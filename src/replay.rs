//! Replays recorded agent runs. Before every action the agent took, each method builds the
//! context it would have handed over, and we count what is in it.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result};
use parquet::file::reader::SerializedFileReader;
use parquet::record::reader::RowIter;
use parquet::record::{Field, Row};
use rayon::prelude::*;
use regex::Regex;
use serde::Serialize;

use crate::baselines::{mask, truncate};
use crate::compact::{Limits, compact};
use crate::sweagent;
use crate::transcript::{Counter, Entry, Kind, Role, Slot, context_tokens, stale_views};

/// Contexts at least this long are also reported on their own.
pub const LONG_CONTEXT: usize = 16_000;

static IDENTIFIER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z_][A-Za-z0-9_]{2,}").expect("valid pattern"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Full,
    Mask(usize),
    Truncate(usize),
    Ballast(Option<usize>),
}

impl Method {
    pub fn standard() -> Vec<Method> {
        vec![
            Method::Full,
            Method::Mask(5),
            Method::Mask(10),
            Method::Mask(20),
            Method::Truncate(8_000),
            Method::Truncate(16_000),
            Method::Ballast(None),
            Method::Ballast(Some(16_000)),
            Method::Ballast(Some(8_000)),
        ]
    }

    pub fn name(&self) -> String {
        match self {
            Method::Full => "full history".into(),
            Method::Mask(window) => format!("mask, last {window}"),
            Method::Truncate(budget) => format!("truncate to {}k", budget / 1000),
            Method::Ballast(None) => "ballast".into(),
            Method::Ballast(Some(budget)) => format!("ballast to {}k", budget / 1000),
        }
    }

    pub fn apply(&self, entries: &[Entry], upto: usize, counter: &Counter) -> Vec<Slot> {
        match *self {
            Method::Full => vec![Slot::Kept; upto],
            Method::Mask(window) => mask(entries, upto, window, counter),
            Method::Truncate(budget) => truncate(entries, upto, budget),
            Method::Ballast(budget) => {
                compact(entries, upto, Limits { budget, keep_last: 5 }, counter)
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Tally {
    pub points: u64,
    pub tokens: u64,
    /// Tokens of file views still in context although their lines have changed.
    pub stale_tokens: u64,
    /// File lines the agent has seen that are still current, and how many remain visible.
    pub live_lines: u64,
    pub live_lines_kept: u64,
    /// Names in the agent's next command that occur earlier in the full history,
    /// and how many still occur in the compacted one.
    pub names: u64,
    pub names_kept: u64,
    /// `edit a:b` commands, and those whose target lines are visible in current form.
    pub edits: u64,
    pub edits_visible: u64,
    /// Original size of what was replaced or dropped, by reason.
    pub removed: BTreeMap<String, u64>,
}

impl Tally {
    fn add(&mut self, other: &Tally) {
        self.points += other.points;
        self.tokens += other.tokens;
        self.stale_tokens += other.stale_tokens;
        self.live_lines += other.live_lines;
        self.live_lines_kept += other.live_lines_kept;
        self.names += other.names;
        self.names_kept += other.names_kept;
        self.edits += other.edits;
        self.edits_visible += other.edits_visible;
        for (reason, tokens) in &other.removed {
            *self.removed.entry(reason.clone()).or_default() += tokens;
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Row2 {
    pub method: String,
    pub all: Tally,
    pub long: Tally,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub trajectories: u64,
    pub long_context_tokens: usize,
    pub rows: Vec<Row2>,
}

pub struct Trajectory {
    pub id: String,
    pub messages: Vec<(Role, String)>,
}

pub fn trajectories(path: &Path) -> Result<impl Iterator<Item = Result<Trajectory>>> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let reader = SerializedFileReader::new(file)?;
    Ok(RowIter::from_file_into(Box::new(reader)).map(|row| Ok(trajectory(&row?))))
}

fn trajectory(row: &Row) -> Trajectory {
    let mut id = String::new();
    let mut messages = Vec::new();
    for (name, field) in row.get_column_iter() {
        match (name.as_str(), field) {
            ("instance_id", Field::Str(value)) => id = value.clone(),
            ("trajectory", Field::ListInternal(list)) => {
                messages.extend(list.elements().iter().filter_map(message));
            }
            _ => {}
        }
    }
    Trajectory { id, messages }
}

fn message(field: &Field) -> Option<(Role, String)> {
    let Field::Group(group) = field else { return None };
    let mut role = None;
    let mut text = None;
    let mut system_prompt = None;
    for (name, field) in group.get_column_iter() {
        match (name.as_str(), field) {
            ("role", Field::Str(value)) => {
                role = match value.as_str() {
                    "system" => Some(Role::System),
                    "user" => Some(Role::User),
                    "ai" | "assistant" => Some(Role::Assistant),
                    _ => None,
                }
            }
            ("text", Field::Str(value)) => text = Some(value.clone()),
            ("system_prompt", Field::Str(value)) => system_prompt = Some(value.clone()),
            _ => {}
        }
    }
    Some((role?, text.or(system_prompt)?))
}

pub fn replay(files: &[impl AsRef<Path>], limit: usize, methods: &[Method]) -> Result<Report> {
    let counter = Counter::new();
    let mut totals = vec![[Tally::default(), Tally::default()]; methods.len()];
    let mut seen = 0u64;

    let mut flush = |batch: &mut Vec<Trajectory>| {
        let partial: Vec<Vec<[Tally; 2]>> = std::mem::take(batch)
            .into_par_iter()
            .map(|one| measure(&sweagent::parse(one.messages, &counter), methods, &counter))
            .collect();
        for tallies in partial {
            for (total, tally) in totals.iter_mut().zip(tallies) {
                total[0].add(&tally[0]);
                total[1].add(&tally[1]);
            }
        }
    };

    let mut batch = Vec::new();
    'files: for file in files {
        for one in trajectories(file.as_ref())? {
            if seen as usize >= limit {
                break 'files;
            }
            batch.push(one?);
            seen += 1;
            if batch.len() == 256 {
                flush(&mut batch);
            }
        }
    }
    flush(&mut batch);

    let rows = methods
        .iter()
        .zip(totals)
        .map(|(method, [all, long])| Row2 { method: method.name(), all, long })
        .collect();
    Ok(Report { trajectories: seen, long_context_tokens: LONG_CONTEXT, rows })
}

fn names(text: &str) -> impl Iterator<Item = &str> {
    IDENTIFIER.find_iter(text).map(|found| found.as_str())
}

fn lines<'a>(entry: &'a Entry) -> impl Iterator<Item = (&'a str, u32)> {
    let window = match &entry.kind {
        Kind::View { file, first, last } => Some((file.as_str(), *first..=*last)),
        _ => None,
    };
    window.into_iter().flat_map(|(file, range)| range.map(move |line| (file, line)))
}

pub fn measure(entries: &[Entry], methods: &[Method], counter: &Counter) -> Vec<[Tally; 2]> {
    let mut tallies = vec![[Tally::default(), Tally::default()]; methods.len()];
    let words: Vec<HashSet<&str>> = entries.iter().map(|entry| names(&entry.text).collect()).collect();
    let mut open = None;

    for (at, entry) in entries.iter().enumerate() {
        if entry.role == Role::User {
            open = sweagent::open_file(&entry.text);
        }
        let Some(command) = (entry.role == Role::Assistant).then(|| sweagent::command(&entry.text)).flatten()
        else {
            continue;
        };
        let history = &entries[..at];
        if !history.iter().any(Entry::is_observation) {
            continue;
        }

        let stale = stale_views(entries, at);
        let live: HashSet<(&str, u32)> =
            history.iter().zip(&stale).filter(|(_, stale)| !**stale).flat_map(|(entry, _)| lines(entry)).collect();
        let wanted: HashSet<&str> =
            names(command).filter(|name| words[..at].iter().any(|set| set.contains(name))).collect();
        let target = sweagent::edit_range(command)
            .zip(open)
            .filter(|((start, end), _)| start <= end);
        let full: usize = history.iter().map(|entry| entry.tokens).sum();

        for (method, tally) in methods.iter().zip(&mut tallies) {
            let slots = method.apply(entries, at, counter);
            let mut one = Tally {
                points: 1,
                tokens: context_tokens(history, &slots) as u64,
                live_lines: live.len() as u64,
                names: wanted.len() as u64,
                ..Tally::default()
            };
            let mut visible: HashSet<(&str, u32)> = HashSet::new();
            let mut note_words: HashSet<&str> = HashSet::new();
            for (index, slot) in slots.iter().enumerate() {
                let entry = &history[index];
                match slot {
                    Slot::Kept if stale[index] => one.stale_tokens += entry.tokens as u64,
                    Slot::Kept => visible.extend(lines(entry)),
                    Slot::Stub { text, reason, .. } => {
                        note_words.extend(names(text));
                        *one.removed.entry(format!("{reason:?}").to_lowercase()).or_default() +=
                            entry.tokens as u64;
                    }
                    Slot::Dropped => {
                        *one.removed.entry("dropped".into()).or_default() += entry.tokens as u64;
                    }
                }
            }
            one.live_lines_kept = visible.len() as u64;
            one.names_kept = wanted
                .iter()
                .filter(|name| {
                    note_words.contains(*name)
                        || (0..at).any(|index| slots[index] == Slot::Kept && words[index].contains(*name))
                })
                .count() as u64;
            if let Some(((start, end), file)) = target {
                one.edits = 1;
                one.edits_visible = (start..=end).all(|line| visible.contains(&(file, line))) as u64;
            }
            tally[0].add(&one);
            if full >= LONG_CONTEXT {
                tally[1].add(&one);
            }
        }
    }
    tallies
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sweagent::tests::{output, say, see, start, window};

    const A: &str = "/repo/a.py";

    fn ran(body: &str) -> String {
        output(body).replace("n/a", A)
    }

    fn entries() -> Vec<Entry> {
        let mut log = start();
        log.push(say("open a.py"));
        log.push(see(window(A, 1, 100, 300, A)));
        log.push(say("python check_widget.py"));
        log.push(see(ran("NameError: frobnicate_widget is not defined")));
        log.push(say("edit 10:12\nfixed\nend_of_edit"));
        log.push(see(window(A, 1, 100, 300, A)));
        log.push(say("search_file frobnicate_widget"));
        log.push(see(ran("No matches")));
        log.push(say("edit 20:21\nagain\nend_of_edit"));
        sweagent::parse(log, &Counter::new())
    }

    fn tally(method: Method) -> Tally {
        let counter = Counter::new();
        measure(&entries(), &[method], &counter).remove(0)[0].clone()
    }

    #[test]
    fn full_history_carries_the_stale_view() {
        let full = tally(Method::Full);
        assert_eq!(full.points, 4);
        assert!(full.stale_tokens > 0);
        assert_eq!(full.live_lines, full.live_lines_kept);
        assert_eq!(full.names, full.names_kept);
        assert_eq!((full.edits, full.edits_visible), (2, 2));
        assert!(full.removed.is_empty());
    }

    #[test]
    fn ballast_drops_only_the_stale_view() {
        let full = tally(Method::Full);
        let ours = tally(Method::Ballast(None));
        assert_eq!(ours.stale_tokens, 0);
        assert!(ours.tokens < full.tokens);
        assert_eq!(ours.live_lines_kept, full.live_lines_kept);
        assert_eq!(ours.names_kept, full.names_kept);
        assert_eq!(ours.edits_visible, 2);
        assert_eq!(ours.removed.keys().collect::<Vec<_>>(), vec!["stale"]);
    }

    #[test]
    fn masking_everything_loses_names_and_edit_targets() {
        let masked = tally(Method::Mask(0));
        assert_eq!(masked.live_lines_kept, 0);
        assert_eq!(masked.edits_visible, 0);
        assert!(masked.names_kept < masked.names, "frobnicate_widget only appeared in tool output");
    }
}
