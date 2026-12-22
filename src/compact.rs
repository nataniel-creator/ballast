//! The method. First drop what is wrong or duplicated: the part of a file view from the
//! first line edited afterwards, views shown again later, previews of rejected edits, earlier
//! runs of a command that was run again. Then, if a budget is set, replace the oldest remaining tool output
//! with one-line notes until the context fits, and shorten the oldest notes if it still
//! does not. What the assistant and the user wrote is never touched.

use std::collections::{HashMap, HashSet};

use crate::sweagent::footer;
use crate::transcript::{Counter, Entry, Kind, LaterChanges, Reason, Slot, context_tokens};

const PREVIEW: &str = "This is how your edit would have looked if applied";
const SHORT_NOTE: &str = "[omitted]";
const HEADER: &str = "[File: ";

#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    /// Token budget for the whole context. `None` only removes stale and duplicated content.
    pub budget: Option<usize>,
    /// Newest observations the budget pass never touches.
    pub keep_last: usize,
}

pub fn compact(entries: &[Entry], upto: usize, limits: Limits, counter: &Counter) -> Vec<Slot> {
    let entries = &entries[..upto];
    let mut slots = vec![Slot::Kept; upto];
    let newest = entries.iter().rposition(Entry::is_observation);

    let mut later = LaterChanges::default();
    let mut shown: HashMap<&str, Vec<(u32, u32)>> = HashMap::new();
    let mut ran: HashSet<(&str, &str)> = HashSet::new();

    for index in (0..upto).rev() {
        let entry = &entries[index];
        let note = match &entry.kind {
            Kind::Prose => None,
            Kind::View { file, first, last } => {
                let current = later.current_upto(file, *last);
                let windows = shown.entry(file).or_default();
                if current < *last {
                    let part = (current >= *first && !covered(windows, *first, current))
                        .then(|| trimmed_view(&entry.text, file, current, *last))
                        .flatten();
                    if part.is_some() {
                        windows.push((*first, current));
                    }
                    let note = part.unwrap_or_else(|| stale_note(file, *first, *last));
                    Some((Reason::Stale, note))
                } else if covered(windows, *first, *last) {
                    Some((Reason::Repeated, repeated_note(file, *first, *last)))
                } else {
                    windows.push((*first, *last));
                    None
                }
            }
            Kind::Rejected => Some((Reason::Rejected, rejected_note(&entry.text))),
            Kind::Output { cwd, command } => (!ran.insert((cwd, command)))
                .then(|| (Reason::Rerun, output_note(&entry.text, "an earlier run"))),
        };
        if let Some((reason, text)) = note
            && Some(index) != newest
        {
            replace(&mut slots[index], entry, text, reason, counter);
        }
        later.add(&entry.changes);
    }

    if let Some(budget) = limits.budget {
        enforce(entries, &mut slots, budget, limits.keep_last, counter);
    }
    slots
}

fn enforce(
    entries: &[Entry],
    slots: &mut [Slot],
    budget: usize,
    keep_last: usize,
    counter: &Counter,
) {
    let observations: Vec<usize> = (0..entries.len())
        .filter(|&index| entries[index].is_observation())
        .collect();
    let evictable = &observations[..observations.len().saturating_sub(keep_last.max(1))];
    let mut total = context_tokens(entries, slots);

    for &index in evictable {
        if total <= budget {
            return;
        }
        let trimmed = matches!(&slots[index], Slot::Stub { text, .. } if text.contains(HEADER));
        if slots[index] != Slot::Kept && !trimmed {
            continue;
        }
        let entry = &entries[index];
        let text = match &entry.kind {
            Kind::View { file, first, last } if trimmed => stale_note(file, *first, *last),
            Kind::View { file, first, last } => budget_view_note(file, *first, *last),
            Kind::Output { .. } => output_note(&entry.text, "this command"),
            Kind::Rejected => rejected_note(&entry.text),
            Kind::Prose => continue,
        };
        replace(&mut slots[index], entry, text, Reason::Budget, counter);
        total = context_tokens(entries, slots);
    }

    let short = counter.count(SHORT_NOTE);
    for &index in evictable {
        if total <= budget {
            return;
        }
        let before = size(&entries[index], &slots[index]);
        if before > short {
            let reason = match &slots[index] {
                Slot::Stub { reason, .. } => *reason,
                _ => Reason::Budget,
            };
            slots[index] = Slot::Stub {
                text: SHORT_NOTE.into(),
                tokens: short,
                reason,
            };
            total -= before - short;
        }
    }
}

fn size(entry: &Entry, slot: &Slot) -> usize {
    match slot {
        Slot::Kept => entry.tokens,
        Slot::Stub { tokens, .. } => *tokens,
        Slot::Dropped => 0,
    }
}

/// Swaps an entry for a note, unless the note would not be shorter.
fn replace(slot: &mut Slot, entry: &Entry, text: String, reason: Reason, counter: &Counter) {
    let tokens = counter.count(&text);
    if tokens < size(entry, slot) {
        *slot = Slot::Stub {
            text,
            tokens,
            reason,
        };
    }
}

fn covered(windows: &[(u32, u32)], first: u32, last: u32) -> bool {
    let mut sorted = windows.to_vec();
    sorted.sort_unstable();
    let mut next = first;
    for (start, end) in sorted {
        if start > next {
            break;
        }
        next = next.max(end.saturating_add(1));
        if next > last {
            return true;
        }
    }
    false
}

/// The view up to line `current`, with a note in place of the rest.
fn trimmed_view(text: &str, file: &str, current: u32, last: u32) -> Option<String> {
    let mut offset = text.find(HEADER)?;
    for line in text[offset..].split_inclusive('\n') {
        let number = line
            .split_once(':')
            .and_then(|(number, _)| number.parse::<u32>().ok());
        if number.is_some_and(|number| number > current) {
            let kept = &text[..offset];
            let from = current + 1;
            return Some(format!(
                "{kept}[{file} lines {from}-{last} omitted: edited after this was shown]"
            ));
        }
        offset += line.len();
    }
    None
}

fn stale_note(file: &str, first: u32, last: u32) -> String {
    format!("[{file} lines {first}-{last} omitted: the file was edited after this was shown]")
}

fn repeated_note(file: &str, first: u32, last: u32) -> String {
    format!("[{file} lines {first}-{last} omitted: shown again below]")
}

fn budget_view_note(file: &str, first: u32, last: u32) -> String {
    format!(
        "[{file} lines {first}-{last} omitted to save space: unchanged since, open the file to see them]"
    )
}

fn rejected_note(text: &str) -> String {
    let head = text.find(PREVIEW).map_or("", |end| text[..end].trim_end());
    format!("{head}\n[preview omitted: the edit was not applied]")
}

fn output_note(text: &str, what: &str) -> String {
    let body = &text[..text.len() - footer(text).len()];
    let lines = body.lines().count();
    let last: String = body
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("")
        .chars()
        .take(200)
        .collect();
    format!("[output of {what} omitted: {lines} lines, ending with: {last}]")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sweagent::parse;
    use crate::sweagent::tests::{output, say, see, start, window};
    use crate::transcript::Role;

    const A: &str = "/repo/a.py";

    fn run(log: Vec<(Role, String)>, limits: Limits) -> (Vec<Entry>, Vec<Slot>) {
        let counter = Counter::new();
        let entries = parse(log, &counter);
        let slots = compact(&entries, entries.len(), limits, &counter);
        (entries, slots)
    }

    fn reason(slot: &Slot) -> Option<Reason> {
        match slot {
            Slot::Stub { reason, .. } => Some(*reason),
            _ => None,
        }
    }

    #[test]
    fn view_is_stale_only_if_its_lines_changed() {
        let mut log = start();
        log.push(say("open a.py"));
        log.push(see(window(A, 1, 100, 300, A)));
        log.push(say("goto 200"));
        log.push(see(window(A, 150, 250, 300, A)));
        log.push(say("edit 120:121\nx\nend_of_edit"));
        log.push(see(window(A, 70, 170, 300, A)));
        log.push(say("python t.py"));
        log.push(see(output("ok")));

        let (_, slots) = run(log, Limits::default());
        assert_eq!(reason(&slots[3]), None, "lines 1-100 are above the edit");
        assert_eq!(reason(&slots[5]), Some(Reason::Stale));
        assert_eq!(reason(&slots[7]), None);
    }

    #[test]
    fn lines_above_an_edit_stay() {
        let mut log = start();
        log.push(say("open a.py"));
        log.push(see(window(A, 1, 100, 300, A)));
        log.push(say("goto 80"));
        log.push(see(window(A, 31, 130, 300, A)));
        log.push(say("edit 60:60\nx\nend_of_edit"));
        log.push(see(window(A, 10, 110, 300, A)));

        let (entries, slots) = run(log.clone(), Limits::default());
        let Slot::Stub { text, reason, .. } = &slots[3] else {
            panic!("expected a stub")
        };
        assert_eq!(*reason, Reason::Stale);
        assert!(text.contains("\n9:line 9 of") && text.contains("\n59:line 59 of"));
        assert!(!text.contains("\n60:line 60 of"));
        assert!(text.ends_with("[/repo/a.py lines 60-100 omitted: edited after this was shown]"));
        let Slot::Stub { text, .. } = &slots[5] else {
            panic!("expected a stub")
        };
        assert!(
            !text.contains(HEADER),
            "lines 31-59 are in the views around it"
        );

        let full = context_tokens(&entries, &vec![Slot::Kept; entries.len()]);
        let (_, slots) = run(
            log,
            Limits {
                budget: Some(full / 3),
                keep_last: 1,
            },
        );
        let Slot::Stub { text, reason, .. } = &slots[3] else {
            panic!("expected a stub")
        };
        assert_eq!(*reason, Reason::Budget);
        assert!(!text.contains(HEADER));
    }

    #[test]
    fn earlier_copy_of_the_same_lines_goes() {
        let mut log = start();
        log.push(say("open a.py"));
        log.push(see(window(A, 1, 100, 300, A)));
        log.push(say("scroll_down"));
        log.push(see(window(A, 101, 200, 300, A)));
        log.push(say("open a.py 60"));
        log.push(see(window(A, 10, 110, 300, A)));
        log.push(say("goto 1"));
        log.push(see(window(A, 1, 100, 300, A)));

        let (_, slots) = run(log, Limits::default());
        assert_eq!(reason(&slots[3]), Some(Reason::Repeated));
        assert_eq!(
            reason(&slots[5]),
            None,
            "lines 111-200 appear nowhere later"
        );
        assert_eq!(
            reason(&slots[7]),
            None,
            "only later views count, and they stop at line 100"
        );
        assert_eq!(reason(&slots[9]), None);
    }

    #[test]
    fn rejected_preview_keeps_the_error() {
        let rejected = format!(
            "Your proposed edit has introduced new syntax error(s).\nERRORS:\n- E999 IndentationError\n\n{PREVIEW}\n{}\nYour changes have NOT been applied.\n{}",
            window(A, 1, 60, 300, A),
            output("")
        );
        let mut log = start();
        log.push(say("edit 5:5\n x\nend_of_edit"));
        log.push(see(rejected.clone()));

        let (_, slots) = run(log.clone(), Limits::default());
        assert_eq!(
            slots[3],
            Slot::Kept,
            "the newest observation is never touched"
        );

        log.push(say("edit 5:5\nx\nend_of_edit"));
        log.push(see(window(A, 1, 100, 300, A)));
        let (_, slots) = run(log, Limits::default());
        let Slot::Stub { text, reason, .. } = &slots[3] else {
            panic!("expected a stub")
        };
        assert_eq!(*reason, Reason::Rejected);
        assert!(text.contains("E999 IndentationError"));
        assert!(!text.contains("line 30 of"));
        assert!(!text.contains("bash-$"));
    }

    #[test]
    fn only_the_last_run_of_a_command_keeps_its_output() {
        let failure = "Traceback (most recent call last):\n".repeat(20) + "ValueError: boom";
        let mut log = start();
        log.push(say("python t.py"));
        log.push(see(output(&failure)));
        log.push(say("ls"));
        log.push(see(output("a.py\nt.py")));
        log.push(say("python t.py"));
        log.push(see(output("all good")));

        let (_, slots) = run(log, Limits::default());
        let Slot::Stub { text, reason, .. } = &slots[3] else {
            panic!("expected a stub")
        };
        assert_eq!(*reason, Reason::Rerun);
        assert!(text.contains("ending with: ValueError: boom"));
        assert_eq!(slots[5], Slot::Kept);
        assert_eq!(slots[7], Slot::Kept);
    }

    #[test]
    fn budget_takes_the_oldest_output_first_and_spares_the_newest() {
        let long = "result line\n".repeat(150);
        let mut log = start();
        log.push(say("python a.py"));
        log.push(see(output(&long)));
        log.push(say("open a.py"));
        log.push(see(window(A, 1, 100, 300, A)));
        log.push(say("python b.py"));
        log.push(see(output(&long)));
        log.push(say("open b.py"));
        log.push(see(window("/repo/b.py", 1, 100, 300, "/repo/b.py")));

        let (entries, untouched) = run(log.clone(), Limits::default());
        assert!(untouched.iter().all(|slot| *slot == Slot::Kept));
        let full = context_tokens(&entries, &untouched);

        let (_, slots) = run(
            log.clone(),
            Limits {
                budget: Some(full - 10),
                keep_last: 1,
            },
        );
        assert_eq!(reason(&slots[3]), Some(Reason::Budget));
        assert_eq!(slots[5], Slot::Kept);

        let (entries, slots) = run(
            log,
            Limits {
                budget: Some(0),
                keep_last: 1,
            },
        );
        assert!(matches!(&slots[3], Slot::Stub { text, .. } if text == SHORT_NOTE));
        assert_eq!(reason(&slots[5]), Some(Reason::Budget));
        assert_eq!(reason(&slots[7]), Some(Reason::Budget));
        assert_eq!(slots[9], Slot::Kept);
        assert!(
            slots
                .iter()
                .zip(&entries)
                .all(|(slot, entry)| entry.is_observation() || *slot == Slot::Kept)
        );
    }

    #[test]
    fn never_makes_the_context_longer() {
        let mut log = start();
        log.push(say("ls"));
        log.push(see(output("a")));
        log.push(say("ls"));
        log.push(see(output("a")));
        let (entries, slots) = run(
            log,
            Limits {
                budget: Some(0),
                keep_last: 1,
            },
        );
        let kept: usize = entries.iter().map(|entry| entry.tokens).sum();
        assert!(context_tokens(&entries, &slots) <= kept);
    }

    #[test]
    fn coverage_needs_no_gaps() {
        assert!(covered(&[(1, 50), (51, 120)], 10, 100));
        assert!(covered(&[(40, 120), (1, 50)], 10, 100));
        assert!(!covered(&[(1, 50), (52, 120)], 10, 100));
        assert!(!covered(&[(20, 120)], 10, 100));
        assert!(!covered(&[], 1, 1));
    }
}
