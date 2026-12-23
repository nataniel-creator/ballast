use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

use regex::Regex;
use tiktoken_rs::CoreBPE;

static REWRITES_TREE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bgit\s+(checkout|stash|reset|restore|apply|revert|clean|pull|merge)\b|\bpatch\s")
        .expect("valid pattern")
});
static WRITES_FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bsed\s+-i|\b(rm|mv|cp|tee|truncate)\s|[^0-9&>]>|^>").expect("valid pattern")
});

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Prompts, the task and everything the assistant wrote. Never compacted.
    Prose,
    /// A window of a file, lines `first..=last`.
    View {
        file: String,
        first: u32,
        last: u32,
    },
    /// Preview of an edit the editor refused to apply.
    Rejected,
    Output {
        cwd: String,
        command: String,
    },
}

/// Something that happened to files on disk right before an entry was recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    /// `None` when any file may have changed, e.g. after `git checkout`.
    pub file: Option<String>,
    /// Lines above this one are untouched.
    pub from_line: u32,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub role: Role,
    pub text: String,
    pub kind: Kind,
    pub changes: Vec<Change>,
    pub tokens: usize,
}

impl Entry {
    pub fn is_observation(&self) -> bool {
        self.role == Role::User && self.kind != Kind::Prose
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reason {
    Stale,
    Repeated,
    Rejected,
    Rerun,
    Budget,
    Masked,
}

/// What a method decided to put in the context in place of one entry.
#[derive(Clone, Debug, PartialEq)]
pub enum Slot {
    Kept,
    Stub {
        text: String,
        tokens: usize,
        reason: Reason,
    },
    Dropped,
}

pub fn context_tokens(entries: &[Entry], slots: &[Slot]) -> usize {
    entries
        .iter()
        .zip(slots)
        .map(|(entry, slot)| match slot {
            Slot::Kept => entry.tokens,
            Slot::Stub { tokens, .. } => *tokens,
            Slot::Dropped => 0,
        })
        .sum()
}

pub struct Counter(CoreBPE);

impl Counter {
    pub fn new() -> Self {
        Counter(tiktoken_rs::cl100k_base().expect("bundled vocabulary loads"))
    }

    pub fn count(&self, text: &str) -> usize {
        self.0.count_ordinary(text)
    }
}

impl Default for Counter {
    fn default() -> Self {
        Self::new()
    }
}

/// Changes collected while walking a transcript backwards, so that at any entry it
/// holds exactly the changes that happened after it.
#[derive(Default)]
pub struct LaterChanges<'a> {
    files: HashMap<&'a str, u32>,
    any: Option<u32>,
}

impl<'a> LaterChanges<'a> {
    pub fn add(&mut self, changes: &'a [Change]) {
        for change in changes {
            let slot = match &change.file {
                Some(file) => self.files.entry(file).or_insert(u32::MAX),
                None => self.any.get_or_insert(u32::MAX),
            };
            *slot = (*slot).min(change.from_line);
        }
    }

    /// Last line of a view ending at `last` that no later change can have touched.
    /// A result below the view's first line means none of it is current any more.
    pub fn current_upto(&self, file: &str, last: u32) -> u32 {
        let changed = self
            .files
            .get(file)
            .copied()
            .into_iter()
            .chain(self.any)
            .min();
        changed.map_or(last, |line| last.min(line.saturating_sub(1)))
    }
}

/// For every entry before `upto` that is a file view: the last line of it that is still current.
pub fn current_upto(entries: &[Entry], upto: usize) -> Vec<u32> {
    let mut later = LaterChanges::default();
    let mut current = vec![0; upto];
    for index in (0..upto).rev() {
        if let Kind::View { file, last, .. } = &entries[index].kind {
            current[index] = later.current_upto(file, *last);
        }
        later.add(&entries[index].changes);
    }
    current
}

/// Guesses which of the files shown so far a shell command has changed.
pub fn shell_changes(command: &str, seen_files: &BTreeSet<String>) -> Vec<Change> {
    if REWRITES_TREE.is_match(command) {
        return vec![Change {
            file: None,
            from_line: 1,
        }];
    }
    if !WRITES_FILE.is_match(command) {
        return Vec::new();
    }
    seen_files
        .iter()
        .filter(|file| command.contains(file.rsplit('/').next().unwrap_or(file)))
        .map(|file| Change {
            file: Some(file.clone()),
            from_line: 1,
        })
        .collect()
}

/// The number a line of a file listing starts with, as in `12:text` or `    12\ttext`.
pub fn line_number(line: &str) -> Option<u32> {
    let line = line.trim_start();
    let rest = line.trim_start_matches(|c: char| c.is_ascii_digit());
    if rest.starts_with(':') || rest.starts_with('\t') {
        line[..line.len() - rest.len()].parse().ok()
    } else {
        None
    }
}
