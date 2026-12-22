use std::collections::HashMap;

use tiktoken_rs::CoreBPE;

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

    pub fn touch(&self, file: &str, last_line: u32) -> bool {
        let first_changed = self
            .files
            .get(file)
            .copied()
            .into_iter()
            .chain(self.any)
            .min();
        first_changed.is_some_and(|line| line <= last_line)
    }
}

/// For every entry before `upto`: is it a file view whose lines have changed since?
pub fn stale_views(entries: &[Entry], upto: usize) -> Vec<bool> {
    let mut later = LaterChanges::default();
    let mut stale = vec![false; upto];
    for index in (0..upto).rev() {
        if let Kind::View { file, last, .. } = &entries[index].kind {
            stale[index] = later.touch(file, *last);
        }
        later.add(&entries[index].changes);
    }
    stale
}
