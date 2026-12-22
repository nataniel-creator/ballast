//! Reads SWE-agent style logs: the assistant ends each message with one fenced command,
//! the next user message is what the environment printed.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::Regex;

use crate::transcript::{Change, Counter, Entry, Kind, Role};

const REJECTED: &str = "Your proposed edit has introduced new syntax error";

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid pattern")
}

static FENCE: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)```[^\n]*\n(.*?)```"));
static HEADER: LazyLock<Regex> = LazyLock::new(|| re(r"(?m)^\[File: (.+?) \(\d+ lines total\)\]"));
static NUMBERED: LazyLock<Regex> = LazyLock::new(|| re(r"(?m)^(\d+):"));
static EDIT: LazyLock<Regex> = LazyLock::new(|| re(r"^edit\s+(\d+):(\d+)"));
static OPEN_FILE: LazyLock<Regex> = LazyLock::new(|| re(r"\(Open file: (.+?)\)\n"));
static DIRECTORY: LazyLock<Regex> = LazyLock::new(|| re(r"\(Current directory: (.+?)\)\n"));
static REWRITES_TREE: LazyLock<Regex> = LazyLock::new(|| {
    re(r"\bgit\s+(checkout|stash|reset|restore|apply|revert|clean|pull|merge)\b|\bpatch\s")
});
static WRITES_FILE: LazyLock<Regex> =
    LazyLock::new(|| re(r"\bsed\s+-i|\b(rm|mv|cp|tee|truncate)\s|[^0-9&>]>|^>"));

/// The command an assistant message ends with.
pub fn command(text: &str) -> Option<&str> {
    let block = FENCE.captures_iter(text).last()?;
    Some(block.get(1)?.as_str().trim())
}

/// Lines `a..=b` that an `edit a:b` command replaces.
pub fn edit_range(command: &str) -> Option<(u32, u32)> {
    let found = EDIT.captures(command)?;
    Some((found[1].parse().ok()?, found[2].parse().ok()?))
}

pub fn open_file(observation: &str) -> Option<&str> {
    let file = OPEN_FILE.captures(observation)?.get(1)?.as_str();
    (file != "n/a").then_some(file)
}

/// The prompt lines the environment appends to every observation.
pub fn footer(observation: &str) -> &str {
    observation
        .rfind("\n(Open file:")
        .map_or("", |start| &observation[start..])
}

pub fn parse(messages: Vec<(Role, String)>, counter: &Counter) -> Vec<Entry> {
    let mut entries = Vec::with_capacity(messages.len());
    let mut pending: Option<String> = None;
    let mut cwd = String::new();
    let mut seen_files = BTreeSet::new();

    for (role, text) in messages {
        let mut kind = Kind::Prose;
        let mut changes = Vec::new();
        match role {
            Role::Assistant => pending = command(&text).map(str::to_owned),
            Role::User => {
                if let Some(command) = pending.take() {
                    (kind, changes) = observe(&command, &text, &cwd, &seen_files);
                }
                if let Kind::View { file, .. } = &kind {
                    seen_files.insert(file.clone());
                }
                if let Some(found) = DIRECTORY.captures(&text) {
                    cwd = found[1].to_owned();
                }
            }
            Role::System => {}
        }
        let tokens = counter.count(&text);
        entries.push(Entry {
            role,
            text,
            kind,
            changes,
            tokens,
        });
    }
    entries
}

fn observe(
    command: &str,
    text: &str,
    cwd: &str,
    seen_files: &BTreeSet<String>,
) -> (Kind, Vec<Change>) {
    if text.contains(REJECTED) {
        return (Kind::Rejected, Vec::new());
    }

    if let Some(header) = HEADER.captures(text) {
        let file = header[1].to_owned();
        let window = &text[header.get(0).unwrap().end()..];
        let mut numbers = NUMBERED
            .captures_iter(window)
            .filter_map(|n| n[1].parse::<u32>().ok());
        if let Some(first) = numbers.next() {
            let last = numbers.last().unwrap_or(first).max(first);
            let verb = command.split_whitespace().next().unwrap_or("");
            let from_line = match verb {
                "edit" => Some(edit_range(command).map_or(1, |(start, _)| start)),
                "create" => Some(1),
                _ => None,
            };
            let changes = from_line
                .map(|from_line| Change {
                    file: Some(file.clone()),
                    from_line,
                })
                .into_iter()
                .collect();
            return (Kind::View { file, first, last }, changes);
        }
    }

    let changes = if REWRITES_TREE.is_match(command) {
        vec![Change {
            file: None,
            from_line: 1,
        }]
    } else if WRITES_FILE.is_match(command) {
        seen_files
            .iter()
            .filter(|file| command.contains(file.rsplit('/').next().unwrap_or(file)))
            .map(|file| Change {
                file: Some(file.clone()),
                from_line: 1,
            })
            .collect()
    } else {
        Vec::new()
    };
    (
        Kind::Output {
            cwd: cwd.to_owned(),
            command: command.to_owned(),
        },
        changes,
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn window(file: &str, first: u32, last: u32, total: u32, open: &str) -> String {
        let lines: String = (first..=last)
            .map(|n| format!("{n}:line {n} of {file}\n"))
            .collect();
        format!(
            "[File: {file} ({total} lines total)]\n{lines}\n(Open file: {open})\n(Current directory: /repo)\nbash-$"
        )
    }

    pub fn output(body: &str) -> String {
        format!("{body}\n\n(Open file: n/a)\n(Current directory: /repo)\nbash-$")
    }

    pub fn say(command: &str) -> (Role, String) {
        (
            Role::Assistant,
            format!("Let me do this.\n```\n{command}\n```\n"),
        )
    }

    pub fn see(text: String) -> (Role, String) {
        (Role::User, text)
    }

    pub fn start() -> Vec<(Role, String)> {
        vec![
            (Role::System, "You are a programmer.".into()),
            (Role::User, output("Fix the bug in a.py")),
        ]
    }

    #[test]
    fn takes_the_last_fenced_block() {
        let text = "First\n```\nls\n```\nthen\n```bash\nopen a.py 10\n```\n";
        assert_eq!(command(text), Some("open a.py 10"));
        assert_eq!(command("no command here"), None);
    }

    #[test]
    fn classifies_observations() {
        let mut log = start();
        log.push(say("open a.py"));
        log.push(see(window("/repo/a.py", 1, 100, 250, "/repo/a.py")));
        log.push(say("python run.py"));
        log.push(see(output("Traceback\nValueError: boom")));
        log.push(say("edit 40:41\nx = 1\nend_of_edit"));
        log.push(see(format!(
            "{REJECTED}(s).\nERRORS:\n- E999\n{}",
            output("")
        )));
        log.push(say("edit 40:41\n    x = 1\nend_of_edit"));
        log.push(see(window("/repo/a.py", 1, 100, 250, "/repo/a.py")));

        let entries = parse(log, &Counter::new());
        assert_eq!(entries[1].kind, Kind::Prose);
        assert!(!entries[1].is_observation());
        assert_eq!(
            entries[3].kind,
            Kind::View {
                file: "/repo/a.py".into(),
                first: 1,
                last: 100
            }
        );
        assert!(entries[3].changes.is_empty());
        assert_eq!(
            entries[5].kind,
            Kind::Output {
                cwd: "/repo".into(),
                command: "python run.py".into()
            }
        );
        assert_eq!(entries[7].kind, Kind::Rejected);
        assert!(entries[7].changes.is_empty());
        assert_eq!(
            entries[9].changes,
            vec![Change {
                file: Some("/repo/a.py".into()),
                from_line: 40
            }]
        );
        assert!(entries.iter().all(|entry| entry.tokens > 0));
    }

    #[test]
    fn shell_writes_mark_files_changed() {
        let mut log = start();
        log.push(say("open a.py"));
        log.push(see(window("/repo/a.py", 1, 50, 50, "/repo/a.py")));
        log.push(say("sed -i 's/x/y/' a.py"));
        log.push(see(output("")));
        log.push(say("grep -n foo b.py > /dev/null"));
        log.push(see(output("")));
        log.push(say("git checkout ."));
        log.push(see(output("Updated 1 path")));
        log.push(say("python t.py 2>&1"));
        log.push(see(output("ok")));

        let entries = parse(log, &Counter::new());
        assert_eq!(
            entries[5].changes,
            vec![Change {
                file: Some("/repo/a.py".into()),
                from_line: 1
            }]
        );
        assert!(entries[7].changes.is_empty());
        assert_eq!(
            entries[9].changes,
            vec![Change {
                file: None,
                from_line: 1
            }]
        );
        assert!(entries[11].changes.is_empty());
    }

    #[test]
    fn reads_footer_fields() {
        let text = window("/repo/a.py", 1, 3, 3, "/repo/a.py");
        assert_eq!(open_file(&text), Some("/repo/a.py"));
        assert_eq!(open_file(&output("x")), None);
        assert!(footer(&text).starts_with("\n(Open file: /repo/a.py)"));
        assert_eq!(footer("plain"), "");
        assert_eq!(edit_range("edit 12:15\nfoo\nend_of_edit"), Some((12, 15)));
    }
}
