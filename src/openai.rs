//! Reads the messages of an OpenAI chat request. Tool results are matched to the calls they
//! answer: a shell tool, or the `str_replace_editor` file tool that SWE-agent and OpenHands
//! give their models. Results of any other tool are treated as plain command output.

use std::collections::{BTreeSet, HashMap};

use serde_json::Value;

use crate::transcript::{Change, Counter, Entry, Kind, Role, Slot, line_number, shell_changes};

#[derive(Clone, Debug)]
pub struct Tools {
    pub shell: Vec<String>,
    pub editor: Vec<String>,
}

impl Default for Tools {
    fn default() -> Self {
        Tools {
            shell: vec!["bash".into(), "execute_bash".into()],
            editor: vec!["str_replace_editor".into()],
        }
    }
}

struct Call<'a> {
    name: &'a str,
    raw: &'a str,
    arguments: Value,
}

pub fn parse(messages: &[Value], tools: &Tools, counter: &Counter) -> Vec<Entry> {
    let mut calls: HashMap<&str, Call> = HashMap::new();
    let mut seen_files = BTreeSet::new();
    let mut entries = Vec::with_capacity(messages.len());

    for message in messages {
        let role = message["role"].as_str().unwrap_or("");
        let text = text_of(&message["content"]);
        let mut kind = Kind::Prose;
        let mut changes = Vec::new();
        let mut tokens = 0;

        for call in message["tool_calls"].as_array().into_iter().flatten() {
            let function = &call["function"];
            let raw = function["arguments"].as_str().unwrap_or("");
            tokens += counter.count(raw);
            if let (Some(id), Some(name)) = (call["id"].as_str(), function["name"].as_str()) {
                let arguments = serde_json::from_str(raw).unwrap_or(Value::Null);
                calls.insert(
                    id,
                    Call {
                        name,
                        raw,
                        arguments,
                    },
                );
            }
        }
        if role == "tool"
            && let Some(text) = &text
            && let Some(call) = message["tool_call_id"]
                .as_str()
                .and_then(|id| calls.get(id))
        {
            (kind, changes) = observe(call, text, tools, &seen_files);
            if let Kind::View { file, .. } = &kind {
                seen_files.insert(file.clone());
            }
        }

        let text = text.unwrap_or_default();
        tokens += counter.count(&text);
        let role = match role {
            "system" | "developer" => Role::System,
            "assistant" => Role::Assistant,
            _ => Role::User,
        };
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

/// Puts the notes into the request in place of the tool results they stand for.
pub fn apply(messages: &mut [Value], slots: &[Slot]) {
    for (message, slot) in messages.iter_mut().zip(slots) {
        if let Slot::Stub { text, .. } = slot {
            message["content"] = Value::String(text.clone());
        }
    }
}

/// Message content as text, or `None` if it holds anything else, such as an image.
fn text_of(content: &Value) -> Option<String> {
    match content {
        Value::Null => Some(String::new()),
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                (part["type"] == "text")
                    .then(|| part["text"].as_str())
                    .flatten()
            })
            .collect::<Option<Vec<_>>>()
            .map(|texts| texts.join("\n")),
        _ => None,
    }
}

fn observe(
    call: &Call,
    text: &str,
    tools: &Tools,
    seen_files: &BTreeSet<String>,
) -> (Kind, Vec<Change>) {
    let named = |names: &[String]| names.iter().any(|name| name == call.name);
    let output = |command: String| Kind::Output {
        cwd: String::new(),
        command,
    };
    let other = || output(format!("{} {}", call.name, call.raw));

    if named(&tools.shell) {
        let command = call.arguments["command"].as_str().unwrap_or(call.raw);
        return (
            output(command.to_owned()),
            shell_changes(command, seen_files),
        );
    }
    let Some(file) = call.arguments["path"]
        .as_str()
        .filter(|_| named(&tools.editor))
    else {
        return (other(), Vec::new());
    };

    let failed = text.trim_start().starts_with("ERROR") || text.contains("No replacement was");
    let mut numbers = text.lines().filter_map(line_number);
    let window = numbers
        .next()
        .map(|first| (first, numbers.next_back().unwrap_or(first).max(first)));
    let from_line = match call.arguments["command"].as_str().unwrap_or("") {
        "view" => None,
        _ if failed => None,
        "insert" => Some(call.arguments["insert_line"].as_u64().unwrap_or(0) as u32 + 1),
        "str_replace" => Some(window.map_or(1, |(first, _)| first)),
        _ => Some(1),
    };
    let changes = from_line
        .map(|from_line| Change {
            file: Some(file.to_owned()),
            from_line,
        })
        .into_iter()
        .collect();
    let kind = match window {
        Some((first, last)) if !failed => Kind::View {
            file: file.to_owned(),
            first,
            last,
        },
        _ => other(),
    };
    (kind, changes)
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::json;

    use super::*;
    use crate::compact::{Limits, compact};
    use crate::transcript::Reason;

    pub fn listing(file: &str, first: u32, last: u32) -> String {
        let lines: String = (first..=last)
            .map(|n| format!("{n:>6}\tline {n} of {file}\n"))
            .collect();
        format!("Here's the result of running `cat -n` on {file}:\n{lines}")
    }

    pub fn call(id: &str, name: &str, arguments: Value) -> Value {
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": id, "type": "function",
            "function": {"name": name, "arguments": arguments.to_string()},
        }]})
    }

    pub fn result(id: &str, content: &str) -> Value {
        json!({"role": "tool", "tool_call_id": id, "content": content})
    }

    pub fn conversation() -> Vec<Value> {
        let file = "/repo/a.py";
        let edited = format!(
            "The file {file} has been edited. {}",
            listing(file, 56, 64).replace("line 60 of", "changed")
        );
        vec![
            json!({"role": "system", "content": "You are a programmer."}),
            json!({"role": "user", "content": [{"type": "text", "text": "Fix a.py"}]}),
            call(
                "c1",
                "str_replace_editor",
                json!({"command": "view", "path": file}),
            ),
            result("c1", &listing(file, 1, 100)),
            call("c2", "bash", json!({"command": "python t.py"})),
            result("c2", &"Traceback\n".repeat(30)),
            call(
                "c3",
                "str_replace_editor",
                json!({"command": "str_replace", "path": file, "old_str": "a", "new_str": "b"}),
            ),
            result("c3", &edited),
            call("c4", "bash", json!({"command": "python t.py"})),
            result("c4", "ok"),
            call("c5", "grep_tool", json!({"pattern": "x"})),
            result("c5", "a.py:3"),
        ]
    }

    #[test]
    fn matches_results_to_calls() {
        let entries = parse(&conversation(), &Tools::default(), &Counter::new());
        assert_eq!(entries[1].text, "Fix a.py");
        assert!(!entries[1].is_observation());
        assert_eq!(
            entries[3].kind,
            Kind::View {
                file: "/repo/a.py".into(),
                first: 1,
                last: 100
            }
        );
        assert_eq!(
            entries[5].kind,
            Kind::Output {
                cwd: String::new(),
                command: "python t.py".into()
            }
        );
        assert_eq!(
            entries[7].changes,
            vec![Change {
                file: Some("/repo/a.py".into()),
                from_line: 56
            }]
        );
        assert!(matches!(
            entries[7].kind,
            Kind::View {
                first: 56,
                last: 64,
                ..
            }
        ));
        assert!(
            matches!(&entries[11].kind, Kind::Output { command, .. } if command.starts_with("grep_tool "))
        );
        assert!(entries[2].tokens > 0, "call arguments count");
    }

    #[test]
    fn failed_edits_and_unknown_content_change_nothing() {
        let mut messages = conversation();
        messages[7] = result("c3", "ERROR: No replacement was performed.");
        messages[9] = json!({"role": "tool", "tool_call_id": "c4", "content": [
            {"type": "image_url", "image_url": {"url": "data:..."}}
        ]});
        let entries = parse(&messages, &Tools::default(), &Counter::new());
        assert!(entries[7].changes.is_empty());
        assert!(matches!(entries[7].kind, Kind::Output { .. }));
        assert_eq!(entries[9].kind, Kind::Prose);
    }

    #[test]
    fn notes_replace_tool_results_only() {
        let counter = Counter::new();
        let mut messages = conversation();
        let original = messages.clone();
        let entries = parse(&messages, &Tools::default(), &counter);
        let slots = compact(&entries, entries.len(), Limits::default(), &counter);
        apply(&mut messages, &slots);

        let reasons: Vec<Option<Reason>> = slots
            .iter()
            .map(|slot| match slot {
                Slot::Stub { reason, .. } => Some(*reason),
                _ => None,
            })
            .collect();
        assert_eq!(reasons[3], Some(Reason::Stale));
        assert_eq!(reasons[5], Some(Reason::Rerun));
        assert_eq!(reasons.iter().flatten().count(), 2);

        let view = messages[3]["content"].as_str().unwrap();
        assert!(view.contains("\tline 55 of") && !view.contains("\tline 56 of"));
        assert!(view.ends_with("[/repo/a.py lines 56-100 omitted: edited after this was shown]"));
        for index in [0, 1, 2, 4, 6, 7, 8, 9, 10, 11] {
            assert_eq!(messages[index], original[index]);
        }
        assert_eq!(messages[3]["tool_call_id"], "c1");
    }
}
