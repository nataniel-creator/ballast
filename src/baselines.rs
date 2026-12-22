//! What agents usually do instead: hide old tool output, or cut the oldest messages.

use crate::transcript::{Counter, Entry, Reason, Slot};

/// Keeps the newest `window` observations and replaces older ones with a one-line note.
pub fn mask(entries: &[Entry], upto: usize, window: usize, counter: &Counter) -> Vec<Slot> {
    let mut slots = vec![Slot::Kept; upto];
    let mut newer = 0;
    for index in (0..upto).rev() {
        let entry = &entries[index];
        if !entry.is_observation() {
            continue;
        }
        if newer >= window {
            let text = format!(
                "Old environment output: ({} lines omitted)",
                entry.text.lines().count()
            );
            let tokens = counter.count(&text);
            if tokens < entry.tokens {
                slots[index] = Slot::Stub {
                    text,
                    tokens,
                    reason: Reason::Masked,
                };
            }
        }
        newer += 1;
    }
    slots
}

/// Keeps the system prompt, the task and as many of the newest messages as fit.
pub fn truncate(entries: &[Entry], upto: usize, budget: usize) -> Vec<Slot> {
    let head = upto.min(2);
    let mut slots = vec![Slot::Dropped; upto];
    slots[..head].fill(Slot::Kept);
    let mut total: usize = entries[..head].iter().map(|entry| entry.tokens).sum();
    for index in (head..upto).rev() {
        total += entries[index].tokens;
        if total > budget {
            break;
        }
        slots[index] = Slot::Kept;
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sweagent::parse;
    use crate::sweagent::tests::{output, say, see, start};

    fn log() -> Vec<Entry> {
        let mut log = start();
        for step in 0..4 {
            log.push(say(&format!("python step{step}.py")));
            log.push(see(output(&"some output\n".repeat(30))));
        }
        parse(log, &Counter::new())
    }

    #[test]
    fn mask_keeps_the_newest_outputs() {
        let entries = log();
        let slots = mask(&entries, entries.len(), 2, &Counter::new());
        let masked: Vec<usize> = (0..slots.len())
            .filter(|&index| matches!(slots[index], Slot::Stub { .. }))
            .collect();
        assert_eq!(masked, vec![3, 5]);
        assert_eq!(slots[1], Slot::Kept, "the task is not tool output");
    }

    #[test]
    fn truncate_keeps_head_and_tail() {
        let entries = log();
        let head: usize = entries[..2].iter().map(|entry| entry.tokens).sum();
        let tail: usize = entries[8..].iter().map(|entry| entry.tokens).sum();
        let slots = truncate(&entries, entries.len(), head + tail);
        let kept: Vec<usize> = (0..slots.len())
            .filter(|&index| slots[index] == Slot::Kept)
            .collect();
        assert_eq!(kept, vec![0, 1, 8, 9]);
    }
}
