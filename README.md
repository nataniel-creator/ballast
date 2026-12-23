# ballast

A coding agent fills its context with tool output, and part of it stops being true while the agent works. It opens a file, edits it, and the old copy stays in the history next to the new one. ballast removes that part first. It makes no model calls. It only tracks what happened to each file after the agent saw it.

```
agent history  --->  what changed after       --->  remove, oldest first
(messages and        each piece was shown           1. file lines edited since they were shown
 tool output)                                       2. file lines that are shown again later
                                                    3. previews of edits the editor rejected
                                                    4. output of a command that was run again
                                                    only if a token budget is set:
                                                    5. the oldest tool output that is left
```

Each removed piece is replaced by a one-line note that says what was there: the file and line range, or the last line of a command's output. Steps 1 to 4 remove nothing the agent could still rely on. Text written by the user or by the agent is never touched.

## Running it

```
cargo run --release -- replay data/train-00000-of-00012.parquet
cargo run --release -- show data/train-00000-of-00012.parquet --row 7
```

`replay` compares methods on recorded agent runs and prints the tables below. `show` prints one run the way the agent would see it after compaction. The recordings are [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) (CC-BY-4.0). Any of its parquet files works:

```
curl -L --create-dirs -o data/train-00000-of-00012.parquet https://huggingface.co/datasets/nebius/SWE-agent-trajectories/resolve/main/data/train-00000-of-00012.parquet
```

## In front of an agent

```
cargo run --release -- proxy --upstream https://api.openai.com
```

This listens on `http://127.0.0.1:8484`. Point the agent's API base URL at `http://127.0.0.1:8484/v1` and every chat request is compacted on its way out. The API key and everything else in the request pass through untouched, responses come back as they are, and the only thing printed is the token count before and after. `--budget 16000` turns on step 5.

The proxy understands a shell tool (`bash`, `execute_bash`) and the `str_replace_editor` file tool, which is what SWE-agent and OpenHands give their models. Other names can be set with `--shell-tool` and `--editor-tool`. Results of tools it does not know are only touched by step 4 and step 5. It has been tested against a stand-in API, not yet with a real agent on a real task.

## Results

6,670 recorded runs with 168,146 agent actions. Before every action each method builds the context it would hand to the model. The table covers the 47,576 actions taken with at least 16k tokens of history, where compaction matters. Tokens are counted with `cl100k_base`.

| method | tokens | of full | stale | code kept | edit target |
|---|---:|---:|---:|---:|---:|
| full history | 21,628 | 100.0% | 11.5% | 100.0% | 89.3% |
| keep last 5 tool outputs | 10,273 | 47.5% | 1.9% | 23.7% | 57.8% |
| keep last 10 tool outputs | 12,137 | 56.1% | 4.5% | 35.7% | 62.5% |
| keep last 20 tool outputs | 15,403 | 71.2% | 8.1% | 57.2% | 72.5% |
| cut oldest messages to 16k | 15,662 | 72.4% | 10.4% | 62.0% | 71.0% |
| ballast, steps 1 to 4 | 13,753 | 63.6% | 0.0% | 100.0% | 89.3% |
| ballast, budget 16k | 12,704 | 58.7% | 0.0% | 85.0% | 88.1% |
| ballast, budget 8k | 9,547 | 44.1% | 0.0% | 27.4% | 64.5% |

`stale` is the share of the context spent on file lines that were edited after they were shown. `code kept` is the share of still-current file lines the agent has seen that are still readable. `edit target` is how often the lines an `edit a:b` command replaces are readable in their current form.

Steps 1 to 4 alone make long contexts 36% smaller and lose none of the current code. Hiding old tool output down to a similar size keeps a third to a half of it. Across all actions the saving is 28.5%: 12.8 points from stale file lines, 6.6 from rejected edit previews, 5.1 from repeated commands, 3.9 from repeated views. With a tight budget the advantage shrinks, and at 8k ballast is close to the baselines.

Full output for all actions is in [results/train-00000.txt](results/train-00000.txt).

## What this does not show

These are counts on recordings. No model was run on the compacted contexts, so nothing here says the agent solves more tasks.

Which lines are stale is decided by ballast's own rule: an edit at line n marks that file as changed from n down. Checked against the recordings, 99.9% of lines kept as current read the same the next time they were shown. Of the lines marked stale, 53% also read the same, so the rule drops more than it must. Changes made through the shell (`sed -i`, `git checkout`) are recognised by pattern and can be missed.

Names the agent uses in its next command and could only know from tool output survive 93.3% of the time on long histories with steps 1 to 4, against 90.1% and 96.2% for keeping the last 10 and 20 outputs. The missing ones were in output of commands that were run again.

The agent in these recordings saw only its last five observations in full, so what it did next already reflects that. `replay` reads only the SWE-agent log format.

Replacing an old message changes the start of the prompt, so a provider-side prompt cache is lost from that message on. The notes are the same on every request until something else changes, but the cost is real and not measured here.
