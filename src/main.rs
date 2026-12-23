use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use ballast::compact::{Limits, compact};
use ballast::openai::Tools;
use ballast::proxy::{Settings, serve};
use ballast::replay::{Method, Report, Tally, replay, trajectories};
use ballast::sweagent;
use ballast::transcript::{Counter, Role, Slot, context_tokens};

#[derive(Parser)]
#[command(about = "Context compaction for coding agents that knows what is still on disk")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compare methods on recorded SWE-agent runs (parquet files)
    Replay {
        files: Vec<PathBuf>,
        /// Stop after this many runs
        #[arg(long, default_value_t = usize::MAX)]
        limit: usize,
        /// Also write the numbers as JSON
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Print one recorded run the way the agent would see it after compaction
    Show {
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        row: usize,
        /// Token budget; without it only stale and duplicated content is removed
        #[arg(long)]
        budget: Option<usize>,
    },
    /// Run between an agent and an OpenAI-compatible API, compacting each chat request
    Proxy {
        #[arg(long, default_value = "127.0.0.1:8484")]
        listen: String,
        #[arg(long, default_value = "https://api.openai.com")]
        upstream: String,
        /// Token budget; without it only stale and duplicated content is removed
        #[arg(long)]
        budget: Option<usize>,
        /// Names of the agent's shell tools
        #[arg(long, value_delimiter = ',', default_value = "bash,execute_bash")]
        shell_tool: Vec<String>,
        /// Names of the agent's file tools that follow the str_replace_editor interface
        #[arg(long, value_delimiter = ',', default_value = "str_replace_editor")]
        editor_tool: Vec<String>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Replay { files, limit, json } => {
            if files.is_empty() {
                bail!("give at least one parquet file");
            }
            let report = replay(&files, limit, &Method::standard())?;
            print(&report);
            if let Some(path) = json {
                std::fs::write(&path, serde_json::to_string_pretty(&report)? + "\n")
                    .with_context(|| format!("cannot write {}", path.display()))?;
            }
        }
        Command::Show { file, row, budget } => show(&file, row, budget)?,
        Command::Proxy {
            listen,
            upstream,
            budget,
            shell_tool,
            editor_tool,
        } => {
            let server = tiny_http::Server::http(&listen)
                .map_err(|error| anyhow::anyhow!("cannot listen on {listen}: {error}"))?;
            eprintln!("listening on http://{listen}, forwarding to {upstream}");
            let limits = Limits {
                budget,
                keep_last: 5,
            };
            let tools = Tools {
                shell: shell_tool,
                editor: editor_tool,
            };
            serve(
                server,
                Settings {
                    upstream,
                    limits,
                    tools,
                },
            );
        }
    }
    Ok(())
}

fn percent(part: u64, whole: u64) -> String {
    if whole == 0 {
        "-".into()
    } else {
        format!("{:.1}%", 100.0 * part as f64 / whole as f64)
    }
}

fn table(title: &str, rows: &[(&str, &Tally)]) {
    let Some(full) = rows.first().map(|(_, tally)| tally.tokens) else {
        return;
    };
    println!("\n{title}");
    println!(
        "{:<18} {:>9} {:>8} {:>8} {:>10} {:>10} {:>12}",
        "method", "tokens", "of full", "stale", "code kept", "tool names", "edit target"
    );
    for (name, tally) in rows {
        println!(
            "{:<18} {:>9} {:>8} {:>8} {:>10} {:>10} {:>12}",
            name,
            tally.tokens.checked_div(tally.points).unwrap_or(0),
            percent(tally.tokens, full),
            percent(tally.stale_tokens, tally.tokens),
            percent(tally.live_lines_kept, tally.live_lines),
            percent(tally.names_kept, tally.names),
            percent(tally.edits_visible, tally.edits),
        );
    }
}

fn print(report: &Report) {
    let all: Vec<_> = report
        .rows
        .iter()
        .map(|row| (row.method.as_str(), &row.all))
        .collect();
    let long: Vec<_> = report
        .rows
        .iter()
        .map(|row| (row.method.as_str(), &row.long))
        .collect();
    let points = all.first().map_or(0, |(_, tally)| tally.points);
    println!("{} runs, {} agent actions", report.trajectories, points);
    let check = &report.recheck;
    println!("\nchange tracking, checked on lines the agent was shown again later");
    println!(
        "kept as current  {:>9} lines, {} read the same later",
        check.kept_lines,
        percent(check.kept_same, check.kept_lines)
    );
    println!(
        "marked stale     {:>9} lines, {} read the same later",
        check.stale_lines,
        percent(check.stale_same, check.stale_lines)
    );
    table("all actions", &all);
    table(
        &format!(
            "actions taken with {}k tokens or more of history",
            report.long_context_tokens / 1000
        ),
        &long,
    );

    let Some(ours) = report.rows.iter().find(|row| row.method == "ballast") else {
        return;
    };
    let full = all.first().map_or(0, |(_, tally)| tally.tokens);
    println!("\ntokens ballast saved, by reason, as a share of the full history");
    for (reason, tokens) in &ours.all.saved {
        println!("{reason:<10} {:>8}", percent(*tokens, full));
    }
}

fn show(file: &Path, row: usize, budget: Option<usize>) -> Result<()> {
    let one = trajectories(file)?.nth(row).context("no such row")??;
    let counter = Counter::new();
    let entries = sweagent::parse(one.messages, &counter);
    let slots = compact(
        &entries,
        entries.len(),
        Limits {
            budget,
            keep_last: 5,
        },
        &counter,
    );
    for (entry, slot) in entries.iter().zip(&slots) {
        let who = match entry.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        match slot {
            Slot::Kept => println!("--- {who}\n{}\n", entry.text),
            Slot::Stub { text, reason, .. } => println!("--- {who} ({reason:?})\n{text}\n"),
            Slot::Dropped => {}
        }
    }
    let before: usize = entries.iter().map(|entry| entry.tokens).sum();
    eprintln!(
        "{}: {} tokens, {} after compaction",
        one.id,
        before,
        context_tokens(&entries, &slots)
    );
    Ok(())
}
