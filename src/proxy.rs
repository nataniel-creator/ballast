//! A local server that sits between an agent and an OpenAI-compatible API. Chat requests
//! are compacted on the way out; everything else, and every response, passes through as is.

use std::io::{Read, Write};
use std::sync::Arc;
use std::thread;

use anyhow::{Context, Result};
use serde_json::Value;
use tiny_http::{Method, Request, Response, Server};
use ureq::http;

use crate::compact::{Limits, compact};
use crate::openai::{self, Tools};
use crate::transcript::{Counter, context_tokens};

/// Headers that describe one connection or one encoding of the body, not the message.
const HOP_HEADERS: [&str; 6] = [
    "host",
    "connection",
    "content-length",
    "transfer-encoding",
    "accept-encoding",
    "content-encoding",
];

pub struct Settings {
    /// Where requests go, e.g. `https://api.openai.com`.
    pub upstream: String,
    pub limits: Limits,
    pub tools: Tools,
}

pub fn serve(server: Server, settings: Settings) {
    let settings = Arc::new(settings);
    let counter = Arc::new(Counter::new());
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .build()
        .into();

    for request in server.incoming_requests() {
        let (settings, counter, agent) = (settings.clone(), counter.clone(), agent.clone());
        thread::spawn(move || {
            if let Err(error) = forward(request, &settings, &counter, &agent) {
                eprintln!("{error:#}");
            }
        });
    }
}

/// Compacts the messages of a chat request. Returns the new body with the token counts
/// before and after, or `None` if there is nothing to change.
pub fn compact_request(
    body: &[u8],
    settings: &Settings,
    counter: &Counter,
) -> Option<(Vec<u8>, usize, usize)> {
    let mut request: Value = serde_json::from_slice(body).ok()?;
    let messages = request.get_mut("messages")?.as_array_mut()?;
    let entries = openai::parse(messages, &settings.tools, counter);
    let slots = compact(&entries, entries.len(), settings.limits, counter);
    let before: usize = entries.iter().map(|entry| entry.tokens).sum();
    let after = context_tokens(&entries, &slots);
    if after == before {
        return None;
    }
    openai::apply(messages, &slots);
    Some((serde_json::to_vec(&request).ok()?, before, after))
}

fn forward(
    mut request: Request,
    settings: &Settings,
    counter: &Counter,
    agent: &ureq::Agent,
) -> Result<()> {
    let mut body = Vec::new();
    request.as_reader().read_to_end(&mut body)?;
    let path = request.url().to_owned();
    let is_chat = *request.method() == Method::Post
        && path
            .split('?')
            .next()
            .unwrap_or("")
            .ends_with("/chat/completions");
    if is_chat && let Some((smaller, before, after)) = compact_request(&body, settings, counter) {
        eprintln!("{before} -> {after} tokens");
        body = smaller;
    }

    let mut outgoing = http::Request::builder()
        .method(request.method().as_str())
        .uri(format!("{}{path}", settings.upstream.trim_end_matches('/')));
    for header in request.headers() {
        if !HOP_HEADERS.iter().any(|name| header.field.equiv(name)) {
            outgoing = outgoing.header(header.field.as_str().as_str(), header.value.as_str());
        }
    }
    let sent = if body.is_empty() {
        outgoing.body(()).map(|outgoing| agent.run(outgoing))
    } else {
        outgoing.body(body).map(|outgoing| agent.run(outgoing))
    };
    let response = match sent.context("bad request").and_then(|sent| Ok(sent?)) {
        Ok(response) => response,
        Err(error) => {
            let message = format!("ballast could not reach the API: {error:#}\n");
            request.respond(Response::from_string(message).with_status_code(502))?;
            return Err(error);
        }
    };

    let status = response.status();
    let mut out = request.into_writer();
    let reason = status.canonical_reason().unwrap_or("");
    write!(out, "HTTP/1.1 {} {reason}\r\n", status.as_u16())?;
    for (name, value) in response.headers() {
        if !HOP_HEADERS.contains(&name.as_str()) {
            out.write_all(name.as_str().as_bytes())?;
            out.write_all(b": ")?;
            out.write_all(value.as_bytes())?;
            out.write_all(b"\r\n")?;
        }
    }
    out.write_all(b"transfer-encoding: chunked\r\nconnection: close\r\n\r\n")?;

    // Written chunk by chunk and flushed each time, so streamed answers arrive as they come.
    let mut reader = response.into_body().into_reader();
    let mut buffer = [0u8; 8192];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        write!(out, "{read:x}\r\n")?;
        out.write_all(&buffer[..read])?;
        out.write_all(b"\r\n")?;
        out.flush()?;
    }
    out.write_all(b"0\r\n\r\n")?;
    out.flush()?;
    Ok(())
}
