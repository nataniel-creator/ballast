use std::thread;

use serde_json::{Value, json};
use tiny_http::{Header, Response, Server};

use ballast::compact::Limits;
use ballast::openai::Tools;
use ballast::proxy::{Settings, serve};

/// Stands in for the API: answers chat requests with what it was sent, anything else with 404.
fn fake_api() -> String {
    let server = Server::http("127.0.0.1:0").unwrap();
    let address = server.server_addr().to_ip().unwrap();
    thread::spawn(move || {
        for mut request in server.incoming_requests() {
            let mut body = String::new();
            request.as_reader().read_to_string(&mut body).unwrap();
            let key = request
                .headers()
                .iter()
                .find(|header| header.field.equiv("authorization"))
                .map(|header| header.value.to_string());
            let response = if request.url() == "/v1/chat/completions" {
                let answer = json!({"received": body, "authorization": key}).to_string();
                let json = Header::from_bytes("content-type", "application/json").unwrap();
                Response::from_string(answer).with_header(json)
            } else {
                Response::from_string("no such page").with_status_code(404)
            };
            request.respond(response).unwrap();
        }
    });
    format!("http://{address}")
}

fn proxy(upstream: String) -> String {
    let server = Server::http("127.0.0.1:0").unwrap();
    let address = server.server_addr().to_ip().unwrap();
    let settings = Settings {
        upstream,
        limits: Limits::default(),
        tools: Tools::default(),
    };
    thread::spawn(move || serve(server, settings));
    format!("http://{address}")
}

fn listing(first: u32, last: u32) -> String {
    (first..=last)
        .map(|n| format!("{n:>6}\tline {n}\n"))
        .collect()
}

fn call(id: &str, arguments: Value) -> Value {
    json!({"role": "assistant", "content": null, "tool_calls": [{
        "id": id, "type": "function",
        "function": {"name": "str_replace_editor", "arguments": arguments.to_string()},
    }]})
}

#[test]
fn chat_requests_are_compacted_and_the_rest_passes_through() {
    let proxy = proxy(fake_api());
    let client: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .build()
        .into();

    let request = json!({
        "model": "some-model",
        "stream": false,
        "messages": [
            {"role": "user", "content": "Fix a.py"},
            call("c1", json!({"command": "view", "path": "/repo/a.py"})),
            {"role": "tool", "tool_call_id": "c1", "content": listing(1, 80)},
            call("c2", json!({"command": "insert", "path": "/repo/a.py", "insert_line": 40, "new_str": "x"})),
            {"role": "tool", "tool_call_id": "c2", "content": listing(37, 45)},
        ],
    });
    let mut response = client
        .post(format!("{proxy}/v1/chat/completions"))
        .header("authorization", "Bearer test-key")
        .header("content-type", "application/json")
        .send(request.to_string())
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "application/json");
    let answer: Value =
        serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(answer["authorization"], "Bearer test-key");

    let received: Value = serde_json::from_str(answer["received"].as_str().unwrap()).unwrap();
    assert_eq!(received["model"], "some-model");
    let old_view = received["messages"][2]["content"].as_str().unwrap();
    assert!(old_view.contains("\tline 40\n") && !old_view.contains("\tline 41\n"));
    assert!(old_view.ends_with("[/repo/a.py lines 41-80 omitted: edited after this was shown]"));
    for index in [0, 1, 3, 4] {
        assert_eq!(received["messages"][index], request["messages"][index]);
    }
    let keys: Vec<&String> = received.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["model", "stream", "messages"], "key order is kept");

    let mut other = client.get(format!("{proxy}/v1/models")).call().unwrap();
    assert_eq!(other.status(), 404);
    assert_eq!(other.body_mut().read_to_string().unwrap(), "no such page");
}

#[test]
fn unreachable_api_gives_502() {
    let proxy = proxy("http://127.0.0.1:1".into());
    let client: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .build()
        .into();
    let response = client
        .post(format!("{proxy}/v1/chat/completions"))
        .send("{}")
        .unwrap();
    assert_eq!(response.status(), 502);
}
