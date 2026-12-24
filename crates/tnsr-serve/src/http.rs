use super::{Chat, Model, Request};
use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};
use tiny_http::{Header, Method, Request as HttpRequest, Response, Server};
use tnsr_inference::TokenSession;

const MAX_BODY: u64 = 1024 * 1024;

fn reply(req: HttpRequest, status: u16, value: Value) {
    let mut response = Response::from_string(value.to_string()).with_status_code(status);
    if let Ok(header) = Header::from_bytes("Content-Type", "application/json") {
        response.add_header(header);
    }
    let _ = req.respond(response);
}

fn error(req: HttpRequest, status: u16, message: &str) {
    let kind = match status {
        429 => "rate_limit_error",
        500 => "server_error",
        _ => "invalid_request_error",
    };
    reply(
        req,
        status,
        json!({"error":{"type":kind,"message":message}}),
    );
}

fn frame(writer: &mut dyn Write, data: &str) -> std::io::Result<()> {
    let event = format!("data: {data}\n\n");
    write!(writer, "{:x}\r\n{event}\r\n", event.len())?;
    writer.flush()
}

// Leave room for a newly scheduled writer to drain a short burst. Never
// indefinitely retain the resident session waiting for a slow socket.
fn send_event(tx: &SyncSender<String>, mut event: String) -> Result<()> {
    let deadline = Instant::now() + Duration::from_millis(100);
    loop {
        match tx.try_send(event) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Full(data)) if Instant::now() < deadline => {
                event = data;
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(_) => return Err(anyhow!("stream cancelled or stalled")),
        }
    }
}

fn handle(
    mut req: HttpRequest,
    id: &str,
    model: &impl Model,
    session: &mut impl TokenSession,
    writers: &Arc<AtomicUsize>,
) {
    let mut body = vec![];
    if req
        .as_reader()
        .take(MAX_BODY + 1)
        .read_to_end(&mut body)
        .is_err()
        || body.len() as u64 > MAX_BODY
    {
        return error(req, 413, "invalid or oversized request");
    }
    let Ok(chat) = serde_json::from_slice::<Chat>(&body) else {
        return error(req, 400, "invalid request or unsupported option");
    };
    if chat.model != id {
        return error(req, 404, "unknown model");
    };
    let request = match Request::new(&chat, model, session.capacity()) {
        Ok(r) => r,
        Err(e) => return error(req, 400, &e.to_string()),
    };
    if !chat.stream {
        return match request.run(model, session, |_| Ok(())) {
            Ok(response) => reply(req, 200, response),
            Err(_) => error(req, 500, "generation failed"),
        };
    }
    // A slow client can retain at most this many events, never the decoder.
    // Dropping the receiver propagates a disconnect to the generation loop.
    if writers.load(Ordering::Acquire) >= 8 {
        return error(req, 429, "too many streaming clients");
    }
    let active = writers.clone();
    active.fetch_add(1, Ordering::AcqRel);
    let (send, receive) = sync_channel::<String>(32);
    std::thread::spawn(move || {
        let mut output = req.into_writer();
        let write = || -> std::io::Result<()> {
            output.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
            for data in receive {
                frame(&mut output, &data)?;
            }
            output.write_all(b"0\r\n\r\n")?;
            output.flush()
        };
        let _ = write();
        active.fetch_sub(1, Ordering::AcqRel);
    });
    let result = request.run(model, session, |v| send_event(&send, v.to_string()));
    let final_event = if result.is_err() {
        json!({"error":{"type":"server_error","message":"generation failed"}}).to_string()
    } else {
        "[DONE]".into()
    };
    let _ = send_event(&send, final_event);
}

/// Keep one decoder resident. The receiver accepts requests while generation
/// runs, but only a bounded number can wait for that decoder.
pub fn serve(
    server: Server,
    id: &str,
    model: &impl Model,
    session: &mut impl TokenSession,
    queue: usize,
) -> Result<()> {
    let (send, receive) = sync_channel(queue);
    let name = id.to_owned();
    let listing = json!({
        "object": "list",
        "data": [{"object": "model", "id": name, "created": 0, "owned_by": "local"}],
    });
    std::thread::Builder::new()
        .name("admission".into())
        .spawn(move || {
            for req in server.incoming_requests() {
                match (req.method(), req.url()) {
                    (Method::Get, "/v1/models") => reply(req, 200, listing.clone()),
                    (Method::Post, "/v1/chat/completions") => match send.try_send(req) {
                        Ok(()) => (),
                        Err(TrySendError::Full(req)) => error(req, 429, "generation queue full"),
                        Err(TrySendError::Disconnected(_)) => break,
                    },
                    _ => error(req, 404, "unknown endpoint"),
                }
            }
        })?;
    let writers = Arc::new(AtomicUsize::new(0));
    for req in receive {
        handle(req, id, model, session, &writers);
    }
    Ok(())
}
