use laya_onnx::{LayaEngine, LayaOptions, Question, QuestionSet};
use serde_json::{json, Value};
use std::{env, io::{Read, Write}, net::{TcpListener, TcpStream}, path::PathBuf, sync::Arc};

fn response(status: &str, body: Value) -> Vec<u8> {
    let data = body.to_string();
    format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}", data.len()).into_bytes()
}

fn question_set(value: &Value) -> Result<QuestionSet, String> {
    let object = value.as_object().ok_or("questions must be an object")?;
    let mut set = QuestionSet::new();
    for (id, raw) in object {
        let q = raw.as_object().ok_or_else(|| format!("question '{id}' must be an object"))?;
        let instructions = q.get("instructions").cloned().unwrap_or(Value::String(id.clone()));
        let kind = q.get("type").and_then(Value::as_str).unwrap_or("noul");
        let question = match kind {
            "choice" => {
                let criteria = q.get("criteria").and_then(Value::as_object).ok_or_else(|| format!("choice '{id}' needs criteria"))?;
                Question::choice(instructions, criteria.iter().map(|(label, description)| (label.clone(), description.clone())))
                    .map_err(|e| e.to_string())?
            }
            "score" => {
                let levels = q.get("levels").and_then(Value::as_array).ok_or_else(|| format!("score '{id}' needs levels"))?;
                Question::score(instructions, levels.clone()).map_err(|e| e.to_string())?
            }
            "noul" => Question::noul(instructions, q.get("if_false").cloned().unwrap_or(Value::Null), q.get("if_true").cloned().unwrap_or(Value::Null)),
            other => return Err(format!("unsupported question type '{other}'")),
        };
        set.insert(id.clone(), question).map_err(|e| e.to_string())?;
    }
    Ok(set)
}

fn result_json(result: laya_onnx::LayaResult) -> Value {
    let answers = result.iter().map(|(id, answer)| {
        let value = match answer {
            laya_onnx::Answer::Choice(choice) => json!({"type":"choice", "choice":choice.choice, "probabilities":choice.probabilities.iter().map(|(k,v)|(k.clone(),json!(v))).collect::<serde_json::Map<_,_>>(), "confidence":answer.confidence(), "answer_confidence":answer.answer_confidence()}),
            laya_onnx::Answer::Score(score) => json!({"type":"score", "score":score.score, "legend":score.legend, "probabilities":score.probabilities, "confidence":answer.confidence(), "answer_confidence":answer.answer_confidence()}),
            laya_onnx::Answer::Noul(noul) => json!({"type":"noul", "value":noul.value(), "probability":noul.probability, "confidence":answer.confidence(), "answer_confidence":answer.answer_confidence()}),
        };
        (id.to_string(), value)
    }).collect::<serde_json::Map<_, _>>();
    json!({"model": result.model(), "answers": answers, "usage": {"input_tokens": result.usage().input_tokens, "output_tokens": result.usage().output_tokens}})
}

fn handle(mut stream: TcpStream, engine: Option<&Arc<LayaEngine>>, api_key: &str) {
    let mut input = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        let count = match stream.read(&mut chunk) { Ok(0) | Err(_) => return, Ok(count) => count };
        input.extend_from_slice(&chunk[..count]);
        let Some(header_end) = input.windows(4).position(|window| window == b"\r\n\r\n") else { continue };
        let header = String::from_utf8_lossy(&input[..header_end]);
        let content_length = header.lines().find_map(|line| {
            line.strip_prefix("Content-Length:").and_then(|value| value.trim().parse::<usize>().ok())
        }).unwrap_or(0);
        if input.len() >= header_end + 4 + content_length { break; }
    }
    let text = String::from_utf8_lossy(&input);
    let mut parts = text.split("\r\n\r\n");
    let head = parts.next().unwrap_or("");
    let body = parts.next().unwrap_or("");
    let mut lines = head.lines();
    let request = lines.next().unwrap_or("");
    let mut auth = "";
    for line in lines {
        if let Some(value) = line.strip_prefix("Authorization:") { auth = value.trim(); }
    }
    let path = request.split_whitespace().nth(1).unwrap_or("/");
    if api_key != "" && auth != format!("Bearer {api_key}") {
        let _ = stream.write_all(&response("401 Unauthorized", json!({"error":"invalid bearer token"})));
        return;
    }
    if path == "/health" {
        let ready = engine.is_some();
        let status = if ready { "200 OK" } else { "503 Service Unavailable" };
        let _ = stream.write_all(&response(status, json!({"status": if ready {"ok"} else {"loading"}, "model_ready": ready})));
        return;
    }
    if path != "/v1/systemone" || request.starts_with("GET") {
        let _ = stream.write_all(&response("404 Not Found", json!({"error":"use POST /v1/systemone"})));
        return;
    }
    let result = (|| {
        let payload: Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
        let state = payload.get("state").cloned().ok_or("missing state")?;
        let questions = question_set(payload.get("questions").ok_or("missing questions")?)?;
        let engine = engine.ok_or("model is not ready")?;
        let result = engine.predict(state, &questions).map_err(|e| e.to_string())?;
        Ok::<Value, String>(result_json(result))
    })();
    let (status, body) = match result { Ok(value) => ("200 OK", value), Err(error) => ("400 Bad Request", json!({"error": error})) };
    let _ = stream.write_all(&response(status, body));
}

fn main() {
    let host = env::var("LAYA_HOST").unwrap_or_else(|_| "0.0.0.0".into());
    let port = env::var("LAYA_PORT").unwrap_or_else(|_| "8123".into());
    let api_key = env::var("LAYA_API_KEY").unwrap_or_default();
    let model_directory = env::var_os("LAYA_ONNX_DIR").map(PathBuf::from);
    let options = LayaOptions { model_directory, intra_op_threads: Some(2), inter_op_threads: Some(1), ..Default::default() };
    let engine = match LayaEngine::create(options) {
        Ok(engine) => Some(Arc::new(engine)),
        Err(error) => { eprintln!("Laya model unavailable: {error}"); None }
    };
    let listener = TcpListener::bind(format!("{host}:{port}")).expect("bind Laya server");
    eprintln!("Laya server listening on http://{host}:{port}");
    for stream in listener.incoming().flatten() { handle(stream, engine.as_ref(), &api_key); }
}
