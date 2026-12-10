//! MCP (Model Context Protocol) integration: a small HTTP JSON-RPC server on
//! 127.0.0.1 so an AI can read the show and create / edit / activate scenes,
//! plus a stdio bridge (`autolight --mcp-stdio`) for clients that start a process.

use crate::model::*;
use crate::state::{lock, Core, Shared, SlotId};
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

pub const PROTOCOL: &str = "2025-06-18";

pub fn start_server(shared: Shared, port: u16) {
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => {
            lock(&shared).mcp_status = format!("Fehler: Port {port} nicht verfügbar ({e})");
            return;
        }
    };
    lock(&shared).mcp_status = format!("läuft: http://127.0.0.1:{port}/mcp");
    std::thread::Builder::new()
        .name("mcp".into())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                let sh = shared.clone();
                std::thread::spawn(move || {
                    let _ = handle_conn(stream, sh);
                });
            }
        })
        .expect("mcp thread");
}

fn handle_conn(mut s: TcpStream, shared: Shared) -> std::io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(15)))?;
    let mut data = vec![];
    let mut buf = [0u8; 8192];
    let header_end;
    loop {
        let n = s.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        data.extend_from_slice(&buf[..n]);
        if let Some(p) = find(&data, b"\r\n\r\n") {
            header_end = p + 4;
            break;
        }
        if data.len() > 1 << 20 {
            return Ok(());
        }
    }
    let head = String::from_utf8_lossy(&data[..header_end]).to_string();
    let mut lines = head.lines();
    let first = lines.next().unwrap_or("");
    let method = first.split_whitespace().next().unwrap_or("").to_string();
    let mut clen = 0usize;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                clen = v.trim().parse().unwrap_or(0);
            }
        }
    }
    while data.len() < header_end + clen {
        let n = s.read(&mut buf)?;
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
    }
    let body = &data[header_end..(header_end + clen).min(data.len())];
    let cors = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\n";
    match method.as_str() {
        "OPTIONS" => {
            write!(s, "HTTP/1.1 204 No Content\r\n{cors}Content-Length: 0\r\nConnection: close\r\n\r\n")?;
        }
        "POST" => {
            let resp = match serde_json::from_slice::<Value>(body) {
                Ok(Value::Array(msgs)) => {
                    let out: Vec<Value> = msgs.iter().filter_map(|m| handle_rpc(&shared, m)).collect();
                    if out.is_empty() { None } else { Some(Value::Array(out)) }
                }
                Ok(m) => handle_rpc(&shared, &m),
                Err(e) => Some(json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":format!("Parse error: {e}")}})),
            };
            match resp {
                Some(v) => {
                    let b = v.to_string();
                    write!(
                        s,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{cors}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                        b.len(),
                        b
                    )?;
                }
                None => {
                    write!(s, "HTTP/1.1 202 Accepted\r\n{cors}Content-Length: 0\r\nConnection: close\r\n\r\n")?;
                }
            }
        }
        _ => {
            let b = "AutoLight MCP server. Use POST /mcp (JSON-RPC).";
            write!(s, "HTTP/1.1 405 Method Not Allowed\r\nContent-Type: text/plain\r\n{cors}Allow: POST\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", b.len(), b)?;
        }
    }
    s.flush()
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

pub fn handle_rpc(shared: &Shared, msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let id = id?; // notifications get no answer
    let params = msg.get("params").cloned().unwrap_or(json!({}));
    let result: Result<Value, (i64, String)> = match method {
        "initialize" => {
            let pv = params.get("protocolVersion").and_then(|v| v.as_str()).unwrap_or(PROTOCOL);
            let pv = if ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"].contains(&pv) { pv } else { PROTOCOL };
            Ok(json!({
                "protocolVersion": pv,
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "autolight", "title": "AutoLight", "version": env!("CARGO_PKG_VERSION")},
                "instructions": format!("AutoLight steuert Lampen automatisch zur Musik. Szenen gelten immer für genau eine Funktionsgruppe (dimmer, color, position, beam, gobo, focus, effect). Nutze scene_schema, um Muster und Felder zu sehen, list_scenes/get_scene zum Lesen und create_scene/update_scene/delete_scene/activate_scene zum Ändern.\n\n{}", crate::train_mcp::INSTRUCTIONS)
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_list() })),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let args = params.get("arguments").cloned().unwrap_or(json!({}));
            let (text, is_err) = {
                let mut core = lock(shared);
                let r = call_tool(&mut core, &name, &args);
                let (text, is_err) = match r {
                    Ok(v) => (serde_json::to_string_pretty(&v).unwrap_or_default(), false),
                    Err(e) => (e, true),
                };
                core.log_mcp(format!("{} {}{}", if is_err { "✗" } else { "✓" }, name, if is_err { format!(": {text}") } else { String::new() }));
                (text, is_err)
            };
            if !is_err && crate::train_mcp::starts_analysis(&name) {
                crate::songs::ensure_worker(shared);
            }
            Ok(json!({"content": [{"type": "text", "text": text}], "isError": is_err}))
        }
        "resources/list" => Ok(json!({"resources": []})),
        "prompts/list" => Ok(json!({"prompts": []})),
        _ => Err((-32601, format!("Unbekannte Methode {method}"))),
    };
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err((c, m)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": c, "message": m}}),
    })
}

fn enum_keys<T: serde::Serialize + Copy>(all: &[T]) -> Vec<String> {
    all.iter().filter_map(|v| serde_json::to_value(v).ok().and_then(|x| x.as_str().map(|s| s.to_string()))).collect()
}

fn scene_props() -> Value {
    json!({
        "name": {"type": "string"},
        "group": {"type": "string", "enum": ["dimmer","color","position","beam","gobo","focus","effect"], "description": "Funktionsgruppe (wird aus pattern abgeleitet, wenn weggelassen)"},
        "pattern": {"type": "string", "enum": enum_keys(&Pattern::ALL)},
        "wave": {"type": "string", "enum": enum_keys(&Wave::ALL), "description": "Wellenform/Fade; auto = Programm wählt passend zur Musik"},
        "rate": {"type": "number", "description": "Beats pro Zyklus (z.B. 1, 2, 4, 8, 16)"},
        "spread": {"type": "number", "description": "0..1 Phasenversatz über die Lampen"},
        "energy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": "Energiebereich [min,max] 0..1, in dem die Regie die Szene nutzt"},
        "moods": {"type": "array", "items": {"type": "string", "enum": enum_keys(&Mood::ALL)}},
        "colors": {"type": "array", "items": {"type": "string"}, "description": "Farbpalette als #rrggbb"},
        "points": {"type": "array", "items": {"type": "string"}, "description": "Namen der Bezugspunkte (für Position-Szenen); leer = alle"},
        "size": {"type": "number", "description": "Tiefe/Größe/Geschwindigkeit je nach Muster"},
        "level": {"type": "number", "description": "Pegel/Wert je nach Muster (bei Gobos: Gobo-Nummer)"},
        "random": {"type": "number", "description": "Zufall 0..1: mischt Reihenfolge und Timing der Lampen (bei jedem Start der Szene neu). Für Zufalls-Strobe: pattern fx_strobe_random"},
        "target": {"type": "string", "enum": ["all","even","odd"]},
        "fits": {"type": "string", "enum": ["any","moving","static"], "description": "Für welche Lampen (nur Dimmer: Moving Heads oder feste Lampen)"},
        "auto": {"type": "boolean", "description": "Darf die automatische Regie die Szene nutzen"},
        "note": {"type": "string"}
    })
}

fn tool_list() -> Vec<Value> {
    let empty = json!({"type": "object", "properties": {}});
    let mut create = scene_props();
    create["name"] = json!({"type": "string"});
    let mut update = scene_props();
    update["id"] = json!({"type": "integer"});
    vec![
        json!({"name": "get_status", "description": "Aktueller Zustand: BPM, Stimmung, Songabschnitt, Intensität, aktive Szenen je Slot.", "inputSchema": empty}),
        json!({"name": "list_fixtures", "description": "Alle gepatchten Lampen mit Typ, Universum, Adresse, Position und Funktionsgruppen.", "inputSchema": empty}),
        json!({"name": "list_points", "description": "Bezugspunkte im Raum (für Position-Szenen).", "inputSchema": empty}),
        json!({"name": "scene_schema", "description": "Erklärt Gruppen, Muster (mit Bedeutung von level/size), Wellenformen, Stimmungen und Slots.", "inputSchema": empty}),
        json!({"name": "list_scenes", "description": "Szenen auflisten, optional nach Gruppe gefiltert.", "inputSchema": {"type":"object","properties":{"group":{"type":"string"}}}}),
        json!({"name": "get_scene", "description": "Eine Szene vollständig lesen.", "inputSchema": {"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}}),
        json!({"name": "create_scene", "description": "Neue Szene anlegen. Eine Szene betrifft immer genau eine Funktionsgruppe.", "inputSchema": {"type":"object","properties": create, "required":["name","pattern"]}}),
        json!({"name": "update_scene", "description": "Felder einer Szene ändern (nur angegebene Felder).", "inputSchema": {"type":"object","properties": update, "required":["id"]}}),
        json!({"name": "delete_scene", "description": "Szene löschen.", "inputSchema": {"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}}),
        json!({"name": "activate_scene", "description": "Szene sofort live schalten und festhalten (überschreibt die Automatik für diesen Slot).", "inputSchema": {"type":"object","properties":{"id":{"type":"integer"},"slot":{"type":"string","enum": SlotId::ALL.iter().map(|s| s.key()).collect::<Vec<_>>()}},"required":["id"]}}),
        json!({"name": "release_scene", "description": "Festgehaltene Szene wieder der Automatik überlassen (slot oder 'all').", "inputSchema": {"type":"object","properties":{"slot":{"type":"string"}},"required":["slot"]}}),
        json!({"name": "set_intensity", "description": "Intensität (0 = Show einfrieren, 1 = voll abgehen; ändert nicht die Helligkeit) und/oder Master-Helligkeit setzen.", "inputSchema": {"type":"object","properties":{"intensity":{"type":"number"},"master":{"type":"number"}}}}),
        json!({"name": "set_auto", "description": "Automatische Szenenwahl an/aus.", "inputSchema": {"type":"object","properties":{"enabled":{"type":"boolean"}},"required":["enabled"]}}),
    ]
    .into_iter()
    .chain(crate::train_mcp::tools())
    .collect()
}

fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

pub fn parse_color(v: &Value) -> Option<[u8; 3]> {
    match v {
        Value::String(s) => {
            let s = s.trim().trim_start_matches('#');
            if s.len() == 6 {
                let p = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).ok();
                Some([p(0)?, p(2)?, p(4)?])
            } else {
                None
            }
        }
        Value::Array(a) if a.len() == 3 => Some([a[0].as_u64()? as u8, a[1].as_u64()? as u8, a[2].as_u64()? as u8]),
        _ => None,
    }
}

pub fn scene_json(show: &Show, s: &Scene) -> Value {
    let mut v = serde_json::to_value(s).unwrap_or(json!({}));
    v["colors"] = json!(s.colors.iter().map(|c| hex(*c)).collect::<Vec<_>>());
    v["points"] = json!(s.points.iter().filter_map(|id| show.point(*id).map(|p| p.name.clone())).collect::<Vec<_>>());
    v
}

pub fn apply_patch(show: &Show, base: &Scene, args: &Value) -> Result<Scene, String> {
    let mut v = serde_json::to_value(base).map_err(|e| e.to_string())?;
    let obj = args.as_object().ok_or("Argumente müssen ein Objekt sein")?;
    let mut group_given = false;
    for (k, val) in obj {
        match k.as_str() {
            "id" | "builtin" => {}
            "colors" => {
                let arr = val.as_array().ok_or("colors muss eine Liste sein")?;
                let cols: Vec<[u8; 3]> = arr.iter().map(|c| parse_color(c).ok_or(format!("Ungültige Farbe {c}"))).collect::<Result<_, _>>()?;
                v["colors"] = json!(cols);
            }
            "points" => {
                let arr = val.as_array().ok_or("points muss eine Liste sein")?;
                let mut ids = vec![];
                for p in arr {
                    let id = match p {
                        Value::Number(n) => n.as_u64(),
                        Value::String(s) => show.points.iter().find(|x| x.name.eq_ignore_ascii_case(s.trim())).map(|x| x.id),
                        _ => None,
                    }
                    .ok_or(format!("Unbekannter Bezugspunkt {p}"))?;
                    ids.push(id);
                }
                v["points"] = json!(ids);
            }
            "group" => {
                group_given = true;
                v["group"] = val.clone();
            }
            _ => {
                v[k] = val.clone();
            }
        }
    }
    let mut s: Scene = serde_json::from_value(v).map_err(|e| format!("Ungültige Szene: {e}"))?;
    if !group_given {
        s.group = s.pattern.group();
    }
    if s.pattern.group() != s.group {
        return Err(format!(
            "Muster {} gehört zur Gruppe {}, nicht zu {}",
            s.pattern.key(),
            s.pattern.group().key(),
            s.group.key()
        ));
    }
    s.rate = s.rate.clamp(0.0625, 128.0);
    s.spread = s.spread.clamp(0.0, 1.0);
    s.random = s.random.clamp(0.0, 1.0);
    s.energy = [s.energy[0].clamp(0.0, 1.0), s.energy[1].clamp(0.0, 1.0)];
    Ok(s)
}

fn get_id(args: &Value) -> Result<u64, String> {
    args.get("id").and_then(|v| v.as_u64()).ok_or_else(|| "id fehlt".to_string())
}

pub fn call_tool(core: &mut Core, name: &str, args: &Value) -> Result<Value, String> {
    if let Some(r) = crate::train_mcp::call(core, name, args) {
        return r;
    }
    match name {
        "get_status" => {
            let a = &core.analysis;
            let slots: Vec<Value> = SlotId::ALL
                .iter()
                .map(|sl| {
                    let st = core.director.slots.get(sl);
                    let cur = st.and_then(|s| s.cur).and_then(|id| core.show.scene(id));
                    json!({
                        "slot": sl.key(),
                        "scene": cur.map(|s| json!({"id": s.id, "name": s.name})),
                        "wave": st.map(|s| s.cur_wave.key()),
                        "locked": core.control.locks.contains_key(sl),
                    })
                })
                .collect();
            Ok(json!({
                "bpm": (a.bpm * 10.0).round() / 10.0,
                "mood": a.mood.key(),
                "section": a.section.label(),
                "energy": a.energy,
                "level": core.director.level,
                "intensity": core.control.intensity,
                "master": core.control.master,
                "auto": core.control.auto,
                "fixtures": core.show.fixtures.len(),
                "scenes": core.show.scenes.len(),
                "slots": slots,
                "recent_decisions": core.director.log.iter().take(8).collect::<Vec<_>>(),
            }))
        }
        "list_fixtures" => Ok(json!(core
            .show
            .fixtures
            .iter()
            .map(|f| {
                let ty = core.show.ty(&f.type_id);
                json!({
                    "id": f.id, "name": f.name,
                    "type": ty.map(|t| t.display()),
                    "kind": ty.map(|t| t.physical.kind.label()),
                    "mode": core.show.mode_of(f).map(|m| m.name.clone()),
                    "universe": f.universe, "address": f.address,
                    "moving_head": core.show.is_moving(f),
                    "position": f.pos,
                    "groups": core.show.mode_of(f).map(|m| m.groups().iter().map(|g| g.key()).collect::<Vec<_>>()),
                    "calibrated_points": f.calib.len(),
                })
            })
            .collect::<Vec<_>>())),
        "list_points" => Ok(json!(core.show.points.iter().map(|p| json!({"id": p.id, "name": p.name, "position": p.pos})).collect::<Vec<_>>())),
        "scene_schema" => Ok(json!({
            "groups": Group::SCENE.iter().map(|g| json!({"key": g.key(), "label": g.label(),
                "patterns": Pattern::for_group(*g).iter().map(|p| json!({"key": p.key(), "label": p.label(), "help": p.help()})).collect::<Vec<_>>()})).collect::<Vec<_>>(),
            "waves": Wave::ALL.iter().map(|w| json!({"key": w.key(), "label": w.label()})).collect::<Vec<_>>(),
            "moods": Mood::ALL.iter().map(|m| m.key()).collect::<Vec<_>>(),
            "slots": SlotId::ALL.iter().map(|s| json!({"key": s.key(), "label": s.label()})).collect::<Vec<_>>(),
            "notes": "Intensität 0 = Show einfrieren (alles bleibt stehen), 1 = voll; die Helligkeit regelt nur master. Die Regie wählt Szenen, deren energy-Bereich zum aktuellen Pegel passt und deren moods zur Stimmung passen. Shaper und Control werden nie über Szenen gesteuert."
        })),
        "list_scenes" => {
            let g = args.get("group").and_then(|v| v.as_str()).and_then(Group::from_key);
            Ok(json!(core
                .show
                .scenes
                .iter()
                .filter(|s| g.map(|g| s.group == g).unwrap_or(true))
                .map(|s| json!({"id": s.id, "name": s.name, "group": s.group.key(), "pattern": s.pattern.key(), "wave": s.wave.key(), "energy": s.energy, "builtin": s.builtin, "auto": s.auto}))
                .collect::<Vec<_>>()))
        }
        "get_scene" => {
            let id = get_id(args)?;
            let s = core.show.scene(id).ok_or("Szene nicht gefunden")?;
            Ok(scene_json(&core.show, s))
        }
        "create_scene" => {
            let mut base = Scene::default();
            if let Some(p) = args.get("pattern").cloned() {
                base.pattern = serde_json::from_value(p).map_err(|e| format!("Ungültiges pattern: {e}"))?;
                base.group = base.pattern.group();
            }
            let mut s = apply_patch(&core.show, &base, args)?;
            s.id = core.show.new_id();
            s.builtin = false;
            if s.note.is_empty() {
                s.note = "Von der KI erstellt".into();
            }
            let out = scene_json(&core.show, &s);
            core.show.scenes.push(s);
            core.show_rev += 1;
            Ok(out)
        }
        "update_scene" => {
            let id = get_id(args)?;
            let base = core.show.scene(id).cloned().ok_or("Szene nicht gefunden")?;
            let mut s = apply_patch(&core.show, &base, args)?;
            s.id = id;
            let out = scene_json(&core.show, &s);
            if let Some(x) = core.show.scenes.iter_mut().find(|x| x.id == id) {
                *x = s;
            }
            core.show_rev += 1;
            Ok(out)
        }
        "delete_scene" => {
            let id = get_id(args)?;
            let before = core.show.scenes.len();
            core.show.scenes.retain(|s| s.id != id);
            core.control.locks.retain(|_, v| *v != id);
            core.show_rev += 1;
            if core.show.scenes.len() == before {
                Err("Szene nicht gefunden".into())
            } else {
                Ok(json!({"deleted": id}))
            }
        }
        "activate_scene" => {
            let id = get_id(args)?;
            let s = core.show.scene(id).cloned().ok_or("Szene nicht gefunden")?;
            let slots: Vec<SlotId> = match args.get("slot").and_then(|v| v.as_str()) {
                Some(k) => vec![SlotId::from_key(k).ok_or("Unbekannter Slot")?],
                None => SlotId::for_scene(&s),
            };
            for sl in &slots {
                if !sl.accepts(&s) {
                    return Err(format!("Szene passt nicht in Slot {}", sl.key()));
                }
                core.control.locks.insert(*sl, id);
            }
            Ok(json!({"active": s.name, "slots": slots.iter().map(|s| s.key()).collect::<Vec<_>>()}))
        }
        "release_scene" => {
            let k = args.get("slot").and_then(|v| v.as_str()).unwrap_or("all");
            if k == "all" {
                core.control.locks.clear();
            } else {
                let sl = SlotId::from_key(k).ok_or("Unbekannter Slot")?;
                core.control.locks.remove(&sl);
            }
            Ok(json!({"released": k}))
        }
        "set_intensity" => {
            if let Some(v) = args.get("intensity").and_then(|v| v.as_f64()) {
                core.control.intensity = (v as f32).clamp(0.0, 1.0);
            }
            if let Some(v) = args.get("master").and_then(|v| v.as_f64()) {
                core.control.master = (v as f32).clamp(0.0, 1.0);
            }
            Ok(json!({"intensity": core.control.intensity, "master": core.control.master}))
        }
        "set_auto" => {
            core.control.auto = args.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
            Ok(json!({"auto": core.control.auto}))
        }
        _ => Err(format!("Unbekanntes Werkzeug {name}")),
    }
}

/// `autolight --mcp-stdio`: forwards newline-delimited JSON-RPC from stdin to the running app.
pub fn stdio_bridge(port: u16) {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        let resp = post(port, &line);
        let text = match resp {
            Ok(b) => b,
            Err(e) => {
                let id = serde_json::from_str::<Value>(&line).ok().and_then(|v| v.get("id").cloned());
                match id {
                    Some(id) => json!({"jsonrpc":"2.0","id":id,"error":{"code":-32000,"message":format!("AutoLight läuft nicht oder MCP ist aus (Port {port}): {e}")}}).to_string(),
                    None => String::new(),
                }
            }
        };
        if !text.trim().is_empty() {
            let _ = writeln!(out, "{}", text.trim());
            let _ = out.flush();
        }
    }
}

fn post(port: u16, body: &str) -> std::io::Result<String> {
    let mut s = TcpStream::connect(("127.0.0.1", port))?;
    s.set_read_timeout(Some(Duration::from_secs(30)))?;
    write!(
        s,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )?;
    let mut resp = vec![];
    s.read_to_end(&mut resp)?;
    let p = find(&resp, b"\r\n\r\n").map(|p| p + 4).unwrap_or(resp.len());
    Ok(String::from_utf8_lossy(&resp[p..]).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Core;
    use std::sync::{Arc, Mutex};

    #[test]
    fn create_and_update_scene() {
        let shared = Arc::new(Mutex::new(Core::new(crate::library::demo_show())));
        let r = handle_rpc(&shared, &json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"create_scene","arguments":{"name":"KI Test","pattern":"col_chase","colors":["#ff0000","#00ff00"],"wave":"square"}}})).unwrap();
        assert_eq!(r["result"]["isError"], json!(false), "{r}");
        let id = lock(&shared).show.scenes.last().unwrap().id;
        let r = handle_rpc(&shared, &json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"update_scene","arguments":{"id":id,"rate":2}}})).unwrap();
        assert_eq!(r["result"]["isError"], json!(false), "{r}");
        assert_eq!(lock(&shared).show.scene(id).unwrap().group, Group::Color);
        let r = handle_rpc(&shared, &json!({"jsonrpc":"2.0","id":3,"method":"tools/list"})).unwrap();
        assert!(r["result"]["tools"].as_array().unwrap().len() > 8);
    }
}
