//! Lets an outside AI (Claude, ChatGPT & co. over MCP) do the KI-Training for the person: add
//! songs, read what the analysis heard in every bar, label the bars, correct the beat grid and
//! train the model. It works with the same data and steps as the "KI-Training" tab, so
//! everything it does shows up there and can be checked or undone by the person.
//!
//! The outside AI can't hear the music: it judges from the analysis numbers per bar (energy,
//! bass, highs, rhythm...), the song's name and its own knowledge of how songs are built.

use crate::brain::{CLASSES, FEATURE_NAMES, NF};
use crate::model::Section;
use crate::songs::{Song, SongStatus};
use crate::state::Core;
use serde_json::{json, Value};
use std::path::Path;

pub const INSTRUCTIONS: &str = "KI-Training: AutoLight hat ein kleines KI-Modell, das Songabschnitte (Intro, Strophe, Build-Up, Fake-Drop, Drop, Refrain, Breakdown, Outro …) erkennt und dafür trainiert werden kann. \
Ablauf: training_overview lesen → ggf. add_songs (Musikdateien oder Ordner) → warten, bis der Status „bereit“ ist → get_song (Merkmale je Takt, Abschnitte, Beat-Raster) → label_bars (was jeder Takt wirklich ist) → train_song. \
Optional: set_grid, wenn Tempo oder die „1“ des Takts falsch sind (z. B. halbes/doppeltes Tempo), mit confirm=true lernt AutoLight daraus. \
Du hörst die Musik nicht: entscheide anhand der Zahlen je Takt (energie, bass, bass_rueckkehr, hoehen_steigen, rhythmus_dichte, kick_da …), des Songnamens und deines Wissens über den Aufbau solcher Songs. Typisch: Build-Up = Energie und Höhen steigen, Kick/Bass fehlen oft; Drop = Bass kommt zurück, höchste Energie; Breakdown = wenig Bass und Kick; Fake-Drop = kurz fast Stille direkt nach dem Build-Up. Ändere nur, wo du dir einigermaßen sicher bist.";

const AUDIO_EXT: [&str; 8] = ["mp3", "wav", "flac", "ogg", "m4a", "aac", "aif", "aiff"];

fn key(s: Section) -> String {
    serde_json::to_value(s).ok().and_then(|v| v.as_str().map(String::from)).unwrap_or_default()
}

fn keys() -> Vec<String> {
    Section::SONG_ORDER.iter().map(|s| key(*s)).collect()
}

/// A section from its key, its German name or a common English word.
pub fn parse_section(s: &str) -> Option<Section> {
    let norm = |x: &str| x.trim().to_lowercase().replace(['-', ' ', '/'], "_");
    let t = norm(s);
    if let Ok(v) = serde_json::from_value::<Section>(json!(t)) {
        return Some(v);
    }
    let syn = match t.as_str() {
        "build_up" | "buildup" | "riser" | "build" => Some(Section::Aufbau),
        "verse" | "vers" => Some(Section::Strophe),
        "chorus" | "hook" => Some(Section::Refrain),
        "fakedrop" => Some(Section::FakeDrop),
        "silence" | "pause" => Some(Section::Stille),
        "calm" | "ruhig_teil" | "ruhiger_teil" => Some(Section::Ruhig),
        _ => None,
    };
    syn.or_else(|| Section::SONG_ORDER.into_iter().find(|x| norm(x.label()) == t))
}

fn r2(v: f32) -> f64 {
    ((v as f64) * 100.0).round() / 100.0
}

fn status_text(s: &Song) -> String {
    match &s.status {
        SongStatus::Waiting => "wartet auf Analyse".into(),
        SongStatus::Analysing(p) => format!("wird analysiert ({:.0} %)", p * 100.0),
        SongStatus::Ready => "bereit".into(),
        SongStatus::Failed(e) => format!("Fehler: {e}"),
    }
}

fn song_id(args: &Value) -> Result<u64, String> {
    args.get("song_id").and_then(|v| v.as_u64()).ok_or_else(|| "song_id fehlt (siehe training_overview)".to_string())
}

fn ready_song(core: &mut Core, id: u64) -> Result<&mut Song, String> {
    let s = core.songs.get_mut(id).ok_or_else(|| format!("Keinen Song mit song_id {id} gefunden"))?;
    if s.status != SongStatus::Ready || s.bars() == 0 {
        return Err(format!("„{}“ ist noch nicht bereit: {}", s.name, status_text(s)));
    }
    Ok(s)
}

pub fn tools() -> Vec<Value> {
    let id = json!({"type": "integer", "description": "song_id aus training_overview"});
    vec![
        json!({"name": "training_overview", "description": "KI-Training: Anleitung, alle Abschnitts-Arten mit Bedeutung, alle Songs (Status, Takte, Korrekturen, trainiert?) und was das Modell schon kann. Zuerst aufrufen.", "inputSchema": {"type": "object", "properties": {}}}),
        json!({"name": "add_songs", "description": "Musikdateien (mp3, wav, flac, ogg, m4a, aac, aiff) oder ganze Ordner zum KI-Training hinzufügen. AutoLight analysiert sie im Hintergrund (mehrere gleichzeitig); mit training_overview den Status prüfen.", "inputSchema": {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}, "description": "Absolute Pfade zu Dateien oder Ordnern"}}, "required": ["paths"]}}),
        json!({"name": "get_song", "description": "Was AutoLight in einem Song gehört hat: je Takt Startzeit, erkannter Abschnitt, aktuelle Antwort, ob dort eine gespeicherte Phrase beginnt, und 16 Merkmale (Namen in 'merkmale', alle etwa 0..1), dazu das Beat-Raster und die gespeicherten Phrasenstarts (Zeiten, Takte, Quelle z. B. all-in-one). Lange Songs mit from_bar/to_bar seitenweise lesen.", "inputSchema": {"type": "object", "properties": {"song_id": id, "from_bar": {"type": "integer", "description": "erster Takt (ab 1)"}, "to_bar": {"type": "integer", "description": "letzter Takt (einschließlich)"}}, "required": ["song_id"]}}),
        json!({"name": "label_bars", "description": "Sagen, was Takte wirklich sind (wie die Abschnitts-Knöpfe im KI-Training). Takte ab 1 gezählt, to_bar einschließlich. Danach train_song aufrufen.", "inputSchema": {"type": "object", "properties": {"song_id": id, "parts": {"type": "array", "items": {"type": "object", "properties": {"from_bar": {"type": "integer"}, "to_bar": {"type": "integer"}, "section": {"type": "string", "enum": keys()}}, "required": ["from_bar", "to_bar", "section"]}}}, "required": ["song_id", "parts"]}}),
        json!({"name": "train_song", "description": "Die Antworten eines Songs übernehmen: sie werden zu Lernbeispielen und das Modell trainiert im Hintergrund (ersetzt, was dieser Song vorher beigebracht hat).", "inputSchema": {"type": "object", "properties": {"song_id": id}, "required": ["song_id"]}}),
        json!({"name": "set_grid", "description": "Beat-Raster eines Songs korrigieren (2. Training): Tempo (z. B. das Doppelte, wenn die Analyse halbes Tempo hörte), Verschiebung in ms, die „1“ um ganze Schläge verschieben. confirm=true teilt die Takte neu ein und AutoLight lernt Tempobereich, Versatz und woran es die 1 erkennt. reset=true nimmt wieder das Raster der Analyse.", "inputSchema": {"type": "object", "properties": {"song_id": id, "bpm": {"type": "number"}, "shift_ms": {"type": "number"}, "move_beat_one": {"type": "integer", "description": "+1 = die 1 einen Schlag später, -1 = früher"}, "beat_one_s": {"type": "number", "description": "Absolut: hier (Sekunden) liegt eine 1 – zusammen mit bpm legt das das ganze Raster fest (für Lehrer-Programme wie BeatNet)"}, "source": {"type": "string", "description": "Wer das Raster bestätigt, z. B. „BeatNet“ (wird im KI-Training angezeigt)"}, "keep_person": {"type": "boolean", "description": "true = ein Raster, das die Person selbst bestätigt hat, nicht verändern"}, "confirm": {"type": "boolean"}, "reset": {"type": "boolean"}}, "required": ["song_id"]}}),
        json!({"name": "set_phrases", "description": "Wo in einem Song Phrasen beginnen (3. Training, z. B. von einem Lehrer-Programm wie all-in-one): Zeiten in Sekunden, an denen ein neuer Teil/eine neue Phrase anfängt. Songs mit bestätigtem Raster lernen daraus, woran AutoLight Phrasenstarts erkennt. Songs, die die Person selbst korrigiert und trainiert hat, lernen weiter aus deren Abschnitten. Leere Liste löscht.", "inputSchema": {"type": "object", "properties": {"song_id": id, "starts_s": {"type": "array", "items": {"type": "number"}}, "source": {"type": "string", "description": "Wer die Phrasen gesetzt hat, z. B. „all-in-one“"}}, "required": ["song_id", "starts_s"]}}),
        json!({"name": "reanalyse_song", "description": "Einen Song mit dem aktuellen Modell noch einmal analysieren (Antworten bleiben). Zeigt danach in training_overview, wie gut die Erkennung jetzt passt.", "inputSchema": {"type": "object", "properties": {"song_id": id}, "required": ["song_id"]}}),
    ]
}

/// Tools that start the background analysis.
pub fn starts_analysis(name: &str) -> bool {
    matches!(name, "add_songs" | "reanalyse_song" | "set_phrases")
}

pub fn call(core: &mut Core, name: &str, args: &Value) -> Option<Result<Value, String>> {
    Some(match name {
        "training_overview" => Ok(overview(core)),
        "add_songs" => add_songs(core, args),
        "get_song" => get_song(core, args),
        "label_bars" => label_bars(core, args),
        "train_song" => train_song(core, args),
        "set_grid" => set_grid(core, args),
        "set_phrases" => set_phrases(core, args),
        "reanalyse_song" => reanalyse(core, args),
        _ => return None,
    })
}

fn overview(core: &Core) -> Value {
    let b = &core.brain;
    let g = crate::grid::lock_global().clone();
    json!({
        "anleitung": INSTRUCTIONS,
        "abschnitte": Section::SONG_ORDER.iter().map(|s| json!({"key": key(*s), "name": s.label(), "bedeutung": s.explain()})).collect::<Vec<_>>(),
        "songs": core.songs.songs.iter().map(|s| json!({
            "song_id": s.id,
            "name": s.name,
            "datei": s.path,
            "status": status_text(s),
            "bpm": r2(s.bpm),
            "takte": s.bars(),
            "dauer_s": s.duration.round(),
            "korrigierte_takte": s.corrected_bars(),
            "uebereinstimmung_erkennung_prozent": s.agreement().map(|a| (a * 100.0).round()),
            "trainiert": s.trained,
            "raster_bestaetigt": s.grid_confirmed,
            "raster_bestaetigt_von": if s.grid_confirmed { Some(s.grid_by.clone().unwrap_or_else(|| "Person".into())) } else { None },
            "per_ki_beschriftet": s.ai_labeled,
            "phrasen": s.phrase_starts.len(),
            "phrasen_von": s.phrase_by,
            "phrasen_hinweise_aufgezeichnet": !s.phrases.is_empty(),
        })).collect::<Vec<_>>(),
        "modell": {
            "lernbeispiele": b.examples,
            "beispiele_je_abschnitt": CLASSES.iter().zip(b.counts.iter()).map(|(c, n)| (key(*c), json!(n))).collect::<serde_json::Map<String, Value>>(),
            "aktiv": b.ready,
            "lernt_gerade": b.training,
        },
        "raster_modell": {
            "songs": g.songs,
            "tempo_bereich_bpm": [r2(g.learned.tempo_lo), r2(g.learned.tempo_hi)],
            "versatz_ms": r2(g.learned.offset_ms),
            "eins_richtig_prozent_vorher_nachher": [(g.meter_before * 100.0).round(), (g.meter_after * 100.0).round()],
            "phrasen_songs": g.phrase_songs,
            "phrasenstart_richtig_prozent_vorher_nachher": [(g.phrase_before * 100.0).round(), (g.phrase_after * 100.0).round()],
            "eins_ki": crate::beatone::latest().map(|n| json!({
                "in_benutzung": n.in_use,
                "songs": n.songs,
                "geprueft_an_songs": n.val_songs,
                "eins_richtig_prozent_ungesehen": {"ki": (n.right_net * 100.0).round(), "gewichte": (n.right_rules * 100.0).round()},
            })),
        },
    })
}

fn add_songs(core: &mut Core, args: &Value) -> Result<Value, String> {
    let paths = args.get("paths").and_then(|v| v.as_array()).ok_or("paths fehlt")?;
    let is_audio = |p: &Path| p.extension().and_then(|e| e.to_str()).is_some_and(|e| AUDIO_EXT.contains(&e.to_lowercase().as_str()));
    let mut files = vec![];
    let mut problems = vec![];
    for p in paths.iter().filter_map(|v| v.as_str()) {
        let path = Path::new(p);
        if path.is_dir() {
            let mut found: Vec<_> = std::fs::read_dir(path).map_err(|e| format!("{p}: {e}"))?.flatten().map(|e| e.path()).filter(|f| f.is_file() && is_audio(f)).collect();
            found.sort();
            if found.is_empty() {
                problems.push(format!("{p}: keine Musikdateien darin"));
            }
            files.extend(found);
        } else if path.is_file() && is_audio(path) {
            files.push(path.to_path_buf());
        } else if path.is_file() {
            problems.push(format!("{p}: keine unterstützte Musikdatei ({})", AUDIO_EXT.join(", ")));
        } else {
            problems.push(format!("{p}: nicht gefunden"));
        }
    }
    let mut added = vec![];
    for f in files {
        let s = f.to_string_lossy().to_string();
        if core.songs.songs.iter().any(|x| x.path == s) {
            problems.push(format!("{s}: ist schon dabei"));
            continue;
        }
        let id = core.songs.add(&f);
        added.push(json!({"song_id": id, "datei": s}));
    }
    if added.is_empty() && !problems.is_empty() {
        return Err(problems.join("; "));
    }
    Ok(json!({"hinzugefuegt": added, "hinweise": problems, "naechster_schritt": "Die Analyse läuft im Hintergrund. Mit training_overview prüfen, bis der Status „bereit“ ist."}))
}

fn get_song(core: &mut Core, args: &Value) -> Result<Value, String> {
    let id = song_id(args)?;
    let s = ready_song(core, id)?;
    let n = s.bars();
    let a = args.get("from_bar").and_then(|v| v.as_u64()).unwrap_or(1).clamp(1, n as u64) as u32;
    let max_page = 128;
    let e = args.get("to_bar").and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or(n).clamp(a, n).min(a + max_page - 1);
    // mean features per bar (silent frames count as silence)
    let mut sum = vec![[0f32; NF]; n as usize];
    let mut cnt = vec![0u32; n as usize];
    for f in &s.frames {
        if let Some(acc) = sum.get_mut(f.bar as usize) {
            for i in 0..NF {
                acc[i] += f.x[i];
            }
            cnt[f.bar as usize] += 1;
        }
    }
    // the bar each stored phrase start falls on (the nearest bar start)
    let phrase_bar = |t: f32| -> u32 {
        (0..n).min_by(|x, y| (s.bar_start(*x) - t).abs().partial_cmp(&(s.bar_start(*y) - t).abs()).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0)
    };
    let starts_bar: Vec<u32> = s.phrase_starts.iter().map(|t| phrase_bar(*t)).collect();
    let bars: Vec<Value> = (a - 1..e)
        .map(|b| {
            let c = cnt[b as usize].max(1) as f32;
            json!({
                "takt": b + 1,
                "start_s": r2(s.bar_start(b)),
                "phrasenstart": starts_bar.contains(&b),
                "erkannt": key(s.bar_auto[b as usize]),
                "antwort": key(s.bar_set[b as usize]),
                "merkmale": sum[b as usize].iter().map(|v| r2(v / c)).collect::<Vec<_>>(),
            })
        })
        .collect();
    let grid = s.current_grid().map(|g| g.normalized());
    let auto = s.auto_grid();
    Ok(json!({
        "song_id": s.id,
        "name": s.name,
        "datei": s.path,
        "bpm": r2(s.bpm),
        "dauer_s": s.duration.round(),
        "takte_gesamt": n,
        "merkmale": FEATURE_NAMES,
        "raster": {
            "bpm": grid.map(|g| r2(g.bpm as f32)),
            "erste_eins_s": grid.map(|g| (g.t0 * 1000.0).round() / 1000.0),
            "von_der_analyse_bpm": auto.map(|g| r2(g.bpm as f32)),
            "bestaetigt": s.grid_confirmed,
            "vergleich": s.grid_stats,
            "hinweis": if s.beats.is_empty() { "Mit einer älteren Version analysiert: erst reanalyse_song, dann lässt sich das Raster stellen." } else { "" },
        },
        "phrasen": {
            "von": s.phrase_by,
            "starts_s": s.phrase_starts.iter().map(|t| r2(*t)).collect::<Vec<_>>(),
            "starts_takt": starts_bar.iter().map(|b| b + 1).collect::<Vec<_>>(),
            "gelernt_wird_aus": if s.trained && !s.ai_labeled && s.corrected_bars() > 0 { "den Abschnitten der Person" } else if s.phrase_starts.is_empty() { "nichts (keine Phrasen gespeichert)" } else if s.grid_confirmed { "diesen Phrasenstarts" } else { "nichts, solange das Raster nicht bestätigt ist" },
        },
        "takte": bars,
        "weiter_ab_takt": if e < n { Some(e + 1) } else { None },
    }))
}

fn label_bars(core: &mut Core, args: &Value) -> Result<Value, String> {
    let id = song_id(args)?;
    let parts = args.get("parts").and_then(|v| v.as_array()).ok_or("parts fehlt")?.clone();
    let s = ready_song(core, id)?;
    let n = s.bars();
    // check everything first, then change
    let mut todo = vec![];
    for p in &parts {
        let a = p.get("from_bar").and_then(|v| v.as_u64()).ok_or("from_bar fehlt")? as u32;
        let e = p.get("to_bar").and_then(|v| v.as_u64()).unwrap_or(a as u64) as u32;
        let name = p.get("section").and_then(|v| v.as_str()).ok_or("section fehlt")?;
        let sec = parse_section(name).ok_or_else(|| format!("Unbekannter Abschnitt „{name}“ – erlaubt: {}", keys().join(", ")))?;
        if a < 1 || e < a || e > n {
            return Err(format!("Takt {a}–{e} gibt es nicht: der Song hat {n} Takte (gezählt ab 1)"));
        }
        todo.push((a, e, sec));
    }
    let mut changed = 0;
    for (a, e, sec) in todo {
        for b in a - 1..e {
            if s.bar_set[b as usize] != sec {
                changed += 1;
            }
            s.bar_set[b as usize] = sec;
        }
    }
    s.ai_labeled = true;
    let out = json!({
        "geaenderte_takte": changed,
        "abweichend_von_erkennung": s.corrected_bars(),
        "uebereinstimmung_erkennung_prozent": s.agreement().map(|a| (a * 100.0).round()),
        "naechster_schritt": "train_song aufrufen, damit das Modell daraus lernt.",
    });
    core.songs.dirty = true;
    Ok(out)
}

fn train_song(core: &mut Core, args: &Value) -> Result<Value, String> {
    let id = song_id(args)?;
    let s = ready_song(core, id)?;
    let n = crate::songs::train_song(s);
    if n == 0 {
        return Err("Keine Lernbeispiele: alle Takte sind „Stille“.".into());
    }
    let name = s.name.clone();
    core.songs.dirty = true;
    Ok(json!({"song": name, "lernbeispiele": n, "hinweis": "Das Modell trainiert jetzt im Hintergrund. reanalyse_song zeigt danach, wie gut es den Song erkennt."}))
}

fn set_grid(core: &mut Core, args: &Value) -> Result<Value, String> {
    let id = song_id(args)?;
    let s = ready_song(core, id)?;
    let source = args.get("source").and_then(|v| v.as_str()).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    if args.get("keep_person").and_then(|v| v.as_bool()).unwrap_or(false) && s.grid_confirmed && s.grid_by.is_none() {
        return Err(format!("„{}“: das Raster hat die Person selbst bestätigt – bleibt unverändert.", s.name));
    }
    let mut learn = false;
    if args.get("reset").and_then(|v| v.as_bool()).unwrap_or(false) {
        learn = s.grid_confirmed;
        s.reset_grid();
    } else {
        if s.beats.is_empty() {
            return Err("Dieser Song wurde mit einer älteren Version analysiert – erst reanalyse_song.".into());
        }
        let mut g = s.current_grid().ok_or("Im Song wurden zu wenige Schläge gefunden, um ein Raster zu legen.")?;
        let orig = g;
        if let Some(bpm) = args.get("bpm").and_then(|v| v.as_f64()) {
            if !(40.0..=240.0).contains(&bpm) {
                return Err("bpm muss zwischen 40 und 240 liegen".into());
            }
            g = g.with_bpm(bpm, s.duration as f64 / 2.0);
        }
        if let Some(ms) = args.get("shift_ms").and_then(|v| v.as_f64()) {
            g.t0 += ms.clamp(-2000.0, 2000.0) / 1000.0;
        }
        if let Some(k) = args.get("move_beat_one").and_then(|v| v.as_i64()) {
            g.t0 += k.clamp(-3, 3) as f64 * g.beat_len();
        }
        if let Some(t) = args.get("beat_one_s").and_then(|v| v.as_f64()) {
            if !(t.is_finite() && t >= 0.0 && t <= s.duration as f64 + 1.0) {
                return Err(format!("beat_one_s muss im Song liegen (0 bis {:.0} s)", s.duration));
            }
            g.t0 = t;
        }
        let g = g.normalized();
        if g != orig.normalized() {
            s.grid = Some(g);
            s.grid_confirmed = false;
        }
        if args.get("confirm").and_then(|v| v.as_bool()).unwrap_or(false) {
            s.confirm_grid();
            s.grid_by = source;
            learn = true;
        }
    }
    let g = s.current_grid().map(|g| g.normalized());
    let mut out = json!({
        "raster_bpm": g.map(|g| r2(g.bpm as f32)),
        "erste_eins_s": g.map(|g| (g.t0 * 1000.0).round() / 1000.0),
        "bestaetigt": s.grid_confirmed,
        "takte": s.bars(),
        "vergleich_mit_analyse": s.grid_stats,
    });
    core.songs.dirty = true;
    if learn {
        let m = crate::songs::retrain_grid(&core.songs);
        out["gelernt"] = json!({
            "songs": m.songs,
            "tempo_bereich_bpm": [r2(m.learned.tempo_lo), r2(m.learned.tempo_hi)],
            "versatz_ms": r2(m.learned.offset_ms),
            "eins_richtig_prozent_vorher_nachher": [(m.meter_before * 100.0).round(), (m.meter_after * 100.0).round()],
        });
    } else if !s_confirmed(core, id) {
        out["hinweis"] = json!("Noch nicht bestätigt: mit confirm=true teilt AutoLight die Takte neu ein und lernt daraus.");
    }
    Ok(out)
}

fn set_phrases(core: &mut Core, args: &Value) -> Result<Value, String> {
    let id = song_id(args)?;
    let list = args.get("starts_s").and_then(|v| v.as_array()).ok_or("starts_s fehlt")?.clone();
    let source = args.get("source").and_then(|v| v.as_str()).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let s = ready_song(core, id)?;
    let mut starts = vec![];
    for v in &list {
        let t = v.as_f64().ok_or("starts_s: nur Zahlen (Sekunden)")?;
        if !(t.is_finite() && t >= 0.0 && t <= s.duration as f64 + 1.0) {
            return Err(format!("Phrasenstart {t} liegt nicht im Song (0 bis {:.0} s)", s.duration));
        }
        starts.push(t as f32);
    }
    starts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    starts.dedup_by(|a, b| (*a - *b).abs() < 0.05);
    s.phrase_by = if starts.is_empty() { None } else { source };
    s.phrase_starts = starts;
    let n = s.phrase_starts.len();
    let person = s.trained && !s.ai_labeled && s.corrected_bars() > 0;
    // analysed by a version that didn't record phrase clues yet: analyse again (answers stay)
    let reanalyse = s.phrases.is_empty();
    if reanalyse {
        s.status = SongStatus::Waiting;
    }
    let confirmed = s.grid_confirmed;
    core.songs.dirty = true;
    let mut out = json!({"phrasenstarts": n});
    if person {
        out["hinweis"] = json!("Die Person hat diesen Song selbst korrigiert und trainiert: gelernt wird weiter aus ihren Abschnitten.");
    } else if !confirmed {
        out["hinweis"] = json!("Gespeichert. Gelernt wird daraus, sobald das Raster des Songs bestätigt ist (set_grid confirm=true).");
    }
    if reanalyse {
        out["analyse"] = json!("Der Song wird neu analysiert, um die Phrasen-Hinweise aufzuzeichnen (Antworten bleiben); danach set_phrases noch einmal aufrufen oder das Raster bestätigen, damit gelernt wird.");
    } else if confirmed {
        let m = crate::songs::retrain_grid(&core.songs);
        out["gelernt"] = json!({
            "songs_mit_phrasen": m.phrase_songs,
            "takte": m.phrase_samples,
            "phrasenstart_richtig_prozent_vorher_nachher": [(m.phrase_before * 100.0).round(), (m.phrase_after * 100.0).round()],
        });
    }
    Ok(out)
}

fn s_confirmed(core: &mut Core, id: u64) -> bool {
    core.songs.get_mut(id).is_some_and(|s| s.grid_confirmed)
}

fn reanalyse(core: &mut Core, args: &Value) -> Result<Value, String> {
    let id = song_id(args)?;
    let s = core.songs.get_mut(id).ok_or_else(|| format!("Keinen Song mit song_id {id} gefunden"))?;
    if matches!(s.status, SongStatus::Analysing(_)) {
        return Ok(json!({"hinweis": "Wird schon analysiert."}));
    }
    s.status = SongStatus::Waiting;
    core.songs.dirty = true;
    Ok(json!({"hinweis": "Analyse gestartet. Mit training_overview prüfen, bis der Status „bereit“ ist."}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{lock, Core};
    use std::sync::{Arc, Mutex};

    fn call_json(shared: &crate::state::Shared, name: &str, args: Value) -> (bool, Value) {
        let r = crate::mcp::handle_rpc(shared, &json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}})).unwrap();
        let err = r["result"]["isError"].as_bool().unwrap_or(true);
        let text = r["result"]["content"][0]["text"].as_str().unwrap_or("").to_string();
        (err, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    /// An outside AI reads a song, labels its breakdown as calm, trains, and moves the grid.
    #[test]
    fn outside_ai_trains_a_song() {
        crate::brain::set_read_only();
        let mut core = Core::new(crate::library::demo_show());
        core.songs = crate::songs::demo_library();
        let shared = Arc::new(Mutex::new(core));
        let (err, ov) = call_json(&shared, "training_overview", json!({}));
        assert!(!err, "{ov}");
        assert_eq!(ov["songs"][0]["song_id"], json!(1));
        assert!(ov["abschnitte"].as_array().unwrap().len() == 11);

        let (err, song) = call_json(&shared, "get_song", json!({"song_id": 1}));
        assert!(!err, "{song}");
        let bars = song["takte"].as_array().unwrap();
        assert!(bars.len() > 50);
        assert_eq!(bars[0]["merkmale"].as_array().unwrap().len(), NF);
        assert_eq!(song["phrasen"]["starts_s"], json!([]));
        // stored phrase starts can be read back, with the bars they fall on
        let t9 = bars[8]["start_s"].as_f64().unwrap() + 0.05;
        {
            let mut c = lock(&shared);
            let s = c.songs.get_mut(1).unwrap();
            s.phrase_starts = vec![t9 as f32];
            s.phrase_by = Some("all-in-one".into());
        }
        let (_, p) = call_json(&shared, "get_song", json!({"song_id": 1, "to_bar": 12}));
        assert_eq!(p["phrasen"]["von"], json!("all-in-one"));
        assert_eq!(p["phrasen"]["starts_takt"], json!([9]));
        assert_eq!(p["takte"][8]["phrasenstart"], json!(true));
        assert_eq!(p["takte"][7]["phrasenstart"], json!(false));
        {
            let mut c = lock(&shared);
            let s = c.songs.get_mut(1).unwrap();
            s.phrase_starts.clear();
            s.phrase_by = None;
        }
        // the AI says: bars 17-24 are "Ruhiger Teil", 25-32 a build-up (English name is fine)
        let (err, r) = call_json(&shared, "label_bars", json!({"song_id": 1, "parts": [
            {"from_bar": 17, "to_bar": 24, "section": "ruhig"},
            {"from_bar": 25, "to_bar": 30, "section": "Build-Up"}
        ]}));
        assert!(!err, "{r}");
        {
            let c = lock(&shared);
            let s = c.songs.get(1).unwrap();
            assert!(s.ai_labeled);
            assert!((16..24).all(|b| s.bar_set[b] == Section::Ruhig));
            assert!((24..30).all(|b| s.bar_set[b] == Section::Aufbau));
        }
        // nonsense is refused without changing anything
        let (err, r) = call_json(&shared, "label_bars", json!({"song_id": 1, "parts": [{"from_bar": 1, "to_bar": 2, "section": "drop"}, {"from_bar": 5, "to_bar": 999, "section": "drop"}]}));
        assert!(err, "{r}");
        assert_ne!(lock(&shared).songs.get(1).unwrap().bar_set[0], Section::Drop);
        let (err, r) = call_json(&shared, "train_song", json!({"song_id": 1}));
        assert!(!err, "{r}");
        assert!(r["lernbeispiele"].as_u64().unwrap() > 100);
        assert!(lock(&shared).songs.get(1).unwrap().trained);
        // the grid: half time, confirmed
        let (err, r) = call_json(&shared, "set_grid", json!({"song_id": 1, "bpm": 63.0, "confirm": true}));
        assert!(!err, "{r}");
        assert_eq!(r["bestaetigt"], json!(true));
        assert!((r["raster_bpm"].as_f64().unwrap() - 63.0).abs() < 0.01);
        assert_eq!(r["gelernt"]["songs"], json!(1));
        // a teacher program must leave a grid the person confirmed alone when asked to
        let (err, r) = call_json(&shared, "set_grid", json!({"song_id": 1, "bpm": 126.0, "beat_one_s": 1.25, "source": "BeatNet", "keep_person": true, "confirm": true}));
        assert!(err, "{r}");
        assert!((lock(&shared).songs.get(1).unwrap().grid.unwrap().bpm - 63.0).abs() < 0.01);
        // the whole grid set at once: tempo and where a 1 is
        let (err, r) = call_json(&shared, "set_grid", json!({"song_id": 1, "bpm": 126.0, "beat_one_s": 1.25, "source": "BeatNet", "confirm": true}));
        assert!(!err, "{r}");
        {
            let c = lock(&shared);
            let s = c.songs.get(1).unwrap();
            let g = s.grid.unwrap();
            assert!((g.bpm - 126.0).abs() < 1e-9);
            // a 1 at 1.25 s: 1.25 s is a whole number of bars after t0
            let bars = (1.25 - g.t0) / g.bar_len();
            assert!((bars - bars.round()).abs() < 1e-9, "t0 {} bars {bars}", g.t0);
            assert!(s.grid_confirmed);
            assert_eq!(s.grid_by.as_deref(), Some("BeatNet"));
        }
        let (_, ov) = call_json(&shared, "training_overview", json!({}));
        assert_eq!(ov["songs"][0]["raster_bestaetigt_von"], json!("BeatNet"));
        // a teacher's grid may be replaced by the next teacher run
        let (err, r) = call_json(&shared, "set_grid", json!({"song_id": 1, "bpm": 125.0, "beat_one_s": 1.0, "source": "BeatNet", "keep_person": true, "confirm": true}));
        assert!(!err, "{r}");
        let (err, _) = call_json(&shared, "set_grid", json!({"song_id": 1, "beat_one_s": -3.0}));
        assert!(err);
        let (err, _) = call_json(&shared, "get_song", json!({"song_id": 99}));
        assert!(err);
    }

    #[test]
    fn section_names() {
        assert_eq!(parse_section("fake_drop"), Some(Section::FakeDrop));
        assert_eq!(parse_section("Fake-Drop"), Some(Section::FakeDrop));
        assert_eq!(parse_section("chorus"), Some(Section::Refrain));
        assert_eq!(parse_section("Ruhiger Teil"), Some(Section::Ruhig));
        assert_eq!(parse_section("Strophe"), Some(Section::Strophe));
        assert_eq!(parse_section("quatsch"), None);
    }
}
