//! MIDI input from any controller (pad controller, keyboard, DJ controller, fader box …):
//! keys and buttons trigger actions, faders and knobs drive faders. Nothing is mapped at first;
//! the MIDI tab learns a key or knob by pressing it. The mapping is stored in the show
//! (`Show::midi`).

use crate::model::{Section, Show};
use crate::state::{Core, Shared, SlotId, lock};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct MidiConfig {
    pub enabled: bool,
    /// input port name; empty = automatic (the first one)
    pub port: String,
    /// note number -> action key (see `actions`)
    pub notes: BTreeMap<u8, String>,
    /// controller number -> fader key (see `FADERS`), or an action key for buttons that send
    /// a controller (pressed = 64 … 127, released = 0 … 63)
    pub cc: BTreeMap<u8, String>,
}

impl Default for MidiConfig {
    fn default() -> Self {
        MidiConfig { enabled: true, port: String::new(), notes: BTreeMap::new(), cc: BTreeMap::new() }
    }
}

/// What the next key or knob on the device is assigned to (MIDI tab, "learn").
#[derive(Clone, Debug, PartialEq)]
pub enum Learn {
    Action(String),
    Fader(String),
}

// ---------------------------------------------------------------------------
// What a pad can do

/// One entry of the action list.
#[derive(Clone, Debug)]
pub struct Action {
    pub key: String,
    pub label: String,
    /// shorter text for the key tile
    pub short: String,
    pub group: &'static str,
    /// a colour for the pad
    pub color: [u8; 3],
    /// only while the pad is held
    pub hold: bool,
    pub help: &'static str,
}

/// What faders and knobs can drive.
pub const FADERS: [(&str, &str); 2] = [("master", "Master"), ("intensity", "Intensität")];

pub fn fader_label(key: &str) -> Option<&'static str> {
    FADERS.iter().find(|f| f.0 == key).map(|f| f.1)
}

const HOLD: [u8; 3] = [150, 90, 210];
const SWITCH: [u8; 3] = [70, 160, 90];
const BEAT: [u8; 3] = [60, 120, 210];
const LEVEL: [u8; 3] = [220, 150, 50];
const TEACH: [u8; 3] = [200, 70, 120];

fn act(key: impl Into<String>, label: impl Into<String>, group: &'static str, color: [u8; 3], hold: bool, help: &'static str) -> Action {
    let label: String = label.into();
    Action { key: key.into(), short: label.clone(), label, group, color, hold, help }
}

fn slot_short(slot: SlotId) -> &'static str {
    match slot {
        SlotId::DimMoving => "Dimmer Moving",
        SlotId::DimStatic => "Dimmer fest",
        SlotId::Color => "Farbe",
        SlotId::Position => "Position",
        SlotId::Beam => "Beam",
        SlotId::Gobo => "Gobo",
        SlotId::Focus => "Fokus",
        SlotId::Effect => "Effekte",
    }
}

fn short(mut a: Action, s: impl Into<String>) -> Action {
    a.short = s.into();
    a
}

/// Every action, in the order of the list (the scenes come from the show).
pub fn actions(show: &Show) -> Vec<Action> {
    let mut v = vec![
        act("flash", "Flash (halten)", "Halten", HOLD, true, "Alle Lampen voll weiß, solange das Pad gedrückt ist."),
        act("strobe", "Strobe (halten)", "Halten", HOLD, true, "Alle Lampen blitzen, solange das Pad gedrückt ist."),
        act("random_strobe", "Zufalls-Strobe (halten)", "Halten", HOLD, true, "Zufällige Lampen blitzen, solange das Pad gedrückt ist."),
        act("blackout_hold", "Blackout (halten)", "Halten", HOLD, true, "Alles dunkel, solange das Pad gedrückt ist."),
        act("auto", "Automatik an/aus", "Schalter", SWITCH, false, "Aus = die Szenen bleiben stehen, die Regie wechselt nichts mehr."),
        act("blackout", "Blackout an/aus", "Schalter", SWITCH, false, "Dunkel bis zum nächsten Druck."),
        act("brain", "KI-Modell an/aus", "Schalter", SWITCH, false, "Aus = nur die festen Regeln erkennen die Abschnitte."),
        short(act("bpm_lock", "Tempo festhalten an/aus", "Schalter", SWITCH, false, "Hält das aktuelle Tempo fest, bis du wieder drückst."), "Tempo fest"),
        act("tap", "Tap Tempo", "Takt", BEAT, false, "Im Takt mehrmals drücken."),
        act("one", "Hier ist die 1", "Takt", BEAT, false, "Auf den ersten Schlag eines Takts drücken."),
        short(act("int_0", "Intensität 0 % (Einfrieren)", "Intensität", LEVEL, false, "Alles bleibt stehen, wie es gerade ist."), "Einfrieren (0 %)"),
        act("int_25", "Intensität 25 %", "Intensität", LEVEL, false, ""),
        act("int_50", "Intensität 50 %", "Intensität", LEVEL, false, ""),
        act("int_75", "Intensität 75 %", "Intensität", LEVEL, false, ""),
        act("int_100", "Intensität 100 %", "Intensität", LEVEL, false, "So, wie die Musik es will."),
        act("int_up", "Intensität +10 %", "Intensität", LEVEL, false, ""),
        act("int_down", "Intensität −10 %", "Intensität", LEVEL, false, ""),
        act("master_100", "Master 100 %", "Intensität", LEVEL, false, ""),
        act("master_50", "Master 50 %", "Intensität", LEVEL, false, ""),
        act("master_up", "Master +10 %", "Intensität", LEVEL, false, ""),
        act("master_down", "Master −10 %", "Intensität", LEVEL, false, ""),
    ];
    for s in Section::SONG_ORDER.into_iter().filter(|s| crate::brain::class_index(*s).is_some()) {
        v.push(short(
            act(
                format!("teach:{}", crate::osc::section_key(s)),
                format!("Das ist: {}", s.label()),
                "KI beibringen",
                TEACH,
                false,
                "Die letzten Sekunden waren dieser Abschnitt – das KI-Modell lernt daraus.",
            ),
            format!("Das ist {}", s.short()),
        ));
    }
    v.push(short(act("free_all", "Alle Szenen automatisch", "Szenen", [150, 150, 165], false, "Gibt alle festgehaltenen Szenen frei."), "Alle Szenen auto"));
    for slot in SlotId::ALL {
        let c = slot.group().color();
        v.push(short(act(format!("next:{}", slot.key()), format!("{}: nächste Szene", slot.label()), "Szenen", c, false, "Hält die nächste passende Szene fest."), format!("{} ▶", slot_short(slot))));
        v.push(short(act(format!("free:{}", slot.key()), format!("{}: automatisch", slot.label()), "Szenen", c, false, "Die Automatik wählt hier wieder selbst."), format!("{} auto", slot_short(slot))));
    }
    const CAM: [u8; 3] = [90, 170, 230];
    v.push(short(act("cam_next", "Nächste Kamera-Ansicht", "Kamera", CAM, false, "Die Live-Ansicht springt zur nächsten gespeicherten Kamera-Ansicht."), "Kamera ▶"));
    v.push(short(act("cam_prev", "Vorige Kamera-Ansicht", "Kamera", CAM, false, "Die Live-Ansicht springt zur vorigen gespeicherten Kamera-Ansicht."), "◀ Kamera"));
    for cv in &show.camera_views {
        v.push(act(format!("cam:{}", cv.id), format!("Kamera: {}", cv.name), "Kamera", CAM, false, "Die Live-Ansicht fährt zu dieser gespeicherten Kamera-Ansicht."));
    }
    for s in &show.scenes {
        if SlotId::for_scene(s).is_empty() {
            continue;
        }
        v.push(act(format!("scene:{}", s.id), s.name.clone(), "Szene festhalten", s.group.color(), false, "Drücken hält die Szene fest, nochmal drücken gibt sie frei."));
    }
    v
}

pub fn find(show: &Show, key: &str) -> Option<Action> {
    actions(show).into_iter().find(|a| a.key == key)
}

/// Is a switch / held scene on right now? None for one-shot actions.
pub fn is_on(c: &Core, key: &str) -> Option<bool> {
    let k = &c.control;
    Some(match key {
        "flash" => k.pad_flash,
        "strobe" => k.pad_strobe,
        "random_strobe" => k.pad_random,
        "blackout_hold" => k.pad_blackout,
        "auto" => k.auto,
        "blackout" => k.blackout,
        "brain" => !c.audio_ctl.brain_off,
        "bpm_lock" => c.audio_ctl.bpm_lock.is_some(),
        _ => {
            if let Some(id) = key.strip_prefix("scene:").and_then(|x| x.parse::<u64>().ok()) {
                k.locks.values().any(|v| *v == id)
            } else if let Some(slot) = key.strip_prefix("free:").and_then(SlotId::from_key) {
                !k.locks.contains_key(&slot)
            } else if let Some(id) = key.strip_prefix("cam:").and_then(|x| x.parse::<u64>().ok()) {
                c.camera_active == Some(id)
            } else {
                return None;
            }
        }
    })
}

/// Run an action. `on` = pad pressed (true) or released (false); only held actions use the release.
pub fn run(c: &mut Core, key: &str, on: bool) {
    match key {
        "flash" => c.control.pad_flash = on,
        "strobe" => c.control.pad_strobe = on,
        "random_strobe" => c.control.pad_random = on,
        "blackout_hold" => c.control.pad_blackout = on,
        _ if !on => {}
        "auto" => c.control.auto = !c.control.auto,
        "blackout" => c.control.blackout = !c.control.blackout,
        "brain" => c.audio_ctl.brain_off = !c.audio_ctl.brain_off,
        "bpm_lock" => {
            c.audio_ctl.bpm_lock = match c.audio_ctl.bpm_lock {
                Some(_) => None,
                None => Some(c.analysis.bpm),
            }
        }
        "tap" => c.audio_ctl.taps.push(Instant::now()),
        "one" => c.audio_ctl.set_one = true,
        "int_0" => c.control.intensity = 0.0,
        "int_25" => c.control.intensity = 0.25,
        "int_50" => c.control.intensity = 0.5,
        "int_75" => c.control.intensity = 0.75,
        "int_100" => c.control.intensity = 1.0,
        "int_up" => c.control.intensity = (c.control.intensity + 0.1).clamp(0.0, 1.0),
        "int_down" => c.control.intensity = (c.control.intensity - 0.1).clamp(0.0, 1.0),
        "master_100" => c.control.master = 1.0,
        "master_50" => c.control.master = 0.5,
        "master_up" => c.control.master = (c.control.master + 0.1).clamp(0.0, 1.0),
        "master_down" => c.control.master = (c.control.master - 0.1).clamp(0.0, 1.0),
        "free_all" => c.control.locks.clear(),
        // the Live view (UI thread) picks this up on its next frame
        "cam_next" | "cam_prev" => c.camera_request = Some(key.to_string()),
        _ if key.starts_with("cam:") => c.camera_request = Some(key.to_string()),
        _ => {
            if let Some(name) = key.strip_prefix("teach:") {
                if let Some(s) = Section::SONG_ORDER.into_iter().find(|s| crate::osc::section_key(*s) == name) {
                    c.audio_ctl.teach = Some(s);
                }
            } else if let Some(slot) = key.strip_prefix("free:").and_then(SlotId::from_key) {
                c.control.locks.remove(&slot);
            } else if let Some(slot) = key.strip_prefix("next:").and_then(SlotId::from_key) {
                let cands: Vec<u64> = c.show.scenes.iter().filter(|s| slot.accepts(s)).map(|s| s.id).collect();
                if cands.is_empty() {
                    return;
                }
                let cur = c.control.locks.get(&slot).copied().or_else(|| c.director.slots.get(&slot).and_then(|s| s.cur));
                let next = match cur.and_then(|id| cands.iter().position(|x| *x == id)) {
                    Some(i) => cands[(i + 1) % cands.len()],
                    None => cands[0],
                };
                c.control.locks.insert(slot, next);
            } else if let Some(id) = key.strip_prefix("scene:").and_then(|x| x.parse::<u64>().ok()) {
                let Some(scene) = c.show.scene(id) else { return };
                // a dimmer scene for both kinds of fixtures goes to both dimmer slots
                let slots = SlotId::for_scene(scene);
                if slots.iter().all(|sl| c.control.locks.get(sl) == Some(&id)) {
                    for sl in slots {
                        c.control.locks.remove(&sl);
                    }
                } else {
                    for sl in slots {
                        c.control.locks.insert(sl, id);
                    }
                }
            }
        }
    }
}

/// A controller (0..1) moves a fader.
pub fn fader(c: &mut Core, key: &str, v: f32) {
    match key {
        "master" => c.control.master = v.clamp(0.0, 1.0),
        "intensity" => c.control.intensity = v.clamp(0.0, 1.0),
        _ => {}
    }
}

/// Let go of everything held (the device went away, the mapping changed).
pub fn release_all(c: &mut Core) {
    c.control.pad_flash = false;
    c.control.pad_strobe = false;
    c.control.pad_random = false;
    c.control.pad_blackout = false;
    c.midi.held.clear();
}

/// Name of a fader or an action for messages.
fn what(show: &Show, key: &str) -> String {
    fader_label(key).map(str::to_string).or_else(|| find(show, key).map(|a| a.label)).unwrap_or_else(|| "nicht belegt".into())
}

// ---------------------------------------------------------------------------
// Messages

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Msg {
    Note { ch: u8, note: u8, vel: u8, on: bool },
    Cc { ch: u8, cc: u8, val: u8 },
}

pub fn parse(b: &[u8]) -> Option<Msg> {
    let st = *b.first()?;
    let ch = (st & 0x0F) + 1;
    match st & 0xF0 {
        0x90 if b.len() >= 3 => Some(Msg::Note { ch, note: b[1], vel: b[2], on: b[2] > 0 }),
        0x80 if b.len() >= 3 => Some(Msg::Note { ch, note: b[1], vel: b[2], on: false }),
        0xB0 if b.len() >= 3 => Some(Msg::Cc { ch, cc: b[1], val: b[2] }),
        _ => None,
    }
}

/// What the MIDI page shows: the connection and what came in.
#[derive(Default)]
pub struct MidiStatus {
    pub status: String,
    pub ports: Vec<String>,
    pub connected: Option<String>,
    pub held: BTreeSet<u8>,
    pub cc: BTreeMap<u8, u8>,
    pub last: Option<(Instant, String)>,
    pub rescan: bool,
    /// notes that came in since the start (shown as keys on the MIDI tab)
    pub seen_notes: BTreeSet<u8>,
    /// set by the MIDI tab: the next key / knob gets this
    pub learn: Option<Learn>,
    /// counts the learned assignments (the tab ends its learn mode when it changes)
    pub learned: u64,
}

/// Learn mode: the message becomes the assignment instead of doing something. True if used.
fn learn(c: &mut Core, m: Msg) -> bool {
    let Some(l) = c.midi.learn.clone() else { return false };
    let text = match (m, l) {
        (Msg::Note { note, on: true, .. }, Learn::Action(k)) => {
            c.show.midi.notes.insert(note, k.clone());
            format!("Note {note} gelernt → {}", what(&c.show, &k))
        }
        (Msg::Note { on: true, .. }, Learn::Fader(k)) => {
            c.midi.last = Some((Instant::now(), format!("{} braucht einen Fader oder Drehregler (CC), keine Taste", what(&c.show, &k))));
            return true;
        }
        (Msg::Cc { cc, .. }, Learn::Fader(k)) => {
            c.show.midi.cc.insert(cc, k.clone());
            format!("CC {cc} gelernt → {}", what(&c.show, &k))
        }
        (Msg::Cc { cc, val, .. }, Learn::Action(k)) if val >= 64 => {
            c.show.midi.cc.insert(cc, k.clone());
            format!("CC {cc} (Taste) gelernt → {}", what(&c.show, &k))
        }
        // releases and the falling half of a button: let them pass silently
        (Msg::Note { .. }, _) | (Msg::Cc { .. }, _) => return matches!(m, Msg::Cc { .. }),
    };
    c.midi.learn = None;
    c.midi.learned += 1;
    c.midi.last = Some((Instant::now(), text));
    release_all(c);
    true
}

/// A message from the device.
pub fn handle(c: &mut Core, m: Msg) {
    if let Msg::Note { note, .. } = m {
        c.midi.seen_notes.insert(note);
    }
    if learn(c, m) {
        if let Msg::Cc { cc, val, .. } = m {
            c.midi.cc.insert(cc, val);
        }
        return;
    }
    match m {
        Msg::Note { ch, note, vel, on } => {
            if on {
                c.midi.held.insert(note);
            } else {
                c.midi.held.remove(&note);
            }
            let act = c.show.midi.notes.get(&note).cloned();
            if on {
                let what = act.as_deref().and_then(|k| find(&c.show, k)).map(|a| a.label).unwrap_or_else(|| "nicht belegt".into());
                c.midi.last = Some((Instant::now(), format!("Note {note} (Kanal {ch}, Anschlag {vel}) → {what}")));
            }
            if let Some(k) = act {
                run(c, &k, on);
            }
        }
        Msg::Cc { ch, cc, val } => {
            let prev = c.midi.cc.insert(cc, val);
            let act = c.show.midi.cc.get(&cc).cloned();
            let name = act.as_deref().map(|k| what(&c.show, k)).unwrap_or_else(|| "nicht belegt".into());
            c.midi.last = Some((Instant::now(), format!("CC {cc} (Kanal {ch}) = {val} → {name}")));
            match act {
                Some(k) if fader_label(&k).is_some() => fader(c, &k, val as f32 / 127.0),
                // a button that sends a controller: press at 64 and up, release below
                Some(k) => {
                    let (was, is) = (prev.is_some_and(|p| p >= 64), val >= 64);
                    if was != is {
                        run(c, &k, is);
                    }
                }
                None => {}
            }
        }
    }
}

/// Which port to open: the chosen one, otherwise the first.
pub fn choose(ports: &[String], want: &str) -> Option<String> {
    if want.is_empty() {
        return ports.first().cloned();
    }
    let w = want.to_lowercase();
    ports.iter().find(|p| **p == want).or_else(|| ports.iter().find(|p| p.to_lowercase().contains(&w))).cloned()
}

/// The MIDI thread: looks for ports every two seconds, (re)connects to the chosen one.
pub fn spawn(shared: Shared) {
    std::thread::Builder::new()
        .name("midi".into())
        .spawn(move || {
            let mut conn: Option<(String, midir::MidiInputConnection<()>)> = None;
            let mut last_scan: Option<Instant> = None;
            loop {
                let (enabled, want, rescan) = {
                    let mut c = lock(&shared);
                    (c.show.midi.enabled, c.show.midi.port.clone(), std::mem::take(&mut c.midi.rescan))
                };
                let due = rescan || last_scan.is_none_or(|t| t.elapsed() > Duration::from_secs(2));
                if due {
                    last_scan = Some(Instant::now());
                    let input = midir::MidiInput::new("AutoLight");
                    let (ports, status) = match &input {
                        Ok(i) => (i.ports().iter().filter_map(|p| i.port_name(p).ok()).collect::<Vec<_>>(), None),
                        Err(e) => (vec![], Some(format!("MIDI nicht verfügbar: {e}"))),
                    };
                    let target = if enabled { choose(&ports, &want) } else { None };
                    if conn.as_ref().map(|x| &x.0) != target.as_ref() || conn.as_ref().is_some_and(|x| !ports.contains(&x.0)) {
                        if let Some((_, old)) = conn.take() {
                            old.close();
                            release_all(&mut lock(&shared));
                        }
                        if let (Some(name), Ok(input)) = (target.clone(), input) {
                            let port = input.ports().into_iter().find(|p| input.port_name(p).ok().as_deref() == Some(name.as_str()));
                            if let Some(port) = port {
                                let sh = shared.clone();
                                match input.connect(
                                    &port,
                                    "AutoLight-Eingang",
                                    move |_, bytes, _| {
                                        if let Some(m) = parse(bytes) {
                                            handle(&mut lock(&sh), m);
                                        }
                                    },
                                    (),
                                ) {
                                    Ok(cn) => conn = Some((name, cn)),
                                    Err(e) => {
                                        let mut c = lock(&shared);
                                        c.midi.status = format!("{name} lässt sich nicht öffnen: {e}");
                                    }
                                }
                            }
                        }
                    }
                    let mut c = lock(&shared);
                    c.midi.ports = ports.clone();
                    c.midi.connected = conn.as_ref().map(|x| x.0.clone());
                    c.midi.status = if let Some(s) = status {
                        s
                    } else if !enabled {
                        "MIDI aus".into()
                    } else if let Some(n) = &c.midi.connected {
                        format!("Verbunden: {n}")
                    } else if ports.is_empty() {
                        "Kein MIDI-Gerät gefunden – Controller per USB anstecken".into()
                    } else if !want.is_empty() {
                        format!("„{want}“ ist nicht angeschlossen")
                    } else {
                        c.midi.status.clone()
                    };
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn core() -> Core {
        Core::new(crate::library::demo_show())
    }

    #[test]
    fn parses_messages() {
        assert_eq!(parse(&[0x90, 36, 100]), Some(Msg::Note { ch: 1, note: 36, vel: 100, on: true }));
        assert_eq!(parse(&[0x91, 36, 0]), Some(Msg::Note { ch: 2, note: 36, vel: 0, on: false }));
        assert_eq!(parse(&[0x80, 36, 64]), Some(Msg::Note { ch: 1, note: 36, vel: 64, on: false }));
        assert_eq!(parse(&[0xB0, 1, 127]), Some(Msg::Cc { ch: 1, cc: 1, val: 127 }));
        assert_eq!(parse(&[0xF8]), None);
    }

    #[test]
    fn actions_are_unique() {
        let show = crate::library::demo_show();
        let all = actions(&show);
        let keys: BTreeSet<_> = all.iter().map(|a| a.key.clone()).collect();
        assert_eq!(keys.len(), all.len());
        assert!(MidiConfig::default().notes.is_empty() && MidiConfig::default().cc.is_empty());
    }

    #[test]
    fn learning_assigns_the_next_key() {
        let mut c = core();
        // a key: the press is learned, not run
        c.midi.learn = Some(Learn::Action("flash".into()));
        handle(&mut c, Msg::Note { ch: 1, note: 60, vel: 90, on: true });
        assert_eq!(c.show.midi.notes[&60], "flash");
        assert!(c.midi.learn.is_none() && c.midi.learned == 1 && !c.control.pad_flash);
        handle(&mut c, Msg::Note { ch: 1, note: 60, vel: 0, on: false });
        // a fader does not take a key, only a knob
        c.midi.learn = Some(Learn::Fader("master".into()));
        handle(&mut c, Msg::Note { ch: 1, note: 61, vel: 90, on: true });
        assert!(!c.show.midi.notes.contains_key(&61) && c.midi.learn.is_some());
        handle(&mut c, Msg::Cc { ch: 1, cc: 7, val: 40 });
        assert_eq!(c.show.midi.cc[&7], "master");
        assert_eq!(c.control.master, 1.0, "the learning move does not change the master yet");
        // a button that sends a controller
        c.midi.learn = Some(Learn::Action("auto".into()));
        handle(&mut c, Msg::Cc { ch: 1, cc: 20, val: 0 });
        assert!(c.midi.learn.is_some());
        handle(&mut c, Msg::Cc { ch: 1, cc: 20, val: 127 });
        assert_eq!(c.show.midi.cc[&20], "auto");
        assert_eq!(c.midi.learned, 3);
    }

    #[test]
    fn keys_and_knobs_drive_the_show() {
        let mut c = core();
        c.show.midi.notes.insert(36, "flash".into());
        c.show.midi.cc.insert(1, "master".into());
        c.show.midi.cc.insert(2, "intensity".into());
        c.show.midi.cc.insert(20, "auto".into());
        // flash while held
        handle(&mut c, Msg::Note { ch: 1, note: 36, vel: 90, on: true });
        assert!(c.control.pad_flash && c.midi.held.contains(&36));
        handle(&mut c, Msg::Note { ch: 1, note: 36, vel: 0, on: false });
        assert!(!c.control.pad_flash && c.midi.held.is_empty());
        // switches flip on press only
        let auto = c.control.auto;
        run(&mut c, "auto", true);
        run(&mut c, "auto", false);
        assert_eq!(c.control.auto, !auto);
        // a CC button: press flips, release does nothing, the next press flips back
        handle(&mut c, Msg::Cc { ch: 1, cc: 20, val: 127 });
        assert_eq!(c.control.auto, auto);
        handle(&mut c, Msg::Cc { ch: 1, cc: 20, val: 0 });
        assert_eq!(c.control.auto, auto);
        handle(&mut c, Msg::Cc { ch: 1, cc: 20, val: 127 });
        assert_eq!(c.control.auto, !auto);
        // faders
        handle(&mut c, Msg::Cc { ch: 1, cc: 1, val: 0 });
        assert_eq!(c.control.master, 0.0);
        handle(&mut c, Msg::Cc { ch: 1, cc: 2, val: 127 });
        assert_eq!(c.control.intensity, 1.0);
        run(&mut c, "int_down", true);
        assert!((c.control.intensity - 0.9).abs() < 1e-5);
        // scenes: next one is held, a scene key toggles
        run(&mut c, "next:position", true);
        let first = *c.control.locks.get(&SlotId::Position).expect("Position festgehalten");
        run(&mut c, "next:position", true);
        assert_ne!(c.control.locks[&SlotId::Position], first);
        let key = format!("scene:{first}");
        run(&mut c, &key, true);
        assert_eq!(c.control.locks[&SlotId::Position], first);
        assert_eq!(is_on(&c, &key), Some(true));
        run(&mut c, &key, true);
        assert!(!c.control.locks.contains_key(&SlotId::Position));
        run(&mut c, "next:color", true);
        run(&mut c, "free_all", true);
        assert!(c.control.locks.is_empty());
        // teaching
        run(&mut c, "teach:drop", true);
        assert_eq!(c.audio_ctl.teach, Some(Section::Drop));
        assert!(c.midi.seen_notes.contains(&36));
    }

    #[test]
    fn picks_a_port() {
        let ports = vec!["IAC-Treiber Bus 1".to_string(), "Launchpad Mini".to_string()];
        assert_eq!(choose(&ports, "").as_deref(), Some("IAC-Treiber Bus 1"));
        assert_eq!(choose(&ports, "launch").as_deref(), Some("Launchpad Mini"));
        assert_eq!(choose(&ports, "nanoKONTROL"), None);
        assert_eq!(choose(&[], ""), None);
    }

    #[test]
    fn old_show_gets_the_defaults() {
        let s: Show = serde_json::from_str(r#"{"name":"alt"}"#).unwrap();
        assert_eq!(s.midi, MidiConfig::default());
        // the training aids are shown until switched off
        assert!(s.ai_training_ui && Show::default().ai_training_ui);
        // no saved camera views yet, no tempo doubling, no OSC
        assert!(s.camera_views.is_empty());
        assert_eq!(s.audio.min_bpm, 0.0);
        assert!(!s.net.osc.enabled && s.net.usb.driver == crate::model::UsbDriver::Aus);
        let s: Show = serde_json::from_str(r#"{"name":"alt","audio":{"device":"","gain":1.0}}"#).unwrap();
        assert_eq!(s.audio.min_bpm, 0.0);
    }

    #[test]
    fn camera_keys_ask_the_live_view() {
        let mut c = Core::new(Show::default());
        c.show.camera_views.push(crate::model::CameraView { id: 7, name: "Bühne".into(), ..Default::default() });
        let keys: Vec<String> = actions(&c.show).into_iter().map(|a| a.key).collect();
        assert!(keys.contains(&"cam:7".to_string()) && keys.contains(&"cam_next".to_string()));
        run(&mut c, "cam:7", true);
        assert_eq!(c.camera_request.as_deref(), Some("cam:7"));
        assert_eq!(is_on(&c, "cam:7"), Some(false));
        c.camera_active = Some(7);
        assert_eq!(is_on(&c, "cam:7"), Some(true));
    }
}

#[cfg(test)]
mod device_tests {
    /// Lists the MIDI inputs of this computer (run by hand: cargo test -- --ignored list_ports).
    #[test]
    #[ignore]
    fn list_ports() {
        let i = midir::MidiInput::new("AutoLight-Test").expect("CoreMIDI");
        let names: Vec<String> = i.ports().iter().filter_map(|p| i.port_name(p).ok()).collect();
        println!("MIDI-Eingänge: {names:?}");
    }
}
