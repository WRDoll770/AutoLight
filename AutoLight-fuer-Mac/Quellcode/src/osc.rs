//! OSC output: tells a lighting console or other software what the music does.
//!
//! Two modes:
//! - grandMA3: command lines over OSC (`/<prefix>/cmd ,s "Go+ Sequence 1"`), one per beat, bar,
//!   section change or tempo change, as set up in the Network tab, and optionally the music level
//!   on an executor fader (`/<prefix>/Page1/Fader201 ,i 0…100`). In grandMA3: Menu › In & Out ›
//!   OSC, add a line with the computer's IP and the port, "Receive" and "Receive Command" on.
//! - generic: plain values for Resolume, TouchDesigner, QLC+, Chataigne …
//!   (`/<prefix>/bpm ,f`, `/beat ,i 1…4`, `/bar ,i`, `/section ,s`, `/level ,f 0…1`).
//!
//! The console keeps its own DMX output; AutoLight only sends cues and values (no fixture data).

use crate::model::Section;
use crate::state::{Shared, lock};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::UdpSocket;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// config

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OscMode {
    /// command lines for grandMA3
    #[default]
    GrandMa3,
    /// plain values (bpm, beat, bar, section, level)
    Generic,
}

impl OscMode {
    pub const ALL: [OscMode; 2] = [OscMode::GrandMa3, OscMode::Generic];
    pub fn label(self) -> &'static str {
        match self {
            OscMode::GrandMa3 => "grandMA3 (Befehle)",
            OscMode::Generic => "Allgemein (Werte)",
        }
    }
    /// The usual address prefix in this mode.
    pub fn default_prefix(self) -> &'static str {
        match self {
            OscMode::GrandMa3 => "gma3",
            OscMode::Generic => "autolight",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct OscConfig {
    pub enabled: bool,
    pub mode: OscMode,
    pub host: String,
    pub port: u16,
    /// first part of every address ("gma3" → /gma3/cmd); empty = none
    pub prefix: String,
    /// grandMA3: command when the tempo changes; {bpm} = tempo (whole number)
    pub bpm_cmd: String,
    /// grandMA3: command on every beat
    pub beat_cmd: String,
    /// grandMA3: command on beat 1 of every bar
    pub bar_cmd: String,
    /// grandMA3: command when the music enters a section (key = section, see `section_key`)
    pub section_cmds: BTreeMap<String, String>,
    /// grandMA3: fader that follows the music level, e.g. "Page1/Fader201"; empty = off
    pub level_fader: String,
}

impl Default for OscConfig {
    fn default() -> Self {
        OscConfig {
            enabled: false,
            mode: OscMode::GrandMa3,
            host: "127.0.0.1".into(),
            port: 8000,
            prefix: "gma3".into(),
            bpm_cmd: "Master 3.1 At BPM {bpm}".into(),
            beat_cmd: String::new(),
            bar_cmd: String::new(),
            section_cmds: BTreeMap::new(),
            level_fader: String::new(),
        }
    }
}

/// The key of a section in `OscConfig::section_cmds` and in generic `/section` messages.
pub fn section_key(s: Section) -> String {
    format!("{s:?}").to_lowercase()
}

// ---------------------------------------------------------------------------
// encoding

#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    F(f32),
    I(i32),
    S(String),
}

/// Appends data padded with zeros to a multiple of 4 bytes (always at least one zero).
fn pad(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(data);
    let n = 4 - data.len() % 4;
    out.extend(std::iter::repeat_n(0u8, n));
}

pub fn message(address: &str, args: &[Arg]) -> Vec<u8> {
    let mut tags = String::from(",");
    let mut payload = vec![];
    for a in args {
        match a {
            Arg::F(f) => {
                tags.push('f');
                payload.extend_from_slice(&f.to_be_bytes());
            }
            Arg::I(i) => {
                tags.push('i');
                payload.extend_from_slice(&i.to_be_bytes());
            }
            Arg::S(s) => {
                tags.push('s');
                pad(&mut payload, s.as_bytes());
            }
        }
    }
    let mut out = vec![];
    pad(&mut out, address.as_bytes());
    pad(&mut out, tags.as_bytes());
    out.extend(payload);
    out
}

/// "/prefix/rest", or "/rest" without a prefix.
fn address(prefix: &str, rest: &str) -> String {
    let p = prefix.trim().trim_matches('/');
    let r = rest.trim().trim_matches('/');
    if p.is_empty() { format!("/{r}") } else { format!("/{p}/{r}") }
}

/// Fills in {bpm}, {bar}, {beat} and {section} of a command.
fn fill(cmd: &str, s: &Snap) -> String {
    cmd.replace("{bpm}", &format!("{:.0}", s.bpm))
        .replace("{bar}", &s.bar().to_string())
        .replace("{beat}", &s.beat_in_bar().to_string())
        .replace("{section}", &section_key(s.section))
}

// ---------------------------------------------------------------------------
// what goes out when

/// What the sender needs to know about the music right now.
#[derive(Clone, Copy, Debug)]
pub struct Snap {
    /// beats since start (the engine's clock)
    pub clock: f64,
    /// which beat (mod 4) is the 1 of a bar
    pub downbeat: i64,
    pub bpm: f32,
    pub section: Section,
    /// the program's level (0..1)
    pub level: f32,
}

impl Snap {
    fn beat(&self) -> i64 {
        self.clock.floor() as i64
    }
    fn bar(&self) -> i64 {
        ((self.clock - self.downbeat as f64) / 4.0).floor() as i64
    }
    /// 1 … 4
    fn beat_in_bar(&self) -> i64 {
        (self.beat() - self.downbeat).rem_euclid(4) + 1
    }
}

/// Remembers what was sent, so that only changes (and beats) go out.
#[derive(Default)]
pub struct Tracker {
    beat: Option<i64>,
    bar: Option<i64>,
    section: Option<Section>,
    bpm: Option<i32>,
    level: Option<i32>,
    refresh: Option<Instant>,
}

impl Tracker {
    /// The messages for this moment. `now` is for the regular refresh of the state values.
    pub fn step(&mut self, cfg: &OscConfig, s: &Snap, now: Instant) -> Vec<Vec<u8>> {
        let mut out = vec![];
        let first = self.beat.is_none();
        let new_beat = self.beat.is_some_and(|b| b != s.beat());
        let new_bar = self.bar.is_some_and(|b| b != s.bar());
        let new_section = self.section.is_some_and(|x| x != s.section);
        let bpm = s.bpm.round() as i32;
        let new_bpm = self.bpm != Some(bpm);
        // values are sent again now and then: the receiver may have started after us
        let refresh = self.refresh.is_none_or(|t| now.duration_since(t) >= Duration::from_secs(2));
        if refresh {
            self.refresh = Some(now);
        }
        match cfg.mode {
            OscMode::GrandMa3 => {
                let mut cmd = |c: &str| {
                    if !c.trim().is_empty() {
                        out.push(message(&address(&cfg.prefix, "cmd"), &[Arg::S(fill(c.trim(), s))]));
                    }
                };
                if new_bpm {
                    cmd(&cfg.bpm_cmd);
                }
                if new_section {
                    if let Some(c) = cfg.section_cmds.get(&section_key(s.section)) {
                        cmd(c);
                    }
                }
                if new_bar {
                    cmd(&cfg.bar_cmd);
                }
                if new_beat {
                    cmd(&cfg.beat_cmd);
                }
                if !cfg.level_fader.trim().is_empty() {
                    let v = (s.level.clamp(0.0, 1.0) * 100.0).round() as i32;
                    if self.level != Some(v) || refresh {
                        out.push(message(&address(&cfg.prefix, &cfg.level_fader), &[Arg::I(v)]));
                    }
                    self.level = Some(v);
                }
            }
            OscMode::Generic => {
                let p = &cfg.prefix;
                if new_bpm || refresh {
                    out.push(message(&address(p, "bpm"), &[Arg::F(s.bpm)]));
                }
                if new_section || first || refresh {
                    out.push(message(&address(p, "section"), &[Arg::S(section_key(s.section))]));
                }
                if new_bar {
                    out.push(message(&address(p, "bar"), &[Arg::I(s.bar() as i32)]));
                }
                if new_beat {
                    out.push(message(&address(p, "beat"), &[Arg::I(s.beat_in_bar() as i32)]));
                }
                let v = (s.level.clamp(0.0, 1.0) * 200.0).round() as i32;
                if self.level != Some(v) || refresh {
                    out.push(message(&address(p, "level"), &[Arg::F(s.level.clamp(0.0, 1.0))]));
                }
                self.level = Some(v);
            }
        }
        self.beat = Some(s.beat());
        self.bar = Some(s.bar());
        self.section = Some(s.section);
        self.bpm = Some(bpm);
        out
    }
}

// ---------------------------------------------------------------------------
// thread

pub fn spawn(shared: Shared) {
    std::thread::Builder::new().name("osc".into()).spawn(move || run(shared)).expect("osc thread");
}

fn run(shared: Shared) {
    let mut sock: Option<UdpSocket> = None;
    let mut tracker = Tracker::default();
    let mut target = String::new();
    let mut mode = OscMode::GrandMa3;
    loop {
        let (cfg, snap, out_on) = {
            let c = lock(&shared);
            let snap = Snap { clock: c.director.clock, downbeat: c.analysis.downbeat, bpm: c.analysis.bpm, section: c.analysis.section, level: c.director.level };
            (c.show.net.osc.clone(), snap, c.output_enabled)
        };
        if !cfg.enabled || !out_on {
            let status = if cfg.enabled { "Ausgabe gestoppt" } else { "aus" };
            lock(&shared).net.osc_status = status.into();
            tracker = Tracker::default();
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }
        let addr = format!("{}:{}", if cfg.host.trim().is_empty() { "127.0.0.1" } else { cfg.host.trim() }, cfg.port);
        if addr != target || cfg.mode != mode {
            tracker = Tracker::default();
            target = addr;
            mode = cfg.mode;
        }
        if sock.is_none() {
            match UdpSocket::bind("0.0.0.0:0") {
                Ok(s) => sock = Some(s),
                Err(e) => {
                    lock(&shared).net.osc_status = format!("Fehler: {e}");
                    std::thread::sleep(Duration::from_secs(1));
                    continue;
                }
            }
        }
        let msgs = tracker.step(&cfg, &snap, Instant::now());
        let mut err = None;
        if let Some(s) = &sock {
            for m in &msgs {
                if let Err(e) = s.send_to(m, &target) {
                    err = Some(e.to_string());
                }
            }
        }
        lock(&shared).net.osc_status = match err {
            Some(e) => format!("Fehler beim Senden an {target}: {e}"),
            None => format!("sendet an {target}"),
        };
        // beats need to go out on time: look 200 times a second
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(clock: f64, section: Section) -> Snap {
        Snap { clock, downbeat: 0, bpm: 128.0, section, level: 0.5 }
    }

    /// Reads back the address and string/int arguments of a message (enough for these tests).
    fn decode(m: &[u8]) -> (String, Vec<String>) {
        let z = |from: usize| from + m[from..].iter().position(|b| *b == 0).unwrap();
        let next = |end: usize| (end / 4 + 1) * 4;
        let a_end = z(0);
        let addr = String::from_utf8_lossy(&m[..a_end]).to_string();
        let t_start = next(a_end);
        let t_end = z(t_start);
        let tags = String::from_utf8_lossy(&m[t_start + 1..t_end]).to_string();
        let mut at = next(t_end);
        let mut args = vec![];
        for t in tags.chars() {
            match t {
                's' => {
                    let e = z(at);
                    args.push(String::from_utf8_lossy(&m[at..e]).to_string());
                    at = next(e);
                }
                'i' => {
                    args.push(i32::from_be_bytes(m[at..at + 4].try_into().unwrap()).to_string());
                    at += 4;
                }
                'f' => {
                    args.push(format!("{:.2}", f32::from_be_bytes(m[at..at + 4].try_into().unwrap())));
                    at += 4;
                }
                _ => {}
            }
        }
        (addr, args)
    }

    #[test]
    fn osc_bytes() {
        let m = message("/gma3/cmd", &[Arg::S("Go+".into())]);
        assert_eq!(m, b"/gma3/cmd\0\0\0,s\0\0Go+\0".to_vec());
        let f = message("/a/bpm", &[Arg::F(0.5)]);
        let mut want = b"/a/bpm\0\0,f\0\0".to_vec();
        want.extend_from_slice(&0.5f32.to_be_bytes());
        assert_eq!(f, want);
        assert_eq!(address("", "cmd"), "/cmd");
        assert_eq!(address("/gma3/", "/Page1/Fader201"), "/gma3/Page1/Fader201");
    }

    #[test]
    fn grandma3_commands_on_beat_bar_section_and_tempo() {
        let mut cfg = OscConfig { beat_cmd: "Go+ Sequence 1".into(), bar_cmd: "Go+ Sequence 2".into(), level_fader: "Page1/Fader201".into(), ..Default::default() };
        cfg.section_cmds.insert("drop".into(), "Go Sequence 10 Cue {bar}".into());
        let mut t = Tracker::default();
        let now = Instant::now();
        // first look: the tempo and the fader, no beat yet
        let a: Vec<_> = t.step(&cfg, &snap(0.2, Section::Aufbau), now).iter().map(|m| decode(m)).collect();
        assert_eq!(a, vec![("/gma3/cmd".to_string(), vec!["Master 3.1 At BPM 128".to_string()]), ("/gma3/Page1/Fader201".to_string(), vec!["50".to_string()])]);
        // same beat: nothing
        assert!(t.step(&cfg, &snap(0.6, Section::Aufbau), now).is_empty());
        // next beat
        let b: Vec<_> = t.step(&cfg, &snap(1.1, Section::Aufbau), now).iter().map(|m| decode(m).1[0].clone()).collect();
        assert_eq!(b, vec!["Go+ Sequence 1"]);
        // beat 1 of bar 1, and the drop starts
        let c: Vec<_> = t.step(&cfg, &snap(4.05, Section::Drop), now).iter().map(|m| decode(m).1[0].clone()).collect();
        assert_eq!(c, vec!["Go Sequence 10 Cue 1", "Go+ Sequence 2", "Go+ Sequence 1"]);
        // without a prefix the address is plain /cmd
        let mut t2 = Tracker::default();
        let bare = OscConfig { prefix: String::new(), ..Default::default() };
        assert_eq!(decode(&t2.step(&bare, &snap(0.0, Section::Groove), now)[0]).0, "/cmd");
    }

    #[test]
    fn generic_values() {
        let cfg = OscConfig { mode: OscMode::Generic, prefix: "autolight".into(), ..Default::default() };
        let mut t = Tracker::default();
        let now = Instant::now();
        let a: Vec<_> = t.step(&cfg, &snap(3.5, Section::Groove), now).iter().map(|m| decode(m)).collect();
        let addrs: Vec<&str> = a.iter().map(|x| x.0.as_str()).collect();
        assert_eq!(addrs, ["/autolight/bpm", "/autolight/section", "/autolight/level"]);
        assert_eq!(a[1].1, ["groove"]);
        let b: Vec<_> = t.step(&cfg, &snap(4.0, Section::Groove), now + Duration::from_millis(10)).iter().map(|m| decode(m)).collect();
        assert_eq!(b, vec![("/autolight/bar".to_string(), vec!["1".to_string()]), ("/autolight/beat".to_string(), vec!["1".to_string()])]);
        // the state values come again after two seconds
        let c = t.step(&cfg, &snap(4.2, Section::Groove), now + Duration::from_secs(3));
        assert_eq!(c.len(), 3);
    }

    /// The running thread sends to a local test socket.
    #[test]
    fn thread_sends() {
        let rx = UdpSocket::bind("127.0.0.1:0").unwrap();
        rx.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let mut show = crate::library::demo_show();
        show.net.osc = OscConfig { enabled: true, port: rx.local_addr().unwrap().port(), ..Default::default() };
        let core = crate::state::Core::new(show);
        let shared = std::sync::Arc::new(std::sync::Mutex::new(core));
        spawn(shared.clone());
        let mut buf = [0u8; 1024];
        let n = rx.recv(&mut buf).expect("nothing received");
        let (addr, args) = decode(&buf[..n]);
        assert_eq!(addr, "/gma3/cmd");
        assert!(args[0].starts_with("Master 3.1 At BPM "));
        assert!(lock(&shared).net.osc_status.starts_with("sendet an 127.0.0.1:"));
    }
}
