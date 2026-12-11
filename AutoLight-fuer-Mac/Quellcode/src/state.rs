//! Shared state between the UI, the light engine, audio analysis, network output and MCP.

use crate::engine::Director;
use crate::model::*;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::Ipv4Addr;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

pub type Shared = Arc<Mutex<Core>>;

pub fn lock(s: &Shared) -> MutexGuard<'_, Core> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Debug)]
pub struct AnalysisSnapshot {
    pub source: String,
    pub running: bool,
    pub error: Option<String>,
    pub sample_rate: u32,
    pub bpm: f32,
    pub bpm_confidence: f32,
    pub beat_pos: f64,
    pub at: Instant,
    /// Beat index (mod 4) that is beat 1 of a bar.
    pub downbeat: i64,
    /// Bar index (mod 8) that starts an 8-bar phrase; bars are counted as floor((beat - downbeat) / 4).
    pub phrase_bar: i64,
    /// How sure the bar/phrase detection is (0..1).
    pub meter_conf: f32,
    pub level_db: f32,
    pub energy: f32,
    pub energy_mid: f32,
    pub energy_long: f32,
    pub bass: f32,
    pub mid: f32,
    pub high: f32,
    pub brightness: f32,
    pub mood: Mood,
    pub section: Section,
    pub spectrum: Vec<f32>,
    pub onset_hist: Vec<f32>,
    pub energy_hist: Vec<f32>,
}

impl Default for AnalysisSnapshot {
    fn default() -> Self {
        AnalysisSnapshot {
            source: "—".into(),
            running: false,
            error: None,
            sample_rate: 0,
            bpm: 120.0,
            bpm_confidence: 0.0,
            beat_pos: 0.0,
            at: Instant::now(),
            downbeat: 0,
            phrase_bar: 0,
            meter_conf: 0.0,
            level_db: -90.0,
            energy: 0.0,
            energy_mid: 0.0,
            energy_long: 0.0,
            bass: 0.0,
            mid: 0.0,
            high: 0.0,
            brightness: 0.0,
            mood: Mood::Ruhig,
            section: Section::Stille,
            spectrum: vec![0.0; 32],
            onset_hist: vec![],
            energy_hist: vec![],
        }
    }
}

impl AnalysisSnapshot {
    pub fn beat_now(&self) -> f64 {
        self.beat_pos + self.at.elapsed().as_secs_f64() * self.bpm as f64 / 60.0
    }
    /// Bar number at a beat position (bars start on beat 1).
    pub fn bar_at(&self, beat: f64) -> i64 {
        ((beat - self.downbeat as f64) / 4.0).floor() as i64
    }
    /// (beat in bar 0..3, bar in phrase 0..7) at a beat position.
    pub fn meter_at(&self, beat: f64) -> (i64, i64) {
        let b = (beat.floor() as i64 - self.downbeat).rem_euclid(4);
        let bar = (self.bar_at(beat) - self.phrase_bar).rem_euclid(8);
        (b, bar)
    }
}

#[derive(Default)]
pub struct AudioControl {
    pub taps: Vec<Instant>,
    pub bpm_lock: Option<f32>,
    pub restart: bool,
    pub nudge: f64,
    /// "Hier ist die 1": the beat closest to now is beat 1 of a phrase.
    pub set_one: bool,
    /// "Das ist gerade …": teach the AI model the section of the last seconds
    pub teach: Option<Section>,
    pub brain_reset: bool,
    /// use only the built-in rules, not the AI model
    pub brain_off: bool,
}

/// What the small AI model knows and says (shown in the app).
#[derive(Clone, Default)]
pub struct BrainStatus {
    pub examples: usize,
    pub labels: u32,
    /// examples per section, in the order of `brain::CLASSES`
    pub counts: [u32; crate::brain::K],
    pub hits: u32,
    pub tested: u32,
    pub ready: bool,
    pub training: bool,
    pub guess: Option<(Section, f32)>,
    pub rules: Option<Section>,
    pub last_taught: Option<Section>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum SlotId {
    DimMoving,
    DimStatic,
    Color,
    Position,
    Beam,
    Gobo,
    Focus,
    Effect,
}

impl SlotId {
    pub const ALL: [SlotId; 8] = [
        SlotId::DimMoving,
        SlotId::DimStatic,
        SlotId::Color,
        SlotId::Position,
        SlotId::Beam,
        SlotId::Gobo,
        SlotId::Focus,
        SlotId::Effect,
    ];
    pub fn group(self) -> Group {
        match self {
            SlotId::DimMoving | SlotId::DimStatic => Group::Dimmer,
            SlotId::Color => Group::Color,
            SlotId::Position => Group::Position,
            SlotId::Beam => Group::Beam,
            SlotId::Gobo => Group::Gobo,
            SlotId::Focus => Group::Focus,
            SlotId::Effect => Group::Effect,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            SlotId::DimMoving => "Dimmer – Moving Heads",
            SlotId::DimStatic => "Dimmer – feste Lampen",
            SlotId::Color => "Farbe",
            SlotId::Position => "Position",
            SlotId::Beam => "Beam (Zoom/Iris/Frost)",
            SlotId::Gobo => "Gobo",
            SlotId::Focus => "Fokus",
            SlotId::Effect => "Effekte (Prisma/Strobe)",
        }
    }
    pub fn key(self) -> &'static str {
        match self {
            SlotId::DimMoving => "dimmer_moving",
            SlotId::DimStatic => "dimmer_static",
            SlotId::Color => "color",
            SlotId::Position => "position",
            SlotId::Beam => "beam",
            SlotId::Gobo => "gobo",
            SlotId::Focus => "focus",
            SlotId::Effect => "effect",
        }
    }
    pub fn from_key(s: &str) -> Option<SlotId> {
        SlotId::ALL.into_iter().find(|x| x.key() == s)
    }
    /// Which fixtures this slot drives.
    pub fn applies(self, moving: bool) -> bool {
        match self {
            SlotId::DimMoving => moving,
            SlotId::DimStatic => !moving,
            _ => true,
        }
    }
    /// Can a scene with these fits be used in this slot?
    pub fn accepts(self, s: &Scene) -> bool {
        if s.group != self.group() {
            return false;
        }
        match self {
            SlotId::DimMoving => s.fits != Fits::Static,
            SlotId::DimStatic => s.fits != Fits::Moving,
            _ => true,
        }
    }
    /// Slots that a scene of this group would go to.
    pub fn for_scene(s: &Scene) -> Vec<SlotId> {
        SlotId::ALL.into_iter().filter(|sl| sl.accepts(s)).collect()
    }
}

pub struct Control {
    pub intensity: f32,
    pub master: f32,
    pub auto: bool,
    pub blackout: bool,
    pub flash: bool,
    pub strobe_hold: bool,
    /// random fixtures flash while held
    pub random_strobe_hold: bool,
    pub locks: HashMap<SlotId, u64>,
    /// held on a MIDI pad (kept apart from the buttons on screen, which are read every frame)
    pub pad_flash: bool,
    pub pad_strobe: bool,
    pub pad_random: bool,
    pub pad_blackout: bool,
}

impl Default for Control {
    fn default() -> Self {
        Control { intensity: 0.6, master: 1.0, auto: true, blackout: false, flash: false, strobe_hold: false, random_strobe_hold: false, locks: HashMap::new(), pad_flash: false, pad_strobe: false, pad_random: false, pad_blackout: false }
    }
}

/// Manual fader values from the setup / alignment page (fixture id, channel index) -> 0..1.
#[derive(Default)]
pub struct Programmer {
    pub values: HashMap<(u64, usize), f32>,
    /// Alignment: the live show is paused, only these fixtures are lit (by the programmer values).
    pub solo: Vec<u64>,
    /// the alignment page is open: everything not in `solo` is dark
    pub align: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Values {
    pub dimmer: f32,
    pub color: [f32; 3],
    pub pan_deg: f32,
    pub tilt_deg: f32,
    pub zoom: f32,
    pub focus: f32,
    pub iris: f32,
    pub frost: f32,
    pub gobo: usize,
    pub gobo_rot: f32,
    pub prism: f32,
    pub prism_rot: f32,
    pub strobe: f32,
    /// An effect (random strobe) takes over the dimmer: Some(level).
    pub fx_gate: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct NodeInfo {
    pub ip: String,
    pub short_name: String,
    pub long_name: String,
    /// every universe (app numbering) any output port of any bind index listens to
    pub universes: Vec<u32>,
    pub last_seen: Instant,
    pub proto: Proto,
    /// Art-Net 4: one entry per bind index (a node with 8 ports answers with 2 × 4 ports)
    pub binds: Vec<BindInfo>,
}

/// One port of an Art-Net node (1..4 within its bind index).
#[derive(Clone, Debug, PartialEq)]
pub struct BindPort {
    pub port: u8,
    pub output: bool,
    pub input: bool,
    /// 15-bit Art-Net port addresses (Net:SubNet:Universe)
    pub out_pa: u16,
    pub in_pa: u16,
}

/// What one ArtPollReply of a node says (one per bind index).
#[derive(Clone, Debug)]
pub struct BindInfo {
    pub index: u8,
    pub net: u8,
    pub sub: u8,
    pub ports: Vec<BindPort>,
    pub last_seen: Instant,
}

#[derive(Clone, Debug)]
pub struct IfaceInfo {
    pub name: String,
    pub ip: Ipv4Addr,
    pub broadcast: Ipv4Addr,
}

#[derive(Default)]
pub struct NetStatus {
    pub nodes: Vec<NodeInfo>,
    pub packets: u64,
    pub pps: f32,
    pub error: Option<String>,
    pub interfaces: Vec<IfaceInfo>,
    pub bound: String,
    pub last_poll: Option<Instant>,
    pub sent_universes: Vec<u32>,
    /// Art-Net packets (ArtAddress) the output thread should unicast: (node ip, packet)
    pub to_send: Vec<(String, Vec<u8>)>,
    /// USB-DMX output: what it is doing, whether frames go out, serial ports found
    pub usb_status: String,
    pub usb_ok: bool,
    pub usb_ports: Vec<String>,
    /// look for USB ports again now
    pub usb_rescan: bool,
    /// OSC output (grandMA3 or generic)
    pub osc_status: String,
}

pub struct Core {
    pub show: Show,
    pub analysis: AnalysisSnapshot,
    pub control: Control,
    pub programmer: Programmer,
    pub director: Director,
    pub live: HashMap<u64, Values>,
    pub dmx: BTreeMap<u32, [u8; 512]>,
    /// screenshot preview only: raw DMX held on single fixtures (from their first channel on)
    pub dmx_hold: HashMap<u64, Vec<u8>>,
    /// screenshot preview only: when set, every other fixture stays dark
    pub preview_solo: Vec<u64>,
    /// a camera view the Live view should switch to (MIDI): "cam:<id>", "cam_next", "cam_prev"
    pub camera_request: Option<String>,
    /// the saved camera view the Live view shows right now (for the pad lights)
    pub camera_active: Option<u64>,
    pub net: NetStatus,
    pub audio_ctl: AudioControl,
    pub brain: BrainStatus,
    pub songs: crate::songs::SongLib,
    pub audio_devices: Vec<String>,
    pub refresh_devices: bool,
    pub mcp_log: VecDeque<String>,
    pub mcp_status: String,
    pub discover_now: bool,
    pub output_enabled: bool,
    pub show_rev: u64,
    pub midi: crate::midi::MidiStatus,
}

impl Core {
    pub fn new(show: Show) -> Core {
        Core {
            show,
            analysis: AnalysisSnapshot::default(),
            control: Control::default(),
            programmer: Programmer::default(),
            director: Director::default(),
            live: HashMap::new(),
            dmx: BTreeMap::new(),
            dmx_hold: HashMap::new(),
            preview_solo: vec![],
            camera_request: None,
            camera_active: None,
            net: NetStatus::default(),
            audio_ctl: AudioControl::default(),
            brain: BrainStatus::default(),
            songs: crate::songs::SongLib::default(),
            audio_devices: vec![],
            refresh_devices: true,
            mcp_log: VecDeque::new(),
            mcp_status: "aus".into(),
            discover_now: true,
            output_enabled: true,
            show_rev: 0,
            midi: Default::default(),
        }
    }

    pub fn log_mcp(&mut self, s: String) {
        self.mcp_log.push_front(s);
        self.mcp_log.truncate(200);
    }
}
