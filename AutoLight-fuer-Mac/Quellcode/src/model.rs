//! Data model: fixture types (from GDTF or built in), patched fixtures, reference
//! points, scenes and the whole show.

use crate::math::{M3, V3};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Feature groups

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Group {
    Dimmer,
    Color,
    Position,
    Beam,
    Gobo,
    Focus,
    Effect,
    Shaper,
    Control,
    Other,
}

impl Group {
    pub const SCENE: [Group; 7] = [
        Group::Dimmer,
        Group::Color,
        Group::Position,
        Group::Beam,
        Group::Gobo,
        Group::Focus,
        Group::Effect,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Group::Dimmer => "Dimmer",
            Group::Color => "Farbe",
            Group::Position => "Position",
            Group::Beam => "Beam",
            Group::Gobo => "Gobo",
            Group::Focus => "Fokus",
            Group::Effect => "Effekte",
            Group::Shaper => "Shaper",
            Group::Control => "Control",
            Group::Other => "Sonstiges",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Group::Dimmer => "dimmer",
            Group::Color => "color",
            Group::Position => "position",
            Group::Beam => "beam",
            Group::Gobo => "gobo",
            Group::Focus => "focus",
            Group::Effect => "effect",
            Group::Shaper => "shaper",
            Group::Control => "control",
            Group::Other => "other",
        }
    }

    pub fn from_key(s: &str) -> Option<Group> {
        let s = s.to_ascii_lowercase();
        [
            Group::Dimmer,
            Group::Color,
            Group::Position,
            Group::Beam,
            Group::Gobo,
            Group::Focus,
            Group::Effect,
            Group::Shaper,
            Group::Control,
            Group::Other,
        ]
        .into_iter()
        .find(|g| g.key() == s)
    }

    pub fn color(self) -> [u8; 3] {
        match self {
            Group::Dimmer => [240, 220, 120],
            Group::Color => [240, 110, 200],
            Group::Position => [110, 190, 255],
            Group::Beam => [140, 240, 200],
            Group::Gobo => [255, 160, 90],
            Group::Focus => [180, 160, 255],
            Group::Effect => [255, 90, 90],
            Group::Shaper => [150, 150, 150],
            Group::Control => [120, 120, 120],
            Group::Other => [100, 100, 100],
        }
    }

    /// Classify a GDTF attribute name (with its feature, e.g. "Dimmer.Dimmer").
    pub fn classify(attr: &str, feature: &str) -> Group {
        let a = attr.to_ascii_lowercase();
        let starts = |p: &str| a.starts_with(p);
        if a.contains("speed") || a.contains("time") || a.contains("mode") || a.contains("reset") {
            return Group::Control;
        }
        if starts("dimmer") {
            Group::Dimmer
        } else if starts("pan") || starts("tilt") || starts("positioneffect") || starts("xyz") {
            Group::Position
        } else if starts("prism") || starts("effects") || starts("shutter") || starts("strobe") {
            Group::Effect
        } else if starts("color")
            || starts("cto")
            || starts("ctc")
            || starts("ctb")
            || starts("tint")
            || starts("hsb")
            || starts("cie")
        {
            Group::Color
        } else if starts("gobo") {
            Group::Gobo
        } else if starts("focus") {
            Group::Focus
        } else if starts("zoom") || starts("iris") || starts("frost") || starts("beam") {
            Group::Beam
        } else if starts("blade") || starts("shaper") || starts("keystone") {
            Group::Shaper
        } else if starts("control")
            || starts("fan")
            || starts("function")
            || starts("lamp")
            || starts("display")
            || starts("maintenance")
        {
            Group::Control
        } else {
            let f = feature.split('.').next().unwrap_or("").to_ascii_lowercase();
            match f.as_str() {
                "dimmer" => Group::Dimmer,
                "position" => Group::Position,
                "color" => Group::Color,
                "gobo" => Group::Gobo,
                "focus" => Group::Focus,
                "beam" => Group::Beam,
                "shapers" | "shaper" => Group::Shaper,
                "control" => Group::Control,
                _ => Group::Other,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Waveforms / fade curves

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wave {
    Auto,
    Linear,
    Sine,
    Square,
    RampUp,
    RampDown,
}

impl Wave {
    pub const ALL: [Wave; 6] = [Wave::Auto, Wave::Linear, Wave::Sine, Wave::Square, Wave::RampUp, Wave::RampDown];
    pub const REAL: [Wave; 5] = [Wave::Linear, Wave::Sine, Wave::Square, Wave::RampUp, Wave::RampDown];

    pub fn label(self) -> &'static str {
        match self {
            Wave::Auto => "Automatisch",
            Wave::Linear => "Linear / Dreieck",
            Wave::Sine => "Sinus",
            Wave::Square => "Rechteck / Hard Cut",
            Wave::RampUp => "Ramp Up (Fade-In + Hard-Out)",
            Wave::RampDown => "Ramp Down / Sägezahn (Hard-In + Fade-Out)",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            Wave::Auto => "Auto",
            Wave::Linear => "Linear",
            Wave::Sine => "Sinus",
            Wave::Square => "Rechteck",
            Wave::RampUp => "Ramp Up",
            Wave::RampDown => "Ramp Down",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Wave::Auto => "auto",
            Wave::Linear => "linear",
            Wave::Sine => "sine",
            Wave::Square => "square",
            Wave::RampUp => "ramp_up",
            Wave::RampDown => "ramp_down",
        }
    }

    /// Periodic shape, p in [0,1) -> [0,1].
    pub fn shape(self, p: f32) -> f32 {
        let p = p.rem_euclid(1.0);
        match self {
            Wave::Linear => 1.0 - (2.0 * p - 1.0).abs(),
            Wave::Sine | Wave::Auto => 0.5 - 0.5 * (std::f32::consts::TAU * p).cos(),
            Wave::Square => {
                if p < 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Wave::RampUp => p.powf(1.6),
            Wave::RampDown => (1.0 - p).powf(2.0),
        }
    }

    /// Transition curve, t in [0,1] -> mix amount in [0,1].
    pub fn ease(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Wave::Linear => t,
            Wave::Sine | Wave::Auto => 0.5 - 0.5 * (std::f32::consts::PI * t).cos(),
            Wave::Square => 1.0,
            Wave::RampUp => t.powf(2.5),
            Wave::RampDown => 1.0 - (1.0 - t).powf(2.5),
        }
    }
}

// ---------------------------------------------------------------------------
// Music descriptions

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mood {
    Ruhig,
    Warm,
    Groovy,
    Energetisch,
    Euphorisch,
    Duester,
}

impl Mood {
    pub const ALL: [Mood; 6] = [Mood::Ruhig, Mood::Warm, Mood::Groovy, Mood::Energetisch, Mood::Euphorisch, Mood::Duester];
    pub fn label(self) -> &'static str {
        match self {
            Mood::Ruhig => "Ruhig",
            Mood::Warm => "Warm",
            Mood::Groovy => "Groovy",
            Mood::Energetisch => "Energetisch",
            Mood::Euphorisch => "Euphorisch",
            Mood::Duester => "Düster",
        }
    }
    pub fn key(self) -> &'static str {
        match self {
            Mood::Ruhig => "ruhig",
            Mood::Warm => "warm",
            Mood::Groovy => "groovy",
            Mood::Energetisch => "energetisch",
            Mood::Euphorisch => "euphorisch",
            Mood::Duester => "duester",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Section {
    Stille,
    Ruhig,
    Groove,
    Aufbau,
    Drop,
    Breakdown,
    Intro,
    /// verse
    Strophe,
    /// a short pause or gag right after the build-up, before the real drop
    FakeDrop,
    /// chorus: the high point as a loud sing-along instead of a bass drop
    Refrain,
    Outro,
}

impl Section {
    /// In the order a song usually runs (for buttons and lists).
    pub const SONG_ORDER: [Section; 11] = [
        Section::Intro,
        Section::Strophe,
        Section::Groove,
        Section::Ruhig,
        Section::Aufbau,
        Section::FakeDrop,
        Section::Drop,
        Section::Refrain,
        Section::Breakdown,
        Section::Outro,
        Section::Stille,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Section::Stille => "Stille",
            Section::Ruhig => "Ruhiger Teil",
            Section::Groove => "Groove",
            Section::Aufbau => "Build-Up",
            Section::Drop => "Drop",
            Section::Breakdown => "Breakdown",
            Section::Intro => "Intro",
            Section::Strophe => "Strophe",
            Section::FakeDrop => "Fake-Drop",
            Section::Refrain => "Refrain",
            Section::Outro => "Outro",
        }
    }

    /// A short name for small buttons.
    pub fn short(self) -> &'static str {
        match self {
            Section::Ruhig => "Ruhig",
            Section::Breakdown => "Break",
            s => s.label(),
        }
    }

    pub fn explain(self) -> &'static str {
        match self {
            Section::Stille => "Keine Musik.",
            Section::Ruhig => "Ruhige Musik ohne treibenden Beat.",
            Section::Groove => "Durchlaufender Beat, mittlere Energie.",
            Section::Aufbau => "Spannungsaufbau vor dem Höhepunkt: Snare-Rolls, Riser, wird immer intensiver.",
            Section::Drop => "Höhepunkt mit massivem Bass und Beat zum Tanzen.",
            Section::Breakdown => "Beat raus nach dem Drop – Flächen, Melodie oder Gesang, zum Luftholen.",
            Section::Intro => "Simpler Beat oder Sample am Anfang, zum Reinmischen.",
            Section::Strophe => "Kurzer Teil, Thema wird angerissen, Stimmung locker aufgebaut.",
            Section::FakeDrop => "Kurze Pause oder Einwurf direkt nach dem Build-Up, bevor es richtig losgeht.",
            Section::Refrain => "Höhepunkt als lauter, simpler Mitsing-Refrain.",
            Section::Outro => "Auslaufender Beat am Ende, zum Rausmischen.",
        }
    }

    /// Which of the six basic kinds of light the director uses for this section.
    pub fn base(self) -> Section {
        match self {
            Section::Intro | Section::Strophe | Section::Outro => Section::Groove,
            Section::Refrain => Section::Drop,
            Section::FakeDrop => Section::Stille,
            s => s,
        }
    }
}

// ---------------------------------------------------------------------------
// Fixture types

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FixtureKind {
    MovingHead,
    Par,
    Strobe,
    Dimmer,
    Other,
}

impl FixtureKind {
    pub fn label(self) -> &'static str {
        match self {
            FixtureKind::MovingHead => "Moving Head",
            FixtureKind::Par => "Scheinwerfer / PAR",
            FixtureKind::Strobe => "Strobe",
            FixtureKind::Dimmer => "Dimmer",
            FixtureKind::Other => "Sonstiges",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct ChannelSet {
    pub name: String,
    pub from: f32,
    pub to: f32,
    pub slot: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct ChannelFunction {
    pub name: String,
    pub attribute: String,
    pub from: f32,
    pub to: f32,
    pub phys_from: f32,
    pub phys_to: f32,
    pub wheel: Option<String>,
    pub sets: Vec<ChannelSet>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DmxChannel {
    /// 1-based offsets inside the footprint: coarse first, then fine bytes.
    pub offsets: Vec<u16>,
    pub attribute: String,
    pub group: Group,
    /// Default value, 0..1
    pub default: f32,
    pub geometry: String,
    pub functions: Vec<ChannelFunction>,
}

impl DmxChannel {
    pub fn bytes(&self) -> usize {
        self.offsets.len().max(1)
    }
    pub fn max_raw(&self) -> u32 {
        (1u64 << (8 * self.bytes().min(3))) as u32 - 1
    }
    pub fn function_at(&self, v: f32) -> Option<&ChannelFunction> {
        self.functions.iter().rev().find(|f| v >= f.from - 1e-6).or(self.functions.first())
    }
    pub fn attr_is(&self, name: &str) -> bool {
        self.attribute.eq_ignore_ascii_case(name)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DmxMode {
    pub name: String,
    pub channels: Vec<DmxChannel>,
    pub footprint: u16,
}

impl DmxMode {
    pub fn has_attr(&self, a: &str) -> bool {
        self.channels.iter().any(|c| c.attr_is(a))
    }
    pub fn is_moving(&self) -> bool {
        self.has_attr("Pan") && self.has_attr("Tilt")
    }
    pub fn groups(&self) -> Vec<Group> {
        let mut g: Vec<Group> = self.channels.iter().map(|c| c.group).collect();
        g.sort();
        g.dedup();
        g
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct WheelSlot {
    pub name: String,
    pub color: Option<[f32; 3]>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Wheel {
    pub name: String,
    pub slots: Vec<WheelSlot>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Physical {
    pub kind: FixtureKind,
    /// Body size in metres (width, height, depth).
    pub size: [f32; 3],
    pub beam_angle: f32,
    pub pan_range: f32,
    pub tilt_range: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FixtureType {
    pub id: String,
    pub name: String,
    pub manufacturer: String,
    pub short_name: String,
    pub builtin: bool,
    pub source_file: Option<String>,
    pub modes: Vec<DmxMode>,
    pub wheels: Vec<Wheel>,
    pub physical: Physical,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl FixtureType {
    pub fn wheel(&self, name: &str) -> Option<&Wheel> {
        self.wheels.iter().find(|w| w.name == name)
    }
    pub fn display(&self) -> String {
        if self.manufacturer.is_empty() {
            self.name.clone()
        } else {
            format!("{} {}", self.manufacturer, self.name)
        }
    }
}

// ---------------------------------------------------------------------------
// Patched fixtures

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Calib {
    pub point: u64,
    /// Normalised pan/tilt 0..1 as stored from the faders.
    pub pan: f32,
    pub tilt: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fixture {
    pub id: u64,
    pub name: String,
    pub type_id: String,
    pub mode: usize,
    pub universe: u32,
    pub address: u16,
    pub pos: [f32; 3],
    /// yaw, pitch, roll in degrees
    pub rot: [f32; 3],
    pub hanging: bool,
    #[serde(default)]
    pub calib: Vec<Calib>,
}

impl Fixture {
    pub fn rotation(&self) -> M3 {
        let d = std::f32::consts::PI / 180.0;
        let base = M3::rot_y(self.rot[0] * d)
            .mul(&M3::rot_x(self.rot[1] * d))
            .mul(&M3::rot_z(self.rot[2] * d));
        if self.hanging {
            base.mul(&M3::rot_z(std::f32::consts::PI))
        } else {
            base
        }
    }

    /// Position of the light output (head).
    pub fn head_pos(&self, ty: Option<&FixtureType>) -> V3 {
        let h = ty.map(|t| t.physical.size[1]).unwrap_or(0.3);
        let up = self.rotation().apply(V3::new(0.0, 1.0, 0.0));
        V3::from_arr(self.pos) + up * (h * 0.6)
    }

    /// World-space beam direction for pan/tilt in degrees.
    pub fn beam_dir(&self, pan_deg: f32, tilt_deg: f32) -> V3 {
        let d = std::f32::consts::PI / 180.0;
        let (p, t) = (pan_deg * d, tilt_deg * d);
        let local = V3::new(t.sin() * p.sin(), t.cos(), t.sin() * p.cos());
        self.rotation().apply(local).norm()
    }

    /// Pan/tilt in degrees (centre = 0) that aims the beam at `target`.
    pub fn aim_at(&self, ty: Option<&FixtureType>, target: V3) -> (f32, f32) {
        let from = self.head_pos(ty);
        let dir = (target - from).norm();
        let local = self.rotation().transpose().apply(dir);
        let r = 180.0 / std::f32::consts::PI;
        let t = local.y.clamp(-1.0, 1.0).acos() * r;
        let p = local.x.atan2(local.z) * r;
        if p.abs() > 90.0 {
            let p2 = if p > 0.0 { p - 180.0 } else { p + 180.0 };
            (p2, -t)
        } else {
            (p, t)
        }
    }

    pub fn calib_for(&self, point: u64) -> Option<&Calib> {
        self.calib.iter().find(|c| c.point == point)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefPoint {
    pub id: u64,
    pub name: String,
    pub pos: [f32; 3],
}

/// Which sides of the room stop the beams in the stage view (the floor always does).
/// Side walls are at ±width/2, back = stage side (−z), front = audience side (+z).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Walls {
    pub sides: bool,
    pub back: bool,
    pub front: bool,
    pub ceiling: bool,
}

impl Default for Walls {
    fn default() -> Self {
        Walls { sides: false, back: false, front: false, ceiling: false }
    }
}

// ---------------------------------------------------------------------------
// Scenes

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pattern {
    DimStatic,
    DimPulse,
    DimChase,
    DimPingPong,
    DimAlternate,
    DimSparkle,
    DimCenterOut,
    DimRandom,
    ColStatic,
    ColChase,
    ColFade,
    ColAlternate,
    ColRandom,
    PosAim,
    PosCircle,
    PosFigure8,
    PosSweep,
    PosFan,
    PosBallyhoo,
    PosCross,
    BeamZoom,
    BeamZoomPulse,
    BeamIrisPulse,
    BeamFrost,
    GoboOpen,
    GoboStatic,
    GoboRotate,
    GoboShake,
    GoboCycle,
    FocusStatic,
    FocusBreathe,
    FxStrobe,
    FxPrism,
    FxPrismRotate,
    FxStrobeRandom,
}

impl Pattern {
    pub const ALL: [Pattern; 35] = [
        Pattern::DimStatic,
        Pattern::DimPulse,
        Pattern::DimChase,
        Pattern::DimPingPong,
        Pattern::DimAlternate,
        Pattern::DimSparkle,
        Pattern::DimCenterOut,
        Pattern::DimRandom,
        Pattern::ColStatic,
        Pattern::ColChase,
        Pattern::ColFade,
        Pattern::ColAlternate,
        Pattern::ColRandom,
        Pattern::PosAim,
        Pattern::PosCircle,
        Pattern::PosFigure8,
        Pattern::PosSweep,
        Pattern::PosFan,
        Pattern::PosBallyhoo,
        Pattern::PosCross,
        Pattern::BeamZoom,
        Pattern::BeamZoomPulse,
        Pattern::BeamIrisPulse,
        Pattern::BeamFrost,
        Pattern::GoboOpen,
        Pattern::GoboStatic,
        Pattern::GoboRotate,
        Pattern::GoboShake,
        Pattern::GoboCycle,
        Pattern::FocusStatic,
        Pattern::FocusBreathe,
        Pattern::FxStrobe,
        Pattern::FxPrism,
        Pattern::FxPrismRotate,
        Pattern::FxStrobeRandom,
    ];

    pub fn group(self) -> Group {
        use Pattern::*;
        match self {
            DimStatic | DimPulse | DimChase | DimPingPong | DimAlternate | DimSparkle | DimCenterOut | DimRandom => Group::Dimmer,
            ColStatic | ColChase | ColFade | ColAlternate | ColRandom => Group::Color,
            PosAim | PosCircle | PosFigure8 | PosSweep | PosFan | PosBallyhoo | PosCross => Group::Position,
            BeamZoom | BeamZoomPulse | BeamIrisPulse | BeamFrost => Group::Beam,
            GoboOpen | GoboStatic | GoboRotate | GoboShake | GoboCycle => Group::Gobo,
            FocusStatic | FocusBreathe => Group::Focus,
            FxStrobe | FxPrism | FxPrismRotate | FxStrobeRandom => Group::Effect,
        }
    }

    pub fn for_group(g: Group) -> Vec<Pattern> {
        Pattern::ALL.into_iter().filter(|p| p.group() == g).collect()
    }

    pub fn key(self) -> String {
        serde_json::to_value(self).ok().and_then(|v| v.as_str().map(|s| s.to_string())).unwrap_or_default()
    }

    pub fn label(self) -> &'static str {
        use Pattern::*;
        match self {
            DimStatic => "Statisch",
            DimPulse => "Puls (alle gleich)",
            DimChase => "Lauflicht",
            DimPingPong => "Ping-Pong",
            DimAlternate => "Gerade / Ungerade",
            DimSparkle => "Funkeln (zufällig)",
            DimCenterOut => "Von der Mitte nach außen",
            DimRandom => "Zufällige Helligkeit",
            ColStatic => "Palette verteilt",
            ColChase => "Farb-Lauflicht",
            ColFade => "Farbverlauf",
            ColAlternate => "Wechsel zwei Farben",
            ColRandom => "Zufallsfarben",
            PosAim => "Auf Punkte richten",
            PosCircle => "Kreis",
            PosFigure8 => "Acht",
            PosSweep => "Schwenk A ↔ B",
            PosFan => "Fächer",
            PosBallyhoo => "Ballyhoo",
            PosCross => "Kreuzen",
            BeamZoom => "Zoom fest",
            BeamZoomPulse => "Zoom-Puls",
            BeamIrisPulse => "Iris-Puls",
            BeamFrost => "Frost",
            GoboOpen => "Offen (kein Gobo)",
            GoboStatic => "Gobo fest",
            GoboRotate => "Gobo rotierend",
            GoboShake => "Gobo-Shake",
            GoboCycle => "Gobo-Wechsel",
            FocusStatic => "Fokus fest",
            FocusBreathe => "Fokus atmen",
            FxStrobe => "Strobe",
            FxPrism => "Prisma",
            FxPrismRotate => "Prisma rotierend",
            FxStrobeRandom => "Zufalls-Strobe",
        }
    }

    pub fn help(self) -> &'static str {
        use Pattern::*;
        match self {
            DimStatic => "level = Helligkeit",
            DimPulse => "Alle pulsieren gemeinsam; size = Tiefe",
            DimChase => "Lauflicht von links nach rechts; spread = Versatz",
            DimPingPong => "Licht läuft hin und her",
            DimAlternate => "Gerade und ungerade Lampen im Wechsel",
            DimSparkle => "Zufällige Lampen blitzen; size = Anteil",
            DimCenterOut => "Welle von der Mitte nach außen",
            DimRandom => "Jede Lampe bekommt pro Durchlauf eine zufällige Helligkeit, mit der Wellenform überblendet; size = Tiefe",
            ColStatic => "Farben der Palette werden auf die Lampen verteilt",
            ColChase => "Farben wandern im Takt über die Lampen",
            ColFade => "Weicher Farbverlauf durch die Palette",
            ColAlternate => "Zwei Farben wechseln sich ab",
            ColRandom => "Pro Durchlauf eine zufällige Farbe aus der Palette; Versatz 0 = alle dieselbe Farbe, sonst jede Lampe ihre eigene",
            PosAim => "Lampen zeigen auf die gewählten Punkte",
            PosCircle => "Kreis um den ersten Punkt; size = Größe",
            PosFigure8 => "Acht um den ersten Punkt",
            PosSweep => "Schwenk zwischen den ersten zwei Punkten",
            PosFan => "Fächer zwischen zwei Punkten öffnet und schließt",
            PosBallyhoo => "Zufällige, weiche Bewegungen zwischen den Punkten",
            PosCross => "Lampen kreuzen sich zwischen zwei Punkten",
            BeamZoom => "level = Zoom (0 eng, 1 weit)",
            BeamZoomPulse => "Zoom pulsiert im Takt",
            BeamIrisPulse => "Iris pulsiert im Takt",
            BeamFrost => "level = Frost",
            GoboOpen => "Kein Gobo",
            GoboStatic => "level = Gobo-Nummer (1, 2, ...)",
            GoboRotate => "level = Gobo-Nummer, size = Drehgeschwindigkeit",
            GoboShake => "Gobo wackelt im Takt",
            GoboCycle => "Gobo wechselt alle rate Beats",
            FocusStatic => "level = Fokus",
            FocusBreathe => "Fokus fährt weich hin und her",
            FxStrobe => "level = Strobe-Geschwindigkeit",
            FxPrism => "Prisma an",
            FxPrismRotate => "Prisma an und rotierend; size = Geschwindigkeit",
            FxStrobeRandom => "Zufällige Lampen blitzen kurz auf; Tempo = Beats pro Blitz-Schritt (0,25 = Sechzehntel), size = Anteil der Lampen pro Schritt, level = Helligkeit",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    All,
    Even,
    Odd,
}

impl Target {
    pub fn label(self) -> &'static str {
        match self {
            Target::All => "Alle",
            Target::Even => "Gerade",
            Target::Odd => "Ungerade",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fits {
    Any,
    Moving,
    Static,
}

impl Fits {
    pub fn label(self) -> &'static str {
        match self {
            Fits::Any => "Alle Lampen",
            Fits::Moving => "Nur Moving Heads",
            Fits::Static => "Nur feste Lampen",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Scene {
    pub id: u64,
    pub name: String,
    pub group: Group,
    pub pattern: Pattern,
    pub wave: Wave,
    /// Beats per cycle.
    pub rate: f32,
    /// 0..1 phase spread across fixtures.
    pub spread: f32,
    /// Energy range 0..1 where this scene fits.
    pub energy: [f32; 2],
    pub moods: Vec<Mood>,
    pub colors: Vec<[u8; 3]>,
    pub points: Vec<u64>,
    pub size: f32,
    pub level: f32,
    /// 0..1: mixes the order and timing of the fixtures (new each time the scene starts).
    pub random: f32,
    pub target: Target,
    pub fits: Fits,
    pub builtin: bool,
    /// Used by the automatic director.
    pub auto: bool,
    pub note: String,
}

impl Default for Scene {
    fn default() -> Self {
        Scene {
            id: 0,
            name: "Neue Szene".into(),
            group: Group::Dimmer,
            pattern: Pattern::DimStatic,
            wave: Wave::Auto,
            rate: 4.0,
            spread: 0.5,
            energy: [0.0, 1.0],
            moods: vec![],
            colors: vec![],
            points: vec![],
            size: 0.5,
            level: 1.0,
            random: 0.0,
            target: Target::All,
            fits: Fits::Any,
            builtin: false,
            auto: true,
            note: String::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Network & audio configuration

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Proto {
    ArtNet,
    Sacn,
}

impl Proto {
    pub fn label(self) -> &'static str {
        match self {
            Proto::ArtNet => "Art-Net",
            Proto::Sacn => "sACN",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManualNode {
    pub name: String,
    pub ip: String,
    pub proto: Proto,
    /// e.g. "1-4, 7"
    pub universes: String,
    pub enabled: bool,
}

pub fn parse_universe_list(s: &str) -> Vec<u32> {
    let mut out = vec![];
    for part in s.split([',', ';', ' ']) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                for u in a.min(b)..=a.max(b).min(a.min(b) + 4096) {
                    out.push(u);
                }
            }
        } else if let Ok(u) = part.parse::<u32>() {
            out.push(u);
        }
    }
    out.sort();
    out.dedup();
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NetConfig {
    /// IPv4 of the interface to use; empty = all interfaces.
    pub iface_ip: String,
    pub artnet: bool,
    pub artnet_broadcast: bool,
    /// Universe 1 in the app = Art-Net 0:0:0
    pub artnet_zero_based: bool,
    pub sacn: bool,
    pub sacn_multicast: bool,
    pub sacn_priority: u8,
    pub fps: u32,
    pub auto_discovery: bool,
    pub manual_nodes: Vec<ManualNode>,
    /// DMX straight out of a USB interface (Eurolite USB-DMX512 PRO, Enttec DMX USB Pro)
    pub usb: UsbConfig,
    /// OSC messages to a console or other software (grandMA3 commands or generic values)
    pub osc: crate::osc::OscConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum UsbDriver {
    #[default]
    Aus,
    /// Eurolite USB-DMX512 PRO (cable / MK2): Enttec Pro protocol at 250 000 baud
    EurolitePro,
    /// Enttec DMX USB Pro: the same protocol at 57 600 baud
    EnttecPro,
    /// a plain FTDI USB-serial adapter with an RS-485 driver (Enttec Open DMX USB and its
    /// many clones): raw DMX, the computer makes the break itself
    OpenDmx,
}

impl UsbDriver {
    pub const ALL: [UsbDriver; 4] = [UsbDriver::Aus, UsbDriver::EurolitePro, UsbDriver::EnttecPro, UsbDriver::OpenDmx];
    pub fn label(self) -> &'static str {
        match self {
            UsbDriver::Aus => "Aus",
            UsbDriver::EurolitePro => "Eurolite USB-DMX512 PRO",
            UsbDriver::EnttecPro => "Enttec DMX USB Pro",
            UsbDriver::OpenDmx => "FTDI-Adapter (Open DMX, generisch)",
        }
    }
    pub fn baud(self) -> u32 {
        match self {
            UsbDriver::EnttecPro => 57_600,
            _ => 250_000,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct UsbConfig {
    pub driver: UsbDriver,
    /// serial port, e.g. "/dev/cu.usbserial-XXXXXXXX"; empty = find it
    pub port: String,
    /// which universe of the show goes out of the cable
    pub universe: u32,
}

impl Default for UsbConfig {
    fn default() -> Self {
        UsbConfig { driver: UsbDriver::Aus, port: String::new(), universe: 1 }
    }
}


impl Default for NetConfig {
    fn default() -> Self {
        NetConfig {
            iface_ip: String::new(),
            artnet: true,
            artnet_broadcast: true,
            artnet_zero_based: true,
            sacn: false,
            sacn_multicast: true,
            sacn_priority: 100,
            fps: 40,
            auto_discovery: true,
            manual_nodes: vec![],
            usb: UsbConfig::default(),
            osc: Default::default(),
        }
    }
}

/// A saved camera position of the Live view (switched with buttons, keys 1-9 or MIDI).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CameraView {
    pub id: u64,
    pub name: String,
    /// "3d", "top" or "front"
    pub mode: String,
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub target: [f32; 3],
}

impl Default for CameraView {
    fn default() -> Self {
        CameraView { id: 0, name: "Ansicht".into(), mode: "3d".into(), yaw: 0.55, pitch: 0.42, dist: 17.0, target: [0.0, 1.6, 1.0] }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    /// "" = demo signal, otherwise input device name.
    pub device: String,
    pub gain: f32,
    /// A detected (or tapped) tempo below this is doubled: in EDM and other fast music such a
    /// tempo means only every second beat was heard. 0 = off (the default).
    pub min_bpm: f32,
}

/// Limit used when the doubling is switched on in the Audio tab.
pub const DEFAULT_MIN_BPM: f32 = 100.0;

impl Default for AudioConfig {
    fn default() -> Self {
        AudioConfig { device: String::new(), gain: 1.0, min_bpm: 0.0 }
    }
}

// ---------------------------------------------------------------------------
// Show

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Show {
    pub name: String,
    pub types: Vec<FixtureType>,
    pub fixtures: Vec<Fixture>,
    pub points: Vec<RefPoint>,
    pub scenes: Vec<Scene>,
    pub net: NetConfig,
    pub audio: AudioConfig,
    pub stage: [f32; 3],
    pub walls: Walls,
    pub next_id: u64,
    pub mcp_enabled: bool,
    pub mcp_port: u16,
    /// which set of built-in scenes this show has seen (newer sets are added once on load)
    pub preset_version: u32,
    /// MIDI controller and what its keys and faders do
    pub midi: crate::midi::MidiConfig,
    /// show the buttons and help for teaching the AI model (can be hidden once it is trained)
    pub ai_training_ui: bool,
    /// saved camera positions of the Live view
    pub camera_views: Vec<CameraView>,
}

impl Default for Show {
    fn default() -> Self {
        Show {
            name: "Neue Show".into(),
            types: vec![],
            fixtures: vec![],
            points: vec![],
            scenes: vec![],
            net: NetConfig::default(),
            audio: AudioConfig::default(),
            stage: [10.0, 5.0, 8.0],
            walls: Walls::default(),
            next_id: 1,
            mcp_enabled: true,
            mcp_port: 3917,
            preset_version: 0,
            midi: crate::midi::MidiConfig::default(),
            ai_training_ui: true,
            camera_views: vec![],
        }
    }
}

impl Show {
    pub fn new_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn ty(&self, id: &str) -> Option<&FixtureType> {
        self.types.iter().find(|t| t.id == id)
    }

    pub fn mode_of(&self, f: &Fixture) -> Option<&DmxMode> {
        self.ty(&f.type_id).and_then(|t| t.modes.get(f.mode))
    }

    pub fn footprint(&self, f: &Fixture) -> u16 {
        self.mode_of(f).map(|m| m.footprint).unwrap_or(1).max(1)
    }

    pub fn is_moving(&self, f: &Fixture) -> bool {
        self.mode_of(f).map(|m| m.is_moving()).unwrap_or(false)
    }

    pub fn point(&self, id: u64) -> Option<&RefPoint> {
        self.points.iter().find(|p| p.id == id)
    }

    pub fn scene(&self, id: u64) -> Option<&Scene> {
        self.scenes.iter().find(|s| s.id == id)
    }

    /// Next free address after all patched fixtures, starting at universe `u`.
    pub fn next_free(&self, u: u32, footprint: u16) -> (u32, u16) {
        let mut uni = u.max(1);
        let mut addr: u16 = 1;
        loop {
            let end = addr as u32 + footprint as u32 - 1;
            if end > 512 {
                uni += 1;
                addr = 1;
                continue;
            }
            let clash = self.fixtures.iter().find(|f| {
                f.universe == uni && {
                    let fe = f.address as u32 + self.footprint(f) as u32 - 1;
                    (f.address as u32) <= end && fe >= addr as u32
                }
            });
            match clash {
                Some(f) => {
                    let fe = f.address as u32 + self.footprint(f) as u32;
                    if fe > 512 {
                        uni += 1;
                        addr = 1;
                    } else {
                        addr = fe as u16;
                    }
                }
                None => return (uni, addr),
            }
        }
    }

    /// Fixtures whose addresses overlap another fixture or run past 512.
    pub fn conflicts(&self) -> Vec<u64> {
        let mut out = vec![];
        for (i, a) in self.fixtures.iter().enumerate() {
            let ae = a.address as u32 + self.footprint(a) as u32 - 1;
            if ae > 512 || a.address == 0 {
                out.push(a.id);
                continue;
            }
            for (j, b) in self.fixtures.iter().enumerate() {
                if i == j || a.universe != b.universe {
                    continue;
                }
                let be = b.address as u32 + self.footprint(b) as u32 - 1;
                if (a.address as u32) <= be && ae >= b.address as u32 {
                    out.push(a.id);
                    break;
                }
            }
        }
        out
    }

    pub fn universes(&self) -> Vec<u32> {
        let mut u: Vec<u32> = self.fixtures.iter().map(|f| f.universe).collect();
        u.sort();
        u.dedup();
        u
    }
}
