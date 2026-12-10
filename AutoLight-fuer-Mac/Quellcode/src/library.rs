//! Built-in generic fixture types, the default scene set and the demo show.

use crate::model::*;

fn cf(name: &str, attr: &str, from: u8, pf: f32, pt: f32) -> ChannelFunction {
    ChannelFunction {
        name: name.into(),
        attribute: attr.into(),
        from: from as f32 / 256.0,
        to: 1.0,
        phys_from: pf,
        phys_to: pt,
        wheel: None,
        sets: vec![],
    }
}

fn ch(offs: &[u16], attr: &str, default: f32, mut funcs: Vec<ChannelFunction>) -> DmxChannel {
    if funcs.is_empty() {
        funcs.push(cf(attr, attr, 0, 0.0, 1.0));
    }
    let n = funcs.len();
    let step = 1.0 / 256f32.powi(offs.len() as i32);
    for i in 0..n {
        funcs[i].to = if i + 1 < n { funcs[i + 1].from - step } else { 1.0 };
        let k = funcs[i].sets.len();
        let fto = funcs[i].to;
        for j in 0..k {
            funcs[i].sets[j].to = if j + 1 < k { funcs[i].sets[j + 1].from - step } else { fto };
        }
    }
    DmxChannel {
        offsets: offs.to_vec(),
        attribute: attr.into(),
        group: Group::classify(attr, ""),
        default,
        geometry: "Head".into(),
        functions: funcs,
    }
}

fn shutter(off: u16) -> DmxChannel {
    ch(
        &[off],
        "Shutter1",
        12.0 / 256.0,
        vec![
            cf("Geschlossen", "Shutter1", 0, 0.0, 0.0),
            cf("Offen", "Shutter1", 8, 1.0, 1.0),
            cf("Strobe", "Shutter1Strobe", 16, 1.0, 20.0),
        ],
    )
}

fn wheel_channel(off: u16, attr: &str, wheel: &str, count: usize, step: u8, extra: Option<(&str, &str, u8)>) -> DmxChannel {
    let mut f = cf(wheel, attr, 0, 0.0, 1.0);
    f.wheel = Some(wheel.into());
    for i in 0..count {
        f.sets.push(ChannelSet { name: format!("Slot {}", i + 1), from: (i as u8 * step) as f32 / 256.0, to: 1.0, slot: Some(i + 1) });
    }
    let mut funcs = vec![f];
    if let Some((n, a, from)) = extra {
        funcs.push(cf(n, a, from, 0.0, 1.0));
    }
    ch(&[off], attr, 0.0, funcs)
}

fn rotate(off: u16, attr: &str) -> DmxChannel {
    ch(&[off], attr, 0.5, vec![cf("Rotation (Mitte = Stopp)", attr, 0, -100.0, 100.0)])
}

pub fn builtin_types() -> Vec<FixtureType> {
    let par = FixtureType {
        id: "builtin:led-par-rgbw".into(),
        name: "LED PAR RGBW".into(),
        manufacturer: "Generisch".into(),
        short_name: "PAR".into(),
        builtin: true,
        source_file: None,
        modes: vec![
            DmxMode {
                name: "8 Kanal".into(),
                footprint: 8,
                channels: vec![
                    ch(&[1], "Dimmer", 0.0, vec![]),
                    ch(&[2], "ColorAdd_R", 0.0, vec![]),
                    ch(&[3], "ColorAdd_G", 0.0, vec![]),
                    ch(&[4], "ColorAdd_B", 0.0, vec![]),
                    ch(&[5], "ColorAdd_W", 0.0, vec![]),
                    shutter(6),
                    ch(&[7], "ColorMacro1", 0.0, vec![]),
                    ch(&[8], "ColorMixMode", 0.0, vec![]),
                ],
            },
            DmxMode {
                name: "4 Kanal (RGBW)".into(),
                footprint: 4,
                channels: vec![
                    ch(&[1], "ColorAdd_R", 0.0, vec![]),
                    ch(&[2], "ColorAdd_G", 0.0, vec![]),
                    ch(&[3], "ColorAdd_B", 0.0, vec![]),
                    ch(&[4], "ColorAdd_W", 0.0, vec![]),
                ],
            },
        ],
        wheels: vec![],
        physical: Physical { kind: FixtureKind::Par, size: [0.22, 0.25, 0.22], beam_angle: 25.0, pan_range: 0.0, tilt_range: 0.0 },
        notes: vec![],
    };

    let spot_colors: [(&str, [f32; 3]); 8] = [
        ("Weiß", [1.0, 1.0, 1.0]),
        ("Rot", [1.0, 0.0, 0.0]),
        ("Orange", [1.0, 0.45, 0.0]),
        ("Gelb", [1.0, 0.9, 0.0]),
        ("Grün", [0.0, 1.0, 0.1]),
        ("Cyan", [0.0, 0.9, 1.0]),
        ("Blau", [0.0, 0.15, 1.0]),
        ("Magenta", [1.0, 0.0, 0.8]),
    ];
    let spot = FixtureType {
        id: "builtin:moving-spot".into(),
        name: "Moving Head Spot".into(),
        manufacturer: "Generisch".into(),
        short_name: "Spot".into(),
        builtin: true,
        source_file: None,
        modes: vec![DmxMode {
            name: "16 Kanal".into(),
            footprint: 16,
            channels: vec![
                ch(&[1, 2], "Pan", 0.5, vec![cf("Pan", "Pan", 0, -270.0, 270.0)]),
                ch(&[3, 4], "Tilt", 0.5, vec![cf("Tilt", "Tilt", 0, -135.0, 135.0)]),
                ch(&[5], "PanTiltSpeed", 0.0, vec![]),
                ch(&[6], "Dimmer", 0.0, vec![]),
                shutter(7),
                wheel_channel(8, "Color1", "Farbrad", 8, 16, Some(("Regenbogen", "Color1WheelSpin", 128))),
                wheel_channel(9, "Gobo1", "Goborad", 8, 12, Some(("Gobo-Shake", "Gobo1SelectShake", 128))),
                rotate(10, "Gobo1PosRotate"),
                ch(&[11], "Prism1", 0.0, vec![cf("Aus", "Prism1", 0, 0.0, 0.0), cf("3-fach Prisma", "Prism1", 128, 1.0, 1.0)]),
                rotate(12, "Prism1PosRotate"),
                ch(&[13], "Focus1", 0.5, vec![]),
                ch(&[14], "Zoom", 0.5, vec![cf("Zoom", "Zoom", 0, 10.0, 35.0)]),
                ch(&[15], "Iris", 0.0, vec![]),
                ch(&[16], "Control1", 0.0, vec![cf("Keine Funktion", "Control1", 0, 0.0, 0.0), cf("Reset", "Control1", 200, 0.0, 0.0)]),
            ],
        }],
        wheels: vec![
            Wheel {
                name: "Farbrad".into(),
                slots: spot_colors.iter().map(|(n, c)| WheelSlot { name: (*n).into(), color: Some(*c) }).collect(),
            },
            Wheel {
                name: "Goborad".into(),
                slots: (0..8)
                    .map(|i| WheelSlot { name: if i == 0 { "Offen".into() } else { format!("Gobo {i}") }, color: None })
                    .collect(),
            },
        ],
        physical: Physical { kind: FixtureKind::MovingHead, size: [0.3, 0.5, 0.25], beam_angle: 18.0, pan_range: 540.0, tilt_range: 270.0 },
        notes: vec![],
    };

    let wash = FixtureType {
        id: "builtin:moving-wash".into(),
        name: "Moving Head Wash RGBW".into(),
        manufacturer: "Generisch".into(),
        short_name: "Wash".into(),
        builtin: true,
        source_file: None,
        modes: vec![DmxMode {
            name: "13 Kanal".into(),
            footprint: 13,
            channels: vec![
                ch(&[1, 2], "Pan", 0.5, vec![cf("Pan", "Pan", 0, -270.0, 270.0)]),
                ch(&[3, 4], "Tilt", 0.5, vec![cf("Tilt", "Tilt", 0, -135.0, 135.0)]),
                ch(&[5], "PanTiltSpeed", 0.0, vec![]),
                ch(&[6], "Dimmer", 0.0, vec![]),
                shutter(7),
                ch(&[8], "ColorAdd_R", 0.0, vec![]),
                ch(&[9], "ColorAdd_G", 0.0, vec![]),
                ch(&[10], "ColorAdd_B", 0.0, vec![]),
                ch(&[11], "ColorAdd_W", 0.0, vec![]),
                ch(&[12], "Zoom", 0.5, vec![cf("Zoom", "Zoom", 0, 8.0, 45.0)]),
                ch(&[13], "Control1", 0.0, vec![cf("Keine Funktion", "Control1", 0, 0.0, 0.0), cf("Reset", "Control1", 200, 0.0, 0.0)]),
            ],
        }],
        wheels: vec![],
        physical: Physical { kind: FixtureKind::MovingHead, size: [0.32, 0.45, 0.3], beam_angle: 30.0, pan_range: 540.0, tilt_range: 270.0 },
        notes: vec![],
    };

    let strobe = FixtureType {
        id: "builtin:strobe".into(),
        name: "LED Strobe".into(),
        manufacturer: "Generisch".into(),
        short_name: "Strobe".into(),
        builtin: true,
        source_file: None,
        modes: vec![DmxMode {
            name: "2 Kanal".into(),
            footprint: 2,
            channels: vec![ch(&[1], "Dimmer", 0.0, vec![]), shutter(2)],
        }],
        wheels: vec![],
        physical: Physical { kind: FixtureKind::Strobe, size: [0.4, 0.2, 0.15], beam_angle: 90.0, pan_range: 0.0, tilt_range: 0.0 },
        notes: vec![],
    };

    let dimmer = FixtureType {
        id: "builtin:dimmer".into(),
        name: "Dimmer (1 Kanal)".into(),
        manufacturer: "Generisch".into(),
        short_name: "Dim".into(),
        builtin: true,
        source_file: None,
        modes: vec![DmxMode { name: "1 Kanal".into(), footprint: 1, channels: vec![ch(&[1], "Dimmer", 0.0, vec![])] }],
        wheels: vec![],
        physical: Physical { kind: FixtureKind::Dimmer, size: [0.25, 0.3, 0.25], beam_angle: 35.0, pan_range: 0.0, tilt_range: 0.0 },
        notes: vec![],
    };

    let rgb = FixtureType {
        id: "builtin:led-par-rgb".into(),
        name: "LED PAR RGB (3 Kanal)".into(),
        manufacturer: "Generisch".into(),
        short_name: "RGB".into(),
        builtin: true,
        source_file: None,
        modes: vec![DmxMode {
            name: "3 Kanal".into(),
            footprint: 3,
            channels: vec![
                ch(&[1], "ColorAdd_R", 0.0, vec![]),
                ch(&[2], "ColorAdd_G", 0.0, vec![]),
                ch(&[3], "ColorAdd_B", 0.0, vec![]),
            ],
        }],
        wheels: vec![],
        physical: Physical { kind: FixtureKind::Par, size: [0.2, 0.22, 0.2], beam_angle: 30.0, pan_range: 0.0, tilt_range: 0.0 },
        notes: vec![],
    };

    vec![spot, wash, par, rgb, strobe, dimmer]
}

// ---------------------------------------------------------------------------
// Default scenes

struct S {
    name: &'static str,
    pattern: Pattern,
    wave: Wave,
    rate: f32,
    spread: f32,
    energy: [f32; 2],
    moods: &'static [Mood],
    colors: &'static [[u8; 3]],
    size: f32,
    level: f32,
    fits: Fits,
    target: Target,
    random: f32,
}

const fn s(name: &'static str, pattern: Pattern, wave: Wave, rate: f32, energy: [f32; 2], moods: &'static [Mood]) -> S {
    S { name, pattern, wave, rate, spread: 0.5, energy, moods, colors: &[], size: 0.5, level: 1.0, fits: Fits::Any, target: Target::All, random: 0.0 }
}

impl S {
    const fn spread(mut self, v: f32) -> S {
        self.spread = v;
        self
    }
    const fn size(mut self, v: f32) -> S {
        self.size = v;
        self
    }
    const fn level(mut self, v: f32) -> S {
        self.level = v;
        self
    }
    const fn colors(mut self, c: &'static [[u8; 3]]) -> S {
        self.colors = c;
        self
    }
    const fn fits(mut self, f: Fits) -> S {
        self.fits = f;
        self
    }
    const fn target(mut self, t: Target) -> S {
        self.target = t;
        self
    }
    const fn random(mut self, v: f32) -> S {
        self.random = v;
        self
    }
}

pub const PAL_OCEAN: &[[u8; 3]] = &[[0, 70, 255], [0, 190, 255], [0, 255, 190]];
pub const PAL_WARM: &[[u8; 3]] = &[[255, 140, 20], [255, 200, 120], [255, 90, 0]];
pub const PAL_SUNSET: &[[u8; 3]] = &[[255, 40, 0], [255, 0, 100], [255, 120, 0], [170, 0, 255]];
pub const PAL_NEON: &[[u8; 3]] = &[[255, 0, 200], [0, 255, 255], [140, 0, 255]];
pub const PAL_FIRE: &[[u8; 3]] = &[[255, 0, 0], [255, 60, 0], [255, 150, 0]];
pub const PAL_FOREST: &[[u8; 3]] = &[[0, 255, 60], [0, 255, 170], [120, 255, 0]];
pub const PAL_ICE: &[[u8; 3]] = &[[255, 255, 255], [140, 200, 255], [0, 120, 255]];
pub const PAL_EUPHORIA: &[[u8; 3]] = &[[255, 0, 150], [255, 200, 0], [0, 200, 255]];
pub const PAL_RAINBOW: &[[u8; 3]] = &[[255, 0, 0], [255, 140, 0], [255, 255, 0], [0, 255, 0], [0, 255, 255], [0, 0, 255], [255, 0, 255]];
pub const PAL_DARK: &[[u8; 3]] = &[[255, 0, 0], [70, 0, 200], [0, 0, 140]];
pub const PAL_PURPLE: &[[u8; 3]] = &[[120, 0, 255], [200, 0, 255], [60, 0, 200]];
pub const PAL_WHITE: &[[u8; 3]] = &[[255, 255, 255]];
pub const PAL_PINK: &[[u8; 3]] = &[[255, 60, 160], [255, 140, 200], [200, 0, 120]];
pub const PAL_CYAN_MAGENTA: &[[u8; 3]] = &[[0, 255, 255], [255, 0, 255]];
pub const PAL_GOLD: &[[u8; 3]] = &[[255, 170, 0], [255, 210, 60], [200, 120, 0]];
pub const PAL_TOXIC: &[[u8; 3]] = &[[120, 255, 0], [255, 255, 0], [0, 255, 80]];
pub const PAL_ROYAL: &[[u8; 3]] = &[[0, 40, 255], [255, 180, 0]];
pub const PAL_CANDY: &[[u8; 3]] = &[[255, 80, 180], [120, 220, 255], [255, 240, 120], [180, 120, 255]];
pub const PAL_RED_WHITE: &[[u8; 3]] = &[[255, 0, 0], [255, 255, 255]];
pub const PAL_BLUE_WHITE: &[[u8; 3]] = &[[0, 60, 255], [255, 255, 255]];
pub const PAL_UV: &[[u8; 3]] = &[[90, 0, 255], [140, 0, 255]];
pub const PAL_SPRING: &[[u8; 3]] = &[[160, 255, 0], [255, 230, 0], [0, 255, 200], [255, 120, 180]];
pub const PAL_LAVA: &[[u8; 3]] = &[[255, 0, 0], [255, 80, 0], [140, 0, 40]];
pub const PAL_AURORA: &[[u8; 3]] = &[[0, 255, 140], [0, 160, 255], [160, 0, 255]];
pub const PAL_CLUB: &[[u8; 3]] = &[[255, 0, 60], [0, 60, 255], [255, 0, 255]];
pub const PAL_BLUE: &[[u8; 3]] = &[[0, 30, 255]];
pub const PAL_RED: &[[u8; 3]] = &[[255, 0, 0]];
pub const PAL_WARM_WHITE: &[[u8; 3]] = &[[255, 200, 140]];

/// The newest set of built-in scenes (shows saved with an older set get the new ones once).
pub const PRESET_VERSION: u32 = 3;

pub fn default_scenes(show: &mut Show) {
    let mut list = presets_v1();
    list.extend(presets_v2());
    list.extend(presets_v3());
    push_scenes(show, list);
    show.preset_version = PRESET_VERSION;
}

/// A show saved before the newest presets: add the new ones (once, so scenes the person
/// deletes later stay deleted). Returns how many were added.
pub fn add_new_presets(show: &mut Show) -> usize {
    if show.preset_version >= PRESET_VERSION {
        return 0;
    }
    let before = show.scenes.len();
    if show.scenes.is_empty() {
        default_scenes(show);
    } else {
        // only the sets this show has not seen yet
        let mut sets = vec![];
        if show.preset_version < 2 {
            sets.extend(presets_v2());
        }
        if show.preset_version < 3 {
            sets.extend(presets_v3());
        }
        let new: Vec<(Group, S)> = sets.into_iter().filter(|(_, s)| !show.scenes.iter().any(|x| x.name == s.name)).collect();
        push_scenes(show, new);
    }
    show.preset_version = PRESET_VERSION;
    show.scenes.len() - before
}

/// The second, larger set of built-in scenes.
fn presets_v2() -> Vec<(Group, S)> {
    use Mood::*;
    use Pattern::*;
    use Wave::*;
    vec![
        // Dimmer
        (Group::Dimmer, s("Kerzenflackern", DimSparkle, Sine, 2.0, [0.0, 0.35], &[Ruhig, Warm]).size(0.25).level(0.6)),
        (Group::Dimmer, s("Sternenhimmel", DimSparkle, Sine, 4.0, [0.0, 0.4], &[Ruhig, Duester]).size(0.2).level(0.7)),
        (Group::Dimmer, s("Gedimmt warm", DimStatic, Auto, 4.0, [0.0, 0.25], &[Warm, Ruhig]).level(0.45)),
        (Group::Dimmer, s("Sanftes Lauflicht", DimChase, Sine, 16.0, [0.0, 0.4], &[Ruhig, Warm]).spread(1.0).size(0.5)),
        (Group::Dimmer, s("Gerade Lampen atmen", DimPulse, Sine, 8.0, [0.1, 0.5], &[Ruhig, Warm]).size(0.6).target(Target::Even)),
        (Group::Dimmer, s("Halbtakt-Puls", DimPulse, Auto, 2.0, [0.3, 0.65], &[Groovy, Warm]).size(0.5)),
        (Group::Dimmer, s("Gerade / Ungerade langsam", DimAlternate, Sine, 8.0, [0.2, 0.6], &[Groovy, Warm]).size(0.8)),
        (Group::Dimmer, s("Ungerade Lampen Puls", DimPulse, Auto, 1.0, [0.4, 0.8], &[Groovy]).size(0.8).target(Target::Odd)),
        (Group::Dimmer, s("Moving Heads Lauflicht", DimChase, Auto, 2.0, [0.4, 0.85], &[Groovy, Euphorisch]).spread(1.0).size(1.0).fits(Fits::Moving)),
        (Group::Dimmer, s("Dunkle Welle", DimChase, Sine, 4.0, [0.3, 0.7], &[Duester]).spread(0.5).size(0.9)),
        (Group::Dimmer, s("Aufbau-Rampe", DimPulse, RampUp, 4.0, [0.45, 0.85], &[Energetisch, Euphorisch]).size(0.8)),
        (Group::Dimmer, s("Feste Lampen Flash", DimPulse, RampDown, 1.0, [0.65, 1.0], &[Energetisch, Euphorisch]).size(1.0).fits(Fits::Static)),
        (Group::Dimmer, s("Ping-Pong schnell", DimPingPong, RampDown, 1.0, [0.7, 1.0], &[Energetisch, Euphorisch]).size(1.0)),
        (Group::Dimmer, s("Welle nach außen schnell", DimCenterOut, RampDown, 1.0, [0.65, 1.0], &[Energetisch, Euphorisch]).spread(0.8).size(1.0)),
        (Group::Dimmer, s("Gerade / Ungerade Halbe", DimAlternate, Square, 1.0, [0.7, 1.0], &[Energetisch, Duester]).size(1.0)),
        (Group::Dimmer, s("Doppel-Puls", DimPulse, RampDown, 0.5, [0.75, 1.0], &[Energetisch]).size(0.9)),
        (Group::Dimmer, s("Hart an / aus", DimPulse, Square, 1.0, [0.75, 1.0], &[Duester, Energetisch]).size(1.0)),
        (Group::Dimmer, s("Funkelregen", DimSparkle, RampDown, 0.25, [0.8, 1.0], &[Euphorisch]).size(0.5)),
        (Group::Dimmer, s("Volle Helligkeit", DimStatic, Auto, 4.0, [0.8, 1.0], &[Euphorisch]).level(1.0)),
        // Colour
        (Group::Color, s("Polarlicht", ColFade, Sine, 32.0, [0.0, 0.5], &[Ruhig]).colors(PAL_AURORA).spread(0.5)),
        (Group::Color, s("Tiefblau", ColStatic, Auto, 8.0, [0.0, 0.45], &[Ruhig, Duester]).colors(PAL_BLUE)),
        (Group::Color, s("Warmweiß", ColStatic, Auto, 8.0, [0.0, 0.5], &[Warm]).colors(PAL_WARM_WHITE)),
        (Group::Color, s("Pink Dream", ColFade, Sine, 16.0, [0.0, 0.5], &[Ruhig, Euphorisch]).colors(PAL_PINK)),
        (Group::Color, s("Gold", ColStatic, Auto, 8.0, [0.0, 0.6], &[Warm, Euphorisch]).colors(PAL_GOLD).spread(1.0)),
        (Group::Color, s("UV-Lila", ColStatic, Auto, 8.0, [0.0, 0.6], &[Duester, Ruhig]).colors(PAL_UV).spread(1.0)),
        (Group::Color, s("Frühling", ColFade, Sine, 16.0, [0.1, 0.6], &[Groovy, Warm]).colors(PAL_SPRING)),
        (Group::Color, s("Ozean-Chase", ColChase, Sine, 8.0, [0.3, 0.7], &[Groovy, Ruhig]).colors(PAL_OCEAN).spread(0.3)),
        (Group::Color, s("Königsblau & Gold", ColAlternate, Sine, 8.0, [0.3, 0.8], &[Warm, Euphorisch]).colors(PAL_ROYAL)),
        (Group::Color, s("Bonbon", ColChase, Auto, 4.0, [0.4, 0.9], &[Groovy, Euphorisch]).colors(PAL_CANDY).spread(0.25)),
        (Group::Color, s("Club-Farben", ColChase, Auto, 4.0, [0.45, 0.95], &[Groovy, Energetisch]).colors(PAL_CLUB).spread(0.34)),
        (Group::Color, s("Lava", ColFade, Sine, 8.0, [0.3, 0.9], &[Duester, Energetisch]).colors(PAL_LAVA)),
        (Group::Color, s("Cyan / Magenta", ColAlternate, Square, 2.0, [0.5, 1.0], &[Energetisch, Euphorisch]).colors(PAL_CYAN_MAGENTA)),
        (Group::Color, s("Blau / Weiß", ColAlternate, Square, 2.0, [0.55, 1.0], &[Euphorisch, Energetisch]).colors(PAL_BLUE_WHITE)),
        (Group::Color, s("Rot pur", ColStatic, Auto, 4.0, [0.5, 1.0], &[Duester, Energetisch]).colors(PAL_RED)),
        (Group::Color, s("Toxisch", ColChase, Auto, 2.0, [0.6, 1.0], &[Duester, Energetisch]).colors(PAL_TOXIC).spread(0.3)),
        (Group::Color, s("Sonnenuntergang schnell", ColChase, Auto, 2.0, [0.55, 1.0], &[Euphorisch, Warm]).colors(PAL_SUNSET).spread(0.25)),
        (Group::Color, s("Rot / Weiß", ColAlternate, Square, 1.0, [0.75, 1.0], &[Energetisch]).colors(PAL_RED_WHITE)),
        (Group::Color, s("Eis-Blitz", ColAlternate, Square, 1.0, [0.8, 1.0], &[Euphorisch]).colors(PAL_ICE)),
        (Group::Color, s("Regenbogen schnell", ColChase, Auto, 1.0, [0.8, 1.0], &[Euphorisch]).colors(PAL_RAINBOW).spread(0.15)),
        // Position
        (Group::Position, s("Kleiner Kreis langsam", PosCircle, Sine, 32.0, [0.0, 0.35], &[Ruhig]).size(0.2).spread(0.25).fits(Fits::Moving)),
        (Group::Position, s("Acht langsam", PosFigure8, Sine, 16.0, [0.0, 0.5], &[Ruhig, Warm]).size(0.35).spread(0.25).fits(Fits::Moving)),
        (Group::Position, s("Fächer langsam", PosFan, Sine, 16.0, [0.1, 0.5], &[Ruhig, Warm]).size(0.6).fits(Fits::Moving)),
        (Group::Position, s("Ballyhoo langsam", PosBallyhoo, Sine, 16.0, [0.2, 0.6], &[Groovy, Duester]).fits(Fits::Moving)),
        (Group::Position, s("Kreuzen langsam", PosCross, Sine, 8.0, [0.2, 0.6], &[Groovy, Warm]).fits(Fits::Moving)),
        (Group::Position, s("Schwenk versetzt", PosSweep, Sine, 8.0, [0.3, 0.75], &[Groovy]).spread(1.0).fits(Fits::Moving)),
        (Group::Position, s("Großer Kreis", PosCircle, Auto, 8.0, [0.4, 0.85], &[Euphorisch, Groovy]).size(0.9).spread(0.5).fits(Fits::Moving)),
        (Group::Position, s("Kreis versetzt", PosCircle, Auto, 4.0, [0.55, 1.0], &[Energetisch]).size(0.6).spread(1.0).fits(Fits::Moving)),
        (Group::Position, s("Schwenk im Takt", PosSweep, Linear, 2.0, [0.6, 1.0], &[Energetisch, Euphorisch]).spread(0.5).fits(Fits::Moving)),
        (Group::Position, s("Acht schnell", PosFigure8, Auto, 4.0, [0.65, 1.0], &[Energetisch]).size(0.7).spread(0.5).fits(Fits::Moving)),
        (Group::Position, s("Fächer schnell", PosFan, Square, 2.0, [0.75, 1.0], &[Euphorisch, Energetisch]).size(1.0).fits(Fits::Moving)),
        // Beam
        (Group::Beam, s("Zoom mittel", BeamZoom, Auto, 4.0, [0.3, 0.7], &[Groovy]).level(0.5)),
        (Group::Beam, s("Frost halb", BeamFrost, Auto, 4.0, [0.2, 0.6], &[Warm]).level(0.4)),
        (Group::Beam, s("Iris atmen", BeamIrisPulse, Sine, 8.0, [0.1, 0.5], &[Ruhig, Duester]).size(0.5)),
        (Group::Beam, s("Zoom-Puls langsam", BeamZoomPulse, Sine, 8.0, [0.2, 0.6], &[Warm, Groovy]).size(0.5)),
        (Group::Beam, s("Frost aus", BeamFrost, Auto, 4.0, [0.5, 1.0], &[Energetisch, Duester]).level(0.0)),
        (Group::Beam, s("Zoom-Puls schnell", BeamZoomPulse, RampDown, 1.0, [0.75, 1.0], &[Energetisch]).size(0.9)),
        // Gobo
        (Group::Gobo, s("Gobo langsam drehend", GoboRotate, Sine, 8.0, [0.1, 0.5], &[Ruhig, Warm]).level(1.0).size(0.15)),
        (Group::Gobo, s("Gobo 1 fest", GoboStatic, Auto, 4.0, [0.2, 0.7], &[Groovy]).level(1.0)),
        (Group::Gobo, s("Gobo 3 fest", GoboStatic, Auto, 4.0, [0.3, 0.8], &[Duester, Euphorisch]).level(3.0)),
        (Group::Gobo, s("Gobo-Shake langsam", GoboShake, Sine, 2.0, [0.4, 0.8], &[Groovy, Duester]).level(2.0)),
        (Group::Gobo, s("Gobo schnell drehend", GoboRotate, Auto, 2.0, [0.7, 1.0], &[Energetisch]).level(2.0).size(0.9)),
        (Group::Gobo, s("Gobo-Wechsel schnell", GoboCycle, Auto, 4.0, [0.7, 1.0], &[Euphorisch, Energetisch])),
        // Focus
        (Group::Focus, s("Fokus weich", FocusStatic, Auto, 4.0, [0.0, 0.5], &[Ruhig]).level(0.2)),
        (Group::Focus, s("Fokus-Puls", FocusBreathe, Auto, 2.0, [0.6, 1.0], &[Energetisch]).size(0.8)),
        // Effects
        (Group::Effect, s("Prisma langsam drehend", FxPrismRotate, Sine, 8.0, [0.4, 0.8], &[Groovy, Ruhig]).size(0.15)),
        (Group::Effect, s("Strobe mittel", FxStrobe, Auto, 4.0, [0.8, 1.0], &[Euphorisch]).level(0.6)),
        (Group::Effect, s("Prisma schnell drehend", FxPrismRotate, Auto, 4.0, [0.8, 1.0], &[Energetisch, Euphorisch]).size(0.9)),
        (Group::Effect, s("Strobe sehr schnell", FxStrobe, Auto, 4.0, [0.92, 1.0], &[Energetisch, Duester]).level(1.0)),
    ]
}

/// The third set: scenes with randomness (random strobe, random colours, shuffled chases).
fn presets_v3() -> Vec<(Group, S)> {
    use Mood::*;
    use Pattern::*;
    use Wave::*;
    vec![
        // Dimmer
        (Group::Dimmer, s("Zufalls-Glimmen", DimRandom, Sine, 8.0, [0.0, 0.4], &[Ruhig, Warm]).size(0.5)),
        (Group::Dimmer, s("Zufalls-Flackern", DimRandom, Sine, 1.0, [0.3, 0.7], &[Groovy, Duester]).size(0.8)),
        (Group::Dimmer, s("Zufall hart", DimRandom, Square, 0.5, [0.7, 1.0], &[Energetisch, Duester]).size(1.0)),
        (Group::Dimmer, s("Lauflicht durcheinander", DimChase, Auto, 2.0, [0.4, 0.85], &[Groovy, Euphorisch]).spread(1.0).size(1.0).random(1.0)),
        (Group::Dimmer, s("Puls verstreut", DimPulse, Sine, 4.0, [0.1, 0.55], &[Ruhig, Warm]).size(0.7).random(0.8)),
        // Colour
        (Group::Color, s("Zufallsfarben weich", ColRandom, Sine, 8.0, [0.0, 0.5], &[Ruhig]).colors(PAL_AURORA).spread(1.0)),
        (Group::Color, s("Zufallsfarben", ColRandom, Auto, 2.0, [0.4, 0.9], &[Groovy, Euphorisch]).colors(PAL_RAINBOW).spread(1.0)),
        (Group::Color, s("Zufallsfarbe für alle", ColRandom, Square, 4.0, [0.5, 1.0], &[Energetisch, Euphorisch]).colors(PAL_CLUB).spread(0.0)),
        (Group::Color, s("Farben verstreut", ColChase, Auto, 4.0, [0.45, 0.95], &[Groovy]).colors(PAL_NEON).spread(0.34).random(1.0)),
        // Position
        (Group::Position, s("Ballyhoo chaotisch", PosBallyhoo, Auto, 2.0, [0.75, 1.0], &[Energetisch, Duester]).spread(1.0).random(1.0).fits(Fits::Moving)),
        (Group::Position, s("Kreis verstreut", PosCircle, Sine, 8.0, [0.3, 0.75], &[Groovy, Warm]).size(0.4).spread(0.0).random(1.0).fits(Fits::Moving)),
        // Effects
        (Group::Effect, s("Zufalls-Blitze", FxStrobeRandom, Square, 0.5, [0.7, 1.0], &[Euphorisch, Energetisch]).size(0.2)),
        (Group::Effect, s("Zufalls-Strobe", FxStrobeRandom, Square, 0.25, [0.8, 1.0], &[Energetisch, Euphorisch, Duester]).size(0.3)),
        (Group::Effect, s("Zufalls-Strobe dicht", FxStrobeRandom, Square, 0.125, [0.9, 1.0], &[Energetisch, Duester]).size(0.5)),
    ]
}

/// The first set of built-in scenes.
fn presets_v1() -> Vec<(Group, S)> {
    use Mood::*;
    use Pattern::*;
    use Wave::*;
    vec![
        // Dimmer
        (Group::Dimmer, s("Ruhiges Leuchten", DimStatic, Auto, 4.0, [0.0, 0.35], &[Ruhig, Warm]).level(0.75)),
        (Group::Dimmer, s("Atmen", DimPulse, Sine, 8.0, [0.0, 0.45], &[Ruhig, Warm]).size(0.6)),
        (Group::Dimmer, s("Langsame Welle", DimChase, Sine, 8.0, [0.1, 0.5], &[Ruhig, Warm, Groovy]).spread(1.0).size(0.7)),
        (Group::Dimmer, s("Beat-Puls", DimPulse, Auto, 1.0, [0.4, 0.8], &[Groovy, Energetisch]).size(0.7)),
        (Group::Dimmer, s("Flash auf jeden Beat", DimPulse, RampDown, 1.0, [0.65, 1.0], &[Energetisch, Euphorisch, Duester]).size(1.0)),
        (Group::Dimmer, s("Lauflicht", DimChase, Auto, 2.0, [0.35, 0.75], &[Groovy]).spread(1.0).size(1.0)),
        (Group::Dimmer, s("Schnelles Lauflicht", DimChase, RampDown, 1.0, [0.7, 1.0], &[Energetisch, Euphorisch]).spread(1.0).size(1.0)),
        (Group::Dimmer, s("Ping-Pong", DimPingPong, Auto, 4.0, [0.4, 0.8], &[Groovy, Euphorisch]).size(1.0)),
        (Group::Dimmer, s("Gerade / Ungerade", DimAlternate, Square, 2.0, [0.5, 0.9], &[Energetisch, Duester]).size(1.0)),
        (Group::Dimmer, s("Funkeln", DimSparkle, RampDown, 0.5, [0.6, 1.0], &[Euphorisch, Energetisch]).size(0.35)),
        (Group::Dimmer, s("Welle aus der Mitte", DimCenterOut, Auto, 2.0, [0.3, 0.7], &[Groovy, Euphorisch]).spread(0.8).size(0.9)),
        // Colour
        (Group::Color, s("Ozean", ColFade, Sine, 16.0, [0.0, 0.5], &[Ruhig]).colors(PAL_OCEAN).spread(0.3)),
        (Group::Color, s("Warmes Amber", ColStatic, Auto, 8.0, [0.0, 0.55], &[Warm, Ruhig]).colors(PAL_WARM).spread(1.0)),
        (Group::Color, s("Sonnenuntergang", ColFade, Sine, 16.0, [0.2, 0.7], &[Warm, Groovy]).colors(PAL_SUNSET)),
        (Group::Color, s("Neon-Chase", ColChase, Auto, 4.0, [0.45, 1.0], &[Groovy, Energetisch]).colors(PAL_NEON).spread(0.25)),
        (Group::Color, s("Feuer", ColChase, Auto, 2.0, [0.6, 1.0], &[Energetisch, Duester]).colors(PAL_FIRE).spread(0.3)),
        (Group::Color, s("Wald", ColStatic, Auto, 8.0, [0.2, 0.6], &[Groovy, Ruhig]).colors(PAL_FOREST).spread(1.0)),
        (Group::Color, s("Eis", ColStatic, Auto, 8.0, [0.0, 0.5], &[Ruhig, Euphorisch]).colors(PAL_ICE).spread(1.0)),
        (Group::Color, s("Euphorie", ColChase, Auto, 4.0, [0.55, 1.0], &[Euphorisch]).colors(PAL_EUPHORIA).spread(0.34)),
        (Group::Color, s("Regenbogen", ColFade, Linear, 8.0, [0.5, 1.0], &[Euphorisch, Groovy]).colors(PAL_RAINBOW).spread(1.0)),
        (Group::Color, s("Düster Rot / Blau", ColAlternate, Square, 4.0, [0.4, 1.0], &[Duester]).colors(PAL_DARK)),
        (Group::Color, s("Lila Nebel", ColFade, Sine, 16.0, [0.0, 0.6], &[Ruhig, Duester]).colors(PAL_PURPLE)),
        (Group::Color, s("Weißer Peak", ColStatic, Auto, 4.0, [0.85, 1.0], &[Euphorisch, Energetisch]).colors(PAL_WHITE)),
        // Position
        (Group::Position, s("Auf Punkte richten", PosAim, Auto, 8.0, [0.0, 0.4], &[Ruhig, Warm]).fits(Fits::Moving)),
        (Group::Position, s("Langsamer Kreis", PosCircle, Sine, 16.0, [0.0, 0.5], &[Ruhig, Warm, Groovy]).size(0.4).spread(0.25).fits(Fits::Moving)),
        (Group::Position, s("Kreis im Takt", PosCircle, Auto, 4.0, [0.5, 0.9], &[Groovy, Energetisch]).size(0.5).fits(Fits::Moving)),
        (Group::Position, s("Acht", PosFigure8, Auto, 8.0, [0.3, 0.8], &[Groovy, Euphorisch]).size(0.5).spread(0.3).fits(Fits::Moving)),
        (Group::Position, s("Schwenk links-rechts", PosSweep, Sine, 8.0, [0.2, 0.7], &[Groovy, Warm]).spread(0.2).fits(Fits::Moving)),
        (Group::Position, s("Fächer", PosFan, Auto, 8.0, [0.4, 0.9], &[Euphorisch, Groovy]).size(1.0).fits(Fits::Moving)),
        (Group::Position, s("Ballyhoo", PosBallyhoo, Sine, 4.0, [0.7, 1.0], &[Energetisch, Euphorisch]).fits(Fits::Moving)),
        (Group::Position, s("Kreuzen", PosCross, Linear, 4.0, [0.5, 1.0], &[Energetisch, Duester]).fits(Fits::Moving)),
        (Group::Position, s("Schneller Schwenk", PosSweep, Square, 2.0, [0.8, 1.0], &[Energetisch, Duester]).spread(0.0).fits(Fits::Moving)),
        // Beam
        (Group::Beam, s("Zoom weit", BeamZoom, Auto, 4.0, [0.0, 0.5], &[Ruhig, Warm]).level(0.85)),
        (Group::Beam, s("Zoom eng", BeamZoom, Auto, 4.0, [0.5, 1.0], &[Energetisch, Euphorisch, Duester]).level(0.1)),
        (Group::Beam, s("Zoom-Puls", BeamZoomPulse, Auto, 2.0, [0.5, 1.0], &[Groovy, Euphorisch]).size(0.7)),
        (Group::Beam, s("Iris-Puls", BeamIrisPulse, RampDown, 1.0, [0.6, 1.0], &[Energetisch]).size(0.6)),
        (Group::Beam, s("Frost weich", BeamFrost, Auto, 4.0, [0.0, 0.35], &[Ruhig]).level(0.7)),
        // Gobo
        (Group::Gobo, s("Kein Gobo", GoboOpen, Auto, 4.0, [0.0, 1.0], &[])),
        (Group::Gobo, s("Gobo fest", GoboStatic, Auto, 4.0, [0.2, 0.7], &[Groovy, Duester]).level(2.0)),
        (Group::Gobo, s("Gobo rotierend", GoboRotate, Auto, 4.0, [0.3, 0.8], &[Groovy, Euphorisch]).level(3.0).size(0.4)),
        (Group::Gobo, s("Gobo-Wechsel", GoboCycle, Auto, 16.0, [0.4, 0.9], &[Energetisch])),
        (Group::Gobo, s("Gobo-Shake", GoboShake, Auto, 1.0, [0.7, 1.0], &[Energetisch, Duester]).level(4.0)),
        // Focus
        (Group::Focus, s("Fokus scharf", FocusStatic, Auto, 4.0, [0.0, 1.0], &[]).level(0.5)),
        (Group::Focus, s("Fokus atmen", FocusBreathe, Sine, 8.0, [0.0, 0.6], &[Ruhig, Warm]).size(0.5)),
        // Effects
        (Group::Effect, s("Strobe schnell", FxStrobe, Auto, 4.0, [0.85, 1.0], &[Energetisch, Euphorisch, Duester]).level(0.85)),
        (Group::Effect, s("Strobe langsam", FxStrobe, Auto, 4.0, [0.7, 1.0], &[Energetisch]).level(0.4)),
        (Group::Effect, s("Prisma", FxPrism, Auto, 4.0, [0.55, 1.0], &[Euphorisch, Groovy])),
        (Group::Effect, s("Prisma rotierend", FxPrismRotate, Auto, 4.0, [0.65, 1.0], &[Euphorisch, Energetisch]).size(0.5)),
    ]
}

fn push_scenes(show: &mut Show, list: Vec<(Group, S)>) {
    for (group, d) in list {
        let id = show.new_id();
        show.scenes.push(Scene {
            id,
            name: d.name.into(),
            group,
            pattern: d.pattern,
            wave: d.wave,
            rate: d.rate,
            spread: d.spread,
            energy: d.energy,
            moods: d.moods.to_vec(),
            colors: d.colors.to_vec(),
            points: vec![],
            size: d.size,
            level: d.level,
            random: d.random,
            target: d.target,
            fits: d.fits,
            builtin: true,
            auto: true,
            note: String::new(),
        });
    }
}

// ---------------------------------------------------------------------------
// Demo show

pub fn add_fixture(show: &mut Show, type_id: &str, mode: usize, name: String, pos: [f32; 3], rot: [f32; 3], hanging: bool, universe: u32) -> u64 {
    let fp = show.ty(type_id).and_then(|t| t.modes.get(mode)).map(|m| m.footprint).unwrap_or(1);
    let (u, a) = show.next_free(universe, fp);
    let id = show.new_id();
    show.fixtures.push(Fixture { id, name, type_id: type_id.into(), mode, universe: u, address: a, pos, rot, hanging, calib: vec![] });
    id
}

pub fn default_points(show: &mut Show) {
    for (n, p) in [
        ("Bühnenmitte", [0.0, 0.0, 0.0]),
        ("DJ-Pult", [0.0, 1.1, -1.0]),
        ("Publikum links", [-4.0, 0.0, 6.0]),
        ("Publikum Mitte", [0.0, 0.0, 6.5]),
        ("Publikum rechts", [4.0, 0.0, 6.0]),
        ("Rückwand", [0.0, 3.0, -4.0]),
    ] {
        let id = show.new_id();
        show.points.push(RefPoint { id, name: n.into(), pos: p });
    }
}

pub fn demo_show() -> Show {
    let mut show = Show { name: "Demo-Show".into(), types: builtin_types(), ..Default::default() };
    default_points(&mut show);
    for (i, x) in [-3.0f32, -1.0, 1.0, 3.0].iter().enumerate() {
        add_fixture(&mut show, "builtin:moving-spot", 0, format!("Spot {}", i + 1), [*x, 4.5, -1.5], [0.0, 0.0, 0.0], true, 1);
    }
    for (i, x) in [-3.6f32, -1.2, 1.2, 3.6].iter().enumerate() {
        add_fixture(&mut show, "builtin:moving-wash", 0, format!("Wash {}", i + 1), [*x, 4.5, 1.5], [0.0, 0.0, 0.0], true, 1);
    }
    for (i, x) in [-4.5f32, 4.5].iter().enumerate() {
        add_fixture(&mut show, "builtin:strobe", 0, format!("Strobe {}", i + 1), [*x, 4.6, -1.5], [0.0, -40.0, 0.0], true, 1);
    }
    for i in 0..6 {
        let x = -3.75 + i as f32 * 1.5;
        add_fixture(&mut show, "builtin:led-par-rgbw", 0, format!("PAR {}", i + 1), [x, 0.0, -3.4], [0.0, -18.0, 0.0], false, 2);
    }
    default_scenes(&mut show);
    show
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Many built-in scenes, each in the right group, with unique names; an older show gets
    /// the new ones once, and scenes the person deletes afterwards stay deleted.
    #[test]
    fn many_presets_added_once() {
        let mut fresh = Show::default();
        default_scenes(&mut fresh);
        assert!(fresh.scenes.len() >= 110, "{} scenes", fresh.scenes.len());
        assert_eq!(fresh.preset_version, PRESET_VERSION);
        for s in &fresh.scenes {
            assert_eq!(s.pattern.group(), s.group, "{} is in the wrong group", s.name);
            assert_eq!(fresh.scenes.iter().filter(|x| x.name == s.name).count(), 1, "{} twice", s.name);
        }
        for g in Group::SCENE {
            assert!(fresh.scenes.iter().filter(|s| s.group == g).count() >= 4, "few scenes for {g:?}");
        }
        // a show saved with the first set
        let mut old = Show::default();
        push_scenes(&mut old, presets_v1());
        let n_old = old.scenes.len();
        let added = add_new_presets(&mut old);
        assert_eq!(added, presets_v2().len() + presets_v3().len());
        assert_eq!(old.scenes.len(), n_old + added);
        old.scenes.retain(|s| s.name != "Lava");
        assert_eq!(add_new_presets(&mut old), 0);
        assert!(!old.scenes.iter().any(|s| s.name == "Lava"));
        // a show saved with the second set only gets the third, not deleted second-set scenes
        let mut v2 = Show::default();
        let mut l = presets_v1();
        l.extend(presets_v2());
        push_scenes(&mut v2, l);
        v2.preset_version = 2;
        v2.scenes.retain(|s| s.name != "Lava");
        assert_eq!(add_new_presets(&mut v2), presets_v3().len());
        assert!(!v2.scenes.iter().any(|s| s.name == "Lava"));
        assert!(v2.scenes.iter().any(|s| s.pattern == Pattern::FxStrobeRandom));
    }
}
