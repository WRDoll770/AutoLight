//! The light engine: an automatic "director" that picks scenes per feature group
//! from the music analysis and the intensity fader, renders scenes with their
//! waveforms and transition curves, and maps the result onto DMX channels.

use crate::math::*;
use crate::model::*;
use crate::state::*;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct SlotState {
    pub cur: Option<u64>,
    pub prev: Option<u64>,
    pub cur_wave: Wave,
    pub prev_wave: Wave,
    pub cur_mult: f32,
    pub prev_mult: f32,
    pub trans_start: f64,
    pub trans_len: f64,
    pub curve: Wave,
    pub history: VecDeque<u64>,
    /// random seeds of the current / previous scene (new each time a scene starts)
    pub cur_seed: u64,
    pub prev_seed: u64,
}

impl SlotState {
    fn new() -> SlotState {
        SlotState {
            cur: None,
            prev: None,
            cur_wave: Wave::Sine,
            prev_wave: Wave::Sine,
            cur_mult: 1.0,
            prev_mult: 1.0,
            trans_start: 0.0,
            trans_len: 0.0,
            curve: Wave::Linear,
            history: VecDeque::new(),
            cur_seed: 1,
            prev_seed: 1,
        }
    }

    pub fn progress(&self, clock: f64) -> f32 {
        if self.trans_len <= 0.0 {
            1.0
        } else {
            ((clock - self.trans_start) / self.trans_len).clamp(0.0, 1.0) as f32
        }
    }
}

#[derive(Default)]
pub struct Director {
    pub slots: HashMap<SlotId, SlotState>,
    pub last_bar: i64,
    pub last_change_bar: i64,
    pub phrase_count: u64,
    pub last_section: Option<Section>,
    pub level: f32,
    pub clock: f64,
    pub rng: Rng,
    pub log: VecDeque<String>,
    pub stopped: bool,
    /// bar within the 8-bar phrase (0 = phrase start), as of the last bar
    pub bar_in_phrase: i64,
    /// what the program would choose at full intensity (0..1)
    pub auto_level: f32,
    /// the music's own level, smoothed; drives the brightness (the intensity fader does not)
    pub music_level: f32,
}

impl Director {
    fn note(&mut self, s: String) {
        self.log.push_front(s);
        self.log.truncate(40);
    }
}

/// Automatically chosen waveform for a scene whose wave is "Auto".
pub fn auto_wave(group: Group, section: Section, level: f32) -> Wave {
    match section.base() {
        Section::Drop => match group {
            Group::Dimmer => {
                if level > 0.85 {
                    Wave::Square
                } else {
                    Wave::RampDown
                }
            }
            Group::Color => Wave::Square,
            Group::Position => Wave::Linear,
            _ => Wave::RampDown,
        },
        Section::Aufbau => match group {
            Group::Dimmer | Group::Beam => Wave::RampUp,
            _ => Wave::Linear,
        },
        Section::Breakdown | Section::Ruhig | Section::Stille => Wave::Sine,
        _ => {
            if level > 0.7 && group == Group::Dimmer {
                Wave::RampDown
            } else if level < 0.35 {
                Wave::Sine
            } else {
                Wave::Linear
            }
        }
    }
}

/// Transition curve and length (beats) when switching scenes.
pub fn auto_transition(section: Section, level: f32) -> (Wave, f64) {
    if section == Section::FakeDrop {
        // the sudden pause before the real drop: cut at once
        return (Wave::Square, 0.0);
    }
    match section.base() {
        Section::Drop => (Wave::Square, 0.0),
        Section::Aufbau => (Wave::RampUp, 4.0),
        Section::Breakdown | Section::Ruhig | Section::Stille => (Wave::Sine, 8.0),
        _ => {
            if level > 0.7 {
                (Wave::RampDown, 1.0)
            } else {
                (Wave::Linear, 4.0)
            }
        }
    }
}

fn rate_mult(group: Group, level: f32, rate: f32) -> f32 {
    match group {
        Group::Position => {
            if level > 0.8 && rate >= 4.0 {
                0.5
            } else if level < 0.3 {
                2.0
            } else {
                1.0
            }
        }
        Group::Dimmer => {
            if level > 0.8 && rate >= 2.0 {
                0.5
            } else if level < 0.25 && rate <= 4.0 {
                2.0
            } else {
                1.0
            }
        }
        _ => 1.0,
    }
}

fn start(st: &mut SlotState, id: Option<u64>, wave: Wave, mult: f32, curve: Wave, len: f64, clock: f64) {
    st.prev = st.cur;
    st.prev_wave = st.cur_wave;
    st.prev_mult = st.cur_mult;
    st.prev_seed = st.cur_seed;
    st.cur_seed = clock.to_bits() ^ id.unwrap_or(0).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ st.cur_seed.rotate_left(17);
    st.cur = id;
    st.cur_wave = wave;
    st.cur_mult = mult;
    st.trans_start = clock;
    st.trans_len = if curve == Wave::Square { 0.0 } else { len };
    st.curve = curve;
    if let Some(id) = id {
        st.history.push_front(id);
        st.history.truncate(4);
    }
}

fn choose(core: &mut Core, slot: SlotId) -> Option<u64> {
    let Core { show, analysis, control, director, .. } = core;
    let level = director.level;
    let mood = analysis.mood;
    let section = analysis.section;
    let has_moving = show.fixtures.iter().any(|f| show.is_moving(f));
    let has_static = show.fixtures.iter().any(|f| !show.is_moving(f));
    if matches!(slot, SlotId::Position | SlotId::Gobo | SlotId::Focus) && !has_moving {
        return None;
    }
    if (slot == SlotId::DimMoving && !has_moving) || (slot == SlotId::DimStatic && !has_static) {
        return None;
    }
    let st = director.slots.get(&slot).cloned().unwrap_or_else(SlotState::new);
    let other_dim = match slot {
        SlotId::DimMoving => director.slots.get(&SlotId::DimStatic).and_then(|s| s.cur),
        SlotId::DimStatic => director.slots.get(&SlotId::DimMoving).and_then(|s| s.cur),
        _ => None,
    }
    .and_then(|id| show.scene(id).cloned());
    let mut best: (Option<u64>, f32) = (None, f32::MIN);
    if slot == SlotId::Effect {
        // "no effect" is a real option, likely when calm
        let none_score = 1.1 - level * 1.2 + director.rng.f32() * 0.3;
        best = (None, none_score);
    }
    for s in show.scenes.iter().filter(|s| s.auto && slot.accepts(s)) {
        if matches!(s.pattern, Pattern::FxStrobe | Pattern::FxStrobeRandom)
            && !(control.intensity >= 0.6 && (section.base() == Section::Drop || level > 0.85))
        {
            continue;
        }
        let dist = if level < s.energy[0] {
            s.energy[0] - level
        } else if level > s.energy[1] {
            level - s.energy[1]
        } else {
            0.0
        };
        let mut sc = 1.0 - dist * 3.0;
        if s.moods.contains(&mood) {
            sc += if s.group == Group::Color { 0.8 } else { 0.4 };
        } else if s.moods.is_empty() {
            sc += 0.15;
        }
        if st.cur == Some(s.id) {
            sc -= 0.7;
        }
        if st.history.contains(&s.id) {
            sc -= 0.3;
        }
        if let Some(o) = &other_dim {
            if (o.rate - s.rate).abs() < 0.01 {
                sc += 0.15;
            }
            if o.id == s.id {
                sc += 0.1;
            }
        }
        sc += director.rng.f32() * 0.35;
        if sc > best.1 {
            best = (Some(s.id), sc);
        }
    }
    best.0
}

/// Switch a slot to a newly chosen scene; the transition starts at `at` (a beat 1 on the clock).
fn change_slot(core: &mut Core, slot: SlotId, curve: Wave, len: f64, reason: &str, at: f64) {
    let id = choose(core, slot);
    let level = core.director.level;
    let section = core.analysis.section;
    let clock = at;
    let (wave, mult, name) = match id.and_then(|i| core.show.scene(i)) {
        Some(s) => (
            if s.wave == Wave::Auto { auto_wave(s.group, section, level) } else { s.wave },
            rate_mult(s.group, level, s.rate),
            s.name.clone(),
        ),
        None => (Wave::Sine, 1.0, "—".into()),
    };
    let st = core.director.slots.entry(slot).or_insert_with(SlotState::new);
    if st.cur == id {
        return;
    }
    start(st, id, wave, mult, curve, len, clock);
    core.director.note(format!("{}: {} ({}, Übergang {} {:.0} Beats) – {}", slot.label(), name, wave.short(), curve.short(), len, reason));
}

/// Called on beat 1 of a bar (`bar_start` is that beat on the clock). Everything the director
/// changes happens here, so changes always land on a 1: new sections at the bar they start,
/// new scenes at the start of a 4-, 8- or 16-bar phrase counted from the detected phrase start.
fn on_bar(core: &mut Core, bar: i64, bar_start: f64) {
    if !core.control.auto {
        return;
    }
    let section = core.analysis.section;
    let level = core.director.level;
    let phrase_bar = core.analysis.phrase_bar;
    let d = &mut core.director;
    let phrase_len: i64 = if level > 0.75 { 4 } else if level < 0.3 { 16 } else { 8 };
    let in8 = (bar - phrase_bar).rem_euclid(8);
    let on_grid = match phrase_len {
        4 => in8 % 4 == 0,
        8 => in8 == 0,
        _ => (bar - phrase_bar).rem_euclid(16) == 0,
    };
    d.bar_in_phrase = in8;
    let (curve, len) = auto_transition(section, level);
    let mut change: Vec<SlotId> = vec![];
    let mut reason = String::new();
    if d.last_section != Some(section) {
        let prev = d.last_section;
        d.last_section = Some(section);
        if prev.is_some() {
            reason = format!("neuer Abschnitt: {}", section.label());
            change = match section.base() {
                Section::Drop => SlotId::ALL.to_vec(),
                Section::Aufbau => vec![SlotId::DimMoving, SlotId::DimStatic, SlotId::Color, SlotId::Beam, SlotId::Effect],
                Section::Breakdown | Section::Ruhig | Section::Stille => vec![
                    SlotId::DimMoving,
                    SlotId::DimStatic,
                    SlotId::Color,
                    SlotId::Position,
                    SlotId::Beam,
                    SlotId::Gobo,
                    SlotId::Effect,
                ],
                _ => vec![SlotId::DimMoving, SlotId::DimStatic, SlotId::Color, SlotId::Effect],
            };
        }
    } else if on_grid && bar - d.last_change_bar >= 2 {
        d.phrase_count += 1;
        let p = d.phrase_count;
        reason = format!("neue Phrase ({phrase_len} Takte, auf der 1 von Takt {}/8)", in8 + 1);
        change = vec![SlotId::DimMoving, SlotId::DimStatic, SlotId::Effect];
        if p % 2 == 0 {
            change.push(SlotId::Color);
        } else {
            change.push(SlotId::Position);
        }
        if p % 3 == 0 {
            change.push(SlotId::Beam);
            change.push(SlotId::Gobo);
        }
        if p % 4 == 0 {
            change.push(SlotId::Focus);
        }
    } else if section.base() == Section::Aufbau && in8 % 2 == 0 && bar != d.last_change_bar {
        // build-up: speed up the dimmer chases bar by bar (riser)
        for slot in [SlotId::DimMoving, SlotId::DimStatic] {
            if let Some(st) = d.slots.get_mut(&slot) {
                st.cur_mult = (st.cur_mult * 0.5).max(0.125);
            }
        }
    }
    if change.is_empty() {
        return;
    }
    core.director.last_change_bar = bar;
    let locks = core.control.locks.clone();
    for slot in change {
        if !locks.contains_key(&slot) {
            change_slot(core, slot, curve, len, &reason, bar_start);
        }
    }
}

// ---------------------------------------------------------------------------
// Scene evaluation

#[derive(Clone, Copy, Debug)]
pub enum GV {
    Dim(f32),
    Col([f32; 3]),
    Pos(f32, f32),
    Beam(f32, f32, f32),
    Gobo(usize, f32),
    Focus(f32),
    /// strobe, prism, prism rotation, dimmer taken over by the effect
    Fx(f32, f32, f32, Option<f32>),
    None,
}

fn blend(a: GV, b: GV, t: f32) -> GV {
    use GV::*;
    if t >= 1.0 {
        return b;
    }
    match (a, b) {
        (Dim(x), Dim(y)) => Dim(lerp(x, y, t)),
        (Col(x), Col(y)) => Col([lerp(x[0], y[0], t), lerp(x[1], y[1], t), lerp(x[2], y[2], t)]),
        (Pos(a1, a2), Pos(b1, b2)) => Pos(lerp(a1, b1, t), lerp(a2, b2, t)),
        (Beam(a1, a2, a3), Beam(b1, b2, b3)) => Beam(lerp(a1, b1, t), lerp(a2, b2, t), lerp(a3, b3, t)),
        (Gobo(s1, r1), Gobo(s2, r2)) => {
            if t < 0.5 {
                Gobo(s1, r1)
            } else {
                Gobo(s2, r2)
            }
        }
        (Focus(x), Focus(y)) => Focus(lerp(x, y, t)),
        (Fx(s1, p1, r1, g1), Fx(s2, p2, r2, g2)) => {
            let a = t < 0.5;
            Fx(if a { s1 } else { s2 }, if a { p1 } else { p2 }, lerp(r1, r2, t), if a { g1 } else { g2 })
        }
        (_, b) => b,
    }
}

fn ease_shape(w: Wave, x: f32) -> f32 {
    let x = clamp01(x);
    match w {
        Wave::Square => {
            if x > 0.5 {
                1.0
            } else {
                0.0
            }
        }
        Wave::Sine | Wave::Auto => smoothstep(x),
        Wave::RampUp => x * x,
        Wave::RampDown => x.sqrt(),
        Wave::Linear => x,
    }
}

pub struct Ctx<'a> {
    pub show: &'a Show,
    pub clock: f64,
}

/// Pan/tilt (degrees) for a DMX pan/tilt pair of a fixture's mode.
pub fn angle_map(ch: &DmxChannel, fallback_range: f32) -> (f32, f32, f32, f32) {
    if let Some(f) = ch.functions.iter().find(|f| (f.phys_to - f.phys_from).abs() > 1.0) {
        (f.from, f.to, f.phys_from, f.phys_to)
    } else {
        let r = if fallback_range > 1.0 { fallback_range } else { 360.0 };
        (0.0, 1.0, -r / 2.0, r / 2.0)
    }
}

pub fn deg_to_dmx(ch: &DmxChannel, range: f32, deg: f32) -> f32 {
    let (a, b, da, db) = angle_map(ch, range);
    let n = ((deg - da) / (db - da)).clamp(0.0, 1.0);
    a + n * (b - a)
}

pub fn dmx_to_deg(ch: &DmxChannel, range: f32, v: f32) -> f32 {
    let (a, b, da, db) = angle_map(ch, range);
    let n = ((v - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
    da + n * (db - da)
}

pub fn pan_tilt_channels<'a>(show: &'a Show, f: &Fixture) -> Option<(usize, &'a DmxChannel, usize, &'a DmxChannel)> {
    let m = show.mode_of(f)?;
    let pi = m.channels.iter().position(|c| c.attr_is("Pan"))?;
    let ti = m.channels.iter().position(|c| c.attr_is("Tilt"))?;
    Some((pi, &m.channels[pi], ti, &m.channels[ti]))
}

/// Aim of a fixture at a reference point, in degrees: calibrated if available, else geometric.
pub fn aim(show: &Show, f: &Fixture, point: u64) -> (f32, f32) {
    let ty = show.ty(&f.type_id);
    if let (Some(c), Some((_, pc, _, tc))) = (f.calib_for(point), pan_tilt_channels(show, f)) {
        let (pr, tr) = ty.map(|t| (t.physical.pan_range, t.physical.tilt_range)).unwrap_or((540.0, 270.0));
        return (dmx_to_deg(pc, pr, c.pan), dmx_to_deg(tc, tr, c.tilt));
    }
    match show.point(point) {
        Some(p) => f.aim_at(ty, V3::from_arr(p.pos)),
        None => (0.0, 0.0),
    }
}

fn scene_points(show: &Show, s: &Scene) -> Vec<u64> {
    let mut pts: Vec<u64> = s.points.iter().copied().filter(|id| show.point(*id).is_some()).collect();
    if pts.is_empty() {
        pts = show.points.iter().map(|p| p.id).collect();
    }
    pts
}

fn left_right(show: &Show, pts: &[u64]) -> (Option<u64>, Option<u64>) {
    if pts.len() >= 2 && pts.len() <= 2 {
        return (Some(pts[0]), Some(pts[1]));
    }
    let mut v: Vec<&RefPoint> = pts.iter().filter_map(|id| show.point(*id)).collect();
    // prefer points in front (audience side)
    v.sort_by(|a, b| a.pos[0].partial_cmp(&b.pos[0]).unwrap_or(std::cmp::Ordering::Equal));
    (v.first().map(|p| p.id), v.last().map(|p| p.id))
}

fn center_point(show: &Show, pts: &[u64]) -> Option<u64> {
    let v: Vec<&RefPoint> = pts.iter().filter_map(|id| show.point(*id)).collect();
    if v.is_empty() {
        return None;
    }
    let cx = v.iter().map(|p| p.pos[0]).sum::<f32>() / v.len() as f32;
    let cz = v.iter().map(|p| p.pos[2]).sum::<f32>() / v.len() as f32;
    v.iter()
        .min_by(|a, b| {
            let da = (a.pos[0] - cx).powi(2) + (a.pos[2] - cz).powi(2);
            let db = (b.pos[0] - cx).powi(2) + (b.pos[2] - cz).powi(2);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|p| p.id)
}

fn palette(s: &Scene) -> Vec<[f32; 3]> {
    if s.colors.is_empty() {
        vec![[1.0, 1.0, 1.0]]
    } else {
        s.colors.iter().map(|c| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]).collect()
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]
}

#[allow(clippy::too_many_arguments)]
pub fn eval(s: &Scene, wave: Wave, mult: f32, ctx: &Ctx, f: &Fixture, i: usize, n: usize, seed: u64) -> GV {
    use Pattern::*;
    let rate = (s.rate * mult).max(0.0625) as f64;
    let nn = n.max(1) as f32;
    let pos01 = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.5 };
    // "Zufall": every fixture runs a random bit early or late (new each time the scene starts)
    let jitter = s.random.clamp(0.0, 1.0) as f64 * hash01(f.id ^ seed, 0x7177) as f64;
    let base = ctx.clock / rate - jitter;
    // random per step and fixture, the same for the whole step
    let rnd = |key: u64, k: i64| hash01(key ^ s.id.wrapping_mul(0x2545_F491_4F6C_DD1D), k as u64);
    let phase = |extra: f32| fract(base - (s.spread * i as f32 / nn + extra) as f64) as f32;
    let target_ok = match s.target {
        Target::All => true,
        Target::Even => i % 2 == 0,
        Target::Odd => i % 2 == 1,
    };
    if !target_ok {
        return if s.group == Group::Dimmer { GV::Dim(0.0) } else { GV::None };
    }
    let depth = |w: f32| s.level * (1.0 - s.size + s.size * w);
    match s.pattern {
        DimStatic => GV::Dim(s.level),
        DimPulse => GV::Dim(depth(wave.shape(fract(base) as f32))),
        DimChase => GV::Dim(depth(wave.shape(phase(0.0)))),
        DimPingPong => {
            let pp = Wave::Linear.shape(fract(base) as f32);
            let d = (pp - pos01).abs() * nn.max(2.0) / 1.5;
            GV::Dim(depth(ease_shape(wave, 1.0 - d)))
        }
        DimAlternate => {
            let off = if i % 2 == 0 { 0.0 } else { 0.5 };
            GV::Dim(depth(wave.shape(fract(base + off) as f32)))
        }
        DimSparkle => {
            let k = base.floor() as i64 as u64;
            let on = hash01(f.id, k) < s.size.max(0.05);
            GV::Dim(if on { s.level * wave.shape(fract(base) as f32) } else { 0.0 })
        }
        DimCenterOut => {
            let d = (pos01 - 0.5).abs() * 2.0;
            GV::Dim(depth(wave.shape(fract(base - (d * s.spread) as f64) as f32)))
        }
        DimRandom => {
            let k = base.floor() as i64;
            let a = rnd(f.id, k - 1);
            let b = rnd(f.id, k);
            GV::Dim(depth(lerp(a, b, wave.ease(fract(base) as f32))))
        }
        ColStatic => {
            let p = palette(s);
            let idx = if s.spread < 0.01 { 0 } else { i % p.len() };
            GV::Col(p[idx])
        }
        ColChase => {
            let p = palette(s);
            let len = p.len() as i64;
            let off = (i as f32 * s.spread * len as f32).floor() as i64;
            let step = base.floor() as i64 + off;
            let t = fract(base) as f32;
            let cur = p[step.rem_euclid(len) as usize];
            let prev = p[(step - 1).rem_euclid(len) as usize];
            GV::Col(lerp3(prev, cur, wave.ease(t * 2.0)))
        }
        ColFade => {
            let p = palette(s);
            let len = p.len() as f64;
            let x = base * len + (i as f32 * s.spread) as f64 * len / nn as f64;
            let seg = x.floor() as i64;
            let t = fract(x) as f32;
            let a = p[seg.rem_euclid(len as i64) as usize];
            let b = p[(seg + 1).rem_euclid(len as i64) as usize];
            GV::Col(lerp3(a, b, wave.ease(t)))
        }
        ColAlternate => {
            let p = palette(s);
            let c0 = p[0];
            let c1 = p[1 % p.len()];
            let k = base.floor() as i64 + (i % 2) as i64;
            let t = wave.ease((fract(base) as f32) * 2.0);
            GV::Col(if k % 2 == 0 { lerp3(c1, c0, t) } else { lerp3(c0, c1, t) })
        }
        ColRandom => {
            let p = palette(s);
            let key = if s.spread < 0.01 { 0 } else { f.id };
            let k = base.floor() as i64;
            let pick = |k: i64| -> usize {
                let a = (rnd(key, k) * p.len() as f32) as usize % p.len();
                // never the same colour twice in a row
                let prev = (rnd(key, k - 1) * p.len() as f32) as usize % p.len();
                if a == prev && p.len() > 1 { (a + 1) % p.len() } else { a }
            };
            GV::Col(lerp3(p[pick(k - 1)], p[pick(k)], wave.ease(fract(base) as f32 * 2.0)))
        }
        PosAim | PosCircle | PosFigure8 | PosSweep | PosFan | PosBallyhoo | PosCross => {
            let pts = scene_points(ctx.show, s);
            if pts.is_empty() {
                return GV::None;
            }
            let show = ctx.show;
            match s.pattern {
                PosAim => {
                    let (p, t) = aim(show, f, pts[i % pts.len()]);
                    GV::Pos(p, t)
                }
                PosCircle | PosFigure8 => {
                    let c = center_point(show, &pts).unwrap_or(pts[0]);
                    let (cp, ct) = aim(show, f, c);
                    let r = s.size * 25.0;
                    let comp = 1.0 / (ct.to_radians().sin().abs().max(0.35));
                    let ph = std::f32::consts::TAU * phase(0.0);
                    if s.pattern == PosCircle {
                        GV::Pos(cp + r * ph.cos() * comp, ct + r * ph.sin())
                    } else {
                        GV::Pos(cp + r * ph.sin() * comp, ct + r * 0.5 * (2.0 * ph).sin())
                    }
                }
                PosSweep | PosFan | PosCross => {
                    let (l, r) = left_right(show, &pts);
                    let (Some(l), Some(r)) = (l, r) else { return GV::None };
                    let a = aim(show, f, l);
                    let b = aim(show, f, r);
                    match s.pattern {
                        PosSweep => {
                            let x = wave.shape(phase(0.0));
                            GV::Pos(lerp(a.0, b.0, x), lerp(a.1, b.1, x))
                        }
                        PosFan => {
                            let tgt = (lerp(a.0, b.0, pos01), lerp(a.1, b.1, pos01));
                            let c = aim(show, f, center_point(show, &pts).unwrap_or(l));
                            let x = (1.0 - s.size) + s.size * wave.shape(fract(base) as f32);
                            GV::Pos(lerp(c.0, tgt.0, x), lerp(c.1, tgt.1, x))
                        }
                        _ => {
                            let x = wave.shape(fract(base) as f32);
                            let x = if i % 2 == 0 { x } else { 1.0 - x };
                            GV::Pos(lerp(a.0, b.0, x), lerp(a.1, b.1, x))
                        }
                    }
                }
                _ => {
                    // Ballyhoo
                    let off = (s.spread * i as f32 / nn) as f64;
                    let x = base - off;
                    let k = x.floor() as i64;
                    let t = fract(x) as f32;
                    let pick = |k: i64| -> (f32, f32) {
                        let h = hash01(f.id.wrapping_mul(31), k as u64);
                        let pid = pts[((h * pts.len() as f32) as usize).min(pts.len() - 1)];
                        let (p, tl) = aim(show, f, pid);
                        let jx = (hash01(f.id, k as u64 ^ 0xABCD) - 0.5) * 20.0;
                        let jy = (hash01(f.id, k as u64 ^ 0x1234) - 0.5) * 12.0;
                        (p + jx, tl + jy)
                    };
                    let a = pick(k - 1);
                    let b = pick(k);
                    let e = wave.ease(t);
                    GV::Pos(lerp(a.0, b.0, e), lerp(a.1, b.1, e))
                }
            }
        }
        BeamZoom => GV::Beam(s.level.clamp(0.0, 1.0), 0.0, 0.0),
        BeamZoomPulse => GV::Beam(lerp(0.1, 0.1 + 0.8 * s.size, wave.shape(phase(0.0))), 0.0, 0.0),
        BeamIrisPulse => GV::Beam(0.4, s.size * wave.shape(phase(0.0)), 0.0),
        BeamFrost => GV::Beam(0.6, 0.0, s.level.clamp(0.0, 1.0)),
        GoboOpen => GV::Gobo(0, 0.0),
        GoboStatic => GV::Gobo((s.level.round() as usize).max(1), 0.0),
        GoboRotate => GV::Gobo((s.level.round() as usize).max(1), s.size.clamp(-1.0, 1.0)),
        GoboShake => {
            let k = base.floor() as i64;
            let r = s.size.max(0.3);
            GV::Gobo((s.level.round() as usize).max(1), if k % 2 == 0 { r } else { -r })
        }
        GoboCycle => {
            let k = base.floor() as i64 as usize;
            GV::Gobo(1 + (k + (i as f32 * s.spread) as usize) % 7, 0.0)
        }
        FocusStatic => GV::Focus(s.level.clamp(0.0, 1.0)),
        FocusBreathe => GV::Focus((s.level - s.size / 2.0 + s.size * wave.shape(phase(0.0))).clamp(0.0, 1.0)),
        FxStrobe => GV::Fx(s.level.clamp(0.05, 1.0), 0.0, 0.0, None),
        FxPrism => GV::Fx(0.0, 1.0, 0.0, None),
        FxPrismRotate => GV::Fx(0.0, 1.0, s.size.clamp(-1.0, 1.0), None),
        FxStrobeRandom => {
            let k = base.floor() as i64;
            let on = rnd(f.id, k) < s.size.clamp(0.02, 1.0);
            // a short flash at the start of the step
            let lit = on && fract(base) < 0.4;
            GV::Fx(0.0, 0.0, 0.0, Some(if lit { s.level.clamp(0.0, 1.0) } else { 0.0 }))
        }
    }
}

/// Position of each member in the scene's fixture order: the real left-to-right order mixed
/// with a random one by the scene's "Zufall" (0 = left to right, 1 = fully random).
fn shuffled(s: &Scene, seed: u64, ids: &[u64]) -> Vec<usize> {
    let n = ids.len();
    let r = s.random.clamp(0.0, 1.0);
    if r <= 0.0 || n < 2 {
        return (0..n).collect();
    }
    let mut keys: Vec<(f32, usize)> = ids
        .iter()
        .enumerate()
        .map(|(k, id)| ((1.0 - r) * k as f32 / n as f32 + r * hash01(id ^ seed, s.id), k))
        .collect();
    keys.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = vec![0; n];
    for (rank, (_, k)) in keys.into_iter().enumerate() {
        out[k] = rank;
    }
    out
}

fn fallback(slot: SlotId, prev: &Values) -> GV {
    match slot {
        SlotId::DimMoving | SlotId::DimStatic => GV::Dim(0.7),
        SlotId::Color => GV::Col([1.0, 1.0, 1.0]),
        SlotId::Position => GV::Pos(prev.pan_deg, prev.tilt_deg),
        SlotId::Beam => GV::Beam(0.5, 0.0, 0.0),
        SlotId::Gobo => GV::Gobo(0, 0.0),
        SlotId::Focus => GV::Focus(0.5),
        SlotId::Effect => GV::Fx(0.0, 0.0, 0.0, None),
    }
}

fn apply(v: &mut Values, g: GV) {
    match g {
        GV::Dim(x) => v.dimmer = x,
        GV::Col(c) => v.color = c,
        GV::Pos(p, t) => {
            v.pan_deg = p;
            v.tilt_deg = t;
        }
        GV::Beam(z, i, fr) => {
            v.zoom = z;
            v.iris = i;
            v.frost = fr;
        }
        GV::Gobo(s, r) => {
            v.gobo = s;
            v.gobo_rot = r;
        }
        GV::Focus(x) => v.focus = x,
        GV::Fx(s, p, r, g) => {
            v.strobe = s;
            v.prism = p;
            v.prism_rot = r;
            v.fx_gate = g;
        }
        GV::None => {}
    }
}

// ---------------------------------------------------------------------------
// DMX mapping

fn wheel_value(ch: &DmxChannel, ty: &FixtureType, pick: impl Fn(&Wheel) -> Option<usize>) -> Option<f32> {
    let f = ch.functions.iter().find(|f| f.wheel.is_some())?;
    let w = ty.wheel(f.wheel.as_ref()?)?;
    let slot = pick(w)?;
    if let Some(set) = f.sets.iter().find(|s| s.slot == Some(slot + 1)) {
        return Some((set.from + set.to) / 2.0);
    }
    if !f.sets.is_empty() {
        let s = &f.sets[slot.min(f.sets.len() - 1)];
        return Some((s.from + s.to) / 2.0);
    }
    let n = w.slots.len().max(1) as f32;
    Some(f.from + (slot as f32 + 0.5) / n * (f.to - f.from))
}

fn nearest_color_slot(w: &Wheel, c: [f32; 3]) -> Option<usize> {
    let m = c[0].max(c[1]).max(c[2]);
    if m < 0.01 {
        return None;
    }
    let t = [c[0] / m, c[1] / m, c[2] / m];
    w.slots
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.color.map(|sc| (i, (sc[0] - t[0]).powi(2) + (sc[1] - t[1]).powi(2) + (sc[2] - t[2]).powi(2))))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|x| x.0)
}

fn gobo_slot(w: &Wheel, g: usize) -> Option<usize> {
    let open = w
        .slots
        .iter()
        .position(|s| {
            let n = s.name.to_lowercase();
            n.contains("open") || n.contains("offen")
        })
        .unwrap_or(0);
    if g == 0 {
        return Some(open);
    }
    let others: Vec<usize> = (0..w.slots.len()).filter(|i| *i != open).collect();
    if others.is_empty() {
        return Some(open);
    }
    Some(others[(g - 1) % others.len()])
}

fn rotation_value(ch: &DmxChannel, speed: f32) -> f32 {
    if let Some(f) = ch.functions.iter().find(|f| f.phys_from < 0.0 && f.phys_to > 0.0) {
        let n = 0.5 + 0.5 * speed.clamp(-1.0, 1.0);
        return f.from + n * (f.to - f.from);
    }
    if speed.abs() < 0.01 {
        return ch.default;
    }
    let want_ccw = speed < 0.0;
    let cand = ch.functions.iter().find(|f| {
        let n = f.name.to_lowercase() + &f.attribute.to_lowercase();
        (n.contains("rot") || n.contains("spin")) && (n.contains("ccw") == want_ccw)
    });
    match cand.or_else(|| ch.functions.iter().find(|f| f.name.to_lowercase().contains("rot"))) {
        Some(f) => f.from + speed.abs().clamp(0.0, 1.0) * (f.to - f.from),
        None => ch.default,
    }
}

fn shutter_value(ch: &DmxChannel, strobe: f32) -> f32 {
    if strobe > 0.01 {
        if let Some(f) = ch.functions.iter().find(|f| {
            f.attribute.to_lowercase().contains("strobe") || f.name.to_lowercase().contains("strobe")
        }) {
            return f.from + (f.to - f.from) * strobe.clamp(0.0, 1.0);
        }
    }
    if let Some(f) = ch.functions.iter().find(|f| {
        let n = f.name.to_lowercase();
        n.contains("open") || n.contains("offen") || f.attribute.eq_ignore_ascii_case("ShutterOpen")
    }) {
        return (f.from + f.to) / 2.0;
    }
    ch.default
}

/// Value (0..1) for one DMX channel from the abstract fixture values.
pub fn channel_value(ch: &DmxChannel, mode: &DmxMode, ty: &FixtureType, v: &Values) -> f32 {
    let a = ch.attribute.to_ascii_lowercase();
    let has_dimmer = mode.has_attr("Dimmer");
    let dim = if has_dimmer { 1.0 } else { v.dimmer };
    let c = v.color;
    let w = c[0].min(c[1]).min(c[2]);
    let has_white = mode.channels.iter().any(|x| {
        let a = x.attribute.to_ascii_lowercase();
        a == "coloradd_w" || a == "colorrgb_white"
    });
    let sub = if has_white { w } else { 0.0 };
    match a.as_str() {
        "dimmer" => v.dimmer,
        "pan" => deg_to_dmx(ch, ty.physical.pan_range, v.pan_deg),
        "tilt" => deg_to_dmx(ch, ty.physical.tilt_range, v.tilt_deg),
        "coloradd_r" | "colorrgb_red" | "colorrgb_r" => (c[0] - sub) * dim,
        "coloradd_g" | "colorrgb_green" | "colorrgb_g" => (c[1] - sub) * dim,
        "coloradd_b" | "colorrgb_blue" | "colorrgb_b" => (c[2] - sub) * dim,
        "coloradd_w" | "colorrgb_white" => w * dim,
        "colorsub_c" => 1.0 - c[0],
        "colorsub_m" => 1.0 - c[1],
        "colorsub_y" => 1.0 - c[2],
        "zoom" => v.zoom,
        "focus1" | "focus" => v.focus,
        "iris" => v.iris,
        "frost1" | "frost" => v.frost,
        "shutter1" | "shutter" => shutter_value(ch, v.strobe),
        "prism1" => {
            if v.prism > 0.5 {
                ch.functions.get(1).map(|f| (f.from + f.to) / 2.0).unwrap_or(0.75)
            } else {
                ch.functions.first().map(|f| f.from).unwrap_or(ch.default)
            }
        }
        "prism1posrotate" | "prism1pos" => rotation_value(ch, v.prism_rot),
        "gobo1" => wheel_value(ch, ty, |w| gobo_slot(w, v.gobo)).unwrap_or(ch.default),
        "gobo1posrotate" | "gobo1pos" | "gobo1selectspin" => rotation_value(ch, v.gobo_rot),
        _ => {
            if a.starts_with("color") && a[5..].chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                return wheel_value(ch, ty, |w| nearest_color_slot(w, c)).unwrap_or(ch.default);
            }
            ch.default
        }
    }
}

pub fn write_channel(uni: &mut [u8; 512], address: u16, ch: &DmxChannel, val: f32) {
    let bytes = ch.offsets.len().clamp(1, 3);
    let full = 1u64 << (8 * bytes);
    let raw = ((val.clamp(0.0, 1.0) as f64) * full as f64).round().min((full - 1) as f64) as u64;
    for (k, off) in ch.offsets.iter().take(bytes).enumerate() {
        let idx = address as usize + *off as usize - 2;
        if idx < 512 {
            uni[idx] = ((raw >> (8 * (bytes - 1 - k))) & 0xFF) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// Tick

pub fn tick(core: &mut Core, dt: f32) {
    let bpm = core.analysis.bpm.max(30.0);
    let target = core.analysis.beat_now();
    // intensity 0 freezes the show: the clock stands still, so every effect stays exactly as
    // it is, and no scene changes. Turning it up again jumps back onto the beat.
    let frozen = core.control.intensity < 0.005;
    core.director.stopped = frozen;
    if !frozen {
        let d = &mut core.director;
        if d.rng.0 == 0 {
            d.rng = Rng(0x5EED_1234_ABCD);
        }
        d.clock += dt as f64 * bpm as f64 / 60.0;
        let diff = target - d.clock;
        if diff.abs() > 2.0 {
            d.clock = target;
        } else {
            d.clock += diff * 0.1;
        }
    }
    // Overall level for the director. The program decides it from the music alone; the
    // intensity fader scales it: what the music wants × the fader (music 100 % at fader 20 %
    // = 20 %, music 50 % at fader 20 % = 10 %; 0 = stop).
    let a = &core.analysis;
    let intensity = core.control.intensity;
    let e = a.energy_mid * 0.6 + a.energy * 0.4;
    let mut auto = 0.1 + 0.9 * e;
    match a.section {
        Section::Drop => auto += 0.2,
        Section::Aufbau => auto += 0.05,
        Section::Breakdown => auto -= 0.2,
        Section::Ruhig => auto -= 0.1,
        Section::Stille => auto *= 0.5,
        Section::Groove => {}
        Section::Intro | Section::Outro => auto -= 0.1,
        Section::Strophe => auto -= 0.05,
        Section::Refrain => auto += 0.15,
        // a short moment of near darkness before the real drop
        Section::FakeDrop => auto *= 0.15,
    }
    let auto = auto.clamp(0.0, 1.0);
    core.director.auto_level = auto;
    if frozen {
        render(core);
        return;
    }
    {
        let d = &mut core.director;
        d.music_level += (auto - d.music_level) * (dt / 1.5).min(1.0);
    }
    let lvl = auto * intensity.clamp(0.0, 1.0);
    let section = a.section;
    let downbeat = a.downbeat;
    {
        let d = &mut core.director;
        if (section.base() == Section::Drop && lvl > d.level) || section == Section::FakeDrop {
            d.level = lvl;
        } else {
            d.level += (lvl - d.level) * (dt / 1.5).min(1.0);
        }
    }
    let clock = core.director.clock;
    let bar = ((clock - downbeat as f64) / 4.0).floor() as i64;
    let bar_start = downbeat as f64 + bar as f64 * 4.0;
    let into_bar = clock - bar_start;
    let new_section = core.director.last_section.is_some() && core.director.last_section != Some(section);
    if bar != core.director.last_bar {
        core.director.last_bar = bar;
        // a bar that "starts" mid-way (beat 1 was just re-detected) is not a real 1: wait
        if into_bar <= 1.5 {
            on_bar(core, bar, bar_start);
        }
    } else if new_section && into_bar <= 1.5 {
        // the analysis needs a moment to see a new section; when it comes right after beat 1,
        // the change still starts exactly on that 1
        on_bar(core, bar, bar_start);
    }
    // locks and empty slots
    let locks = core.control.locks.clone();
    for slot in SlotId::ALL {
        let cur = core.director.slots.get(&slot).and_then(|s| s.cur);
        if let Some(&id) = locks.get(&slot) {
            if cur != Some(id) {
                if let Some(s) = core.show.scene(id).cloned() {
                    let level = core.director.level;
                    let wave = if s.wave == Wave::Auto { auto_wave(s.group, section, level) } else { s.wave };
                    let st = core.director.slots.entry(slot).or_insert_with(SlotState::new);
                    start(st, Some(id), wave, 1.0, Wave::Linear, 1.0, clock);
                }
            }
        } else if cur.is_none() && core.control.auto {
            let empty_since_start = core.director.slots.get(&slot).map(|s| s.history.is_empty()).unwrap_or(true);
            if empty_since_start && slot != SlotId::Effect {
                change_slot(core, slot, Wave::Sine, 2.0, "Start", clock);
            }
        } else if let Some(id) = cur {
            // scene deleted?
            if core.show.scene(id).is_none() {
                let st = core.director.slots.entry(slot).or_insert_with(SlotState::new);
                start(st, None, Wave::Sine, 1.0, Wave::Linear, 1.0, clock);
                st.history.clear();
            }
        }
    }
    render(core);
}

fn render(core: &mut Core) {
    let Core { show, control, programmer, director, live, dmx, dmx_hold, preview_solo, analysis, .. } = core;
    let clock = director.clock;
    let ctx = Ctx { show, clock };
    let mut order: Vec<usize> = (0..show.fixtures.len()).collect();
    order.sort_by(|a, b| {
        let fa = &show.fixtures[*a];
        let fb = &show.fixtures[*b];
        (fa.pos[0], fa.pos[2]).partial_cmp(&(fb.pos[0], fb.pos[2])).unwrap_or(std::cmp::Ordering::Equal)
    });
    let moving: Vec<bool> = show.fixtures.iter().map(|f| show.is_moving(f)).collect();
    let mut values: Vec<Values> = show
        .fixtures
        .iter()
        .map(|f| {
            let prev = live.get(&f.id).copied();
            let mut v = Values { color: [1.0, 1.0, 1.0], zoom: 0.5, focus: 0.5, ..Default::default() };
            if let Some(p) = prev {
                v.pan_deg = p.pan_deg;
                v.tilt_deg = p.tilt_deg;
            } else if let Some(p) = show.points.first() {
                let (pp, tt) = aim(show, f, p.id);
                v.pan_deg = pp;
                v.tilt_deg = tt;
            }
            v
        })
        .collect();

    for slot in SlotId::ALL {
        let Some(st) = director.slots.get(&slot) else { continue };
        let members: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&k| slot.applies(moving[k]) && (!matches!(slot, SlotId::Position | SlotId::Gobo | SlotId::Focus) || moving[k]))
            .collect();
        let n = members.len();
        let t = st.curve.ease(st.progress(clock));
        let cur = st.cur.and_then(|id| show.scene(id));
        let prev = if t < 1.0 { st.prev.and_then(|id| show.scene(id)) } else { None };
        let ids: Vec<u64> = members.iter().map(|&k| show.fixtures[k].id).collect();
        let cur_order = cur.map(|s| shuffled(s, st.cur_seed, &ids)).unwrap_or_default();
        let prev_order = prev.map(|s| shuffled(s, st.prev_seed, &ids)).unwrap_or_default();
        for (i, &k) in members.iter().enumerate() {
            let f = &show.fixtures[k];
            let fb = fallback(slot, &values[k]);
            let c = match cur {
                Some(s) => eval(s, st.cur_wave, st.cur_mult, &ctx, f, cur_order[i], n, st.cur_seed),
                None => fb,
            };
            let c = if let GV::None = c { fb } else { c };
            let g = if t < 1.0 {
                let p = match prev {
                    Some(s) => eval(s, st.prev_wave, st.prev_mult, &ctx, f, prev_order[i], n, st.prev_seed),
                    None => fb,
                };
                let p = if let GV::None = p { fb } else { p };
                blend(p, c, t)
            } else {
                c
            };
            apply(&mut values[k], g);
        }
    }

    // masters
    // held from the screen or from a MIDI pad
    let strobe_hold = control.strobe_hold || control.pad_strobe;
    let random_hold = control.random_strobe_hold || control.pad_random;
    let flash = control.flash || control.pad_flash;
    let blackout = control.blackout || control.pad_blackout;
    // brightness follows the master and the music, never the intensity fader
    let bright = control.master * (0.6 + 0.4 * director.music_level);
    let t_secs = analysis.at.elapsed().as_secs_f64() + analysis.beat_pos * 60.0 / analysis.bpm.max(30.0) as f64;
    for (k, v) in values.iter_mut().enumerate() {
        let f = &show.fixtures[k];
        // a random strobe takes over the dimmer
        if let Some(g) = v.fx_gate {
            v.dimmer = g;
        }
        v.dimmer *= bright;
        // dedicated strobe fixtures only fire when a strobe effect is running
        let is_strobe_unit = show.ty(&f.type_id).map(|t| t.physical.kind == FixtureKind::Strobe).unwrap_or(false);
        if is_strobe_unit && v.strobe <= 0.01 && v.fx_gate.is_none() {
            v.dimmer = 0.0;
        }
        if strobe_hold {
            v.strobe = 0.85;
            v.dimmer = control.master;
        }
        if random_hold && !strobe_hold {
            // about a third of the fixtures flash, 12 random flashes per second
            let step = (t_secs * 12.0).floor() as i64;
            let lit = hash01(f.id, step as u64) < 0.33 && fract(t_secs * 12.0) < 0.5;
            v.strobe = 0.0;
            v.fx_gate = Some(if lit { 1.0 } else { 0.0 });
            v.dimmer = if lit { control.master } else { 0.0 };
        }
        if flash {
            v.dimmer = 1.0;
            v.strobe = 0.0;
            v.color = [1.0, 1.0, 1.0];
        }
        if director.stopped && !strobe_hold && !random_hold {
            // frozen: everything else stays as it is (the clock stands still), but a running
            // strobe would keep flashing on its own, so it stops
            v.strobe = 0.0;
        }
        if blackout || (!preview_solo.is_empty() && !preview_solo.contains(&f.id)) {
            v.dimmer = 0.0;
        }
        // virtual strobe for fixtures without a shutter channel
        let has_shutter = show.mode_of(f).map(|m| m.channels.iter().any(|c| c.attribute.to_lowercase().starts_with("shutter"))).unwrap_or(false);
        if v.strobe > 0.01 && !has_shutter {
            let hz = 2.0 + 13.0 * v.strobe as f64;
            if fract(t_secs * hz) > 0.3 {
                v.dimmer = 0.0;
            }
        }
        // alignment: the live show pauses, only the selected fixtures (driven by the faders) are lit
        if programmer.align && !programmer.solo.contains(&f.id) {
            v.dimmer = 0.0;
            v.strobe = 0.0;
            v.fx_gate = None;
            if let Some(p) = live.get(&f.id) {
                v.pan_deg = p.pan_deg;
                v.tilt_deg = p.tilt_deg;
            }
        }
    }

    // DMX
    let mut out: BTreeMap<u32, [u8; 512]> = BTreeMap::new();
    for (k, f) in show.fixtures.iter().enumerate() {
        let Some(ty) = show.ty(&f.type_id) else { continue };
        let Some(mode) = ty.modes.get(f.mode) else { continue };
        let uni = out.entry(f.universe).or_insert([0u8; 512]);
        let v = &mut values[k];
        for (ci, ch) in mode.channels.iter().enumerate() {
            let val = match programmer.values.get(&(f.id, ci)) {
                Some(pv) => {
                    // reflect manual faders in the 3D view
                    let a = ch.attribute.to_ascii_lowercase();
                    match a.as_str() {
                        "pan" => v.pan_deg = dmx_to_deg(ch, ty.physical.pan_range, *pv),
                        "tilt" => v.tilt_deg = dmx_to_deg(ch, ty.physical.tilt_range, *pv),
                        "dimmer" => v.dimmer = *pv,
                        "zoom" => v.zoom = *pv,
                        _ => {}
                    }
                    *pv
                }
                None => channel_value(ch, mode, ty, v),
            };
            write_channel(uni, f.address, ch, val);
        }
        if let Some(hold) = dmx_hold.get(&f.id) {
            for (i, b) in hold.iter().enumerate() {
                if let Some(x) = uni.get_mut(f.address as usize + i - 1) {
                    *x = *b;
                }
            }
        }
    }
    *dmx = out;
    live.clear();
    for (k, f) in show.fixtures.iter().enumerate() {
        live.insert(f.id, values[k]);
    }
}

pub fn spawn(shared: Shared) {
    std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let mut last = Instant::now();
            loop {
                let now = Instant::now();
                let dt = (now - last).as_secs_f32().min(0.2);
                last = now;
                {
                    let mut c = lock(&shared);
                    tick(&mut c, dt);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        })
        .expect("engine thread");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run the engine for `bars` bars of simulated music at 50 Hz and collect the max strobe /
    /// prism / dimmer seen and the scene names that were active.
    fn simulate(core: &mut Core, bars: u32, section: Section, energy: f32) -> (f32, f32, f32, Vec<String>) {
        core.analysis.bpm = 128.0;
        core.analysis.section = section;
        core.analysis.energy = energy;
        core.analysis.energy_mid = energy;
        core.analysis.energy_long = energy;
        core.analysis.mood = if energy > 0.7 { Mood::Euphorisch } else { Mood::Groovy };
        let dt = 0.02f32;
        let steps = (bars as f32 * 4.0 * 60.0 / 128.0 / dt) as usize;
        let (mut strobe, mut prism, mut dim) = (0.0f32, 0.0f32, 0.0f32);
        let mut names = vec![];
        for _ in 0..steps {
            core.analysis.beat_pos += (dt * 128.0 / 60.0) as f64;
            core.analysis.at = Instant::now();
            tick(core, dt);
            for v in core.live.values() {
                strobe = strobe.max(v.strobe);
                prism = prism.max(v.prism);
                dim = dim.max(v.dimmer);
            }
            for st in core.director.slots.values() {
                if let Some(s) = st.cur.and_then(|id| core.show.scene(id)) {
                    if !names.contains(&s.name) {
                        names.push(s.name.clone());
                    }
                }
            }
        }
        (strobe, prism, dim, names)
    }

    #[test]
    fn intensity_zero_freezes_everything() {
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 0.8;
        simulate(&mut core, 8, Section::Groove, 0.6);
        let snap = |core: &Core| {
            let mut v: Vec<(u64, [f32; 6])> =
                core.live.iter().map(|(id, v)| (*id, [v.dimmer, v.pan_deg, v.tilt_deg, v.color[0], v.color[1], v.color[2]])).collect();
            v.sort_by_key(|x| x.0);
            v
        };
        core.control.intensity = 0.0;
        simulate(&mut core, 1, Section::Groove, 0.6);
        let frozen = snap(&core);
        let scenes: Vec<_> = core.director.slots.iter().map(|(k, s)| (*k, s.cur)).collect();
        // the music keeps going and even changes, the lights do not
        let (strobe, _, dim, _) = simulate(&mut core, 16, Section::Drop, 0.95);
        assert_eq!(snap(&core), frozen, "the show must stand still at intensity 0");
        assert!(dim > 0.05, "frozen lights stay on, the intensity fader is no dimmer");
        assert_eq!(strobe, 0.0);
        for (k, cur) in scenes {
            assert_eq!(core.director.slots[&k].cur, cur, "no scene changes while frozen");
        }
        // and it goes on again
        core.control.intensity = 0.8;
        simulate(&mut core, 2, Section::Drop, 0.95);
        assert_ne!(snap(&core), frozen);
    }

    #[test]
    fn intensity_does_not_dim() {
        let run = |i: f32| {
            let mut core = Core::new(crate::library::demo_show());
            core.control.intensity = i;
            let lock = core.show.scenes.iter().find(|s| s.name == "Volle Helligkeit").unwrap().id;
            core.control.locks.insert(SlotId::DimMoving, lock);
            core.control.locks.insert(SlotId::DimStatic, lock);
            simulate(&mut core, 4, Section::Groove, 0.6).2
        };
        let (low, high) = (run(0.15), run(1.0));
        assert!((low - high).abs() < 0.01, "dimmer {low} at 15 % vs {high} at 100 %");
    }

    #[test]
    fn calm_music_low_intensity_has_no_strobe() {
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 0.3;
        let (strobe, _, dim, names) = simulate(&mut core, 48, Section::Groove, 0.35);
        eprintln!("calm: {names:?}");
        assert!(dim > 0.05, "lights should be on");
        assert!(strobe < 0.01, "no strobe expected at low intensity, got {strobe}");
    }

    #[test]
    fn intensity_scales_what_the_music_wants() {
        // full fader, calm music: the program stays calm by itself
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 1.0;
        let (strobe, _, dim, _) = simulate(&mut core, 24, Section::Groove, 0.3);
        assert!(dim > 0.05);
        assert!(strobe < 0.01, "calm music must not strobe even at 100 %");
        assert!(core.director.level < 0.6, "level {} should follow the calm music", core.director.level);
        let calm_full = core.director.level;
        // the same calm music at 20 %: a fifth of it
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 0.2;
        simulate(&mut core, 24, Section::Groove, 0.3);
        let want = core.director.auto_level * 0.2;
        assert!((core.director.level - want).abs() < 0.02, "level {} should be music {} × 20 %", core.director.level, core.director.auto_level);
        assert!((core.director.level - calm_full * 0.2).abs() < 0.03);
        // big drop (music wants ~100 %) at 40 %: 40 %
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 0.4;
        simulate(&mut core, 16, Section::Drop, 0.95);
        assert!(core.director.auto_level > 0.9);
        assert!((core.director.level - core.director.auto_level * 0.4).abs() < 0.02, "level {}", core.director.level);
    }

    #[test]
    fn scene_changes_land_on_beat_one_of_the_phrase() {
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 1.0;
        core.analysis.downbeat = 1; // the 1 is on beat 1 of the clock, not 0
        core.analysis.phrase_bar = 3; // phrases start at bar 3, 11, 19...
        simulate(&mut core, 8, Section::Groove, 0.55);
        let mut starts = vec![];
        for _ in 0..40 {
            simulate(&mut core, 2, Section::Groove, 0.55);
            let st = &core.director.slots[&SlotId::DimMoving];
            if st.history.len() > 1 && !starts.contains(&st.trans_start) {
                starts.push(st.trans_start);
            }
        }
        assert!(starts.len() >= 3, "expected several phrase changes, got {starts:?}");
        for t in starts {
            let rel = (t - 1.0) / 4.0;
            assert!((rel - rel.round()).abs() < 1e-9, "change at {t} is not on a beat 1");
            let bar = rel.round() as i64;
            assert_eq!((bar - 3).rem_euclid(4), 0, "change in bar {bar} is off the 4/8 grid");
        }
    }

    #[test]
    fn full_intensity_drop_uses_effects() {
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 1.0;
        simulate(&mut core, 16, Section::Groove, 0.6);
        let (strobe, prism, dim, names) = simulate(&mut core, 48, Section::Drop, 0.95);
        eprintln!("drop: {names:?} level {:.2}", core.director.level);
        assert!(dim > 0.5);
        assert!(core.director.level > 0.8);
        assert!(strobe > 0.01 || prism > 0.5, "expected strobe or prism in a full drop");
    }

    #[test]
    fn random_strobe_flashes_different_fixtures() {
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 1.0;
        let rs = core.show.scenes.iter().find(|s| s.pattern == Pattern::FxStrobeRandom).unwrap().id;
        core.control.locks.insert(SlotId::Effect, rs);
        // per step: which fixtures were lit
        let mut patterns: Vec<Vec<u64>> = vec![];
        for _ in 0..200 {
            core.analysis.beat_pos += 0.02 * 128.0 / 60.0;
            core.analysis.at = Instant::now();
            core.analysis.bpm = 128.0;
            tick(&mut core, 0.02);
            let mut lit: Vec<u64> = core.live.iter().filter(|(_, v)| v.dimmer > 0.3).map(|(id, _)| *id).collect();
            lit.sort();
            if !lit.is_empty() && lit.len() < core.show.fixtures.len() && !patterns.contains(&lit) {
                patterns.push(lit);
            }
        }
        assert!(patterns.len() >= 5, "random strobe should light changing groups of fixtures, got {patterns:?}");
    }

    #[test]
    fn randomness_shuffles_the_order() {
        let s = Scene { id: 7, random: 1.0, ..Default::default() };
        let ids: Vec<u64> = (1..=12).collect();
        let a = shuffled(&s, 1, &ids);
        let b = shuffled(&s, 2, &ids);
        let mut sorted = a.clone();
        sorted.sort();
        assert_eq!(sorted, (0..12).collect::<Vec<_>>(), "a permutation");
        assert_ne!(a, (0..12).collect::<Vec<_>>());
        assert_ne!(a, b, "a new order each time the scene starts");
        let calm = Scene { random: 0.0, ..s };
        assert_eq!(shuffled(&calm, 1, &ids), (0..12).collect::<Vec<_>>());
    }

    #[test]
    fn alignment_pauses_the_show() {
        let mut core = Core::new(crate::library::demo_show());
        core.control.intensity = 1.0;
        simulate(&mut core, 4, Section::Drop, 0.9);
        let heads: Vec<u64> = core.show.fixtures.iter().filter(|f| core.show.is_moving(f)).map(|f| f.id).take(2).collect();
        core.programmer.align = true;
        core.programmer.solo = heads.clone();
        for fid in &heads {
            let f = core.show.fixtures.iter().find(|f| f.id == *fid).unwrap().clone();
            let ty = core.show.ty(&f.type_id).unwrap().clone();
            let mode = ty.modes[f.mode].clone();
            let v = Values { dimmer: 1.0, color: [1.0, 1.0, 1.0], ..Default::default() };
            for (ci, ch) in mode.channels.iter().enumerate() {
                core.programmer.values.insert((*fid, ci), channel_value(ch, &mode, &ty, &v));
            }
        }
        simulate(&mut core, 2, Section::Drop, 0.9);
        for f in &core.show.fixtures {
            let v = core.live[&f.id];
            if heads.contains(&f.id) {
                assert!(v.dimmer > 0.99, "{} should be full", f.name);
            } else {
                assert_eq!(v.dimmer, 0.0, "{} should be dark while aligning", f.name);
            }
        }
    }
}
