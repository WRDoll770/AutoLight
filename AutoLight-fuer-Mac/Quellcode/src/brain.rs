//! A tiny neural network ("KI-Modell") that runs live next to the hand-written analysis and
//! learns the person's own idea of song sections.
//!
//! It sees 16 numbers that the analysis already computes about 11 times a second (energy now,
//! over the last seconds and over the last minute, bass, highs, rhythmic density, kick present,
//! slopes...) and answers which section the music is in. It starts empty: every time the
//! person presses "Das ist gerade: Drop" (or another section), the last seconds of music become
//! examples and the network trains on them in the background. Once it knows at least two
//! sections and is sure, its answer replaces the built-in rules; for sections it has never
//! been shown, the rules stay in charge. About 300 weights, microseconds per answer.

use crate::model::Section;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Number of input features.
pub const NF: usize = 16;
/// What each input means (in the order audio.rs fills them), all roughly 0..1. Shown to an
/// outside AI that labels songs over MCP.
pub const FEATURE_NAMES: [&str; NF] = [
    "energie_jetzt",
    "energie_letzte_sekunden",
    "energie_letzte_minute",
    "energie_ueber_schnitt (0.5 = wie sonst)",
    "bass",
    "bass_langzeit",
    "bass_rueckkehr (Bass jetzt / sonst)",
    "hoehen_steigen (Riser)",
    "hoehen",
    "rhythmus_dichte",
    "kick_da",
    "bass_fehlte_vorher",
    "energie_steigung (0.5 = gleich)",
    "hoehen_steigung (0.5 = gleich)",
    "helligkeit_klang",
    "lautstaerke",
];
const H: usize = 12;
pub const K: usize = 10;
/// The sections the model can learn (silence is always detected by the rules). New sections are
/// only ever added at the end, so examples saved by older versions keep their meaning.
pub const CLASSES: [Section; K] = [
    Section::Ruhig,
    Section::Groove,
    Section::Aufbau,
    Section::Drop,
    Section::Breakdown,
    Section::Intro,
    Section::Strophe,
    Section::FakeDrop,
    Section::Refrain,
    Section::Outro,
];
/// Room for examples. Training takes the same number of steps however many there are, so this
/// only bounds the model file (about 20 MB when full).
const MAX_EXAMPLES: usize = 100_000;
/// A song is thinned out to no fewer examples than this.
const MIN_PER_SONG: usize = 300;

pub fn class_index(s: Section) -> Option<usize> {
    CLASSES.iter().position(|c| *c == s)
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Example {
    pub x: Vec<f32>,
    pub y: u8,
    /// where it came from: 0 = a button press while playing live, otherwise a training song's id
    #[serde(default)]
    pub src: u64,
    /// labelled by an outside AI (over MCP), not by the person
    #[serde(default)]
    pub ai: bool,
}

/// The one model of this app, shared by the live analysis and the song trainer.
pub fn global() -> &'static std::sync::Mutex<Brain> {
    static B: std::sync::OnceLock<std::sync::Mutex<Brain>> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        let path = Brain::path();
        // no training on this computer yet: start with the trained model AutoLight ships with
        let first = !path.exists() && !read_only();
        std::sync::Mutex::new(first.then(Brain::starter).flatten().unwrap_or_else(|| Brain::load(&path)))
    })
}

static READ_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Screenshot runs must not write the person's model or song list.
pub fn set_read_only() {
    READ_ONLY.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn read_only() -> bool {
    READ_ONLY.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn lock_global() -> std::sync::MutexGuard<'static, Brain> {
    global().lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Brain {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    pub data: Vec<Example>,
    /// how often the person taught it
    pub labels: u32,
    /// of the corrections that came while it was already active: how many it had right
    pub hits: u32,
    pub tested: u32,
    #[serde(skip)]
    pub steps_left: u32,
    #[serde(skip)]
    smooth: [f32; K],
    #[serde(skip)]
    current: Option<usize>,
    #[serde(skip)]
    rng: u64,
    #[serde(skip)]
    pub dirty: bool,
    #[serde(skip)]
    cnt: [u32; K],
}

impl Default for Brain {
    fn default() -> Self {
        Brain::new()
    }
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32) / (1u64 << 24) as f32
}

impl Brain {
    pub fn new() -> Brain {
        let mut rng = 0x00C0_FFEE_1234u64;
        let mut init = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| (lcg(&mut rng) - 0.5) * 2.0 * scale).collect() };
        Brain {
            w1: init(H * NF, 0.5),
            b1: vec![0.0; H],
            w2: init(K * H, 0.5),
            b2: vec![0.0; K],
            data: vec![],
            labels: 0,
            hits: 0,
            tested: 0,
            steps_left: 0,
            smooth: [0.0; K],
            current: None,
            rng: 0x5EED,
            dirty: false,
            cnt: [0; K],
        }
    }

    /// Over the limit: thin out evenly (every other example of the song with the most), first
    /// the songs an outside AI labelled, then the person's songs; the person's live button
    /// presses go last, oldest first. Nothing the person taught makes room for an AI's labels.
    fn make_room(&mut self) {
        while self.data.len() > MAX_EXAMPLES {
            let mut per: std::collections::HashMap<(bool, u64), usize> = std::collections::HashMap::new();
            for e in self.data.iter().filter(|e| e.src != 0) {
                *per.entry((e.ai, e.src)).or_default() += 1;
            }
            let pick = |ai: bool| per.iter().filter(|((a, _), n)| *a == ai && **n > MIN_PER_SONG).max_by_key(|(_, n)| **n).map(|(k, _)| *k);
            if let Some((ai, src)) = pick(true).or_else(|| pick(false)) {
                let mut i = 0usize;
                self.data.retain(|e| {
                    if e.src != src || e.ai != ai {
                        return true;
                    }
                    i += 1;
                    i % 2 == 1
                });
            } else if let Some(first) = self.data.iter().position(|e| e.src == 0) {
                let n = (self.data.len() - MAX_EXAMPLES).min(self.data.iter().filter(|e| e.src == 0).count());
                let mut gone = 0;
                let mut i = 0usize;
                self.data.retain(|e| {
                    i += 1;
                    if i > first && e.src == 0 && gone < n {
                        gone += 1;
                        false
                    } else {
                        true
                    }
                });
                if gone == 0 {
                    break;
                }
            } else {
                let n = self.data.len() - MAX_EXAMPLES;
                self.data.drain(0..n);
            }
        }
    }

    fn recount(&mut self) {
        let mut c = [0u32; K];
        for e in &self.data {
            if (e.y as usize) < K && e.x.len() == NF {
                c[e.y as usize] += 1;
            }
        }
        self.cnt = c;
    }

    pub fn path() -> PathBuf {
        crate::app::data_dir().join("ki_modell.json")
    }

    /// The trained model AutoLight ships with.
    pub fn starter() -> Option<Brain> {
        Some(Brain::checked(serde_json::from_str(&crate::transfer::starter("ki_modell.json")?).ok()?))
    }

    pub fn load(path: &Path) -> Brain {
        Brain::checked(std::fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default())
    }

    fn checked(mut b: Brain) -> Brain {
        if b.w1.len() != H * NF || b.b1.len() != H {
            b = Brain::new();
        }
        // a model saved with fewer sections: keep what it learned, add outputs for the new ones
        let old_k = b.b2.len();
        if b.w2.len() != old_k * H || old_k > K {
            let fresh = Brain::new();
            b.w1 = fresh.w1;
            b.b1 = fresh.b1;
            b.w2 = fresh.w2;
            b.b2 = fresh.b2;
            b.steps_left = 80_000;
        } else if old_k < K {
            let fresh = Brain::new();
            b.w2.extend_from_slice(&fresh.w2[old_k * H..]);
            b.b2.extend_from_slice(&fresh.b2[old_k..]);
            b.steps_left = 40_000;
        }
        b.data.retain(|e| (e.y as usize) < K && e.x.len() == NF);
        b.rng = 0x5EED;
        b.recount();
        b
    }

    pub fn save(&mut self, path: &Path) {
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(s) = serde_json::to_string(self) {
            let tmp = path.with_extension("tmp");
            if std::fs::write(&tmp, s).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
        self.dirty = false;
    }

    pub fn reset(&mut self) {
        *self = Brain::new();
        self.dirty = true;
    }

    /// Examples per section (same order as `CLASSES`).
    pub fn counts(&self) -> [u32; K] {
        self.cnt
    }

    /// The model is used once it knows at least two sections.
    pub fn ready(&self) -> bool {
        self.counts().iter().filter(|c| **c > 0).count() >= 2
    }

    fn forward(&self, x: &[f32]) -> ([f32; H], [f32; K]) {
        let mut h = [0.0f32; H];
        for j in 0..H {
            let mut s = self.b1[j];
            for i in 0..NF {
                s += self.w1[j * NF + i] * x[i];
            }
            h[j] = s.tanh();
        }
        let mut z = [0.0f32; K];
        for k in 0..K {
            let mut s = self.b2[k];
            for j in 0..H {
                s += self.w2[k * H + j] * h[j];
            }
            z[k] = s;
        }
        // only sections it has seen can be answered
        let counts = self.counts();
        let m = z.iter().enumerate().filter(|(k, _)| counts[*k] > 0).map(|(_, v)| *v).fold(f32::MIN, f32::max);
        let mut p = [0.0f32; K];
        let mut sum = 0.0;
        for k in 0..K {
            if counts[k] > 0 {
                p[k] = (z[k] - m).exp();
                sum += p[k];
            }
        }
        if sum > 0.0 {
            for v in &mut p {
                *v /= sum;
            }
        }
        (h, p)
    }

    /// The person says the music of the last seconds (`recent` feature vectors) is `section`.
    pub fn teach(&mut self, recent: &[[f32; NF]], section: Section) {
        let Some(y) = class_index(section) else { return };
        if self.ready() {
            if let Some(cur) = self.current {
                self.tested += 1;
                if cur == y {
                    self.hits += 1;
                }
            }
        }
        for x in recent {
            self.data.push(Example { x: x.to_vec(), y: y as u8, src: 0, ai: false });
        }
        self.make_room();
        self.recount();
        self.labels += 1;
        self.steps_left = 40_000;
        // switch at once to what it was just told
        self.smooth = [0.0; K];
        self.smooth[y] = 1.0;
        self.current = Some(y);
        self.dirty = true;
    }

    /// A whole corrected song: its examples replace whatever this song taught before. `ai`: an
    /// outside AI labelled it, not the person.
    pub fn teach_song(&mut self, src: u64, examples: &[([f32; NF], Section)], ai: bool) {
        self.data.retain(|e| e.src != src);
        for (x, s) in examples {
            if let Some(y) = class_index(*s) {
                self.data.push(Example { x: x.to_vec(), y: y as u8, src, ai });
            }
        }
        self.make_room();
        self.recount();
        self.labels += 1;
        self.steps_left = 80_000;
        self.dirty = true;
    }

    /// Forget what one song taught.
    pub fn forget_song(&mut self, src: u64) {
        let before = self.data.len();
        self.data.retain(|e| e.src != src);
        if self.data.len() != before {
            self.recount();
            self.steps_left = 40_000;
            self.dirty = true;
        }
    }

    /// A few training steps (class-balanced stochastic gradient descent). Returns true while
    /// there is training left to do.
    pub fn train(&mut self, steps: u32) -> bool {
        if self.steps_left == 0 || self.data.is_empty() {
            return false;
        }
        let mut by_class: Vec<Vec<usize>> = vec![vec![]; K];
        for (i, e) in self.data.iter().enumerate() {
            by_class[e.y as usize].push(i);
        }
        let known: Vec<usize> = (0..K).filter(|k| !by_class[*k].is_empty()).collect();
        if known.len() < 2 {
            self.steps_left = 0;
            return false;
        }
        let n = steps.min(self.steps_left);
        let lr = 0.03f32;
        let decay = 1e-4f32;
        for _ in 0..n {
            let c = known[((lcg(&mut self.rng) * known.len() as f32) as usize).min(known.len() - 1)];
            let list = &by_class[c];
            let idx = list[((lcg(&mut self.rng) * list.len() as f32) as usize).min(list.len() - 1)];
            let x: Vec<f32> = self.data[idx].x.clone();
            let (h, p) = self.forward(&x);
            // output gradient of cross-entropy
            let mut dz = p;
            dz[c] -= 1.0;
            let mut dh = [0.0f32; H];
            for k in 0..K {
                if known.contains(&k) {
                    for j in 0..H {
                        dh[j] += dz[k] * self.w2[k * H + j];
                        self.w2[k * H + j] -= lr * (dz[k] * h[j] + decay * self.w2[k * H + j]);
                    }
                    self.b2[k] -= lr * dz[k];
                }
            }
            for j in 0..H {
                let g = dh[j] * (1.0 - h[j] * h[j]);
                for i in 0..NF {
                    self.w1[j * NF + i] -= lr * (g * x[i] + decay * self.w1[j * NF + i]);
                }
                self.b1[j] -= lr * g;
            }
        }
        self.steps_left -= n;
        if self.steps_left == 0 {
            self.dirty = true;
        }
        self.steps_left > 0
    }

    /// Feed the newest features (about 11 times a second); returns the model's current answer
    /// and how sure it is, with about a second of smoothing and some hysteresis.
    pub fn observe(&mut self, x: &[f32; NF]) -> Option<(Section, f32)> {
        if !self.ready() {
            self.current = None;
            return None;
        }
        let (_, p) = self.forward(x);
        for k in 0..K {
            self.smooth[k] += (p[k] - self.smooth[k]) * 0.1;
        }
        let best = (0..K).max_by(|a, b| self.smooth[*a].partial_cmp(&self.smooth[*b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0);
        match self.current {
            Some(c) if c != best && self.smooth[best] < self.smooth[c] + 0.15 => {}
            _ => {
                if self.smooth[best] > 0.5 || self.current.is_none() {
                    self.current = Some(best);
                }
            }
        }
        self.current.map(|c| (CLASSES[c], self.smooth[c]))
    }

    /// Combine the rules' answer with the model's: the model wins when it is sure, unless the
    /// rules see silence or a section the model has never been taught.
    pub fn decide(&self, rules: Section, model: Option<(Section, f32)>) -> Section {
        let Some((s, conf)) = model else { return rules };
        // silence and the moment of a fake drop are too short for the smoothed model to see
        if matches!(rules, Section::Stille | Section::FakeDrop) || conf < 0.55 {
            return rules;
        }
        let counts = self.counts();
        match class_index(rules) {
            // a section it was never shown: only overrule the rules when very sure (that is
            // when the person has taught it to call this music something else)
            Some(k) if counts[k] == 0 && conf < 0.85 => rules,
            _ => s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Full: an outside AI's songs are thinned out evenly first; the person's songs and live
    /// button presses stay.
    #[test]
    fn full_model_keeps_what_the_person_taught() {
        let mut b = Brain::new();
        let x = [[0.5f32; NF]; 1];
        for _ in 0..1000 {
            b.teach(&x, Section::Ruhig);
        }
        let person: Vec<([f32; NF], Section)> = (0..5000).map(|i| ([i as f32 / 5000.0; NF], Section::Drop)).collect();
        b.teach_song(7, &person, false);
        let ai: Vec<([f32; NF], Section)> = (0..40_000).map(|i| ([i as f32 / 40_000.0; NF], Section::Aufbau)).collect();
        for src in 100..103 {
            b.teach_song(src, &ai, true);
        }
        assert!(b.data.len() <= MAX_EXAMPLES);
        let n = |f: &dyn Fn(&Example) -> bool| b.data.iter().filter(|e| f(e)).count();
        assert_eq!(n(&|e| e.src == 0), 1000);
        assert_eq!(n(&|e| e.src == 7), 5000);
        // the AI songs were halved, not dropped: each keeps an even spread
        for src in 100..103 {
            let c = n(&|e| e.src == src);
            assert!(c >= 10_000, "{src}: {c}");
        }
        let kept: Vec<f32> = b.data.iter().filter(|e| e.src == 100).map(|e| e.x[0]).collect();
        assert!(kept.first().unwrap() < &0.01 && kept.last().unwrap() > &0.99);
    }
    use crate::audio::{Analyzer, Demo};

    fn demo_truth(bar: i64) -> Section {
        match bar.rem_euclid(64) {
            16..=23 => Section::Breakdown,
            24..=31 => Section::Aufbau,
            32..=47 => Section::Drop,
            _ => Section::Groove,
        }
    }

    /// Teach it the demo's sections a few times during the first pass, then check how often it
    /// names the right section during the second pass.
    #[test]
    fn learns_the_sections_from_a_few_corrections() {
        let (acc, rules, _) = run_teaching(demo_truth);
        assert!(acc > 0.85, "model accuracy {acc}");
        assert!(acc + 0.02 >= rules, "the model must not make things worse ({acc} vs {rules})");
    }

    /// The person hears the demo's breakdown as "Ruhig" (calm) rather than a breakdown: after
    /// being told once, the model follows them where the rules can't.
    #[test]
    fn follows_the_persons_own_idea() {
        let person = |bar: i64| match demo_truth(bar) {
            Section::Breakdown => Section::Ruhig,
            s => s,
        };
        let (acc, rules, _) = run_teaching(person);
        assert!(acc > 0.85, "model follows the person: {acc}");
        // the breakdown is about a tenth of the song: that's what the rules get wrong
        assert!(acc >= rules + 0.08, "the model should beat the rules here ({acc} vs {rules})");
    }

    /// Play the demo twice; in the first pass the person presses the button for `person(bar)`
    /// once in each part. Returns (model+rules accuracy, rules-only accuracy, examples) against
    /// `person` over the second pass.
    fn run_teaching(person: impl Fn(i64) -> Section) -> (f32, f32, usize) {
        let sr = 44100.0;
        let mut demo = Demo::new(sr);
        let mut an = Analyzer::new(sr);
        let mut brain = Brain::new();
        let truth = |bar: i64| person(bar);
        // the person presses a button once in the middle of each part
        let teach_bars = [12i64, 20, 29, 40, 56];
        let mut taught = vec![];
        let (mut n, mut ok, mut rules_ok) = (0u32, 0u32, 0u32);
        let mut last_seq = 0;
        let mut guess = None;
        for _ in 0..(sr * 248.0) as usize {
            let beat = demo.beat();
            let bar = (beat / 4.0).floor() as i64;
            let snap = an.push(demo.sample());
            if an.feature_seq != last_seq {
                last_seq = an.feature_seq;
                guess = brain.observe(&an.features);
                if bar < 64 && teach_bars.contains(&bar) && !taught.contains(&bar) && (beat / 4.0).fract() > 0.9 {
                    taught.push(bar);
                    brain.teach(&an.recent_features(4.0), truth(bar));
                    while brain.train(5000) {}
                }
            }
            if bar >= 66 {
                if let Some(s) = &snap {
                    // skip the first 2 bars of each part (both need a moment to notice)
                    let r = bar.rem_euclid(64);
                    let start = [0i64, 16, 24, 32, 48].iter().copied().filter(|b| *b <= r).max().unwrap_or(0);
                    if r - start >= 2 {
                        n += 1;
                        if brain.decide(s.section, guess) == truth(bar) {
                            ok += 1;
                        }
                        if s.section == truth(bar) {
                            rules_ok += 1;
                        }
                    }
                }
            }
        }
        let acc = ok as f32 / n.max(1) as f32;
        let rules = rules_ok as f32 / n.max(1) as f32;
        eprintln!("model+rules {:.0} %, rules alone {:.0} %, examples {}", acc * 100.0, rules * 100.0, brain.data.len());
        assert_eq!(taught.len(), teach_bars.len());
        (acc, rules, brain.data.len())
    }
}
