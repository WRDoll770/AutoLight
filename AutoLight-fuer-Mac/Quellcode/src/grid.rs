//! The second kind of training: the beat grid. On a training song the person moves the grid the
//! analysis found (tempo, where the beats sit, where beat 1 is) until it is right. From all songs
//! corrected this way AutoLight learns three things and uses them live and in every analysis:
//!
//! * the tempo range the person's music is in (so a 174 BPM track isn't heard as 87),
//! * a constant beat offset in milliseconds (so the lights hit exactly on the kick),
//! * how much each clue (sound changes, crash, kick, snare/clap) says "this is beat 1".

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Clues for beat 1, summed over the recent beats for one candidate position:
/// change on 1, crash on 1, kick on 1, snare on 1, change on 3, snare on 3, snare on 2 and 4.
pub const NM: usize = 7;
pub const DEFAULT_METER_W: [f32; NM] = [1.0, 0.35, 0.15, -0.3, 0.2, -0.3, 0.55];

/// Clues for the start of an 8-bar phrase, summed over the recent bars for one candidate start:
/// for each of (sound change from the bar before, crash/change on its beat 1, a section change
/// the analysis noticed) whether that bar is bar 1, bar 5 or bar 3/7 of the candidate's phrase.
pub const NP: usize = 9;
/// The built-in phrase clue weights (what the phrase estimate did before it could learn).
pub const DEFAULT_PHRASE_W: [f32; NP] = [1.0, 0.45, 0.12, 0.3, 0.135, 0.036, 3.0, 1.35, 0.36];

/// A song teaches the beat offset only when at least this share of the analysis' beats sat on
/// its grid.
pub const OFFSET_MIN_ON_BEAT: f32 = 0.5;

fn default_phrase_w() -> [f32; NP] {
    DEFAULT_PHRASE_W
}

/// What the analysis uses from the grid training.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Learned {
    pub meter_w: [f32; NM],
    pub tempo_lo: f32,
    pub tempo_hi: f32,
    pub tempo_center: f32,
    /// the true beat comes this many ms after the analysis' own beat
    pub offset_ms: f32,
    /// how much each clue says "a phrase starts here"
    #[serde(default = "default_phrase_w")]
    pub phrase_w: [f32; NP],
}

impl Default for Learned {
    fn default() -> Self {
        Learned { meter_w: DEFAULT_METER_W, tempo_lo: 78.0, tempo_hi: 185.0, tempo_center: 122.0, offset_ms: 0.0, phrase_w: DEFAULT_PHRASE_W }
    }
}

impl Learned {
    /// Bring a tempo into the learned range (by doubling or halving).
    pub fn fold(&self, mut bpm: f32) -> f32 {
        if !(bpm > 1.0) {
            return bpm;
        }
        let (lo, hi) = (self.tempo_lo, self.tempo_hi.max(self.tempo_lo * 2.0));
        while bpm < lo {
            bpm *= 2.0;
        }
        while bpm > hi {
            bpm /= 2.0;
        }
        bpm
    }
}

/// A grid the person set: constant tempo, and the time of one beat 1.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Grid {
    pub bpm: f64,
    pub t0: f64,
}

impl Grid {
    pub fn beat_len(&self) -> f64 {
        60.0 / self.bpm.max(1.0)
    }

    pub fn bar_len(&self) -> f64 {
        4.0 * self.beat_len()
    }

    /// Beat number (0 = the beat at t0) at time t, fractional.
    pub fn beat_at(&self, t: f64) -> f64 {
        (t - self.t0) / self.beat_len()
    }

    /// Bar starts from 0 s to `duration` (a partial first bar starts at 0).
    pub fn bar_times(&self, duration: f64) -> Vec<f32> {
        let bar = self.bar_len();
        let first = self.t0.rem_euclid(bar);
        let mut v = vec![];
        if first > 0.05 {
            v.push(0.0);
        }
        let mut t = first;
        while t < duration {
            v.push(t as f32);
            t += bar;
        }
        if v.is_empty() {
            v.push(0.0);
        }
        v
    }

    /// Another tempo, with the beat 1 nearest before `around` (s) staying where it is.
    pub fn with_bpm(self, bpm: f64, around: f64) -> Grid {
        let k = (self.beat_at(around) / 4.0).floor() * 4.0;
        let tp = self.t0 + k * self.beat_len();
        let mut n = Grid { bpm: bpm.clamp(40.0, 240.0), t0: 0.0 };
        n.t0 = tp - k * n.beat_len();
        n
    }

    /// Keep t0 near the start of the song.
    pub fn normalized(mut self) -> Grid {
        self.bpm = self.bpm.clamp(40.0, 240.0);
        self.t0 = self.t0.rem_euclid(self.bar_len());
        self
    }
}

/// A beat the analysis placed: its time, its own running number, and where in the bar the
/// analysis thought it was (0 = beat 1).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BeatMark {
    pub t: f32,
    pub idx: i64,
    pub slot: u8,
}

/// The beat-1 clues at one moment: for the beat `idx` (at time `t`), the clue sums for each of
/// the four candidates "beats with number ≡ p (mod 4) are beat 1".
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeterSample {
    pub t: f32,
    pub idx: i64,
    pub phi: [[f32; NM]; 4],
}

impl MeterSample {
    /// Which candidate is right under `grid`.
    pub fn truth(&self, grid: &Grid) -> usize {
        let k = grid.beat_at(self.t as f64).round() as i64;
        (self.idx - k.rem_euclid(4)).rem_euclid(4) as usize
    }
}

/// The phrase clues at one bar: `bar` is the analysis' own number of the newest complete bar,
/// whose beat 1 was at `t`; `phi[q]` are the clue sums for "phrases start at bars ≡ q (mod 8)".
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhraseSample {
    pub t: f32,
    pub bar: i64,
    pub phi: [[f32; NP]; 8],
}

impl PhraseSample {
    /// Which candidate is right, given the song's grid and the times phrases really start. None
    /// when the analysis had beat 1 wrong here (its bars aren't the grid's bars) or no phrase
    /// start is near.
    pub fn truth(&self, grid: &Grid, starts: &[f32]) -> Option<usize> {
        let pos = grid.beat_at(self.t as f64) / 4.0;
        let g = pos.round();
        if (pos - g).abs() > 0.125 {
            return None;
        }
        let g = g as i64;
        // the known starts nearby vote for where phrases lie (mod 8), nearer ones count more: a
        // single change off the phrase grid (a one-bar fake drop, say) can't move it
        let mut votes = [0.0f32; 8];
        for s in starts {
            let p = (grid.beat_at(*s as f64) / 4.0).round() as i64;
            let d = (p - g).abs();
            if d <= 32 {
                votes[p.rem_euclid(8) as usize] += 1.0 / (1.0 + d as f32 / 8.0);
            }
        }
        let (r, best) = votes.iter().enumerate().fold((0usize, 0.0f32), |a, (i, v)| if *v > a.1 { (i, *v) } else { a });
        if best <= 0.0 {
            return None;
        }
        Some((self.bar - g + r as i64).rem_euclid(8) as usize)
    }
}

/// The candidate whose clues, weighted with `w`, sum highest.
pub fn pick_of<const N: usize, const C: usize>(w: &[f32; N], phi: &[[f32; N]; C]) -> usize {
    let s = |p: usize| (0..N).map(|i| w[i] * phi[p][i]).sum::<f32>();
    (0..C).max_by(|a, b| s(*a).partial_cmp(&s(*b)).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0)
}

/// Learn clue weights: softmax regression over the candidates, pulled towards the built-in
/// weights, and never worse than them on the examples. Returns (weights, share right with the
/// built-in weights, share right with the learned ones).
pub fn fit_clues<const N: usize, const C: usize>(data: &[(&[[f32; N]; C], usize)], built_in: [f32; N]) -> ([f32; N], f32, f32) {
    let acc = |w: &[f32; N]| -> f32 {
        if data.is_empty() {
            return 0.0;
        }
        data.iter().filter(|(phi, y)| pick_of(w, phi) == *y).count() as f32 / data.len() as f32
    };
    let before = acc(&built_in);
    let mut w = built_in;
    if !data.is_empty() {
        let (lr, pull, temp) = (0.05f32, 0.002f32, 4.0f32);
        for _ in 0..300 {
            let mut g = [0.0f32; N];
            for (phi, y) in data {
                let z: [f32; C] = std::array::from_fn(|p| temp * (0..N).map(|i| w[i] * phi[p][i]).sum::<f32>());
                let m = z.iter().cloned().fold(f32::MIN, f32::max);
                let e: [f32; C] = std::array::from_fn(|p| (z[p] - m).exp());
                let sum: f32 = e.iter().sum();
                for p in 0..C {
                    let d = e[p] / sum - if p == *y { 1.0 } else { 0.0 };
                    for i in 0..N {
                        g[i] += temp * d * phi[p][i];
                    }
                }
            }
            for i in 0..N {
                w[i] -= lr * (g[i] / data.len() as f32 + pull * (w[i] - built_in[i]));
            }
        }
        // never worse than the built-in weights on the person's own songs
        if acc(&w) < before {
            w = built_in;
        }
    }
    let after = acc(&w);
    (w, before, after)
}

/// How a song's detected beats compare with the person's grid.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct GridStats {
    pub bpm_detected: f32,
    pub bpm_true: f32,
    /// median of (true beat − detected beat), ms
    pub offset_ms: f32,
    /// share of detected beats within 30 ms of a true beat (after the offset)
    pub on_beat: f32,
    /// share of bars whose beat 1 the analysis had right
    pub one_right: f32,
}

/// Fit a constant-tempo grid to the analysis' beats (what the person starts correcting from).
pub fn fit(beats: &[BeatMark]) -> Option<Grid> {
    if beats.len() < 8 {
        return None;
    }
    let n = beats.len() as f64;
    let (mx, my) = (beats.iter().map(|b| b.idx as f64).sum::<f64>() / n, beats.iter().map(|b| b.t as f64).sum::<f64>() / n);
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for b in beats {
        let dx = b.idx as f64 - mx;
        sxy += dx * (b.t as f64 - my);
        sxx += dx * dx;
    }
    if sxx <= 0.0 {
        return None;
    }
    let spb = sxy / sxx;
    if !(0.2..=1.5).contains(&spb) {
        return None;
    }
    let a = my - spb * mx;
    // beat 1 where the analysis most often put it
    let mut votes = [0u32; 4];
    for b in beats {
        votes[(b.idx - b.slot as i64).rem_euclid(4) as usize] += 1;
    }
    let p = (0..4).max_by_key(|p| votes[*p]).unwrap_or(0) as i64;
    let idx1 = beats[0].idx - (beats[0].idx - p).rem_euclid(4);
    Some(Grid { bpm: 60.0 / spb, t0: a + spb * idx1 as f64 }.normalized())
}

pub fn stats(beats: &[BeatMark], grid: &Grid, bpm_detected: f32) -> GridStats {
    let spb = grid.beat_len();
    let mut offs: Vec<f64> = beats
        .iter()
        .map(|b| {
            let k = grid.beat_at(b.t as f64);
            (k.round() - k) * spb * 1000.0
        })
        .collect();
    offs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = offs.get(offs.len() / 2).copied().unwrap_or(0.0);
    let on = offs.iter().filter(|o| (*o - med).abs() < 30.0).count() as f32 / offs.len().max(1) as f32;
    let (mut ones, mut right) = (0u32, 0u32);
    for b in beats {
        let k = grid.beat_at(b.t as f64).round() as i64;
        if k.rem_euclid(4) == 0 {
            ones += 1;
            if b.slot == 0 {
                right += 1;
            }
        }
    }
    GridStats {
        bpm_detected,
        bpm_true: grid.bpm as f32,
        offset_ms: med as f32,
        on_beat: on,
        one_right: if ones == 0 { 0.0 } else { right as f32 / ones as f32 },
    }
}

/// One corrected song, as the trainer sees it.
pub struct SongGrid<'a> {
    pub grid: Grid,
    pub stats: GridStats,
    pub meter: &'a [MeterSample],
    /// phrase clues recorded in the song's analysis, and where phrases really start (s)
    pub phrases: &'a [PhraseSample],
    pub phrase_starts: &'a [f32],
}

/// What training on all corrected songs gave.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GridModel {
    pub learned: Learned,
    pub songs: u32,
    /// beat-1 picks right on the corrected songs with the built-in weights, and with the learned
    pub meter_before: f32,
    pub meter_after: f32,
    /// songs with known phrase starts, bars learned from, and phrase starts found right with the
    /// built-in clue weights and with the learned
    #[serde(default)]
    pub phrase_songs: u32,
    #[serde(default)]
    pub phrase_samples: u32,
    #[serde(default)]
    pub phrase_before: f32,
    #[serde(default)]
    pub phrase_after: f32,
    /// the one AutoLight ships with, not learned from songs on this computer
    #[serde(default)]
    pub shipped: bool,
}

impl GridModel {
    /// The trained model AutoLight ships with.
    pub fn starter() -> Option<GridModel> {
        let m: GridModel = serde_json::from_str(&crate::transfer::starter("ki_raster.json")?).ok()?;
        Some(GridModel { shipped: true, ..m })
    }

    pub fn path() -> PathBuf {
        crate::app::data_dir().join("ki_raster.json")
    }

    pub fn load() -> GridModel {
        if !Self::path().exists() {
            return Self::starter().unwrap_or_default();
        }
        std::fs::read_to_string(Self::path()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }

    pub fn save(&self) {
        if crate::brain::read_only() {
            return;
        }
        let p = Self::path();
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let tmp = p.with_extension("tmp");
            if std::fs::write(&tmp, s).is_ok() {
                let _ = std::fs::rename(&tmp, &p);
            }
        }
    }

    /// Learn from every corrected song (replaces what was learned before).
    pub fn train(songs: &[SongGrid]) -> GridModel {
        let mut l = Learned::default();
        if songs.is_empty() {
            return GridModel::default();
        }
        // tempo: an octave (or a bit more) around the person's tempos
        let tempos: Vec<f32> = songs.iter().map(|s| s.grid.bpm as f32).collect();
        let center = (tempos.iter().map(|t| t.ln()).sum::<f32>() / tempos.len() as f32).exp().clamp(50.0, 200.0);
        let tmin = tempos.iter().cloned().fold(f32::MAX, f32::min);
        let tmax = tempos.iter().cloned().fold(0.0f32, f32::max);
        l.tempo_center = center;
        l.tempo_lo = (center / std::f32::consts::SQRT_2).min(tmin * 0.95).max(40.0);
        l.tempo_hi = (center * std::f32::consts::SQRT_2).max(tmax * 1.05).max(l.tempo_lo * 2.0 + 1.0);
        // offset: only from songs where the analysis' own beats mostly sit on the grid (where it
        // heard another tempo its "offset" is noise), the median of those, within reason
        let mut offs: Vec<f32> = songs.iter().filter(|s| s.stats.on_beat >= OFFSET_MIN_ON_BEAT).map(|s| s.stats.offset_ms).collect();
        offs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        l.offset_ms = if offs.is_empty() {
            0.0
        } else if offs.len() % 2 == 1 {
            offs[offs.len() / 2]
        } else {
            0.5 * (offs[offs.len() / 2 - 1] + offs[offs.len() / 2])
        }
        .clamp(-150.0, 150.0);
        // beat 1: which clues mark it in the person's music
        let data: Vec<(&[[f32; NM]; 4], usize)> = songs.iter().flat_map(|s| s.meter.iter().map(move |m| (&m.phi, m.truth(&s.grid)))).collect();
        let (w, meter_before, meter_after) = fit_clues(&data, DEFAULT_METER_W);
        l.meter_w = w;
        // phrase starts: from songs whose phrase starts are known
        let pdata: Vec<(&[[f32; NP]; 8], usize)> = songs
            .iter()
            .flat_map(|s| s.phrases.iter().filter_map(move |p| Some((&p.phi, p.truth(&s.grid, s.phrase_starts)?))))
            .collect();
        let (pw, phrase_before, phrase_after) = fit_clues(&pdata, DEFAULT_PHRASE_W);
        l.phrase_w = pw;
        let phrase_songs = songs.iter().filter(|s| !s.phrase_starts.is_empty() && !s.phrases.is_empty()).count() as u32;
        GridModel { learned: l, songs: songs.len() as u32, meter_before, meter_after, phrase_songs, phrase_samples: pdata.len() as u32, phrase_before, phrase_after, shipped: false }
    }
}

/// The grid model in use (live and in every analysis).
pub fn global() -> &'static std::sync::Mutex<GridModel> {
    static G: std::sync::OnceLock<std::sync::Mutex<GridModel>> = std::sync::OnceLock::new();
    G.get_or_init(|| std::sync::Mutex::new(if crate::brain::read_only() { GridModel::default() } else { GridModel::load() }))
}

pub fn lock_global() -> std::sync::MutexGuard<'static, GridModel> {
    global().lock().unwrap_or_else(|e| e.into_inner())
}

pub fn learned() -> Learned {
    lock_global().learned
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_bars_and_fit() {
        let g = Grid { bpm: 120.0, t0: 2.3 }.normalized();
        assert!((g.t0 - 0.3).abs() < 1e-9);
        let bars = g.bar_times(10.0);
        assert_eq!(bars[0], 0.0);
        assert!((bars[1] - 0.3).abs() < 1e-6 && (bars[2] - 2.3).abs() < 1e-6);
        // beats every 0.5 s from 0.1 s, the analysis calls beat 2 (idx 2) a beat 1
        let beats: Vec<BeatMark> = (0..40).map(|i| BeatMark { t: 0.1 + 0.5 * i as f32, idx: i + 7, slot: ((i + 7 - 9).rem_euclid(4)) as u8 }).collect();
        let f = fit(&beats).unwrap();
        assert!((f.bpm - 120.0).abs() < 0.01);
        assert!((f.t0 - 1.1).abs() < 1e-3, "t0 {}", f.t0);
        let s = stats(&beats, &f, 120.0);
        assert!(s.offset_ms.abs() < 1.0 && s.one_right > 0.99);
        // the person says beat 1 is one beat earlier and 20 ms later
        let person = Grid { bpm: 120.0, t0: 0.62 };
        let s = stats(&beats, &person, 120.0);
        assert!((s.offset_ms - 20.0).abs() < 1.0, "{}", s.offset_ms);
        assert!(s.one_right < 0.01);
    }

    #[test]
    fn learns_tempo_range_and_offset() {
        let g = Grid { bpm: 174.0, t0: 0.0 };
        let st = GridStats { offset_ms: 25.0, on_beat: 0.9, ..Default::default() };
        let m = GridModel::train(&[SongGrid { grid: g, stats: st, meter: &[], phrases: &[], phrase_starts: &[] }]);
        assert!((m.learned.fold(87.0) - 174.0).abs() < 0.1, "87 is folded to {}", m.learned.fold(87.0));
        assert!((m.learned.fold(174.0) - 174.0).abs() < 0.1);
        assert!((m.learned.offset_ms - 25.0).abs() < 0.01);
        // a song where the analysis heard another tempo (its beats mostly off the grid) says
        // nothing about the offset; the median keeps one odd song from pulling it
        let lost = GridStats { offset_ms: 140.0, on_beat: 0.1, ..Default::default() };
        let odd = GridStats { offset_ms: -120.0, on_beat: 0.7, ..Default::default() };
        let near = GridStats { offset_ms: 30.0, on_beat: 0.8, ..Default::default() };
        let sg = |stats| SongGrid { grid: g, stats, meter: &[], phrases: &[], phrase_starts: &[] };
        let m = GridModel::train(&[sg(st), sg(lost), sg(odd), sg(near), sg(st)]);
        assert!((m.learned.offset_ms - 25.0).abs() < 0.01, "offset {}", m.learned.offset_ms);
        assert!((Learned::default().fold(87.0) - 87.0).abs() < 0.1);
    }

    /// When the person's music puts beat 1 where the built-in clue weights don't expect it (here:
    /// a strong snare on 1, changes on 3), the learned weights follow.
    #[test]
    fn learns_which_clues_mark_beat_one() {
        let mut rng = 7u64;
        let mut r = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut samples = vec![];
        for i in 0..200 {
            let y = i % 4;
            let phi: [[f32; NM]; 4] = std::array::from_fn(|p| {
                let mut f: [f32; NM] = std::array::from_fn(|_| r() * 0.6);
                if p == y {
                    f[3] += 1.2; // snare on 1
                    f[1] += 0.3;
                } else if (p + 2) % 4 == y {
                    f[0] += 1.0; // big changes fall on 3 for this candidate
                }
                f
            });
            samples.push(MeterSample { t: 0.5 * (i as f32 * 4.0 + 0.0), idx: y as i64, phi });
        }
        // truth: beat idx with k = round(t/0.5) = 4i; candidate = (idx - 0) mod 4 = y
        let g = Grid { bpm: 120.0, t0: 0.0 };
        assert!(samples.iter().all(|m| m.truth(&g) == (m.idx as usize)));
        let m = GridModel::train(&[SongGrid { grid: g, stats: GridStats::default(), meter: &samples, phrases: &[], phrase_starts: &[] }]);
        eprintln!("beat 1 right: built-in {:.0} %, learned {:.0} %, w {:?}", m.meter_before * 100.0, m.meter_after * 100.0, m.learned.meter_w);
        assert!(m.meter_after > m.meter_before + 0.3);
        assert!(m.meter_after > 0.9);
    }

    #[test]
    fn phrase_truth_from_known_starts() {
        // 120 BPM, a bar every 2 s; the analysis numbers bars 3 higher than the grid
        let g = Grid { bpm: 120.0, t0: 0.0 };
        let phi = [[0.0f32; NP]; 8];
        let at = |t: f32, bar: i64| PhraseSample { t, bar, phi };
        // phrases start at grid bars 8 and 16 (16 s, 32 s): analysis bars 11, 19 -> q = 3
        assert_eq!(at(20.0, 13).truth(&g, &[16.0, 32.0]), Some(3));
        // one start off the phrase grid (a fake drop one bar early, 30 s) doesn't move it
        assert_eq!(at(20.0, 13).truth(&g, &[16.0, 30.0, 32.0, 48.0]), Some(3));
        // the analysis' beat 1 is a beat off the grid's: no truth
        assert_eq!(at(20.5, 13).truth(&g, &[16.0, 32.0]), None);
        // no start near: no truth
        assert_eq!(at(200.0, 103).truth(&g, &[16.0]), None);
        assert_eq!(at(20.0, 13).truth(&g, &[]), None);
    }

    /// In the person's music a crash on beat 1 marks the phrase start, while the sound changes
    /// every 4 bars from the middle of the phrase: the learned weights follow the crash.
    #[test]
    fn learns_which_clues_mark_a_phrase_start() {
        let mut rng = 11u64;
        let mut r = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 40) as f32 / (1u64 << 24) as f32
        };
        let g = Grid { bpm: 120.0, t0: 0.0 };
        let mut samples = vec![];
        for i in 0..240i64 {
            let y = (i % 8) as usize;
            let phi: [[f32; NP]; 8] = std::array::from_fn(|q| {
                let mut f: [f32; NP] = std::array::from_fn(|_| r() * 0.3);
                if q == y {
                    f[3] += 0.8; // accent on beat 1 of the real phrase start
                } else if (q + 2) % 8 == y {
                    f[0] += 1.0; // big sound changes two bars later
                }
                f
            });
            // the newest bar i, at 2 s per bar; with phrases at grid bars ≡ 0 the right candidate
            // for analysis bar number (i + y) is y
            samples.push(PhraseSample { t: 2.0 * i as f32, bar: i + y as i64, phi });
        }
        let starts: Vec<f32> = (0..32).map(|k| 16.0 * k as f32).collect();
        // grid bar i, analysis bar i + y: phrases (grid bars ≡ 0) are analysis bars ≡ y
        assert!(samples.iter().all(|p| p.truth(&g, &starts) == Some((p.bar - (p.t / 2.0) as i64).rem_euclid(8) as usize)));
        let m = GridModel::train(&[SongGrid { grid: g, stats: GridStats::default(), meter: &[], phrases: &samples, phrase_starts: &starts }]);
        eprintln!("phrase start right: built-in {:.0} %, learned {:.0} %, w {:?}", m.phrase_before * 100.0, m.phrase_after * 100.0, m.learned.phrase_w);
        assert_eq!(m.phrase_songs, 1);
        assert!(m.phrase_after > m.phrase_before + 0.3);
        assert!(m.phrase_after > 0.9);
        // nothing known about phrases: the built-in weights stay
        let m = GridModel::train(&[SongGrid { grid: g, stats: GridStats::default(), meter: &[], phrases: &samples, phrase_starts: &[] }]);
        assert_eq!(m.learned.phrase_w, DEFAULT_PHRASE_W);
        assert_eq!(m.phrase_songs, 0);
    }
}
