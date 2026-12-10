//! Beat 1 with a small learned model.
//!
//! The clue weights in grid.rs weigh seven sums (sound change, crash, kick, snare per place in
//! the bar). This model looks at each beat together with its neighbours – the accents, how the
//! sound changes and how the notes change (chords and bass notes move on beat 1) – and says how
//! likely the beat is the 1st, 2nd, 3rd or 4th of its bar. Summed over the last bars, that decides
//! where beat 1 is.
//!
//! It learns from every song with a confirmed grid, in the background, and is only used when it
//! does better than the clue weights on songs it was not trained on.

use crate::audio::{BeatLog, NB, NC};
use crate::grid::{pick_of, Grid, MeterSample, NM};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Inputs per beat and hidden neurons.
pub const D: usize = 45;
pub const H: usize = 16;
/// How fast older beats count less in the decision (as in the clue weights).
pub const DECAY: f32 = 0.985;
/// Beats looked back on for a decision.
const WINDOW: i64 = 400;
/// Beats the accents are compared with (their average).
const MEAN_OF: usize = 64;
/// How much better (average log-probability per beat) another beat 1 has to be before the live
/// clock moves there.
pub const MARGIN: f32 = 0.03;
/// Fewest songs to learn from.
pub const MIN_SONGS: usize = 10;
/// Better than the clue weights by at least this much (share of decisions on unseen songs).
const MUST_GAIN: f32 = 0.02;

fn spec_dist(a: &[f32; NB], b: &[f32; NB]) -> f32 {
    a.iter().zip(b).enumerate().map(|(i, (x, y))| (x - y).abs() * if i < 6 { 1.5 } else { 1.0 }).sum()
}

fn cos_dist(a: &[f32; NC], b: &[f32; NC]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    1.0 - dot / (na * nb + 1e-9)
}

fn avg<const N: usize>(a: &[f32; N], b: &[f32; N]) -> [f32; N] {
    std::array::from_fn(|i| 0.5 * (a[i] + b[i]))
}

/// What the model sees of beat `logs[j]` (`logs` sorted by beat number). Needs the beats four
/// before to one after it; None where one of them is missing.
pub fn features(logs: &[BeatLog], j: usize) -> Option<[f32; D]> {
    let c0 = logs.get(j)?;
    let r = c0.idx;
    let lo = j.saturating_sub(8);
    let hi = (j + 3).min(logs.len());
    let find = |o: i64| logs[lo..hi].iter().find(|b| b.idx == r + o);
    let (m4, m3, m2, m1, p1) = (find(-4)?, find(-3)?, find(-2)?, find(-1)?, find(1)?);
    let win = &logs[(j + 1).saturating_sub(MEAN_OF)..=j];
    let mean = |f: fn(&BeatLog) -> f32| (win.iter().map(f).sum::<f32>() / win.len() as f32).max(1e-6);
    let (mk, ms, mc) = (mean(|b| b.kick), mean(|b| b.snare), mean(|b| b.crash));
    let mut v: Vec<f32> = Vec::with_capacity(D);
    for b in [m3, m2, m1, c0, p1] {
        v.extend([b.kick / mk, b.snare / ms, b.crash / mc]);
    }
    v.push(spec_dist(&c0.spec, &m1.spec));
    v.push(spec_dist(&avg(&c0.spec, &p1.spec), &avg(&m2.spec, &m1.spec)));
    v.push(spec_dist(&c0.spec, &m4.spec));
    for (a, b, c, d, e) in [
        (&c0.chroma, &m1.chroma, &p1.chroma, &m2.chroma, &m4.chroma),
        (&c0.bass_notes, &m1.bass_notes, &p1.bass_notes, &m2.bass_notes, &m4.bass_notes),
    ] {
        v.push(cos_dist(a, b));
        v.push(cos_dist(&avg(a, c), &avg(d, b)));
        v.push(cos_dist(a, e));
    }
    v.push(c0.bass_notes.iter().cloned().fold(0.0, f32::max));
    for k in 0..NB {
        v.push(c0.spec[k] - (m3.spec[k] + m2.spec[k] + m1.spec[k] + c0.spec[k]) / 4.0);
    }
    v.try_into().ok()
}

/// The scores of the four candidates "beats ≡ p (mod 4) are beat 1" at beat `n`: the beats'
/// log-probabilities (beat number, log p of being the 1st…4th of the bar) summed over the beats up
/// to n-2, newer ones counting more, as an average per beat. None without beats.
pub fn decide(lp: impl Iterator<Item = (i64, [f32; 4])>, n: i64) -> Option<[f32; 4]> {
    let mut s = [0.0f32; 4];
    let mut ws = 0.0f32;
    for (r, l) in lp {
        if r > n - 2 || r <= n - WINDOW {
            continue;
        }
        let w = DECAY.powi((n - r) as i32);
        ws += w;
        for (p, v) in s.iter_mut().enumerate() {
            *v += w * l[(r - p as i64).rem_euclid(4) as usize];
        }
    }
    (ws > 0.0).then(|| s.map(|v| v / ws))
}

/// The model: standardised inputs → 16 tanh neurons → 4 places in the bar.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OneNet {
    mu: Vec<f32>,
    sd: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    /// songs it learned from
    pub songs: u32,
    /// on songs it was not trained on: decisions right with it and with the clue weights
    pub val_songs: u32,
    pub right_net: f32,
    pub right_rules: f32,
    /// better there than the clue weights, so in use
    pub in_use: bool,
}

impl OneNet {
    fn hidden(&self, x: &[f32; D]) -> [f32; H] {
        std::array::from_fn(|j| {
            let mut z = self.b1[j];
            for i in 0..D {
                z += self.w1[j * D + i] * (x[i] - self.mu[i]) / self.sd[i];
            }
            z.tanh()
        })
    }

    /// Log-probabilities of beat `x` being the 1st, 2nd, 3rd, 4th beat of its bar.
    pub fn logp(&self, x: &[f32; D]) -> [f32; 4] {
        let h = self.hidden(x);
        let o: [f32; 4] = std::array::from_fn(|k| self.b2[k] + (0..H).map(|j| self.w2[k * H + j] * h[j]).sum::<f32>());
        let m = o.iter().cloned().fold(f32::MIN, f32::max);
        let lse = m + o.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
        o.map(|v| v - lse)
    }

    /// Learn from examples (Adam, mini-batches, a little weight decay). None when `stop` says
    /// the work is no longer wanted.
    fn fit(x: &[[f32; D]], y: &[u8], epochs: usize, seed: u64, stop: &dyn Fn() -> bool) -> Option<OneNet> {
        let n = x.len();
        if n == 0 {
            return None;
        }
        let mut mu = vec![0.0f32; D];
        let mut sd = vec![0.0f32; D];
        for r in x {
            for i in 0..D {
                mu[i] += r[i] / n as f32;
            }
        }
        for r in x {
            for i in 0..D {
                sd[i] += (r[i] - mu[i]).powi(2) / n as f32;
            }
        }
        for v in &mut sd {
            *v = v.sqrt() + 1e-6;
        }
        let xs: Vec<[f32; D]> = x.iter().map(|r| std::array::from_fn(|i| (r[i] - mu[i]) / sd[i])).collect();
        let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1;
        let mut rnd = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f32 / (1u64 << 53) as f32
        };
        let u = |r: &mut dyn FnMut() -> f32, b: f32| (r() * 2.0 - 1.0) * b;
        let b1n = 1.0 / (D as f32).sqrt();
        let b2n = 1.0 / (H as f32).sqrt();
        // parameters in one vector: w1, b1, w2, b2
        let (o_b1, o_w2, o_b2) = (H * D, H * D + H, H * D + H + 4 * H);
        let np = o_b2 + 4;
        let mut p: Vec<f32> = (0..np).map(|i| u(&mut rnd, if i < o_w2 { b1n } else { b2n })).collect();
        let (mut m1, mut m2) = (vec![0.0f32; np], vec![0.0f32; np]);
        let (lr, beta1, beta2, eps, wd) = (3e-3f32, 0.9f32, 0.999f32, 1e-8f32, 1e-4f32);
        let mut t = 0i32;
        let mut order: Vec<usize> = (0..n).collect();
        let mut g = vec![0.0f32; np];
        for _ in 0..epochs {
            if stop() {
                return None;
            }
            for i in (1..n).rev() {
                let j = ((rnd() * (i + 1) as f32) as usize).min(i);
                order.swap(i, j);
            }
            for batch in order.chunks(256) {
                g.iter_mut().for_each(|v| *v = 0.0);
                for &s in batch {
                    let xi = &xs[s];
                    let h: [f32; H] = std::array::from_fn(|j| {
                        let mut z = p[o_b1 + j];
                        for i in 0..D {
                            z += p[j * D + i] * xi[i];
                        }
                        z.tanh()
                    });
                    let o: [f32; 4] = std::array::from_fn(|k| p[o_b2 + k] + (0..H).map(|j| p[o_w2 + k * H + j] * h[j]).sum::<f32>());
                    let m = o.iter().cloned().fold(f32::MIN, f32::max);
                    let e: [f32; 4] = o.map(|v| (v - m).exp());
                    let se: f32 = e.iter().sum();
                    let mut dz: [f32; 4] = e.map(|v| v / se);
                    dz[y[s] as usize] -= 1.0;
                    let mut dh = [0.0f32; H];
                    for k in 0..4 {
                        for j in 0..H {
                            g[o_w2 + k * H + j] += dz[k] * h[j];
                            dh[j] += dz[k] * p[o_w2 + k * H + j];
                        }
                        g[o_b2 + k] += dz[k];
                    }
                    for j in 0..H {
                        let a = dh[j] * (1.0 - h[j] * h[j]);
                        for i in 0..D {
                            g[j * D + i] += a * xi[i];
                        }
                        g[o_b1 + j] += a;
                    }
                }
                t += 1;
                let bn = batch.len() as f32;
                let (c1, c2) = (1.0 - beta1.powi(t), 1.0 - beta2.powi(t));
                for i in 0..np {
                    let gi = g[i] / bn + wd * p[i];
                    m1[i] = beta1 * m1[i] + (1.0 - beta1) * gi;
                    m2[i] = beta2 * m2[i] + (1.0 - beta2) * gi * gi;
                    p[i] -= lr * (m1[i] / c1) / ((m2[i] / c2).sqrt() + eps);
                }
            }
        }
        Some(OneNet {
            mu,
            sd,
            w1: p[..o_b1].to_vec(),
            b1: p[o_b1..o_w2].to_vec(),
            w2: p[o_w2..o_b2].to_vec(),
            b2: p[o_b2..].to_vec(),
            ..Default::default()
        })
    }
}

/// One song to learn from: its grid, whether the analysis heard its tempo, what it heard on each
/// beat (with the beat's time) and its beat-1 clues (to compare with the clue weights).
pub struct NetSong {
    pub grid: Grid,
    pub tempo_ok: bool,
    pub logs: Vec<(f32, BeatLog)>,
    pub meter: Vec<MeterSample>,
}

impl NetSong {
    fn sorted(&self) -> (Vec<f32>, Vec<BeatLog>) {
        let mut v: Vec<&(f32, BeatLog)> = self.logs.iter().collect();
        v.sort_by_key(|(_, b)| b.idx);
        v.dedup_by_key(|(_, b)| b.idx);
        (v.iter().map(|(t, _)| *t).collect(), v.into_iter().map(|(_, b)| b.clone()).collect())
    }

    /// Examples: every beat that sits on a grid beat, with its place in the bar (0 = beat 1).
    fn examples(&self, x: &mut Vec<[f32; D]>, y: &mut Vec<u8>) {
        if !self.tempo_ok {
            return;
        }
        let (times, logs) = self.sorted();
        for j in 0..logs.len() {
            let u = self.grid.beat_at(times[j] as f64);
            let k = u.round();
            if (u - k).abs() >= 0.2 {
                continue;
            }
            if let Some(f) = features(&logs, j) {
                x.push(f);
                y.push((k as i64).rem_euclid(4) as u8);
            }
        }
    }

    /// Decisions right with `net` and with the clue weights `w`, and how many were made.
    fn judge(&self, net: &OneNet, w: &[f32; NM]) -> (u32, u32, u32) {
        let (_, logs) = self.sorted();
        let lp: Vec<(i64, [f32; 4])> = (0..logs.len()).filter_map(|j| Some((logs[j].idx, net.logp(&features(&logs, j)?)))).collect();
        let (mut a, mut b, mut n) = (0, 0, 0);
        for m in &self.meter {
            let Some(s) = decide(lp.iter().copied(), m.idx) else { continue };
            let best = (0..4).max_by(|x, y| s[*x].partial_cmp(&s[*y]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0);
            let truth = m.truth(&self.grid);
            n += 1;
            a += (best == truth) as u32;
            b += (pick_of(w, &m.phi) == truth) as u32;
        }
        (a, b, n)
    }
}

const EPOCHS: usize = 40;

/// Train on these songs: first without every fifth song, to see on those whether the model does
/// better than the clue weights `w`; then on all of them. None with too few songs (or `stop`).
pub fn train(songs: &[NetSong], w: &[f32; NM], stop: &dyn Fn() -> bool) -> Option<OneNet> {
    let usable: Vec<&NetSong> = songs.iter().filter(|s| !s.logs.is_empty()).collect();
    if usable.len() < MIN_SONGS {
        return None;
    }
    let (mut x, mut y) = (vec![], vec![]);
    for (i, s) in usable.iter().enumerate() {
        if i % 5 != 4 {
            s.examples(&mut x, &mut y);
        }
    }
    let trial = OneNet::fit(&x, &y, EPOCHS, 1, stop)?;
    let (mut a, mut b, mut n) = (0, 0, 0);
    let mut val_songs = 0;
    for s in usable.iter().skip(4).step_by(5) {
        let (aa, bb, nn) = s.judge(&trial, w);
        a += aa;
        b += bb;
        n += nn;
        val_songs += 1;
    }
    let (right_net, right_rules) = if n > 0 { (a as f32 / n as f32, b as f32 / n as f32) } else { (0.0, 0.0) };
    for (i, s) in usable.iter().enumerate() {
        if i % 5 == 4 {
            s.examples(&mut x, &mut y);
        }
    }
    let mut net = OneNet::fit(&x, &y, EPOCHS, 2, stop)?;
    net.songs = usable.len() as u32;
    net.val_songs = val_songs;
    net.right_net = right_net;
    net.right_rules = right_rules;
    net.in_use = n > 0 && right_net >= right_rules + MUST_GAIN;
    Some(net)
}

// ---------------------------------------------------------------------------------------------
// The model in use, and training it in the background

fn path() -> PathBuf {
    crate::app::data_dir().join("ki_eins.json")
}

fn slot() -> &'static Mutex<Option<Arc<OneNet>>> {
    static S: OnceLock<Mutex<Option<Arc<OneNet>>>> = OnceLock::new();
    S.get_or_init(|| {
        let loaded = if crate::brain::read_only() {
            None
        } else {
            // none on this computer yet: the trained one AutoLight ships with
            let text = if path().exists() { std::fs::read_to_string(path()).ok() } else { crate::transfer::starter("ki_eins.json") };
            text.and_then(|s| serde_json::from_str::<OneNet>(&s).ok()).map(Arc::new)
        };
        Mutex::new(loaded)
    })
}

/// The latest trained model (also when not in use, for showing how it does).
pub fn latest() -> Option<Arc<OneNet>> {
    slot().lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The model to decide beat 1 with, when it does better than the clue weights.
pub fn current() -> Option<Arc<OneNet>> {
    latest().filter(|n| n.in_use)
}

/// Use this model from now on (it came with an import).
pub fn set(net: OneNet) {
    *slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(net));
}

fn install(net: OneNet) {
    if !crate::brain::read_only() {
        if let Ok(s) = serde_json::to_string(&net) {
            let p = path();
            let tmp = p.with_extension("tmp");
            if std::fs::write(&tmp, s).is_ok() {
                let _ = std::fs::rename(&tmp, &p);
            }
        }
    }
    *slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(net));
}

struct Queue {
    turn: u64,
    work: Option<(Vec<NetSong>, [f32; NM])>,
    running: bool,
}

fn queue() -> &'static (Mutex<Queue>, Condvar) {
    static Q: OnceLock<(Mutex<Queue>, Condvar)> = OnceLock::new();
    Q.get_or_init(|| (Mutex::new(Queue { turn: 0, work: None, running: false }), Condvar::new()))
}

/// Train again on these songs, in the background: once nothing new has come for a few seconds
/// (so a whole batch of analyses is learned from at once); newer songs replace older requests.
pub fn request(songs: Vec<NetSong>, w: [f32; NM]) {
    let (m, cv) = queue();
    let mut q = m.lock().unwrap_or_else(|e| e.into_inner());
    q.turn += 1;
    q.work = Some((songs, w));
    cv.notify_all();
    if !q.running {
        q.running = true;
        let _ = std::thread::Builder::new().name("ki-eins".into()).spawn(trainer);
    }
}

fn trainer() {
    let (m, cv) = queue();
    loop {
        let mut q = m.lock().unwrap_or_else(|e| e.into_inner());
        while q.work.is_none() {
            q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        // wait for a quiet moment
        loop {
            let g = q.turn;
            let (q2, _) = cv.wait_timeout(q, std::time::Duration::from_secs(3)).unwrap_or_else(|e| e.into_inner());
            q = q2;
            if q.turn == g {
                break;
            }
        }
        let turn = q.turn;
        let Some((songs, w)) = q.work.take() else { continue };
        drop(q);
        let stop = || m.lock().unwrap_or_else(|e| e.into_inner()).turn != turn;
        if let Some(net) = train(&songs, &w, &stop) {
            if !stop() {
                install(net);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up song at 120 BPM whose beat 1 is only told apart by a chord change (the accents
    /// repeat every two beats, as kick and snare do), with the analysis' beat numbers shifted by
    /// `shift` against the grid.
    fn song(seed: u32, shift: i64, beats: i64) -> NetSong {
        let grid = Grid { bpm: 120.0, t0: 0.0 };
        let mut r = seed;
        let mut rnd = move || {
            r = r.wrapping_mul(1664525).wrapping_add(1013904223);
            (r >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut logs = vec![];
        let mut chord = 0usize;
        for k in 0..beats {
            if k % 4 == 0 {
                chord = (chord + 5) % NC;
            }
            let mut ch = [0.05f32; NC];
            ch[chord] = 1.0;
            ch[(chord + 4) % NC] = 0.7;
            let mut bass = [0.05f32; NC];
            bass[chord] = 1.0;
            let accent = if k % 2 == 0 { 1.0 } else { 0.6 };
            logs.push((
                k as f32 * 0.5,
                BeatLog {
                    idx: k + shift,
                    kick: accent + 0.3 * rnd(),
                    snare: 1.6 - accent + 0.3 * rnd(),
                    crash: 0.2 + 0.2 * rnd(),
                    spec: std::array::from_fn(|i| 1.0 + 0.2 * rnd() + if i < 4 { accent } else { 0.0 }),
                    chroma: ch.map(|v| v + 0.1 * rnd()),
                    bass_notes: bass.map(|v| v + 0.1 * rnd()),
                },
            ));
        }
        let meter = (8..beats / 4).map(|b| MeterSample { t: (b * 4) as f32 * 0.5, idx: b * 4 + shift, phi: [[0.0; NM]; 4] }).collect();
        NetSong { grid, tempo_ok: true, logs, meter }
    }

    #[test]
    fn features_need_neighbours() {
        let s = song(1, 0, 32);
        let (_, logs) = s.sorted();
        assert!(features(&logs, 3).is_none());
        assert!(features(&logs, 4).is_some());
        assert!(features(&logs, 31).is_none());
        // a missing beat (silence) leaves the beats around it without features
        let mut gap = logs.clone();
        gap.remove(10);
        assert!(features(&gap, 10).is_none());
        assert!(features(&gap, 20).is_some());
    }

    #[test]
    fn decides_from_the_newest_beats() {
        // every beat says clearly "I am beat 1 when my number is ≡ 2 (mod 4)"
        let lp: Vec<(i64, [f32; 4])> = (0..100i64).map(|r| {
            let place = (r - 2).rem_euclid(4) as usize;
            (r, std::array::from_fn(|k| if k == place { -0.1 } else { -3.0 }))
        }).collect();
        let s = decide(lp.iter().copied(), 99).unwrap();
        let best = (0..4).max_by(|a, b| s[*a].partial_cmp(&s[*b]).unwrap()).unwrap();
        assert_eq!(best, 2);
        assert!(decide(std::iter::empty(), 5).is_none());
    }

    /// Learns that beat 1 is where the chords change – which seven clue sums that only weigh the
    /// accents can't tell (they repeat every two beats) – and is used for that.
    #[test]
    fn learns_beat_one_from_chord_changes() {
        let songs: Vec<NetSong> = (0..12).map(|i| song(i + 7, (i % 4) as i64, 256)).collect();
        let w = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let net = train(&songs, &w, &|| false).expect("trained");
        assert_eq!(net.songs, 12);
        assert!(net.right_net > 0.95, "{}", net.right_net);
        assert!(net.in_use);
        // and it says so on a song it never saw
        let (a, _, n) = song(99, 3, 200).judge(&net, &w);
        assert!(a as f32 / n as f32 > 0.95);
    }

    #[test]
    fn too_few_songs_or_stopped() {
        let songs: Vec<NetSong> = (0..3).map(|i| song(i, 0, 64)).collect();
        assert!(train(&songs, &[0.0; NM], &|| false).is_none());
        let songs: Vec<NetSong> = (0..12).map(|i| song(i, 0, 64)).collect();
        assert!(train(&songs, &[0.0; NM], &|| true).is_none());
    }
}
