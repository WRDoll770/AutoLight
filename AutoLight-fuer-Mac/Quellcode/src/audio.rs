//! Audio input (cpal or a built-in demo signal) and music analysis:
//! tempo (BPM) and beat phase, downbeat, energy, frequency bands, mood and song section.

use crate::brain::{Brain, NF};
use crate::grid::{Learned, NM, NP};
use crate::math::fract;
use crate::model::{Mood, Section};
use crate::state::{lock, AnalysisSnapshot, BrainStatus, Shared};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const DEMO_BPM: f32 = 126.0;

pub fn list_devices() -> Vec<String> {
    let host = cpal::default_host();
    match host.input_devices() {
        Ok(it) => it.filter_map(|d| d.description().ok().map(|x| x.name().to_string())).collect(),
        Err(_) => vec![],
    }
}

type Buf = Arc<Mutex<Vec<f32>>>;

fn push_samples<T: Copy>(buf: &Buf, data: &[T], ch: usize, conv: fn(T) -> f32) {
    let mut b = buf.lock().unwrap_or_else(|e| e.into_inner());
    let ch = ch.max(1);
    for frame in data.chunks(ch) {
        let s: f32 = frame.iter().map(|v| conv(*v)).sum::<f32>() / ch as f32;
        b.push(s);
    }
    if b.len() > 192_000 {
        let n = b.len() - 96_000;
        b.drain(0..n);
    }
}

fn open_input(name: &str, buf: Buf) -> Result<(cpal::Stream, u32), String> {
    let host = cpal::default_host();
    let dev = host
        .input_devices()
        .map_err(|e| e.to_string())?
        .find(|d| d.description().map(|x| x.name() == name).unwrap_or(false))
        .ok_or_else(|| format!("Eingang '{name}' nicht gefunden"))?;
    let cfg = dev.default_input_config().map_err(|e| e.to_string())?;
    let ch = cfg.channels() as usize;
    let sr = cfg.sample_rate();
    let config = cfg.config();
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => dev.build_input_stream::<f32, _, _>(
            config,
            move |d: &[f32], _: &cpal::InputCallbackInfo| push_samples(&buf, d, ch, |v| v),
            |e| eprintln!("Audio-Fehler: {e}"),
            None,
        ),
        cpal::SampleFormat::I16 => dev.build_input_stream::<i16, _, _>(
            config,
            move |d: &[i16], _: &cpal::InputCallbackInfo| push_samples(&buf, d, ch, |v| v as f32 / 32768.0),
            |e| eprintln!("Audio-Fehler: {e}"),
            None,
        ),
        cpal::SampleFormat::U16 => dev.build_input_stream::<u16, _, _>(
            config,
            move |d: &[u16], _: &cpal::InputCallbackInfo| push_samples(&buf, d, ch, |v| (v as f32 - 32768.0) / 32768.0),
            |e| eprintln!("Audio-Fehler: {e}"),
            None,
        ),
        cpal::SampleFormat::I32 => dev.build_input_stream::<i32, _, _>(
            config,
            move |d: &[i32], _: &cpal::InputCallbackInfo| push_samples(&buf, d, ch, |v| v as f32 / 2147483648.0),
            |e| eprintln!("Audio-Fehler: {e}"),
            None,
        ),
        other => return Err(format!("Sample-Format {other:?} wird nicht unterstützt")),
    }
    .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok((stream, sr))
}

pub fn spawn(shared: Shared) {
    std::thread::Builder::new()
        .name("audio".into())
        .spawn(move || audio_thread(shared))
        .expect("audio thread");
}

fn audio_thread(shared: Shared) {
    let buf: Buf = Arc::new(Mutex::new(Vec::new()));
    let mut stream: Option<cpal::Stream> = None;
    let mut current: Option<String> = None;
    let mut analyzer = Analyzer::new(44100.0);
    let mut demo = Demo::new(44100.0);
    let mut last = Instant::now();
    let mut source_name = String::new();
    let mut error: Option<String> = None;
    // the small AI model: loaded from disk, taught by the person, saved after training
    let brain_path = Brain::path();
    let mut last_seq = 0u64;
    let mut guess: Option<(Section, f32)> = None;
    let mut last_taught: Option<Section> = None;
    loop {
        let (want, gain, restart, refresh, taps, lock_bpm, nudge, set_one, teach, brain_reset, brain_off, min_bpm) = {
            let mut c = lock(&shared);
            let r = std::mem::take(&mut c.audio_ctl.restart);
            let f = std::mem::take(&mut c.refresh_devices);
            let taps = c.audio_ctl.taps.clone();
            let n = std::mem::take(&mut c.audio_ctl.nudge);
            let one = std::mem::take(&mut c.audio_ctl.set_one);
            let teach = c.audio_ctl.teach.take();
            let reset = std::mem::take(&mut c.audio_ctl.brain_reset);
            (c.show.audio.device.clone(), c.show.audio.gain, r, f, taps, c.audio_ctl.bpm_lock, n, one, teach, reset, c.audio_ctl.brain_off, c.show.audio.min_bpm)
        };
        let training = {
            let mut brain = crate::brain::lock_global();
            if brain_reset {
                brain.reset();
                brain.save(&brain_path);
                guess = None;
                last_taught = None;
            }
            if let Some(s) = teach {
                // a fake drop lasts only a moment
                let recent = analyzer.recent_features(if s == Section::FakeDrop { 2.0 } else { 4.0 });
                if !recent.is_empty() {
                    brain.teach(&recent, s);
                    last_taught = Some(s);
                }
            }
            let training = brain.train(400);
            if brain.dirty && !training && !crate::brain::read_only() {
                brain.save(&brain_path);
            }
            training
        };
        if refresh {
            let d = list_devices();
            lock(&shared).audio_devices = d;
        }
        if current.as_ref() != Some(&want) || restart {
            stream = None;
            buf.lock().unwrap_or_else(|e| e.into_inner()).clear();
            error = None;
            let mut sr = 44100.0;
            if want.is_empty() {
                source_name = format!("Demo-Signal ({DEMO_BPM:.0} BPM)");
                demo = Demo::new(sr);
            } else {
                match open_input(&want, buf.clone()) {
                    Ok((s, rate)) => {
                        stream = Some(s);
                        sr = rate as f32;
                        source_name = want.clone();
                    }
                    Err(e) => {
                        error = Some(e);
                        source_name = want.clone();
                    }
                }
            }
            analyzer = Analyzer::new(sr);
            current = Some(want.clone());
            last = Instant::now();
        }
        analyzer.min_bpm = min_bpm;
        analyzer.set_control(&taps, lock_bpm, nudge);
        // what the beat-grid training learned (tempo range, beat offset, beat-1 clues)
        analyzer.learned = crate::grid::learned();
        analyzer.one_net = crate::beatone::current();
        if set_one {
            analyzer.set_one();
        }
        let samples: Vec<f32> = if current.as_deref() == Some("") {
            let el = last.elapsed().as_secs_f64();
            let n = (el * analyzer.sr as f64) as usize;
            if n > 0 {
                last += Duration::from_secs_f64(n as f64 / analyzer.sr as f64);
            }
            (0..n.min(44100)).map(|_| demo.sample()).collect()
        } else {
            std::mem::take(&mut *buf.lock().unwrap_or_else(|e| e.into_inner()))
        };
        let running = current.as_deref() == Some("") || stream.is_some();
        for s in samples {
            if let Some(snap) = analyzer.push(s * gain) {
                let mut brain = crate::brain::lock_global();
                if analyzer.feature_seq != last_seq {
                    last_seq = analyzer.feature_seq;
                    guess = brain.observe(&analyzer.features);
                }
                let mut snap = snap;
                let rules = snap.section;
                if !brain_off {
                    snap.section = brain.decide(rules, guess);
                }
                let mut c = lock(&shared);
                snap.source = source_name.clone();
                snap.running = running;
                snap.error = error.clone();
                c.analysis = snap;
                c.brain = BrainStatus {
                    examples: brain.data.len(),
                    labels: brain.labels,
                    counts: brain.counts(),
                    hits: brain.hits,
                    tested: brain.tested,
                    ready: brain.ready(),
                    training,
                    guess,
                    rules: Some(rules),
                    last_taught,
                };
            }
        }
        if !running {
            let mut c = lock(&shared);
            c.analysis.source = source_name.clone();
            c.analysis.running = false;
            c.analysis.error = error.clone();
            // keep a free-running clock so lights still move
            let bpm = lock_bpm.unwrap_or(120.0);
            let now = c.analysis.beat_now();
            c.analysis.bpm = bpm;
            c.analysis.beat_pos = now;
            c.analysis.at = Instant::now();
            c.analysis.section = Section::Stille;
            if set_one {
                let b = now.round() as i64;
                c.analysis.downbeat = b.rem_euclid(4);
                let bar = c.analysis.bar_at(b as f64);
                c.analysis.phrase_bar = bar.rem_euclid(8);
            }
        }
        std::thread::sleep(Duration::from_millis(6));
    }
}

// ---------------------------------------------------------------------------

struct Ema {
    v: f32,
    a: f32,
}

impl Ema {
    fn new(tau_frames: f32) -> Ema {
        Ema { v: 0.0, a: 1.0 / tau_frames.max(1.0) }
    }
    fn update(&mut self, x: f32) -> f32 {
        self.v += (x - self.v) * self.a;
        self.v
    }
}

/// Number of log-spaced bands (40 Hz .. 5 kHz) in the per-beat spectrum used for change detection.
pub const NB: usize = 20;

/// What happened around one beat: accents right on the beat and the average spectrum over it.
#[derive(Clone)]
struct BeatRec {
    idx: i64,
    kick: f32,
    snare: f32,
    crash: f32,
    spec: [f32; NB],
    has_spec: bool,
    /// pitch classes over the beat (sums of the fine spectrum, `tones` of them): all notes, bass notes
    chroma: [f32; NC],
    bass_notes: [f32; NC],
    tones: u32,
}

impl BeatRec {
    fn new(idx: i64) -> BeatRec {
        BeatRec { idx, kick: 0.0, snare: 0.0, crash: 0.0, spec: [0.0; NB], has_spec: false, chroma: [0.0; NC], bass_notes: [0.0; NC], tones: 0 }
    }
}

/// Pitch classes (C, C#, … B).
pub const NC: usize = 12;

/// Everything the analysis heard on one beat of its own clock: accents right on the beat, the
/// average spectrum over the beat and its notes (pitch classes, all and in the bass).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BeatLog {
    pub idx: i64,
    pub kick: f32,
    pub snare: f32,
    pub crash: f32,
    pub spec: [f32; NB],
    pub chroma: [f32; NC],
    pub bass_notes: [f32; NC],
}

fn spec_dist(a: &[f32; NB], b: &[f32; NB]) -> f32 {
    a.iter().zip(b).enumerate().map(|(i, (x, y))| (x - y).abs() * if i < 6 { 1.5 } else { 1.0 }).sum()
}

pub struct Analyzer {
    pub sr: f32,
    hop: usize,
    win: usize,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    ring: VecDeque<f32>,
    pending: usize,
    prev: Vec<f32>,
    fps: f32,
    onset: VecDeque<f32>,
    onset_raw: VecDeque<f32>,
    beat_onset: VecDeque<f32>,
    beat_raw: VecDeque<f32>,
    high_slow: Ema,
    bass_floor: f32,
    kick_level: f32,
    kick_peak: f32,
    slot_cur: i64,
    slot_max: f32,
    slot_lo: f32,
    slot_hi: f32,
    slot_peak: f32,
    slots: VecDeque<f32>,
    pub density: f32,
    dbg_parts: [f32; 4],
    /// newest input for the AI model, its update counter and the last ~12 s of them
    pub features: [f32; NF],
    pub feature_seq: u64,
    feat_hist: VecDeque<[f32; NF]>,
    bpm: f32,
    conf: f32,
    bpm_hist: VecDeque<f32>,
    beat_pos: f64,
    frames: u64,
    e_fast: Ema,
    e_mid: Ema,
    e_long: Ema,
    bass: Ema,
    mid: Ema,
    high: Ema,
    bass_long: Ema,
    high_long: Ema,
    bright: Ema,
    energy_hist: VecDeque<f32>,
    high_hist: VecDeque<f32>,
    mood: Mood,
    mood_cand: Mood,
    mood_frames: u32,
    section: Section,
    section_frames: u32,
    downbeat: i64,
    phrase_bar: i64,
    meter_conf: f32,
    dbg_scores: [f32; 4],
    downbeat_cand: (i64, u32),
    phrase_cand: (i64, u32),
    manual_until: f64,
    beats: VecDeque<BeatRec>,
    spec_acc: [f32; NB],
    spec_n: u32,
    spec_idx: i64,
    section_hints: VecDeque<f64>,
    db_ref: f32,
    /// hops in a row far under the song's level (a fake drop's pause)
    quiet_frames: u32,
    /// after silence the music starts with an intro, until the first build-up, drop or breakdown
    intro_open: bool,
    pow_s: f32,
    bass_peak: f32,
    act: Ema,
    act_peak: f32,
    high_peak: f32,
    spectrum: Vec<f32>,
    level_db: f32,
    last_tap: Option<Instant>,
    lock_bpm: Option<f32>,
    /// tempos below this are doubled (0 = off), from the show's audio settings
    pub min_bpm: f32,
    /// what the beat-grid training learned (grid.rs); built-in values until set
    pub learned: Learned,
    /// newest beat-1 clues: (beat number, how many beats ago it was, clues per candidate)
    pub meter_sample: Option<(i64, f64, [[f32; NM]; 4])>,
    /// newest phrase clues: (bar number, beat number of its beat 1, clues per candidate start)
    pub phrase_sample: Option<(i64, i64, [[f32; NP]; 8])>,
    /// a fine spectrum (long window, every 4th hop) for notes: chords and bass notes change on beat 1
    long_win: usize,
    long_ring: VecDeque<f32>,
    long_fft: Arc<dyn Fft<f32>>,
    long_window: Vec<f32>,
    chroma_now: [f32; NC],
    bass_now: [f32; NC],
    /// the newest beat whose notes are complete (one beat behind the clock)
    pub beat_done: Option<BeatLog>,
    /// the learned beat-1 model (beatone.rs) when in use; the complete beats it judges and its
    /// answers for them (log p of being the 1st…4th beat of the bar), for the model `lp_of`
    pub one_net: Option<Arc<crate::beatone::OneNet>>,
    logs: VecDeque<BeatLog>,
    logp: VecDeque<Option<[f32; 4]>>,
    lp_of: usize,
}

impl Analyzer {
    pub fn new(sr: f32) -> Analyzer {
        let win = 1024;
        let hop = 512;
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(win);
        let window = (0..win).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / win as f32).cos()).collect();
        // about 0.19 s: fine enough (about 5 Hz) to tell bass notes apart
        let long_win = if sr > 30000.0 { 8192 } else { 4096 };
        let long_fft = planner.plan_fft_forward(long_win);
        let long_window = (0..long_win).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / long_win as f32).cos()).collect();
        let fps = sr / hop as f32;
        Analyzer {
            sr,
            hop,
            win,
            fft,
            window,
            ring: VecDeque::from(vec![0.0; win]),
            pending: 0,
            prev: vec![0.0; win / 2],
            fps,
            onset: VecDeque::new(),
            onset_raw: VecDeque::new(),
            beat_onset: VecDeque::new(),
            beat_raw: VecDeque::new(),
            high_slow: Ema::new(fps * 2.0),
            bass_floor: 0.0,
            kick_level: 0.0,
            kick_peak: 1e-3,
            slot_cur: i64::MIN,
            slot_max: 0.0,
            slot_lo: f32::MAX,
            slot_hi: 0.0,
            slot_peak: 1e-4,
            slots: VecDeque::new(),
            density: 0.0,
            dbg_parts: [0.0; 4],
            features: [0.0; NF],
            feature_seq: 0,
            feat_hist: VecDeque::new(),
            bpm: 120.0,
            conf: 0.0,
            bpm_hist: VecDeque::new(),
            beat_pos: 0.0,
            frames: 0,
            e_fast: Ema::new(fps * 0.3),
            e_mid: Ema::new(fps * 3.0),
            e_long: Ema::new(fps * 12.0),
            bass: Ema::new(fps * 0.4),
            mid: Ema::new(fps * 0.4),
            high: Ema::new(fps * 0.4),
            bass_long: Ema::new(fps * 10.0),
            high_long: Ema::new(fps * 10.0),
            bright: Ema::new(fps * 2.0),
            energy_hist: VecDeque::new(),
            high_hist: VecDeque::new(),
            mood: Mood::Ruhig,
            mood_cand: Mood::Ruhig,
            mood_frames: 0,
            section: Section::Stille,
            section_frames: 0,
            downbeat: 0,
            phrase_bar: 0,
            meter_conf: 0.0,
            dbg_scores: [0.0; 4],
            downbeat_cand: (0, 0),
            phrase_cand: (0, 0),
            manual_until: f64::MIN,
            beats: VecDeque::new(),
            spec_acc: [0.0; NB],
            spec_n: 0,
            spec_idx: 0,
            section_hints: VecDeque::new(),
            db_ref: -40.0,
            quiet_frames: 0,
            intro_open: true,
            pow_s: 0.0,
            bass_peak: 0.05,
            act: Ema::new(fps * 1.0),
            act_peak: 1e-3,
            high_peak: 0.01,
            spectrum: vec![0.0; 32],
            level_db: -90.0,
            last_tap: None,
            lock_bpm: None,
            min_bpm: 0.0,
            learned: Learned::default(),
            meter_sample: None,
            phrase_sample: None,
            long_win,
            long_ring: VecDeque::from(vec![0.0; long_win]),
            long_fft,
            long_window,
            chroma_now: [0.0; NC],
            bass_now: [0.0; NC],
            beat_done: None,
            one_net: None,
            logs: VecDeque::new(),
            logp: VecDeque::new(),
            lp_of: 0,
        }
    }

    /// Doubles a tempo below `min_bpm` (half-time detection: only every second beat heard).
    pub fn double_slow(&self, mut bpm: f32) -> f32 {
        if self.min_bpm > 1.0 && bpm > 1.0 {
            while bpm < self.min_bpm {
                bpm *= 2.0;
            }
        }
        bpm
    }

    pub fn set_control(&mut self, taps: &[Instant], lock_bpm: Option<f32>, nudge: f64) {
        self.lock_bpm = lock_bpm;
        if let Some(b) = lock_bpm {
            self.bpm = b.clamp(40.0, 220.0);
        }
        self.beat_pos += nudge;
        if let Some(&t) = taps.last() {
            if self.last_tap != Some(t) {
                self.last_tap = Some(t);
                let recent: Vec<&Instant> = taps.iter().filter(|x| x.elapsed().as_secs_f32() < 4.0).collect();
                if recent.len() >= 3 {
                    let span = recent[recent.len() - 1].duration_since(*recent[0]).as_secs_f32();
                    let bpm = self.double_slow(60.0 * (recent.len() - 1) as f32 / span.max(0.01));
                    if (40.0..=220.0).contains(&bpm) {
                        self.bpm = bpm;
                        self.bpm_hist.clear();
                        for _ in 0..5 {
                            self.bpm_hist.push_back(bpm);
                        }
                    }
                }
                // beat starts at the tap
                let since = t.elapsed().as_secs_f64() * self.bpm as f64 / 60.0;
                self.beat_pos = self.beat_pos.round() + since;
            }
        }
    }

    /// Push one mono sample; returns a snapshot every few hops.
    pub fn push(&mut self, s: f32) -> Option<AnalysisSnapshot> {
        self.ring.push_back(s);
        if self.ring.len() > self.win {
            self.ring.pop_front();
        }
        self.long_ring.push_back(s);
        if self.long_ring.len() > self.long_win {
            self.long_ring.pop_front();
        }
        self.pending += 1;
        if self.pending < self.hop {
            return None;
        }
        self.pending = 0;
        self.process_hop();
        if self.frames % 3 == 0 { Some(self.snapshot()) } else { None }
    }

    /// Notes from the fine spectrum: pitch classes of everything from 65 Hz to 2 kHz and of the bass
    /// (40–260 Hz), each scaled to sum 1 (so they tell which notes, not how loud).
    fn update_notes(&mut self) {
        let n = self.long_win;
        let mut buf: Vec<Complex<f32>> = self.long_ring.iter().zip(&self.long_window).map(|(s, w)| Complex::new(s * w, 0.0)).collect();
        self.long_fft.process(&mut buf);
        let bin_hz = self.sr / n as f32;
        let mut chroma = [0.0f32; NC];
        let mut bass = [0.0f32; NC];
        for (k, c) in buf.iter().enumerate().take(n / 2).skip(1) {
            let f = k as f32 * bin_hz;
            if f < 40.0 {
                continue;
            }
            if f > 2000.0 {
                break;
            }
            let a = (1.0 + 1000.0 * c.norm() / n as f32).ln();
            let pc = ((12.0 * (f / 440.0).log2()).round() as i64 + 69).rem_euclid(12) as usize;
            if f >= 65.0 {
                chroma[pc] += a;
            }
            if f <= 260.0 {
                bass[pc] += a;
            }
        }
        let norm = |v: &mut [f32; NC]| {
            let s: f32 = v.iter().sum();
            if s > 1e-6 {
                v.iter_mut().for_each(|x| *x /= s);
            }
        };
        norm(&mut chroma);
        norm(&mut bass);
        self.chroma_now = chroma;
        self.bass_now = bass;
    }

    fn process_hop(&mut self) {
        self.frames += 1;
        if self.frames % 4 == 0 {
            self.update_notes();
        }
        let n = self.win;
        let mut buf: Vec<Complex<f32>> = self.ring.iter().zip(&self.window).map(|(s, w)| Complex::new(s * w, 0.0)).collect();
        // RMS of the newest hop
        let rms = (self.ring.iter().rev().take(self.hop).map(|v| v * v).sum::<f32>() / self.hop as f32).sqrt();
        self.fft.process(&mut buf);
        let half = n / 2;
        let bin_hz = self.sr / n as f32;
        let mags: Vec<f32> = buf[..half].iter().map(|c| c.norm() / n as f32).collect();

        // bands & centroid
        let (mut eb, mut em, mut eh, mut tot, mut cen) = (0.0f32, 0.0f32, 0.0f32, 1e-9f32, 0.0f32);
        let mut bass_flux = 0.0f32;
        let mut mid_flux = 0.0f32;
        let mut hi_flux = 0.0f32;
        let mut frame_spec = [0.0f32; NB];
        let mut frame_cnt = [0u32; NB];
        let band_ln = (5000.0f32 / 40.0).ln();
        let mut kick_flux = 0.0f32;
        let mut band_d = [0.0f32; 3];
        let mut band_n = [0.0f32; 3];
        for k in 1..half {
            let f = k as f32 * bin_hz;
            let p = mags[k] * mags[k];
            if f < 150.0 {
                eb += p;
            } else if f < 2000.0 {
                em += p;
            } else if f < 12000.0 {
                eh += p;
            }
            tot += p;
            cen += p * f;
            if f < 120.0 {
                // kick: rise of sub-bass power (linear, so a loud kick beats an offbeat bass line)
                kick_flux += (p - self.prev[k] * self.prev[k]).max(0.0);
            }
            if (30.0..10000.0).contains(&f) {
                let a = (1.0 + 1000.0 * mags[k]).ln();
                let b = (1.0 + 1000.0 * self.prev[k]).ln();
                let d = (a - b).max(0.0);
                let w = if f < 200.0 { 2.0 } else { 1.0 };
                let _ = w;
                if f < 200.0 {
                    band_d[0] += d;
                    band_n[0] += 1.0;
                } else if f < 2000.0 {
                    band_d[1] += d;
                    band_n[1] += 1.0;
                } else {
                    band_d[2] += d;
                    band_n[2] += 1.0;
                }
                if f < 200.0 {
                    bass_flux += d;
                } else if f < 5000.0 {
                    mid_flux += d;
                } else if f > 6000.0 {
                    hi_flux += d;
                }
                if (40.0..5000.0).contains(&f) {
                    let bi = (((f / 40.0).ln() / band_ln) * NB as f32) as usize;
                    if bi < NB {
                        frame_spec[bi] += a;
                        frame_cnt[bi] += 1;
                    }
                }
            }
        }
        for i in 0..NB {
            if frame_cnt[i] > 0 {
                frame_spec[i] /= frame_cnt[i] as f32;
            }
        }
        // Onsets per band, averaged per bin so hi-hats (thousands of bins) don't drown the kick.
        let bd: [f32; 3] = std::array::from_fn(|i| band_d[i] / band_n[i].max(1.0));
        // general onsets (tempo): all bands
        let flux = bd[0] + 0.7 * bd[1] + 0.35 * bd[2];
        // beat onsets (phase): the kick, as a compressed power rise
        let beat_flux = (1.0 + 2000.0 * kick_flux).ln();
        self.prev = mags.clone();
        let centroid = cen / tot;

        // display spectrum (32 log bands 40 Hz .. 16 kHz)
        for (i, v) in self.spectrum.iter_mut().enumerate() {
            let f0 = 40.0 * (400.0f32).powf(i as f32 / 32.0);
            let f1 = 40.0 * (400.0f32).powf((i + 1) as f32 / 32.0);
            let k0 = ((f0 / bin_hz) as usize).clamp(1, half - 1);
            let k1 = ((f1 / bin_hz) as usize).clamp(k0 + 1, half);
            let m = mags[k0..k1].iter().cloned().fold(0.0f32, f32::max);
            let db = 20.0 * (m + 1e-9).log10();
            let target = ((db + 70.0) / 60.0).clamp(0.0, 1.0);
            *v = if target > *v { target } else { *v * 0.9 + target * 0.1 };
        }

        // energy
        let db = 20.0 * (rms + 1e-9).log10();
        self.level_db = db;
        let silent = db < -58.0;
        let (rb, rm, rh) = (eb / tot, em / tot, eh / tot);
        let bass = self.bass.update(rb);
        self.mid.update(rm);
        let high = self.high.update(rh);
        self.high_slow.update(rh);
        if bass < self.bass_floor {
            self.bass_floor = bass;
        } else {
            self.bass_floor += (bass - self.bass_floor) / (self.fps * 4.0);
        }
        let bass_l = self.bass_long.update(rb);
        let high_l = self.high_long.update(rh);
        let bright = self.bright.update((centroid / 5000.0).clamp(0.0, 1.0));

        // onset envelope
        self.onset_raw.push_back(flux);
        if self.onset_raw.len() > 16 {
            self.onset_raw.pop_front();
        }
        let mean = self.onset_raw.iter().sum::<f32>() / self.onset_raw.len() as f32;
        let o = (flux - mean).max(0.0);
        self.onset.push_back(o);
        let max_len = (self.fps * 8.0) as usize;
        while self.onset.len() > max_len {
            self.onset.pop_front();
        }
        self.beat_raw.push_back(beat_flux);
        if self.beat_raw.len() > 16 {
            self.beat_raw.pop_front();
        }
        let bmean = self.beat_raw.iter().sum::<f32>() / self.beat_raw.len() as f32;
        self.beat_onset.push_back((beat_flux - bmean).max(0.0));
        while self.beat_onset.len() > max_len {
            self.beat_onset.pop_front();
        }

        // Energy: how "full" the music is right now, from four cues, each relative to what this
        // song has done recently (slowly forgotten peaks, about a minute):
        //   loudness (24 dB window under the song's loudest part),
        //   kick/bass presence, drum activity (onset density) and highs (hats, risers).
        // A breakdown (pad only) ends up low, groove in the middle, a drop near the top.
        let decay = 0.99993f32;
        // loudness over about a second (power average), so single kicks don't make it jump
        self.pow_s += (rms * rms - self.pow_s) / self.fps;
        let db_s = 10.0 * (self.pow_s + 1e-12).log10();
        self.db_ref = if db_s > self.db_ref { db_s } else { (self.db_ref - 0.0015).max(-45.0) };
        // a sudden hole in the music (fake drop): far under the song's level, right now
        if silent || db < self.db_ref - 16.0 {
            self.quiet_frames += 1;
        } else {
            self.quiet_frames = 0;
        }
        let loud = if silent { 0.0 } else { ((db_s - (self.db_ref - 20.0)) / 20.0).clamp(0.0, 1.0) };
        self.bass_peak = (self.bass_peak * decay).max(bass).max(0.02);
        let low = (bass / self.bass_peak).clamp(0.0, 1.0);
        let act = self.act.update(o);
        self.act_peak = (self.act_peak * decay).max(act).max(1e-4);
        let _busy = (act / self.act_peak).clamp(0.0, 1.0);
        self.high_peak = (self.high_peak * decay).max(high).max(0.005);
        let hi = (high / self.high_peak).clamp(0.0, 1.0);
        // rhythmic density: how many of the last 32 sixteenth notes (2 bars) carry a hit.
        // It follows the music's arrangement, not its volume: a groove fills about half the
        // grid, a drop with 16th hats nearly all of it, a breakdown almost none.
        let slot = (self.beat_pos * 4.0).floor() as i64;
        if slot != self.slot_cur {
            if self.slot_cur != i64::MIN {
                self.slot_peak = (self.slot_peak * 0.9995).max(self.slot_max).max(1e-4);
                self.slots.push_back(self.slot_max);
                while self.slots.len() > 32 {
                    self.slots.pop_front();
                }
            }
            self.slot_cur = slot;
            self.slot_max = 0.0;
            self.slot_lo = f32::MAX;
            self.slot_hi = 0.0;
        }
        // a hit is a jump of the spectral flux inside the sixteenth (fast hats included)
        // (counted in the treble: hats, claps, snares and rolls decide how busy a groove feels)
        let tf = bd[2];
        self.slot_lo = self.slot_lo.min(tf);
        self.slot_hi = self.slot_hi.max(tf);
        self.slot_max = (self.slot_hi - self.slot_lo).max(0.0);
        let thr = self.slot_peak * 0.12;
        let dens = if self.slots.is_empty() {
            0.0
        } else {
            self.slots.iter().map(|&v| ((v - thr) / thr).clamp(0.0, 1.0)).sum::<f32>() / 32.0
        };
        self.density = dens;
        self.dbg_parts = [loud, low, dens, hi];
        let e = if silent { 0.0 } else { (0.30 * loud + 0.22 * low + 0.40 * dens + 0.08 * hi).clamp(0.0, 1.0) };
        let ef = self.e_fast.update(e);
        let emid = self.e_mid.update(e);
        let elong = self.e_long.update(e);

        // beat clock
        self.beat_pos += (self.hop as f64 / self.sr as f64) * self.bpm as f64 / 60.0;
        if !silent {
            let _ = bass_flux;
            self.record_beat(beat_flux, mid_flux, hi_flux, &frame_spec);
        }

        let tempo_every = (self.fps * 0.5) as u64;
        if self.frames % tempo_every.max(1) == 0 && self.lock_bpm.is_none() && !silent {
            self.estimate_tempo();
        }
        let phase_every = (self.fps * 0.25) as u64;
        // kick presence: without a kick (breakdown) the beat clock coasts instead of drifting
        let kick_now = self.beat_onset.back().copied().unwrap_or(0.0);
        self.kick_level += (kick_now - self.kick_level) / (self.fps * 1.5);
        self.kick_peak = (self.kick_peak * 0.99995).max(self.kick_level).max(1e-3);
        let has_kick = self.kick_level > self.kick_peak * 0.4;
        if self.frames % phase_every.max(1) == 0 && !silent && has_kick {
            self.correct_phase();
        }

        // history for slopes, ~11 Hz
        if self.frames % 8 == 0 {
            self.energy_hist.push_back(ef);
            self.high_hist.push_back(high);
            let hl = (self.fps / 8.0 * 10.0) as usize;
            while self.energy_hist.len() > hl {
                self.energy_hist.pop_front();
            }
            while self.high_hist.len() > hl {
                self.high_hist.pop_front();
            }
            self.update_mood_section(silent, ef, emid, elong, bass, bass_l, high, high_l, bright);
        }
    }

    /// Feature vectors of the last `secs` seconds (for teaching the AI model).
    pub fn recent_features(&self, secs: f32) -> Vec<[f32; NF]> {
        let n = ((self.fps / 8.0) * secs) as usize;
        self.feat_hist.iter().rev().take(n).rev().copied().filter(|f| f.iter().any(|v| *v != 0.0)).collect()
    }

    /// The analysis' own beat clock (without the learned offset), the number of hops so far,
    /// the newest onset strength and the beat number that is beat 1 (mod 4) — for recording a
    /// training song's beat grid.
    pub fn raw_beat_pos(&self) -> f64 {
        self.beat_pos
    }

    pub fn hop_count(&self) -> u64 {
        self.frames
    }

    pub fn hop_rate(&self) -> f32 {
        self.fps
    }

    pub fn onset_now(&self) -> f32 {
        self.onset.back().copied().unwrap_or(0.0)
    }

    pub fn downbeat_raw(&self) -> i64 {
        self.downbeat
    }

    /// "Hier ist die 1": the beat nearest to now is beat 1 of a phrase. Held for 32 bars.
    pub fn set_one(&mut self) {
        let b = self.beat_pos.round() as i64;
        self.downbeat = b.rem_euclid(4);
        let bar = (b - self.downbeat).div_euclid(4);
        self.phrase_bar = bar.rem_euclid(8);
        self.manual_until = self.beat_pos + 128.0;
        self.downbeat_cand = (self.downbeat, 0);
        self.phrase_cand = (self.phrase_bar, 0);
        self.meter_conf = 1.0;
    }

    fn beat_rec(&mut self, idx: i64) -> &mut BeatRec {
        let pos = self.beats.iter().rposition(|r| r.idx == idx);
        let i = match pos {
            Some(i) => i,
            None => {
                if self.beats.back().map(|r| r.idx < idx).unwrap_or(true) {
                    self.beats.push_back(BeatRec::new(idx));
                    while self.beats.len() > 160 {
                        self.beats.pop_front();
                    }
                    self.beats.len() - 1
                } else {
                    // a beat from the past (clock moved back): find its place
                    let at = self.beats.iter().position(|r| r.idx > idx).unwrap_or(self.beats.len());
                    self.beats.insert(at, BeatRec::new(idx));
                    at
                }
            }
        };
        &mut self.beats[i]
    }

    /// Collect accents right on each beat and the average spectrum over each beat; when a beat
    /// is complete, update the bar (beat 1) and phrase estimates.
    fn record_beat(&mut self, bass_flux: f32, mid_flux: f32, hi_flux: f32, spec: &[f32; NB]) {
        let bp = self.beat_pos;
        let near = bp.round();
        if (bp - near).abs() < 0.18 {
            let r = self.beat_rec(near as i64);
            r.kick = r.kick.max(bass_flux);
            r.snare = r.snare.max(mid_flux);
            r.crash = r.crash.max(hi_flux);
        }
        // notes belong to the beat at the middle of the long window (it lags behind the clock)
        let lag = self.long_win as f64 * 0.5 / self.sr as f64 * self.bpm as f64 / 60.0;
        let ni = (bp - lag).floor() as i64;
        let (chroma, bass) = (self.chroma_now, self.bass_now);
        if self.beats.back().map(|r| ni >= r.idx - 8).unwrap_or(true) {
            let r = self.beat_rec(ni);
            for i in 0..NC {
                r.chroma[i] += chroma[i];
                r.bass_notes[i] += bass[i];
            }
            r.tones += 1;
        }
        let fl = bp.floor() as i64;
        if fl != self.spec_idx {
            let done = self.spec_idx;
            if self.spec_n > 0 {
                let n = self.spec_n as f32;
                let avg: [f32; NB] = std::array::from_fn(|i| self.spec_acc[i] / n);
                let r = self.beat_rec(done);
                r.spec = avg;
                r.has_spec = true;
            }
            self.spec_acc = [0.0; NB];
            self.spec_n = 0;
            self.spec_idx = fl;
            if fl == done + 1 {
                // the beat before `done` is complete now, its notes included
                if let Some(r) = self.beats.iter().rev().find(|r| r.idx == done - 1).filter(|r| r.has_spec) {
                    let t = r.tones.max(1) as f32;
                    let log = BeatLog {
                        idx: r.idx,
                        kick: r.kick,
                        snare: r.snare,
                        crash: r.crash,
                        spec: r.spec,
                        chroma: std::array::from_fn(|i| r.chroma[i] / t),
                        bass_notes: std::array::from_fn(|i| r.bass_notes[i] / t),
                    };
                    // the clock moved back: forget the beats it will hear again
                    while self.logs.back().map(|b| b.idx >= log.idx).unwrap_or(false) {
                        self.logs.pop_back();
                        self.logp.pop_back();
                    }
                    self.logs.push_back(log.clone());
                    self.logp.push_back(None);
                    while self.logs.len() > 460 {
                        self.logs.pop_front();
                        self.logp.pop_front();
                    }
                    self.beat_done = Some(log);
                }
                self.estimate_meter(done);
            }
        }
        for i in 0..NB {
            self.spec_acc[i] += spec[i];
        }
        self.spec_n += 1;
    }

    /// Per-beat change ("novelty"): spectrum of beats b, b+1 against b-2, b-1. Chord and bass-note
    /// changes, new instruments and section changes land on beat 1.
    fn novelty_map(&self) -> std::collections::HashMap<i64, f32> {
        let mut by_idx = std::collections::HashMap::new();
        for r in self.beats.iter().filter(|r| r.has_spec) {
            by_idx.insert(r.idx, &r.spec);
        }
        let mut nov = std::collections::HashMap::new();
        for r in self.beats.iter() {
            let b = r.idx;
            if let (Some(a0), Some(a1), Some(p0), Some(p1)) = (by_idx.get(&b), by_idx.get(&(b + 1)), by_idx.get(&(b - 2)), by_idx.get(&(b - 1))) {
                let after: [f32; NB] = std::array::from_fn(|i| (a0[i] + a1[i]) * 0.5);
                let before: [f32; NB] = std::array::from_fn(|i| (p0[i] + p1[i]) * 0.5);
                nov.insert(b, spec_dist(&after, &before));
            }
        }
        nov
    }

    fn estimate_meter(&mut self, newest: i64) {
        if self.beats.len() < 24 {
            return;
        }
        let nov = self.novelty_map();
        let mean = |f: &dyn Fn(&BeatRec) -> f32| -> f32 {
            let v: Vec<f32> = self.beats.iter().map(f).collect();
            (v.iter().sum::<f32>() / v.len().max(1) as f32).max(1e-6)
        };
        let mk = mean(&|r| r.kick);
        let ms = mean(&|r| r.snare);
        let mc = mean(&|r| r.crash);
        let mn = (nov.values().sum::<f32>() / nov.len().max(1) as f32).max(1e-6);

        // --- beat 1 of the bar: changes and crashes on 1, snare/clap on 2 and 4 (the clue
        // weights can be learned from grids the person corrected, see grid.rs)
        let mut phi = [[0.0f32; NM]; 4];
        let mut wsum = 0.0f32;
        for r in &self.beats {
            let age = (newest - r.idx).max(0) as f32;
            let w = 0.985f32.powf(age);
            wsum += w;
            let n = nov.get(&r.idx).copied().unwrap_or(0.0) / mn;
            let (k, s, c) = (r.kick / mk, r.snare / ms, r.crash / mc);
            for (p, f) in phi.iter_mut().enumerate() {
                match (r.idx - p as i64).rem_euclid(4) {
                    0 => {
                        f[0] += w * n;
                        f[1] += w * c;
                        f[2] += w * k;
                        f[3] += w * s;
                    }
                    2 => {
                        f[4] += w * n;
                        f[5] += w * s;
                    }
                    _ => f[6] += w * s,
                }
            }
        }
        for f in phi.iter_mut() {
            for v in f.iter_mut() {
                *v /= wsum.max(1e-6);
            }
        }
        let mw = self.learned.meter_w;
        let beats_ago = self.beat_pos - newest as f64;
        self.meter_sample = Some((newest, beats_ago, phi));
        // the learned model decides when there is one in use, else the clue weights
        let (score, margin, conf_bar) = match self.net_scores(newest) {
            Some(s) => {
                let mut sorted = s;
                sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                (s, crate::beatone::MARGIN, ((sorted[0] - sorted[1]) / 0.15).clamp(0.0, 1.0))
            }
            None => {
                let score: [f32; 4] = std::array::from_fn(|p| (0..NM).map(|i| mw[i] * phi[p][i]).sum());
                let scale = score.iter().map(|v| v.abs()).sum::<f32>() / 4.0 + 1e-6;
                let mut sorted = score;
                sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                (score, 0.12 * scale, ((sorted[0] - sorted[1]) / scale).clamp(0.0, 1.0))
            }
        };
        self.dbg_scores = score;
        let (best, _) = score.iter().enumerate().fold((0usize, f32::MIN), |acc, (i, v)| if *v > acc.1 { (i, *v) } else { acc });
        let manual = self.beat_pos < self.manual_until;
        if !manual {
            let best = best as i64;
            let cur = self.downbeat as usize;
            let clearly = score[best as usize] - score[cur] > margin;
            if best != self.downbeat && clearly {
                if self.downbeat_cand.0 == best {
                    self.downbeat_cand.1 += 1;
                } else {
                    self.downbeat_cand = (best, 1);
                }
                // switch only when it stays the better guess for 4 beats in a row
                if self.downbeat_cand.1 >= 4 {
                    // keep the phrase where it was in time
                    let old_bar = (newest - self.downbeat).div_euclid(4);
                    let new_bar = (newest - best).div_euclid(4);
                    self.phrase_bar = (self.phrase_bar + new_bar - old_bar).rem_euclid(8);
                    self.downbeat = best;
                    self.downbeat_cand = (best, 0);
                }
            } else {
                self.downbeat_cand = (self.downbeat, 0);
            }
        }

        // --- phrase start (8-bar grid), once per bar
        if (newest - self.downbeat).rem_euclid(4) == 3 {
            let conf_phrase = self.estimate_phrase(&nov, mn, mc, manual);
            self.meter_conf = if manual { 1.0 } else { 0.5 * conf_bar + 0.5 * conf_phrase };
        } else if !manual {
            self.meter_conf = self.meter_conf * 0.9 + 0.1 * (0.5 * conf_bar + 0.5 * self.meter_conf);
        }
    }

    /// The learned model's scores for the four beat-1 candidates at beat `newest` (None without a
    /// model in use or before it heard enough). Each complete beat is judged once.
    fn net_scores(&mut self, newest: i64) -> Option<[f32; 4]> {
        let net = self.one_net.clone()?;
        let id = Arc::as_ptr(&net) as usize;
        if id != self.lp_of {
            self.logp.iter_mut().for_each(|v| *v = None);
            self.lp_of = id;
        }
        let logs = self.logs.make_contiguous();
        for j in 0..logs.len() {
            if self.logp[j].is_none() {
                if let Some(f) = crate::beatone::features(logs, j) {
                    self.logp[j] = Some(net.logp(&f));
                }
            }
        }
        crate::beatone::decide(self.logs.iter().zip(&self.logp).filter_map(|(b, l)| Some((b.idx, (*l)?))), newest)
    }

    /// Big changes (new section, new instruments, crash on 1) happen at the start of 8-bar phrases.
    fn estimate_phrase(&mut self, nov: &std::collections::HashMap<i64, f32>, mn: f32, mc: f32, manual: bool) -> f32 {
        let db = self.downbeat;
        // bar vectors: average spectrum of the bar's four beats
        let mut bars: std::collections::BTreeMap<i64, ([f32; NB], u32, f32)> = std::collections::BTreeMap::new();
        for r in self.beats.iter().filter(|r| r.has_spec) {
            let bar = (r.idx - db).div_euclid(4);
            let e = bars.entry(bar).or_insert(([0.0; NB], 0, 0.0));
            for i in 0..NB {
                e.0[i] += r.spec[i];
            }
            e.1 += 1;
            if (r.idx - db).rem_euclid(4) == 0 {
                e.2 = nov.get(&r.idx).copied().unwrap_or(0.0) / mn + 0.5 * r.crash / mc;
            }
        }
        let full: Vec<(i64, [f32; NB], f32)> = bars
            .into_iter()
            .filter(|(_, v)| v.1 == 4)
            .map(|(k, v)| (k, std::array::from_fn(|i| v.0[i] / 4.0), v.2))
            .collect();
        if full.len() < 9 {
            return 0.0;
        }
        let mut bn: Vec<(i64, f32)> = vec![];
        for w in full.windows(2) {
            if w[1].0 == w[0].0 + 1 {
                bn.push((w[1].0, spec_dist(&w[1].1, &w[0].1)));
            }
        }
        let mb = (bn.iter().map(|x| x.1).sum::<f32>() / bn.len().max(1) as f32).max(1e-6);
        let beat1: std::collections::HashMap<i64, f32> = full.iter().map(|(k, _, b1)| (*k, *b1)).collect();
        let newest_bar = full.last().map(|x| x.0).unwrap_or(0);
        // section changes the analysis noticed (about a beat late) point at the bar they began in
        let hints: Vec<i64> = self.section_hints.iter().map(|b| ((b - 1.0 - db as f64) / 4.0).round() as i64).collect();
        // clues per candidate start q: (sound change, beat-1 accent, noticed section change) on
        // bar 1, bar 5 or bar 3/7 of q's phrases; the weights can be learned (grid.rs)
        let mut phi = [[0.0f32; NP]; 8];
        let mut wsum = 0.0f32;
        for (k, v) in &bn {
            let age = (newest_bar - k).max(0) as f32;
            let w = 0.97f32.powf(age);
            wsum += w;
            let clue = [v / mb, beat1.get(k).copied().unwrap_or(0.0), if hints.contains(k) { 1.0 } else { 0.0 }];
            for (q, f) in phi.iter_mut().enumerate() {
                let slot = match (k - q as i64).rem_euclid(8) {
                    0 => 0,
                    4 => 1,
                    2 | 6 => 2,
                    _ => continue,
                };
                for (c, x) in clue.iter().enumerate() {
                    f[c * 3 + slot] += w * x;
                }
            }
        }
        for f in phi.iter_mut() {
            for v in f.iter_mut() {
                *v /= wsum.max(1e-6);
            }
        }
        self.phrase_sample = Some((newest_bar, db + 4 * newest_bar, phi));
        let pw = self.learned.phrase_w;
        let score: [f32; 8] = std::array::from_fn(|q| (0..NP).map(|i| pw[i] * phi[q][i]).sum());
        let (best, _) = score.iter().enumerate().fold((0usize, f32::MIN), |acc, (i, v)| if *v > acc.1 { (i, *v) } else { acc });
        let scale = score.iter().map(|v| v.abs()).sum::<f32>() / 8.0 + 1e-6;
        let mut sorted = score;
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let conf = ((sorted[0] - sorted[1]) / scale).clamp(0.0, 1.0);
        if !manual {
            let best = best as i64;
            if best != self.phrase_bar && score[best as usize] - score[self.phrase_bar as usize] > 0.15 * scale {
                if self.phrase_cand.0 == best {
                    self.phrase_cand.1 += 1;
                } else {
                    self.phrase_cand = (best, 1);
                }
                if self.phrase_cand.1 >= 2 {
                    self.phrase_bar = best;
                    self.phrase_cand = (best, 0);
                }
            } else {
                self.phrase_cand = (self.phrase_bar, 0);
            }
        }
        conf
    }

    fn estimate_tempo(&mut self) {
        let len = self.onset.len();
        if (len as f32) < self.fps * 4.0 {
            return;
        }
        let env: Vec<f32> = self.onset.iter().cloned().collect();
        let mean = env.iter().sum::<f32>() / len as f32;
        let env: Vec<f32> = env.iter().map(|v| v - mean).collect();
        let min_lag = (self.fps * 60.0 / 190.0).floor() as usize;
        let max_lag = ((self.fps * 60.0 / 60.0).ceil() as usize).min(len / 2);
        if max_lag <= min_lag + 2 {
            return;
        }
        let acf = |l: usize| -> f32 {
            if l >= len {
                return 0.0;
            }
            let mut s = 0.0;
            for i in l..len {
                s += env[i] * env[i - l];
            }
            s / (len - l) as f32
        };
        let mut raw = vec![0.0f32; max_lag + 2];
        for (l, r) in raw.iter_mut().enumerate().take(max_lag + 2).skip(min_lag.saturating_sub(1)) {
            *r = acf(l);
        }
        let mut best = (0usize, f32::MIN);
        let mut sum_pos = 0.0f32;
        let mut cnt = 0.0f32;
        for l in min_lag..=max_lag {
            let bpm = 60.0 * self.fps / l as f32;
            let prior = (-0.5 * ((bpm / self.learned.tempo_center).log2() / 0.6).powi(2)).exp();
            let two = if 2 * l < len { acf(2 * l) } else { 0.0 };
            let score = (raw[l] + 0.5 * two) * (0.4 + 0.6 * prior);
            if raw[l] > 0.0 {
                sum_pos += raw[l];
                cnt += 1.0;
            }
            if score > best.1 {
                best = (l, score);
            }
        }
        let l = best.0;
        if l <= min_lag || l >= max_lag {
            return;
        }
        let (a, b, c) = (raw[l - 1], raw[l], raw[l + 1]);
        let denom = a - 2.0 * b + c;
        let shift = if denom.abs() > 1e-9 { (0.5 * (a - c) / denom).clamp(-0.5, 0.5) } else { 0.0 };
        let lag = l as f32 + shift;
        let est = self.double_slow(self.learned.fold(60.0 * self.fps / lag));
        self.conf = (b / (sum_pos / cnt.max(1.0) + 1e-9) / 4.0).clamp(0.0, 1.0);
        self.bpm_hist.push_back(est);
        if self.bpm_hist.len() > 9 {
            self.bpm_hist.pop_front();
        }
        let mut sorted: Vec<f32> = self.bpm_hist.iter().cloned().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = sorted[sorted.len() / 2];
        if ((med - self.bpm) / self.bpm).abs() < 0.04 {
            self.bpm = self.bpm * 0.85 + med * 0.15;
        } else {
            let last4: Vec<f32> = self.bpm_hist.iter().rev().take(4).cloned().collect();
            if last4.len() == 4 && last4.iter().all(|v| ((v - med) / med).abs() < 0.03) {
                self.bpm = med;
            }
        }
    }

    fn correct_phase(&mut self) {
        let len = self.beat_onset.len();
        let period = self.fps * 60.0 / self.bpm;
        let span = (self.fps * 6.0).min(len as f32);
        let k_max = (span / period).floor() as usize;
        if k_max < 3 {
            return;
        }
        let get = |x: f32| -> f32 {
            let i = x.floor() as usize;
            let t = x - i as f32;
            if i + 1 >= len {
                return 0.0;
            }
            let a = self.beat_onset[len - 1 - i];
            let b = self.beat_onset[len - 2 - i];
            a + (b - a) * t
        };
        let mut best = (0.0f32, f32::MIN);
        let mut total = 0.0;
        let steps = (period * 2.0).ceil() as usize;
        for st in 0..steps {
            let o = st as f32 * 0.5;
            let mut s = 0.0;
            for k in 0..k_max - 1 {
                s += get(o + k as f32 * period);
            }
            total += s;
            if s > best.1 {
                best = (o, s);
            }
        }
        let mean = total / steps.max(1) as f32;
        if best.1 < mean * 1.3 {
            return;
        }
        let target = best.0 / period; // beats since last beat
        let cur = fract(self.beat_pos) as f32;
        let mut d = target - cur;
        if d > 0.5 {
            d -= 1.0;
        }
        if d < -0.5 {
            d += 1.0;
        }
        self.beat_pos += (d * 0.2) as f64;
    }

    fn slope(h: &VecDeque<f32>, rate: f32) -> f32 {
        let n = h.len();
        if n < 10 {
            return 0.0;
        }
        let take = n.min((rate * 8.0) as usize);
        let ys: Vec<f32> = h.iter().skip(n - take).cloned().collect();
        let m = ys.len() as f32;
        let mx = (m - 1.0) / 2.0;
        let my = ys.iter().sum::<f32>() / m;
        let mut num = 0.0;
        let mut den = 0.0;
        for (i, y) in ys.iter().enumerate() {
            let dx = i as f32 - mx;
            num += dx * (y - my);
            den += dx * dx;
        }
        num / den.max(1e-9) * rate
    }

    #[allow(clippy::too_many_arguments)]
    fn update_mood_section(&mut self, silent: bool, ef: f32, emid: f32, elong: f32, bass: f32, bass_l: f32, high: f32, high_l: f32, bright: f32) {
        let rate = self.fps / 8.0;
        // mood
        let cand = if silent || elong < 0.18 {
            Mood::Ruhig
        } else if elong >= 0.6 && bass > 0.5 && bright < 0.3 {
            Mood::Duester
        } else if elong >= 0.62 && bright >= 0.32 {
            Mood::Euphorisch
        } else if elong >= 0.5 {
            Mood::Energetisch
        } else if self.bpm < 105.0 && elong < 0.5 {
            Mood::Warm
        } else {
            Mood::Groovy
        };
        if cand == self.mood_cand {
            self.mood_frames += 1;
        } else {
            self.mood_cand = cand;
            self.mood_frames = 0;
        }
        if self.mood_frames as f32 > rate * 4.0 {
            self.mood = cand;
        }

        // section
        self.section_frames += 1;
        let age = self.section_frames as f32 / rate;
        let beat_s = 60.0 / self.bpm;
        let e_slope = Self::slope(&self.energy_hist, rate);
        let h_slope = Self::slope(&self.high_hist, rate);
        // Spectral cues are more reliable than loudness (which is normalised adaptively):
        // a breakdown loses the kick/bass, a build-up adds rising highs (snare rolls, risers),
        // and a drop is the bass coming back after a breakdown or build-up.
        let bass_ratio = bass / bass_l.max(0.02);
        let high_ratio = high / high_l.max(0.005);
        // the long averages need ~10 s to settle before ratios mean anything
        let warm = self.frames as f32 > self.fps * 10.0;
        let kick_gone = warm && bass_l > 0.08 && bass_ratio < 0.35;
        let bass_back = warm && bass > 0.25 && bass_ratio > 0.9;
        // a crash cymbal is a short spike; a build-up keeps the highs up for seconds
        let _ = high_ratio;
        let rising_highs = warm && self.high_slow.v / high_l.max(0.005) > 1.8 && h_slope >= 0.0;
        // a drop is the bass coming *back*: it must have been missing in the last seconds
        let bass_back = bass_back && self.bass_floor < bass_l * 0.5;
        // what the small AI model (brain.rs) sees, all roughly 0..1
        let sq = |v: f32, k: f32| 0.5 + 0.5 * (v * k).tanh();
        let f: [f32; NF] = [
            ef,
            emid,
            elong,
            ((emid - elong) * 2.0 + 0.5).clamp(0.0, 1.0),
            bass.clamp(0.0, 1.0),
            bass_l.clamp(0.0, 1.0),
            (bass / bass_l.max(0.02)).min(3.0) / 3.0,
            (self.high_slow.v / high_l.max(0.005)).min(4.0) / 4.0,
            self.dbg_parts[3],
            self.density,
            (self.kick_level / self.kick_peak.max(1e-3)).clamp(0.0, 1.0),
            (self.bass_floor / bass_l.max(0.02)).clamp(0.0, 2.0) / 2.0,
            sq(e_slope, 30.0),
            sq(h_slope, 30.0),
            bright,
            self.dbg_parts[0],
        ];
        self.features = if silent { [0.0; NF] } else { f };
        self.feature_seq += 1;
        self.feat_hist.push_back(self.features);
        while self.feat_hist.len() > (rate * 12.0) as usize {
            self.feat_hist.pop_front();
        }

        // a sudden hole in the music right after a build-up is a fake drop (a moment of
        // silence or a gag before the real drop); it lasts at most two bars
        let hole = self.quiet_frames as f32 > self.fps * 0.15;
        let in_fake = self.section == Section::FakeDrop && age < beat_s * 8.0;
        let new = if hole && (self.section == Section::Aufbau || in_fake) {
            Section::FakeDrop
        } else if self.quiet_frames > 0 && self.section == Section::Aufbau {
            // the music just stopped during a build-up: wait a moment, it may be a fake drop
            Section::Aufbau
        } else if silent {
            Section::Stille
        } else if in_fake && !hole && (bass > bass_l * 0.6 || ef > 0.5) {
            // the music is back after the fake drop: that's the real drop
            Section::Drop
        } else if in_fake {
            Section::FakeDrop
        } else if self.section == Section::Drop && (age < beat_s * 32.0 || (age < beat_s * 64.0 && !kick_gone && emid >= elong * 0.9)) {
            Section::Drop
        } else if matches!(self.section, Section::Aufbau | Section::Breakdown | Section::FakeDrop) && bass_back && !rising_highs {
            Section::Drop
        } else if ef > emid * 1.3 && ef > 0.55 && bass > bass_l * 1.4 && elong > 0.3 && self.frames as f32 > self.fps * 10.0 {
            Section::Drop
        } else if rising_highs || (e_slope > 0.012 && emid > 0.2 && elong > 0.3 && (h_slope > 0.0 || bass < bass_l * 0.85)) {
            Section::Aufbau
        } else if kick_gone || (emid < elong * 0.7 && bass < bass_l * 0.75) {
            Section::Breakdown
        } else if elong < 0.3 {
            Section::Ruhig
        } else {
            Section::Groove
        };
        // after a pause the music starts with an intro, until the first build-up, drop or
        // breakdown (or 32 bars at most)
        if self.section == Section::Stille && age > 2.0 {
            self.intro_open = true;
        }
        if matches!(new, Section::Aufbau | Section::Drop | Section::Breakdown | Section::FakeDrop) || (self.section == Section::Intro && age > beat_s * 128.0) {
            self.intro_open = false;
        }
        let new = if self.intro_open && matches!(new, Section::Groove | Section::Ruhig) { Section::Intro } else { new };
        if new != self.section {
            let can_leave = age > 3.0
                || matches!(new, Section::Drop | Section::FakeDrop)
                || self.section == Section::FakeDrop
                || self.section == Section::Stille
                || new == Section::Stille;
            if can_leave {
                if new != Section::Stille && self.section != Section::Stille {
                    self.section_hints.push_back(self.beat_pos);
                    while self.section_hints.len() > 8 {
                        self.section_hints.pop_front();
                    }
                }
                self.section = new;
                self.section_frames = 0;
            }
        }
    }

    fn snapshot(&self) -> AnalysisSnapshot {
        AnalysisSnapshot {
            source: String::new(),
            running: true,
            error: None,
            sample_rate: self.sr as u32,
            bpm: self.bpm,
            bpm_confidence: if self.lock_bpm.is_some() { 1.0 } else { self.conf },
            // the learned offset: the true beat comes `offset_ms` after the analysis' own
            beat_pos: self.beat_pos - self.learned.offset_ms as f64 / 1000.0 * self.bpm as f64 / 60.0,
            at: Instant::now(),
            downbeat: self.downbeat,
            phrase_bar: self.phrase_bar,
            meter_conf: self.meter_conf,
            level_db: self.level_db,
            energy: self.e_fast.v,
            energy_mid: self.e_mid.v,
            energy_long: self.e_long.v,
            bass: self.bass.v,
            mid: self.mid.v,
            high: self.high.v,
            brightness: self.bright.v,
            mood: self.mood,
            section: self.section,
            spectrum: self.spectrum.clone(),
            onset_hist: self.onset.iter().rev().take(260).rev().cloned().collect(),
            energy_hist: self.energy_hist.iter().cloned().collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Demo signal: a 64-bar dance track with groove, breakdown, build-up and drop.

pub(crate) struct Demo {
    sr: f32,
    t: u64,
    kick_phase: f32,
    bass_phase: f32,
    pad: [f32; 3],
    rng: u64,
    hp: f32,
    /// Start this many beats into the track (tests: the analysis must find beat 1 itself).
    offset: f64,
    clap: bool,
    /// a fake drop: the last two beats of the build-up are silent
    pub(crate) fake_drop: bool,
}

impl Demo {
    pub(crate) fn new(sr: f32) -> Demo {
        Demo { sr, t: 0, kick_phase: 0.0, bass_phase: 0.0, pad: [0.0; 3], rng: 0x1234_5678, hp: 0.0, offset: 0.0, clap: true, fake_drop: false }
    }

    /// Beat position of the track at the next sample.
    #[cfg(test)]
    pub(crate) fn beat(&self) -> f64 {
        self.t as f64 / (self.sr as f64 * 60.0 / DEMO_BPM as f64) + self.offset
    }

    fn noise(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    pub(crate) fn sample(&mut self) -> f32 {
        let spb = self.sr as f64 * 60.0 / DEMO_BPM as f64;
        let beat = self.t as f64 / spb + self.offset;
        self.t += 1;
        let bar = ((beat / 4.0).floor() as i64).rem_euclid(64);
        let bf = fract(beat) as f32;
        let bt = bf * (spb as f32 / self.sr);
        let groove = bar < 16 || bar >= 48;
        let breakdown = (16..24).contains(&bar);
        let build = (24..32).contains(&bar);
        let drop = (32..48).contains(&bar);
        let mut out = 0.0f32;
        let dt = 1.0 / self.sr;
        // kick
        let kick_on = groove || drop || (build && bar < 28);
        if kick_on {
            let env = (-bt * 16.0).exp();
            let f = 48.0 + 110.0 * (-bt * 35.0).exp();
            self.kick_phase += std::f32::consts::TAU * f * dt;
            out += self.kick_phase.sin() * env * if drop { 0.95 } else { 0.75 };
        }
        // offbeat hat
        let n = self.noise();
        self.hp = n - self.hp * 0.2;
        if groove || drop {
            let ht = (bf - 0.5).max(0.0) * (spb as f32 / self.sr);
            if bf >= 0.5 {
                out += self.hp * (-ht * 50.0).exp() * 0.22;
            }
            if drop {
                let q = fract(beat * 4.0) as f32 * (spb as f32 / self.sr) / 4.0;
                out += self.hp * (-q * 90.0).exp() * 0.08;
            }
        }
        // clap on 2 and 4
        let beat_in_bar = (beat.floor() as i64).rem_euclid(4);
        if self.clap && (groove || drop) && (beat_in_bar == 1 || beat_in_bar == 3) {
            out += n * (-bt * 22.0).exp() * 0.22;
        }
        // crash on beat 1 of every 8-bar phrase
        if (groove || drop) && bar % 8 == 0 && beat_in_bar == 0 {
            let ct = bt;
            out += self.hp * (-ct * 2.5).exp() * 0.12;
        }
        // bass on offbeats
        if groove || drop {
            if bf >= 0.5 {
                let f = if (bar / 2) % 2 == 0 { 55.0 } else { 49.0 };
                self.bass_phase = (self.bass_phase + f * dt).fract();
                let env = (-((bf - 0.5) * spb as f32 / self.sr) * 6.0).exp();
                out += (self.bass_phase * 2.0 - 1.0) * env * if drop { 0.35 } else { 0.25 };
            }
        }
        // pad in breakdown & build
        if breakdown || build {
            let freqs = [220.0f32, 277.18, 329.63];
            for (i, f) in freqs.iter().enumerate() {
                self.pad[i] += std::f32::consts::TAU * f * dt;
                out += self.pad[i].sin() * 0.06;
            }
        }
        // build-up snare roll + riser
        if build {
            let prog = ((bar - 24) as f32 + bf / 4.0 + (beat.rem_euclid(4.0) as f32) / 4.0) / 8.0;
            let div = if prog < 0.5 { 1.0 } else if prog < 0.75 { 2.0 } else { 4.0 };
            let st = fract(beat * div) as f32 * (spb as f32 / self.sr) / div as f32;
            out += n * (-st * 30.0).exp() * (0.15 + 0.35 * prog);
            out += self.hp * prog * 0.12;
        }
        if self.fake_drop && bar == 31 && beat.rem_euclid(4.0) >= 2.0 {
            return 0.0;
        }
        out.clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_demo_tempo_and_sections() {
        let sr = 44100.0;
        let mut demo = Demo::new(sr);
        let mut an = Analyzer::new(sr);
        let mut last = None;
        let mut sections = std::collections::BTreeSet::new();
        let mut bpm_at_10s = 0.0;
        let mut early_drop = false;
        // 64 bars at 126 BPM ~ 122 s; run the whole track
        let total = (sr * 125.0) as usize;
        for i in 0..total {
            if let Some(s) = an.push(demo.sample()) {
                sections.insert(format!("{:?}", s.section));
                if (i as f32) < sr * 28.0 && s.section == Section::Drop {
                    early_drop = true;
                }
                let spbar = (sr * 4.0 * 60.0 / DEMO_BPM) as usize;
                if i % spbar < 512 && std::env::var("AL_DEBUG").is_ok() {
                    eprintln!(
                        "bar {:>3} e {:.2} mid {:.2} long {:.2} dens {:.2} bass {:.2} high {:.2} bright {:.2} {:?} {:?}",
                        i / spbar, s.energy, s.energy_mid, s.energy_long, an.density, s.bass, s.high, s.brightness, s.section, s.mood
                    );
                }
                if i as f32 > sr * 10.0 && bpm_at_10s == 0.0 {
                    bpm_at_10s = s.bpm;
                }
                last = Some(s);
            }
        }
        let s = last.expect("snapshots");
        assert!(!early_drop, "drop detected during the intro");
        assert!(sections.contains("Breakdown"), "sections: {sections:?}");
        assert!(sections.contains("Aufbau"), "sections: {sections:?}");
        eprintln!("bpm after 10 s: {bpm_at_10s:.1}, end: {:.1}, sections {:?}", s.bpm, sections);
        assert!((bpm_at_10s - 126.0).abs() < 2.0, "bpm after 10 s = {bpm_at_10s}");
        assert!((s.bpm - 126.0).abs() < 2.0, "bpm = {}", s.bpm);
        assert!(sections.contains("Drop"), "sections: {sections:?}");
    }

    /// A plain kick at 90 BPM: heard as is without the limit, doubled to 180 with it (in EDM
    /// such a tempo means only every second beat was found).
    #[test]
    fn slow_tempo_is_doubled() {
        let sr = 44100.0;
        let run = |min_bpm: f32| -> f32 {
            let mut an = Analyzer::new(sr);
            an.min_bpm = min_bpm;
            let spb = sr * 60.0 / 90.0;
            let mut bpm = 0.0;
            for i in 0..(sr * 20.0) as usize {
                let t = (i as f32 % spb) / sr;
                let x = (t * 55.0 * std::f32::consts::TAU).sin() * (-t * 18.0).exp() * 0.8;
                if let Some(s) = an.push(x) {
                    bpm = s.bpm;
                }
            }
            bpm
        };
        let plain = run(0.0);
        let doubled = run(100.0);
        assert!((plain - 90.0).abs() < 2.0, "without the limit: {plain}");
        assert!((doubled - 180.0).abs() < 3.0, "with the limit: {doubled}");
        let mut an = Analyzer::new(sr);
        an.min_bpm = 100.0;
        assert_eq!(an.double_slow(87.0), 174.0);
        assert_eq!(an.double_slow(45.0), 180.0);
        assert_eq!(an.double_slow(128.0), 128.0);
    }

    /// A demo whose build-up ends in two silent beats: that pause is a fake drop, followed by
    /// the real drop; the first bars after the start are the intro.
    #[test]
    fn finds_fake_drop_and_intro() {
        let sr = 44100.0;
        let mut demo = Demo::new(sr);
        demo.fake_drop = true;
        let mut an = Analyzer::new(sr);
        let (mut fake_at, mut drop_after, mut intro, mut fake_elsewhere) = (None, false, 0u32, 0u32);
        for _ in 0..(sr * 248.0) as usize {
            let beat = demo.beat();
            let bar = (beat / 4.0).floor() as i64;
            if let Some(s) = an.push(demo.sample()) {
                if (64 + 31..64 + 33).contains(&bar) && std::env::var("AL_DEBUG").is_ok() {
                    eprintln!("beat {:.2} {:?} quiet {} db {:.1} ref {:.1}", beat - 256.0, s.section, an.quiet_frames, an.level_db, an.db_ref);
                }
                if bar < 8 && s.section == Section::Intro {
                    intro += 1;
                }
                if s.section == Section::FakeDrop {
                    if bar == 64 + 31 || bar == 64 + 32 {
                        fake_at.get_or_insert(beat - 64.0 * 4.0);
                    } else if bar >= 64 {
                        fake_elsewhere += 1;
                    }
                }
                if fake_at.is_some() && (64 + 32..64 + 34).contains(&bar) && s.section == Section::Drop {
                    drop_after = true;
                }
            }
        }
        eprintln!("fake drop first seen at beat {fake_at:?}, drop after: {drop_after}, intro snapshots {intro}");
        let at = fake_at.expect("fake drop found");
        assert!((126.0..128.5).contains(&at), "fake drop at beat {at}");
        assert!(drop_after, "the real drop follows the fake drop");
        assert_eq!(fake_elsewhere, 0);
        assert!(intro > 50, "the start is the intro");
    }

    /// Average mid-term energy per demo section (bars by the demo's own clock).
    #[test]
    fn energy_follows_the_song() {
        let sr = 44100.0;
        let mut demo = Demo::new(sr);
        let mut an = Analyzer::new(sr);
        let mut acc: std::collections::BTreeMap<&str, (f32, u32)> = Default::default();
        // play the track twice and judge the second time: energy is measured against what the
        // song has already shown (a drop), as it is in a live set
        for _ in 0..(sr * 248.0) as usize {
            let bar = (demo.beat() / 4.0).floor() as i64;
            if let Some(s) = an.push(demo.sample()) {
                if bar < 64 {
                    continue;
                }
                // judge each section from its middle on (the averages need a moment)
                let name = match bar - 64 {
                    10..=15 => "groove",
                    20..=23 => "breakdown",
                    29..=31 => "aufbau",
                    38..=47 => "drop",
                    _ => continue,
                };
                let e = acc.entry(name).or_insert((0.0, 0));
                e.0 += s.energy_mid;
                e.1 += 1;
                if e.1 % 200 == 1 && std::env::var("AL_DEBUG").is_ok() {
                    eprintln!("{name}: loud/low/dens/hi {:?}", an.dbg_parts);
                }
            }
        }
        let avg = |k: &str| acc.get(k).map(|v| v.0 / v.1.max(1) as f32).unwrap_or(-1.0);
        let (g, b, a, d) = (avg("groove"), avg("breakdown"), avg("aufbau"), avg("drop"));
        eprintln!("energy: groove {g:.2} breakdown {b:.2} aufbau {a:.2} drop {d:.2}");
        assert!(b < 0.4, "breakdown should be low: {b}");
        assert!(g > b + 0.2, "groove {g} should be well above breakdown {b}");
        assert!(d > g + 0.05, "drop {d} should be above groove {g}");
        assert!(d > 0.75, "drop should be near the top: {d}");
        assert!(a > b, "build-up {a} should be above breakdown {b}");
    }

    /// Run the demo starting at some beat of a bar and check that beat 1 and the start of each
    /// 8-bar phrase are found (share of snapshots after the first 40 s that are right).
    fn meter_accuracy(offset: f64, clap: bool) -> (f32, f32) {
        let sr = 44100.0;
        let mut demo = Demo::new(sr);
        demo.offset = offset;
        demo.clap = clap;
        let mut an = Analyzer::new(sr);
        let (mut n, mut ok_beat, mut ok_phrase) = (0u32, 0u32, 0u32);
        for i in 0..(sr * 125.0) as usize {
            let true_beat = demo.beat();
            if let Some(s) = an.push(demo.sample()) {
                let spbar = (sr * 4.0 * 60.0 / DEMO_BPM) as usize;
                if i % spbar < 512 && std::env::var("AL_DEBUG").is_ok() {
                    let shift = (true_beat - s.beat_pos).round() as i64;
                    let ph = true_beat - s.beat_pos - shift as f64;
                    let sc: Vec<String> = an.dbg_scores.iter().map(|v| format!("{v:.1}")).collect();
                    eprintln!(
                        "bar {:>3} shift {shift} phase {ph:+.2} down {} ok {} phrase {} exp {} conf {:.2} scores {:?} {:?}",
                        i / spbar,
                        s.downbeat,
                        (s.downbeat + shift).rem_euclid(4) == 0,
                        s.phrase_bar,
                        (-(s.downbeat + shift).div_euclid(4)).rem_euclid(8),
                        s.meter_conf,
                        sc,
                        s.section
                    );
                }
                if (i as f32) < sr * 40.0 {
                    continue;
                }
                let shift = (true_beat - s.beat_pos).round() as i64;
                n += 1;
                if (s.downbeat + shift).rem_euclid(4) == 0 {
                    ok_beat += 1;
                    let expect = (-(s.downbeat + shift).div_euclid(4)).rem_euclid(8);
                    if s.phrase_bar == expect {
                        ok_phrase += 1;
                    }
                }
            }
        }
        (ok_beat as f32 / n as f32, ok_phrase as f32 / n as f32)
    }

    #[test]
    fn finds_beat_one_and_phrases() {
        for (offset, clap) in [(0.0, true), (1.0, true), (2.0, true), (3.0, true), (6.0, true), (1.0, false), (11.0, false)] {
            let (b, p) = meter_accuracy(offset, clap);
            eprintln!("offset {offset} clap {clap}: beat 1 right {:.0} %, phrase right {:.0} %", b * 100.0, p * 100.0);
            assert!(b > 0.9, "beat 1 found only {:.0} % of the time (offset {offset}, clap {clap})", b * 100.0);
            assert!(p > 0.8, "phrase start found only {:.0} % of the time (offset {offset}, clap {clap})", p * 100.0);
        }
    }
}
