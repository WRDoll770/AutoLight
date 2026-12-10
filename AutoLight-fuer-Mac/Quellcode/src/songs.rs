//! Training songs for the small AI model: the person adds music files, AutoLight analyses each
//! one the same way it listens live (rules + AI model), shows the result bar by bar, the person
//! corrects it (this part is the drop, this the breakdown...), and the corrected song becomes
//! training data. A re-analysis afterwards shows how much better the model got.

use crate::audio::Analyzer;
use crate::brain::{self, Brain, NF};
use crate::grid::{BeatMark, Grid, GridModel, GridStats, Learned, MeterSample, PhraseSample, SongGrid};
use crate::model::Section;
use crate::state::{lock, Shared};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Longest song read (minutes).
const MAX_MINUTES: f32 = 20.0;

// ---------------------------------------------------------------------------
// Decoding

/// Read a music file (mp3, wav, flac, ogg, m4a/aac, ...) as mono samples.
pub fn decode_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut out: Vec<f32> = Vec::new();
    let mut rate = 44100;
    decode_stream(path, &mut |sr, s| {
        rate = sr;
        out.extend_from_slice(s);
        true
    })?;
    if out.len() < rate as usize * 5 {
        return Err("Zu kurz oder nicht lesbar (unter 5 Sekunden Ton)".into());
    }
    Ok((out, rate))
}

/// Decode a music file to mono, handing over pieces of about a second as they are ready
/// (`emit(sample_rate, samples)`; return false to stop).
pub fn decode_stream(path: &Path, emit: &mut dyn FnMut(u32, &[f32]) -> bool) -> Result<(), String> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = std::fs::File::open(path).map_err(|e| format!("Datei lässt sich nicht öffnen: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| format!("Format nicht erkannt: {e}"))?;
    let track = format.default_track(TrackType::Audio).ok_or("Keine Tonspur gefunden")?;
    let track_id = track.id;
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).ok_or("Keine Audio-Parameter")?.clone();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|e| format!("Codec wird nicht unterstützt: {e}"))?;
    let mut sr = params.sample_rate.unwrap_or(44100);
    let mut out: Vec<f32> = Vec::new();
    let mut tmp: Vec<f32> = Vec::new();
    let mut total = 0usize;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::IoError(_)) => break,
            Err(e) => {
                if total == 0 && out.is_empty() {
                    return Err(format!("Lesefehler: {e}"));
                }
                break;
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let ch = buf.spec().channels().count().max(1);
                sr = buf.spec().rate();
                tmp.resize(buf.samples_interleaved(), 0.0);
                buf.copy_to_slice_interleaved(&mut tmp);
                for frame in tmp.chunks(ch) {
                    out.push(frame.iter().sum::<f32>() / ch as f32);
                }
                if out.len() >= sr as usize {
                    total += out.len();
                    if !emit(sr, &out) {
                        return Ok(());
                    }
                    out.clear();
                }
                if total as f32 > sr as f32 * 60.0 * MAX_MINUTES {
                    break;
                }
            }
            Err(Error::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }
    if !out.is_empty() {
        emit(sr, &out);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Songs

#[derive(Clone, Serialize, Deserialize)]
pub struct SongFrame {
    pub t: f32,
    pub bar: u32,
    pub x: [f32; NF],
    /// what the analysis said at this moment
    #[serde(default = "stille")]
    pub auto: Section,
}

fn stille() -> Section {
    Section::Stille
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
pub enum SongStatus {
    Waiting,
    Analysing(f32),
    Ready,
    Failed(String),
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Song {
    pub id: u64,
    pub path: String,
    pub name: String,
    pub duration: f32,
    pub bpm: f32,
    /// start time (s) of each bar
    pub bar_times: Vec<f32>,
    /// what the analysis (rules + AI model) said, per bar
    pub bar_auto: Vec<Section>,
    /// the person's answer per bar (starts as a copy of `bar_auto`)
    pub bar_set: Vec<Section>,
    pub frames: Vec<SongFrame>,
    pub status: SongStatus,
    /// in the model's training data
    pub trained: bool,
    /// share of bars the analysis had right in the first analysis after the last training
    pub accuracy: Option<f32>,
    /// share of bars the analysis had right when it was trained, to show the improvement
    pub accuracy_before: Option<f32>,
    // --- beat grid (the second training)
    /// onset strength per analysis hop (0..255), to draw where the hits are
    #[serde(default)]
    pub env: Vec<u8>,
    #[serde(default)]
    pub env_rate: f32,
    /// the beats the analysis placed
    #[serde(default)]
    pub beats: Vec<BeatMark>,
    /// beat-1 clues, every 4th beat
    #[serde(default)]
    pub meter: Vec<MeterSample>,
    /// the grid the person set (None: the analysis' own)
    #[serde(default)]
    pub grid: Option<Grid>,
    /// the person confirmed the grid: it cuts the bars and is learned from
    #[serde(default)]
    pub grid_confirmed: bool,
    #[serde(default)]
    pub grid_stats: Option<GridStats>,
    /// who confirmed the grid: None = the person, otherwise a teacher program (e.g. "BeatNet")
    #[serde(default)]
    pub grid_by: Option<String>,
    /// phrase clues, once per bar (the third training: where phrases start)
    #[serde(default)]
    pub phrases: Vec<PhraseSample>,
    /// where phrases really start (s), set by a teacher program such as all-in-one
    #[serde(default)]
    pub phrase_starts: Vec<f32>,
    /// who set `phrase_starts`
    #[serde(default)]
    pub phrase_by: Option<String>,
    /// what the analysis heard on each beat (time in s; accents, spectrum, notes), for the
    /// learned beat-1 model (beatone.rs)
    #[serde(default)]
    pub beat_log: Vec<(f32, crate::audio::BeatLog)>,
    /// the bars as the analysis cut them
    #[serde(default)]
    pub auto_bar_times: Vec<f32>,
    /// an outside AI (Claude & co. over MCP) labelled bars of this song
    #[serde(default)]
    pub ai_labeled: bool,
    /// the last re-analysis failed (e.g. the music file isn't on this computer); the earlier
    /// analysis and the answers are kept
    #[serde(skip)]
    pub error: Option<String>,
}

impl Song {
    pub fn new(id: u64, path: &Path) -> Song {
        Song {
            id,
            path: path.to_string_lossy().to_string(),
            name: path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Song".into()),
            duration: 0.0,
            bpm: 0.0,
            bar_times: vec![],
            bar_auto: vec![],
            bar_set: vec![],
            frames: vec![],
            status: SongStatus::Waiting,
            trained: false,
            accuracy: None,
            accuracy_before: None,
            env: vec![],
            env_rate: 0.0,
            beats: vec![],
            meter: vec![],
            grid: None,
            grid_confirmed: false,
            grid_stats: None,
            grid_by: None,
            phrases: vec![],
            phrase_starts: vec![],
            phrase_by: None,
            auto_bar_times: vec![],
            ai_labeled: false,
            beat_log: vec![],
            error: None,
        }
    }

    /// The grid the analysis found (constant tempo fitted to its beats).
    pub fn auto_grid(&self) -> Option<Grid> {
        crate::grid::fit(&self.beats)
    }

    /// The person's grid, or the analysis' one.
    pub fn current_grid(&self) -> Option<Grid> {
        self.grid.or_else(|| self.auto_grid())
    }

    /// The person says the grid is right now: the bars follow it, and it is compared with what
    /// the analysis found (for the grid training).
    pub fn confirm_grid(&mut self) -> Option<GridStats> {
        let g = self.current_grid()?.normalized();
        self.grid = Some(g);
        self.grid_confirmed = true;
        let st = crate::grid::stats(&self.beats, &g, self.auto_grid().map(|a| a.bpm as f32).unwrap_or(self.bpm));
        self.grid_stats = Some(st);
        self.rebar(g.bar_times(self.duration as f64));
        Some(st)
    }

    /// Back to the analysis' own grid.
    pub fn reset_grid(&mut self) {
        self.grid = None;
        self.grid_confirmed = false;
        self.grid_stats = None;
        self.grid_by = None;
        if !self.auto_bar_times.is_empty() {
            self.rebar(self.auto_bar_times.clone());
        }
    }

    /// Cut the song into new bars: the detected sections are counted again per bar and the
    /// person's answers kept by time.
    pub fn rebar(&mut self, times: Vec<f32>) {
        if times.is_empty() {
            return;
        }
        let old_times = std::mem::replace(&mut self.bar_times, times);
        let old_set = std::mem::take(&mut self.bar_set);
        for f in &mut self.frames {
            f.bar = (self.bar_times.partition_point(|x| *x <= f.t) as u32).saturating_sub(1);
        }
        self.bar_auto = bar_votes(&self.frames, self.bar_times.len());
        song_shape(&mut self.bar_auto);
        self.bar_set = remap(&old_times, &old_set, self);
        if self.trained {
            self.accuracy = self.agreement();
        }
    }

    pub fn bars(&self) -> u32 {
        self.bar_times.len() as u32
    }

    /// Whether the song's music file is on this computer.
    pub fn music_here(&self) -> bool {
        Path::new(&self.path).is_file()
    }

    pub fn bar_start(&self, b: u32) -> f32 {
        self.bar_times.get(b as usize).copied().unwrap_or(self.duration)
    }

    pub fn bar_at(&self, t: f32) -> u32 {
        (self.bar_times.partition_point(|x| *x <= t) as u32).saturating_sub(1)
    }

    /// The run of equal answers (`bar_set`) around bar `b`: (first, end exclusive).
    pub fn run_at(&self, b: u32) -> (u32, u32) {
        let n = self.bar_set.len() as u32;
        if n == 0 {
            return (0, 0);
        }
        let b = b.min(n - 1);
        let s = self.bar_set[b as usize];
        let mut a = b;
        while a > 0 && self.bar_set[a as usize - 1] == s {
            a -= 1;
        }
        let mut e = b + 1;
        while e < n && self.bar_set[e as usize] == s {
            e += 1;
        }
        (a, e)
    }

    /// Share of bars where the analysis matches the person's answer (silence not counted).
    pub fn agreement(&self) -> Option<f32> {
        let (mut n, mut ok) = (0u32, 0u32);
        for (a, s) in self.bar_auto.iter().zip(&self.bar_set) {
            if *s != Section::Stille {
                n += 1;
                if a == s {
                    ok += 1;
                }
            }
        }
        if n == 0 { None } else { Some(ok as f32 / n as f32) }
    }

    pub fn corrected_bars(&self) -> usize {
        self.bar_auto.iter().zip(&self.bar_set).filter(|(a, s)| a != s).count()
    }

    /// Where phrases start in this song, as far as anyone knows: the person's own section
    /// changes once they corrected and trained the song, otherwise a teacher program's phrase
    /// starts. Empty when nobody knows.
    pub fn phrase_truth(&self) -> Vec<f32> {
        if self.trained && !self.ai_labeled && self.corrected_bars() > 0 {
            let starts: Vec<f32> = (1..self.bar_set.len())
                .filter(|b| self.bar_set[*b] != self.bar_set[b - 1] && self.bar_set[*b] != Section::Stille)
                .filter_map(|b| self.bar_times.get(b).copied())
                .collect();
            if !starts.is_empty() {
                return starts;
            }
        }
        self.phrase_starts.clone()
    }

    /// Training examples: the features of every other frame with the person's answer.
    pub fn examples(&self) -> Vec<([f32; NF], Section)> {
        self.frames
            .iter()
            .enumerate()
            .filter(|(_, f)| f.x.iter().any(|v| *v != 0.0))
            .filter_map(|(i, f)| {
                let s = *self.bar_set.get(f.bar as usize)?;
                // every other frame; all of a fake drop, which only lasts a moment
                if s == Section::Stille || (i % 2 == 1 && s != Section::FakeDrop) { None } else { Some((f.x, s)) }
            })
            .collect()
    }

    /// Take a (new) analysis. Answers the person already gave are kept: each new bar takes the
    /// answer that was given at its middle.
    pub fn apply(&mut self, a: Analysis) {
        let old_times = std::mem::take(&mut self.bar_times);
        let old_set = std::mem::take(&mut self.bar_set);
        self.duration = a.duration;
        self.bpm = a.bpm;
        self.auto_bar_times = a.bar_times.clone();
        self.bar_times = a.bar_times;
        self.bar_auto = a.bar_auto;
        self.frames = a.frames;
        self.env = a.env;
        self.env_rate = a.env_rate;
        self.beats = a.beats;
        self.meter = a.meter;
        self.phrases = a.phrases;
        // three decimals are plenty and keep the song file small
        let r3 = |v: f32| (v * 1000.0).round() / 1000.0;
        self.beat_log = a
            .beat_log
            .into_iter()
            .map(|(t, mut b)| {
                b.kick = r3(b.kick);
                b.snare = r3(b.snare);
                b.crash = r3(b.crash);
                b.spec = b.spec.map(r3);
                b.chroma = b.chroma.map(r3);
                b.bass_notes = b.bass_notes.map(r3);
                (r3(t), b)
            })
            .collect();
        self.bar_set = remap(&old_times, &old_set, self);
        self.status = SongStatus::Ready;
        // a grid the person confirmed keeps cutting the bars
        if self.grid_confirmed {
            if let Some(g) = self.grid {
                self.grid_stats = Some(crate::grid::stats(&self.beats, &g, self.auto_grid().map(|a| a.bpm as f32).unwrap_or(self.bpm)));
                self.rebar(g.bar_times(self.duration as f64));
            }
        }
        if self.trained {
            self.accuracy = self.agreement();
        }
    }
}

/// The person's answers on new bars: each new bar takes the answer given at its middle (bars
/// nobody answered yet take the analysis' answer).
fn remap(old_times: &[f32], old_set: &[Section], song: &Song) -> Vec<Section> {
    (0..song.bars())
        .map(|b| {
            let auto = song.bar_auto[b as usize];
            if old_set.is_empty() {
                return auto;
            }
            let mid = (song.bar_start(b) + song.bar_start(b + 1)) / 2.0;
            let i = (old_times.partition_point(|x| *x <= mid) as usize).saturating_sub(1);
            old_set.get(i).copied().unwrap_or(auto)
        })
        .collect()
}

/// Per bar: what the analysis said most of the time.
fn bar_votes(frames: &[SongFrame], nb: usize) -> Vec<Section> {
    let mut votes: Vec<Vec<(Section, u32)>> = vec![vec![]; nb];
    for f in frames {
        let Some(v) = votes.get_mut(f.bar as usize) else { continue };
        // a fake drop only lasts a beat or two: it marks its bar when it fills a quarter of it
        let w = if f.auto == Section::FakeDrop { 4 } else { 1 };
        match v.iter_mut().find(|(s, _)| *s == f.auto) {
            Some(x) => x.1 += w,
            None => v.push((f.auto, w)),
        }
    }
    let mut out = vec![Section::Stille; nb];
    for b in 0..nb {
        if let Some((s, _)) = votes[b].iter().max_by_key(|v| v.1) {
            out[b] = *s;
        } else if b > 0 {
            out[b] = out[b - 1];
        }
    }
    out
}

/// A whole song is known in advance, so intro and outro can be placed by position: the plain
/// beat before the first build-up/drop/breakdown is the intro, the plain part after the last
/// high point is the outro (each at most 32 bars and a quarter of the song). Intro or outro
/// anywhere else (the AI model doesn't know where in a song it is) becomes groove.
pub fn song_shape(bars: &mut [Section]) {
    use Section::*;
    let n = bars.len();
    if n < 8 {
        return;
    }
    let limit = (n / 4).min(32);
    let plain = |s: Section| matches!(s, Groove | Ruhig | Intro | Outro);
    let first = bars.iter().position(|s| *s != Stille).unwrap_or(n);
    let mut intro_end = first;
    while intro_end < n && plain(bars[intro_end]) {
        intro_end += 1;
    }
    let intro_end = if intro_end < n && intro_end > first + 1 { first + (intro_end - first).min(limit) } else { first };
    let last = bars.iter().rposition(|s| *s != Stille).map(|i| i + 1).unwrap_or(0);
    let mut outro_start = last;
    while outro_start > intro_end && (plain(bars[outro_start - 1]) || bars[outro_start - 1] == Breakdown) {
        outro_start -= 1;
    }
    let has_peak = bars[intro_end..outro_start].iter().any(|s| matches!(s, Drop | Refrain | Aufbau | FakeDrop));
    let outro_start = if has_peak && last > outro_start + 1 { last - (last - outro_start).min(limit) } else { last };
    for (i, s) in bars.iter_mut().enumerate() {
        if *s == Stille {
            continue;
        }
        if i >= first && i < intro_end {
            *s = Intro;
        } else if i >= outro_start && i < last {
            *s = Outro;
        } else if matches!(*s, Intro | Outro) {
            *s = Groove;
        }
    }
}

/// The result of analysing a song.
pub struct Analysis {
    pub duration: f32,
    pub bpm: f32,
    pub bar_times: Vec<f32>,
    pub bar_auto: Vec<Section>,
    pub frames: Vec<SongFrame>,
    pub env: Vec<u8>,
    pub env_rate: f32,
    pub beats: Vec<BeatMark>,
    pub meter: Vec<MeterSample>,
    pub phrases: Vec<PhraseSample>,
    /// what was heard on each beat, with the beat's time (s)
    pub beat_log: Vec<(f32, crate::audio::BeatLog)>,
}

/// Analyse samples like the live input: one warm-up pass (so loudness and averages know the
/// song), then a second pass that records, about 11 times a second, the features and what the
/// rules and the AI model `brain` say, plus the beats and the bar grid.
pub fn analyze_samples(samples: &[f32], sr: f32, brain: &mut Brain, progress: &mut dyn FnMut(f32)) -> Analysis {
    analyze_samples_with(samples, sr, brain, Learned::default(), progress)
}

pub fn analyze_samples_with(samples: &[f32], sr: f32, brain: &mut Brain, learned: Learned, progress: &mut dyn FnMut(f32)) -> Analysis {
    let mut an = Analyzer::new(sr);
    an.learned = learned;
    an.one_net = crate::beatone::current();
    let n = samples.len().max(1);
    let step = (n / 50).max(1);
    for (i, chunk) in samples.chunks(step).enumerate() {
        warm(&mut an, brain, chunk);
        progress(0.5 * (i * step) as f32 / n as f32);
    }
    record(an, samples, sr, brain, progress)
}

/// Analyse a music file. Decoding runs on its own thread and hands the music over piece by
/// piece, so the warm-up pass listens while the file is still being read.
pub fn analyze_file(path: &Path, brain: &mut Brain, learned: Learned, progress: &mut dyn FnMut(f32)) -> Result<Analysis, String> {
    analyze_file_with(path, brain, learned, crate::beatone::current(), progress)
}

/// `analyze_file` with a given beat-1 model (None: the clue weights).
pub fn analyze_file_with(
    path: &Path,
    brain: &mut Brain,
    learned: Learned,
    one_net: Option<std::sync::Arc<crate::beatone::OneNet>>,
    progress: &mut dyn FnMut(f32),
) -> Result<Analysis, String> {
    let (tx, rx) = std::sync::mpsc::sync_channel::<(u32, Vec<f32>)>(32);
    let p = path.to_path_buf();
    let decoder = std::thread::Builder::new()
        .name("song-decode".into())
        .spawn(move || decode_stream(&p, &mut |sr, s| tx.send((sr, s.to_vec())).is_ok()))
        .map_err(|e| e.to_string())?;
    let mut samples: Vec<f32> = Vec::new();
    let mut an: Option<Analyzer> = None;
    let mut sr = 44100u32;
    for (rate, chunk) in rx {
        let a = an.get_or_insert_with(|| {
            sr = rate;
            let mut a = Analyzer::new(rate as f32);
            a.learned = learned;
            a.one_net = one_net.clone();
            a
        });
        warm(a, brain, &chunk);
        samples.extend_from_slice(&chunk);
        // the length isn't known while reading: creep towards half way
        progress(0.45 * (1.0 - (-(samples.len() as f32) / (sr as f32 * 150.0)).exp()));
    }
    decoder.join().map_err(|_| "Lesen abgebrochen".to_string())??;
    let Some(an) = an else { return Err("Keine Töne gefunden".into()) };
    if samples.len() < sr as usize * 5 {
        return Err("Zu kurz oder nicht lesbar (unter 5 Sekunden Ton)".into());
    }
    progress(0.5);
    Ok(record(an, &samples, sr as f32, brain, progress))
}

/// First pass: let the averages and the model's smoothing get to know the song.
fn warm(an: &mut Analyzer, brain: &mut Brain, samples: &[f32]) {
    let mut last_seq = an.feature_seq;
    for s in samples {
        an.push(*s);
        if an.feature_seq != last_seq {
            last_seq = an.feature_seq;
            brain.observe(&an.features);
        }
    }
}

/// Second pass: record features, sections, beats, beat-1 clues and the bar grid.
fn record(mut an: Analyzer, samples: &[f32], sr: f32, brain: &mut Brain, progress: &mut dyn FnMut(f32)) -> Analysis {
    let n = samples.len().max(1);
    let step = (n / 50).max(1);
    let mut last_seq = an.feature_seq;
    let mut last_hop = an.hop_count();
    let mut last_beat = an.raw_beat_pos().floor() as i64;
    an.meter_sample = None;
    an.phrase_sample = None;
    an.beat_done = None;
    let mut beat_log = vec![];
    let mut snap = None;
    let mut bar_times: Vec<f32> = vec![0.0];
    let mut last_raw: Option<i64> = None;
    let mut frames: Vec<SongFrame> = vec![];
    let mut bpms: Vec<f32> = vec![];
    let mut env: Vec<f32> = Vec::with_capacity(n / 512 + 1);
    let mut beats: Vec<BeatMark> = vec![];
    let mut meter: Vec<MeterSample> = vec![];
    let mut phrases: Vec<PhraseSample> = vec![];
    let mut bpm_now = 120.0f64;
    for (i, s) in samples.iter().enumerate() {
        if let Some(sn) = an.push(*s) {
            bpm_now = sn.bpm.max(30.0) as f64;
            snap = Some(sn);
        }
        if i % step == 0 {
            progress(0.5 + 0.5 * i as f32 / n as f32);
        }
        let t = i as f32 / sr;
        if an.hop_count() != last_hop {
            last_hop = an.hop_count();
            env.push(an.onset_now());
            // a beat of the analysis' own clock went by
            let raw = an.raw_beat_pos();
            let idx = raw.floor() as i64;
            if idx > last_beat {
                last_beat = idx;
                let tb = t as f64 - (raw - idx as f64) * 60.0 / bpm_now;
                beats.push(BeatMark { t: tb as f32, idx, slot: (idx - an.downbeat_raw()).rem_euclid(4) as u8 });
            }
            if let Some((bar, one, phi)) = an.phrase_sample.take() {
                let ago = an.raw_beat_pos() - one as f64;
                phrases.push(PhraseSample { t: (t as f64 - ago * 60.0 / bpm_now) as f32, bar, phi });
            }
            if let Some(b) = an.beat_done.take() {
                let ago = an.raw_beat_pos() - b.idx as f64;
                beat_log.push(((t as f64 - ago * 60.0 / bpm_now) as f32, b));
            }
            if let Some((idx, ago, phi)) = an.meter_sample.take() {
                if idx.rem_euclid(4) == 0 {
                    meter.push(MeterSample { t: (t as f64 - ago * 60.0 / bpm_now) as f32, idx, phi });
                }
            }
        }
        if an.feature_seq == last_seq {
            continue;
        }
        last_seq = an.feature_seq;
        let Some(sn) = &snap else { continue };
        let rel = sn.beat_pos - sn.downbeat as f64;
        let raw = (rel / 4.0).floor() as i64;
        match last_raw {
            None => last_raw = Some(raw),
            Some(r) if raw > r => {
                // when exactly the bar began: back from now by how far we are into it
                let into = (rel - raw as f64 * 4.0) * 60.0 / sn.bpm.max(30.0) as f64;
                let start = (t - into as f32).max(bar_times.last().copied().unwrap_or(0.0) + 0.05);
                bar_times.push(start);
                last_raw = Some(raw);
            }
            _ => {}
        }
        let guess = brain.observe(&an.features);
        let auto = brain.decide(sn.section, guess);
        let bar = (bar_times.len() - 1) as u32;
        frames.push(SongFrame { t, bar, x: an.features, auto });
        bpms.push(sn.bpm);
    }
    let mut bar_auto = bar_votes(&frames, bar_times.len());
    song_shape(&mut bar_auto);
    bpms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let bpm = bpms.get(bpms.len() / 2).copied().unwrap_or(0.0);
    // onset curve as bytes, scaled to its loud end
    let mut sorted: Vec<f32> = env.iter().copied().filter(|v| *v > 0.0).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let top = sorted.get(sorted.len() * 99 / 100).copied().unwrap_or(1.0).max(1e-6);
    let env: Vec<u8> = env.iter().map(|v| ((v / top).clamp(0.0, 1.0) * 255.0) as u8).collect();
    Analysis { duration: samples.len() as f32 / sr, bpm, bar_times, bar_auto, frames, env, env_rate: an.hop_rate(), beats, meter, phrases, beat_log }
}

/// Analyse every song with a confirmed grid (all at once, one per core) and write per song its
/// grid, the beats the analysis heard with everything measured on them, and its beat-1 clues.
pub fn export_beats(out: &Path) -> Result<usize, String> {
    let lib = SongLib::load();
    let learned = crate::grid::learned();
    let todo: Vec<&Song> = lib.songs.iter().filter(|s| s.grid_confirmed && s.grid.is_some() && Path::new(&s.path).is_file()).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::<serde_json::Value>::new());
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let Some(s) = todo.get(i) else { break };
                let mut brain = Brain::default();
                let Ok(a) = analyze_file(Path::new(&s.path), &mut brain, learned, &mut |_| {}) else { continue };
                let g = s.grid.unwrap_or(crate::grid::Grid { bpm: 120.0, t0: 0.0 });
                let beats: Vec<Vec<f32>> = a
                    .beat_log
                    .iter()
                    .map(|(t, b)| {
                        let mut v = vec![*t, b.idx as f32, b.kick, b.snare, b.crash];
                        v.extend_from_slice(&b.spec);
                        v.extend_from_slice(&b.chroma);
                        v.extend_from_slice(&b.bass_notes);
                        v
                    })
                    .collect();
                let meter: Vec<Vec<f32>> = a
                    .meter
                    .iter()
                    .map(|m| {
                        let mut v = vec![m.t, m.idx as f32];
                        v.extend(m.phi.iter().flatten());
                        v
                    })
                    .collect();
                let marks: Vec<[f32; 3]> = a.beats.iter().map(|b| [b.t, b.idx as f32, b.slot as f32]).collect();
                let v = serde_json::json!({
                    "id": s.id, "name": s.name, "by": s.grid_by.clone().unwrap_or_else(|| "Person".into()),
                    "bpm": g.bpm, "t0": g.t0, "bpm_detected": a.bpm, "duration": a.duration,
                    "beats": beats, "meter": meter, "marks": marks,
                });
                results.lock().unwrap_or_else(|e| e.into_inner()).push(v);
                eprintln!("{}/{} {}", i + 1, todo.len(), s.name);
            });
        }
    });
    let r = results.into_inner().unwrap_or_default();
    let n = r.len();
    let body = serde_json::json!({"meter_w": learned.meter_w, "songs": r});
    std::fs::write(out, serde_json::to_string(&body).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    Ok(n)
}

/// Work through `items` on every core.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let Some(x) = items.get(i) else { break };
                let r = f(x);
                *out[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
            });
        }
    });
    out.into_iter().filter_map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
}

/// How well the live analysis finds beat 1 on the songs with a confirmed grid: with the clue
/// weights, and with the learned beat-1 model trained without the songs it is judged on (five
/// rounds, a fifth of the songs each). The share of bars whose beat 1 the analysis had right.
pub fn beat_cv() -> Result<String, String> {
    let lib = SongLib::load();
    let learned = crate::grid::learned();
    let todo: Vec<&Song> = lib.songs.iter().filter(|s| s.grid_confirmed && s.grid.is_some() && Path::new(&s.path).is_file()).collect();
    let run = |s: &&Song, net: Option<std::sync::Arc<crate::beatone::OneNet>>| -> Option<(Analysis, f32)> {
        let a = analyze_file_with(Path::new(&s.path), &mut Brain::default(), learned, net, &mut |_| {}).ok()?;
        let g = s.grid?;
        let right = crate::grid::stats(&a.beats, &g, a.bpm).one_right;
        Some((a, right))
    };
    eprintln!("{} Songs, Durchgang ohne Modell …", todo.len());
    let base: Vec<Option<(Analysis, f32)>> = par_map(&todo, |s| run(s, None));
    let songs: Vec<crate::beatone::NetSong> = todo
        .iter()
        .zip(&base)
        .map(|(s, b)| {
            let grid = s.grid.unwrap_or(Grid { bpm: 120.0, t0: 0.0 });
            match b {
                Some((a, _)) => crate::beatone::NetSong { grid, tempo_ok: (a.bpm as f64 / grid.bpm - 1.0).abs() < 0.03, logs: a.beat_log.clone(), meter: a.meter.clone() },
                None => crate::beatone::NetSong { grid, tempo_ok: false, logs: vec![], meter: vec![] },
            }
        })
        .collect();
    let mut with_net: Vec<Option<f32>> = vec![None; todo.len()];
    for f in 0..5 {
        let train: Vec<crate::beatone::NetSong> = songs
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 5 != f)
            .map(|(_, s)| crate::beatone::NetSong { grid: s.grid, tempo_ok: s.tempo_ok, logs: s.logs.clone(), meter: s.meter.clone() })
            .collect();
        let net = crate::beatone::train(&train, &learned.meter_w, &|| false).ok_or("zu wenige Songs")?;
        eprintln!("Runde {}: gelernt aus {} Songs (dort geprüft: KI {:.0} %, Gewichte {:.0} %)", f + 1, net.songs, net.right_net * 100.0, net.right_rules * 100.0);
        let net = std::sync::Arc::new(net);
        let idx: Vec<usize> = (0..todo.len()).filter(|i| i % 5 == f).collect();
        let res = par_map(&idx, |i| run(&todo[*i], Some(net.clone())).map(|(_, r)| (*i, r)));
        for (i, r) in res.into_iter().flatten() {
            with_net[i] = Some(r);
        }
    }
    let mut lines = vec![];
    for (label, only_ok) in [("alle Songs", false), ("Songs, deren Tempo die Analyse richtig hört", true)] {
        let (mut a, mut b, mut n) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..todo.len() {
            if only_ok && !songs[i].tempo_ok {
                continue;
            }
            if let (Some((an, r0)), Some(r1)) = (&base[i], with_net[i]) {
                let w = an.duration as f64;
                a += *r0 as f64 * w;
                b += r1 as f64 * w;
                n += w;
            }
        }
        if n > 0.0 {
            lines.push(format!("{label}: die 1 richtig in {:.1} % der Takte mit den Gewichten, {:.1} % mit dem gelernten Modell", 100.0 * a / n, 100.0 * b / n));
        }
    }
    Ok(lines.join("\n"))
}

// ---------------------------------------------------------------------------
// The song list

#[derive(Default, Serialize, Deserialize)]
pub struct SongLib {
    pub songs: Vec<Song>,
    pub next_id: u64,
    #[serde(skip)]
    pub dirty: bool,
}

impl SongLib {
    pub fn path() -> PathBuf {
        crate::app::data_dir().join("ki_songs.json")
    }

    pub fn load() -> SongLib {
        let mut l: SongLib = std::fs::read_to_string(Self::path()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        for s in &mut l.songs {
            // an analysis that was running when the app closed starts again
            if matches!(s.status, SongStatus::Analysing(_)) {
                s.status = SongStatus::Waiting;
            }
            // analysed by a version that didn't record the beats' notes yet: once more, so the
            // beat-1 model can learn from it (the answers stay)
            if s.status == SongStatus::Ready && s.beat_log.is_empty() && !s.frames.is_empty() && Path::new(&s.path).is_file() {
                s.status = SongStatus::Waiting;
            }
        }
        l.next_id = l.next_id.max(l.songs.iter().map(|s| s.id).max().unwrap_or(0) + 1);
        l
    }

    pub fn save(&mut self) {
        self.dirty = false;
        if brain::read_only() {
            return;
        }
        let p = Self::path();
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(s) = serde_json::to_string(self) {
            let tmp = p.with_extension("tmp");
            if std::fs::write(&tmp, s).is_ok() {
                let _ = std::fs::rename(&tmp, &p);
            }
        }
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut Song> {
        self.songs.iter_mut().find(|s| s.id == id)
    }

    pub fn get(&self, id: u64) -> Option<&Song> {
        self.songs.iter().find(|s| s.id == id)
    }

    pub fn add(&mut self, path: &Path) -> u64 {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        self.songs.push(Song::new(id, path));
        self.dirty = true;
        id
    }

    pub fn waiting(&self) -> usize {
        self.songs.iter().filter(|s| matches!(s.status, SongStatus::Waiting | SongStatus::Analysing(_))).count()
    }
}

/// For the screenshot preview: the built-in demo track, analysed, with one correction made.
pub fn demo_library() -> SongLib {
    let mut d = crate::audio::Demo::new(44100.0);
    d.fake_drop = true;
    let samples: Vec<f32> = (0..44100 * 122).map(|_| d.sample()).collect();
    let mut model = Brain::new();
    let a = analyze_samples(&samples, 44100.0, &mut model, &mut |_| {});
    let mut song = Song::new(1, Path::new("Demo-Song (eingebaut).wav"));
    song.apply(a);
    for b in 0..song.bar_set.len() {
        if song.bar_auto[b] == Section::Breakdown {
            song.bar_set[b] = Section::Ruhig;
        }
    }
    let mut waiting = Song::new(2, Path::new("Mein Set – Teil 2.mp3"));
    waiting.status = SongStatus::Analysing(0.42);
    SongLib { songs: vec![song, waiting], next_id: 3, dirty: false }
}

/// Analysis threads running now.
static WORKERS: AtomicUsize = AtomicUsize::new(0);

/// How many songs are analysed at the same time: every core but two (the live audio, light
/// output and window keep theirs), at least one, at most eight. Each song also decodes on a
/// thread of its own.
pub fn parallel_songs() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).saturating_sub(2).clamp(1, 8)
}

/// Analyse waiting songs in the background, several at once. Doesn't lock the shared state
/// (callers may hold it); threads that find nothing to do end at once.
pub fn ensure_worker(shared: &Shared) {
    let max = parallel_songs();
    for _ in 0..max {
        let running = WORKERS.load(Ordering::SeqCst);
        if running >= max || WORKERS.compare_exchange(running, running + 1, Ordering::SeqCst, Ordering::SeqCst).is_err() {
            break;
        }
        let sh = shared.clone();
        if std::thread::Builder::new().name("song-analysis".into()).spawn(move || worker(sh)).is_err() {
            WORKERS.fetch_sub(1, Ordering::SeqCst);
            break;
        }
    }
}

fn worker(shared: Shared) {
    loop {
        let job = {
            let mut c = lock(&shared);
            let job = c.songs.songs.iter_mut().find(|s| s.status == SongStatus::Waiting).map(|s| {
                s.status = SongStatus::Analysing(0.0);
                (s.id, s.path.clone())
            });
            if job.is_none() {
                // still under the lock, so a song added now finds this thread gone
                WORKERS.fetch_sub(1, Ordering::SeqCst);
            }
            job
        };
        let Some((id, path)) = job else { break };
        let mut model = brain::lock_global().clone();
        let mut last = 0.0f32;
        let result = analyze_file(Path::new(&path), &mut model, crate::grid::learned(), &mut |p| {
            if p - last >= 0.02 {
                last = p;
                if let Some(s) = lock(&shared).songs.get_mut(id) {
                    s.status = SongStatus::Analysing(p);
                }
            }
        });
        let mut c = lock(&shared);
        let mut relearn = false;
        if let Some(s) = c.songs.get_mut(id) {
            match result {
                Ok(a) => {
                    s.error = None;
                    s.apply(a);
                    // fresh beat-1 and phrase clues of a song with a confirmed grid: learn again
                    relearn = s.grid_confirmed && !brain::read_only();
                }
                // analysed before (e.g. on another computer): keep that analysis and the answers
                Err(e) if s.bars() > 0 => {
                    s.status = SongStatus::Ready;
                    s.error = Some(e);
                }
                Err(e) => s.status = SongStatus::Failed(e),
            }
        }
        if relearn {
            retrain_grid(&c.songs);
        }
        c.songs.dirty = true;
    }
}

/// Learn the beat grid from every song whose grid the person confirmed; the result is used live
/// and in every analysis from now on.
pub fn retrain_grid(lib: &SongLib) -> GridModel {
    let confirmed: Vec<&Song> = lib.songs.iter().filter(|s| s.grid_confirmed).collect();
    let starts: Vec<Vec<f32>> = confirmed.iter().map(|s| s.phrase_truth()).collect();
    let list: Vec<SongGrid> = confirmed
        .iter()
        .zip(&starts)
        .filter_map(|(s, st)| Some(SongGrid { grid: s.grid?, stats: s.grid_stats?, meter: &s.meter, phrases: &s.phrases, phrase_starts: st }))
        .collect();
    // a few songs of one's own must not replace what the shipped model learned from many
    let now = crate::grid::lock_global().clone();
    if now.shipped && list.len() < crate::beatone::MIN_SONGS {
        return now;
    }
    let m = GridModel::train(&list);
    m.save();
    *crate::grid::lock_global() = m.clone();
    // and the beat-1 model, in the background
    if !brain::read_only() {
        crate::beatone::request(net_songs(lib), m.learned.meter_w);
    }
    m
}

/// The songs the beat-1 model learns from: confirmed grid and beats recorded.
pub fn net_songs(lib: &SongLib) -> Vec<crate::beatone::NetSong> {
    lib.songs
        .iter()
        .filter(|s| s.grid_confirmed && !s.beat_log.is_empty())
        .filter_map(|s| {
            let grid = s.grid?;
            Some(crate::beatone::NetSong {
                grid,
                tempo_ok: (s.bpm as f64 / grid.bpm - 1.0).abs() < 0.03,
                logs: s.beat_log.clone(),
                meter: s.meter.clone(),
            })
        })
        .collect()
}

/// The person is done correcting a song: it becomes training data (replacing what it taught
/// before) and the model trains in the background. Returns how many examples it added.
pub fn train_song(song: &mut Song) -> usize {
    let ex = song.examples();
    song.accuracy_before = song.agreement();
    song.accuracy = None;
    brain::lock_global().teach_song(song.id, &ex, song.ai_labeled);
    song.trained = !ex.is_empty();
    ex.len()
}

// ---------------------------------------------------------------------------
// Listening to a song while correcting it

#[derive(Default)]
pub struct PlayBuf {
    samples: Vec<f32>,
    sr: f32,
    pos: f64,
    start_at: f32,
    playing: bool,
    loaded: bool,
    error: Option<String>,
    click: Option<Grid>,
}

#[derive(Default)]
pub struct Player {
    stream: Option<cpal::Stream>,
    buf: Arc<Mutex<PlayBuf>>,
    song: Option<u64>,
}

fn pb(buf: &Arc<Mutex<PlayBuf>>) -> std::sync::MutexGuard<'_, PlayBuf> {
    buf.lock().unwrap_or_else(|e| e.into_inner())
}

impl Player {
    /// Play `path` from second `from`.
    pub fn play(&mut self, song: u64, path: &str, from: f32) -> Result<(), String> {
        if self.song != Some(song) {
            self.song = Some(song);
            {
                let mut b = pb(&self.buf);
                *b = PlayBuf { start_at: from, playing: true, ..Default::default() };
            }
            let buf = self.buf.clone();
            let path = path.to_string();
            std::thread::spawn(move || {
                let r = decode_mono(Path::new(&path));
                let mut b = pb(&buf);
                match r {
                    Ok((s, sr)) => {
                        b.samples = s;
                        b.sr = sr as f32;
                        b.pos = b.start_at as f64 * sr as f64;
                        b.loaded = true;
                    }
                    Err(e) => {
                        b.error = Some(e);
                        b.playing = false;
                    }
                }
            });
        } else {
            let mut b = pb(&self.buf);
            b.start_at = from;
            b.pos = from as f64 * b.sr as f64;
            b.playing = true;
        }
        if self.stream.is_none() {
            self.stream = Some(open_output(self.buf.clone())?);
        }
        Ok(())
    }

    pub fn stop(&mut self) {
        pb(&self.buf).playing = false;
        self.stream = None;
    }

    /// (song, seconds) while playing; `None` seconds while still loading.
    pub fn position(&self) -> Option<(u64, Option<f32>)> {
        let b = pb(&self.buf);
        if !b.playing {
            return None;
        }
        Some((self.song?, if b.loaded { Some((b.pos / b.sr.max(1.0) as f64) as f32) } else { None }))
    }

    pub fn error(&self) -> Option<String> {
        pb(&self.buf).error.clone()
    }

    /// Click along with this grid while playing (None: no click).
    pub fn set_click(&self, grid: Option<Grid>) {
        pb(&self.buf).click = grid;
    }
}

fn open_output(buf: Arc<Mutex<PlayBuf>>) -> Result<cpal::Stream, String> {
    let host = cpal::default_host();
    let dev = host.default_output_device().ok_or("Kein Audio-Ausgang gefunden")?;
    let cfg = dev.default_output_config().map_err(|e| e.to_string())?;
    let ch = cfg.channels() as usize;
    let out_sr = cfg.sample_rate() as f64;
    let config = cfg.config();
    let next = move |b: &mut PlayBuf| -> f32 {
        if !b.playing || !b.loaded {
            return 0.0;
        }
        let i = b.pos as usize;
        if i >= b.samples.len() {
            b.playing = false;
            return 0.0;
        }
        b.pos += b.sr as f64 / out_sr;
        let mut v = b.samples[i] * 0.9;
        // a click on every beat of the grid (higher on beat 1), to hear whether it sits right
        if let Some(g) = b.click {
            let k = g.beat_at(i as f64 / b.sr.max(1.0) as f64);
            let since = (k - k.floor()) * g.beat_len();
            if since < 0.035 {
                let one = (k.floor() as i64).rem_euclid(4) == 0;
                let f = if one { 1760.0 } else { 1175.0 };
                let c = (std::f64::consts::TAU * f * since).sin() * (1.0 - since / 0.035) * if one { 0.55 } else { 0.35 };
                v = v * 0.7 + c as f32;
            }
        }
        v
    };
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => dev.build_output_stream::<f32, _, _>(
            config,
            move |d: &mut [f32], _: &cpal::OutputCallbackInfo| {
                let mut b = pb(&buf);
                for frame in d.chunks_mut(ch.max(1)) {
                    let v = next(&mut b);
                    frame.iter_mut().for_each(|x| *x = v);
                }
            },
            |e| eprintln!("Wiedergabe-Fehler: {e}"),
            None,
        ),
        cpal::SampleFormat::I16 => dev.build_output_stream::<i16, _, _>(
            config,
            move |d: &mut [i16], _: &cpal::OutputCallbackInfo| {
                let mut b = pb(&buf);
                for frame in d.chunks_mut(ch.max(1)) {
                    let v = (next(&mut b).clamp(-1.0, 1.0) * 32767.0) as i16;
                    frame.iter_mut().for_each(|x| *x = v);
                }
            },
            |e| eprintln!("Wiedergabe-Fehler: {e}"),
            None,
        ),
        other => return Err(format!("Ausgabe-Format {other:?} wird nicht unterstützt")),
    }
    .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::Demo;

    fn demo_samples(secs: f32) -> Vec<f32> {
        let mut d = Demo::new(44100.0);
        (0..(44100.0 * secs) as usize).map(|_| d.sample()).collect()
    }

    /// The whole song is known, so the plain start is the intro, the plain end the outro, and the
    /// pause before the drop a fake drop.
    #[test]
    fn song_has_intro_fake_drop_and_outro() {
        let mut d = Demo::new(44100.0);
        d.fake_drop = true;
        let samples: Vec<f32> = (0..44100 * 122).map(|_| d.sample()).collect();
        let a = analyze_samples(&samples, 44100.0, &mut Brain::new(), &mut |_| {});
        let s = &a.bar_auto;
        eprintln!("{:?}", s.iter().map(|x| x.short()).collect::<Vec<_>>());
        assert!(s[..12].iter().all(|x| *x == Section::Intro), "intro");
        assert!(s[s.len() - 12..].iter().all(|x| *x == Section::Outro), "outro");
        assert!(s[30..33].contains(&Section::FakeDrop), "fake drop before the drop");
        assert!(s[33..44].iter().all(|x| *x == Section::Drop), "drop");
    }

    #[test]
    fn several_songs_at_once() {
        assert!(parallel_songs() >= 1);
        // songs analysed on separate threads give the same result as one after another
        let samples = demo_samples(40.0);
        let one = analyze_samples(&samples, 44100.0, &mut Brain::new(), &mut |_| {});
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let s = samples.clone();
                std::thread::spawn(move || analyze_samples(&s, 44100.0, &mut Brain::new(), &mut |_| {}).bar_auto)
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), one.bar_auto);
        }
    }

    /// A WAV file on disk is decoded back to the same mono samples.
    #[test]
    fn decodes_a_wav_file() {
        let samples = demo_samples(8.0);
        let path = std::env::temp_dir().join(format!("autolight_test_{}.wav", std::process::id()));
        let mut bytes = vec![];
        let data_len = (samples.len() * 4) as u32; // stereo 16 bit
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&44100u32.to_le_bytes());
        bytes.extend_from_slice(&(44100u32 * 4).to_le_bytes());
        bytes.extend_from_slice(&4u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for s in &samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            bytes.extend_from_slice(&v.to_le_bytes());
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, bytes).unwrap();
        let (got, sr) = decode_mono(&path).unwrap();
        // the same file through the threaded reader + analysis
        let a = analyze_file(&path, &mut Brain::new(), Learned::default(), &mut |_| {}).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!((a.duration - 8.0).abs() < 0.1, "duration {}", a.duration);
        assert_eq!(sr, 44100);
        assert!((got.len() as i64 - samples.len() as i64).abs() < 2048, "{} vs {}", got.len(), samples.len());
        let err = got.iter().zip(&samples).map(|(a, b)| (a - b.clamp(-1.0, 1.0)).abs()).fold(0.0f32, f32::max);
        assert!(err < 0.001, "max error {err}");
    }

    /// A song is cut into bars with sections, the person corrects it, it is trained on, and the
    /// next analysis of the same song follows the correction.
    #[test]
    fn analyse_correct_train_reanalyse() {
        let samples = demo_samples(122.0);
        let mut model = Brain::new();
        let a = analyze_samples(&samples, 44100.0, &mut model, &mut |_| {});
        let mut song = Song::new(1, Path::new("demo.wav"));
        song.apply(a);
        let nb = song.bars();
        eprintln!("bars {nb}, bpm {:.1}", song.bpm);
        assert!((60..=68).contains(&nb), "about 64 bars expected, got {nb}");
        assert!((song.bpm - 126.0).abs() < 2.0);
        assert!(song.bar_auto.contains(&Section::Drop), "drop found: {:?}", song.bar_auto);
        // the person hears the breakdown as calm ("Ruhig") and corrects those bars
        for b in 0..nb as usize {
            if song.bar_auto[b] == Section::Breakdown {
                song.bar_set[b] = Section::Ruhig;
            }
        }
        assert!(song.corrected_bars() > 0);
        let before = song.agreement().unwrap();
        let mut model = Brain::new();
        model.teach_song(song.id, &song.examples(), false);
        while model.train(5000) {}
        let a2 = analyze_samples(&samples, 44100.0, &mut model, &mut |_| {});
        song.apply(a2);
        let after = song.agreement().unwrap();
        eprintln!("agreement before {:.0} %, after training {:.0} %", before * 100.0, after * 100.0);
        assert!(after > before + 0.05, "training on the correction should help ({before} -> {after})");
        assert!(after > 0.9);
    }

    /// The person moves the beat grid of a song to half time: the bars are cut again, and the
    /// grid model learned from it makes the next analysis hear half time too.
    /// The demo's phrases start every 8 bars: the analysis records phrase clues per bar, the
    /// built-in weights find the start, and learning from the known starts keeps it at least as good.
    #[test]
    fn phrase_clues_are_recorded_and_learned() {
        let samples = demo_samples(125.0);
        let a = analyze_samples(&samples, 44100.0, &mut Brain::new(), &mut |_| {});
        let mut song = Song::new(1, Path::new("demo.wav"));
        song.apply(a);
        assert!(song.phrases.len() > 40, "phrase clues for {} bars", song.phrases.len());
        let truth = Grid { bpm: crate::audio::DEMO_BPM as f64, t0: 0.0 };
        song.grid = Some(truth);
        let st = song.confirm_grid().unwrap();
        song.phrase_starts = (0..10).map(|k| (k as f64 * 8.0 * truth.bar_len()) as f32).collect();
        let known = song.phrases.iter().filter(|p| p.t > 40.0 && p.truth(&truth, &song.phrase_starts).is_some()).count();
        assert!(known > 30, "only {known} bars with a known phrase start");
        let m = GridModel::train(&[SongGrid { grid: truth, stats: st, meter: &song.meter, phrases: &song.phrases, phrase_starts: &song.phrase_starts }]);
        eprintln!("demo phrase start: built-in {:.0} %, learned {:.0} % over {} bars", m.phrase_before * 100.0, m.phrase_after * 100.0, m.phrase_samples);
        assert_eq!(m.phrase_songs, 1);
        assert!(m.phrase_before > 0.6, "built-in weights find the demo's phrases only {:.0} %", m.phrase_before * 100.0);
        assert!(m.phrase_after >= m.phrase_before);
        // the person's own section changes count before a teacher's starts once they trained it
        song.bar_set = song.bar_auto.clone();
        let b = song.bar_set.len() / 2;
        song.bar_set[b] = if song.bar_set[b] == Section::Drop { Section::Groove } else { Section::Drop };
        song.trained = true;
        assert!(song.phrase_truth().iter().all(|t| song.bar_times.contains(t)));
        assert_ne!(song.phrase_truth(), song.phrase_starts);
    }

    /// Honest check of the phrase training on real songs: every song with a confirmed grid and
    /// known phrase starts is judged by weights learned from all the *other* songs.
    /// `AL_SONGS=/path/ki_songs.json cargo test --release phrase_cross_validation -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn phrase_cross_validation() {
        let path = std::env::var("AL_SONGS").expect("AL_SONGS=/path/to/ki_songs.json");
        let lib: SongLib = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let songs: Vec<(&Song, Vec<f32>)> = lib.songs.iter().filter(|s| s.grid_confirmed && !s.phrases.is_empty()).map(|s| (s, s.phrase_truth())).filter(|(_, t)| !t.is_empty()).collect();
        let sg = |s: &&Song, t: &Vec<f32>| -> SongGrid<'static> {
            // the songs outlive this test body; leak to keep the borrow simple
            let s: &'static Song = Box::leak(Box::new((*s).clone()));
            let t: &'static [f32] = Box::leak(t.clone().into_boxed_slice());
            SongGrid { grid: s.grid.unwrap(), stats: s.grid_stats.unwrap(), meter: &s.meter, phrases: &s.phrases, phrase_starts: t }
        };
        let (mut n, mut built_in, mut learned) = (0usize, 0usize, 0usize);
        for (i, (s, t)) in songs.iter().enumerate() {
            let others: Vec<SongGrid> = songs.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, (s, t))| sg(s, t)).collect();
            let w = GridModel::train(&others).learned.phrase_w;
            let g = s.grid.unwrap();
            let data: Vec<(&[[f32; crate::grid::NP]; 8], usize)> = s.phrases.iter().filter_map(|p| Some((&p.phi, p.truth(&g, t)?))).collect();
            let a = data.iter().filter(|(phi, y)| crate::grid::pick_of(&crate::grid::DEFAULT_PHRASE_W, phi) == *y).count();
            let b = data.iter().filter(|(phi, y)| crate::grid::pick_of(&w, phi) == *y).count();
            let by = if s.trained && !s.ai_labeled && s.corrected_bars() > 0 { "Person" } else { s.phrase_by.as_deref().unwrap_or("?") };
            eprintln!("{:40} ({by:10}) {:3} Takte: eingebaut {:3.0} %, gelernt (ohne diesen Song) {:3.0} %", s.name.chars().take(40).collect::<String>(), data.len(), 100.0 * a as f32 / data.len().max(1) as f32, 100.0 * b as f32 / data.len().max(1) as f32);
            n += data.len();
            built_in += a;
            learned += b;
        }
        eprintln!("GESAMT {} Songs, {n} Takte: eingebaut {:.1} %, gelernt {:.1} %", songs.len(), 100.0 * built_in as f32 / n.max(1) as f32, 100.0 * learned as f32 / n.max(1) as f32);
    }

    #[test]
    fn grid_correction_is_learned() {
        let samples = demo_samples(60.0);
        let a = analyze_samples(&samples, 44100.0, &mut Brain::new(), &mut |_| {});
        let mut song = Song::new(1, Path::new("demo.wav"));
        song.apply(a);
        let auto = song.auto_grid().expect("grid from the detected beats");
        eprintln!("auto grid {:.2} BPM, t0 {:.3}", auto.bpm, auto.t0);
        assert!((auto.bpm - 126.0).abs() < 1.5, "auto grid {:.2}", auto.bpm);
        let bars_before = song.bars();
        song.grid = Some(Grid { bpm: auto.bpm / 2.0, t0: auto.t0 });
        let st = song.confirm_grid().unwrap();
        assert!(song.grid_confirmed);
        assert!((song.bars() as i32 - (bars_before as i32 + 1) / 2).abs() <= 2, "{bars_before} -> {}", song.bars());
        assert!((st.bpm_detected / st.bpm_true - 2.0).abs() < 0.05);
        let m = GridModel::train(&[SongGrid { grid: song.grid.unwrap(), stats: st, meter: &song.meter, phrases: &song.phrases, phrase_starts: &song.phrase_starts }]);
        eprintln!("learned {:?}", m.learned);
        let a2 = analyze_samples_with(&samples, 44100.0, &mut Brain::new(), m.learned, &mut |_| {});
        eprintln!("bpm after learning {:.1}", a2.bpm);
        assert!((a2.bpm - 63.0).abs() < 2.0, "half time expected, got {:.1}", a2.bpm);
        // back to the analysis' grid
        song.reset_grid();
        assert_eq!(song.bars(), bars_before);
    }
}
