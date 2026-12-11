//! The AutoLight window: live control, patch, stage, alignment, scenes, network, audio and AI pages.

use crate::engine::{self, channel_value, deg_to_dmx, pan_tilt_channels};
use crate::library;
use crate::math::*;
use crate::model::*;
use crate::output::{art_address, artnet_label, universe_of};
use crate::state::*;
use crate::view3d::{self, Camera, ViewMode, ViewOpts};
use crate::math::V3;
use eframe::egui::{self, Color32, RichText, Sense, Stroke, Vec2};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[path = "midi_ui.rs"]
mod midi_ui;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Live,
    Patch,
    Stage,
    Align,
    Scenes,
    Network,
    Audio,
    Training,
    Midi,
    Ai,
}

impl Tab {
    const ALL: [Tab; 10] = [Tab::Live, Tab::Patch, Tab::Stage, Tab::Align, Tab::Scenes, Tab::Network, Tab::Audio, Tab::Midi, Tab::Training, Tab::Ai];
    fn label(self) -> &'static str {
        match self {
            Tab::Live => "Live",
            Tab::Patch => "Geräte & Patch",
            Tab::Stage => "Bühne",
            Tab::Align => "Ausrichten",
            Tab::Scenes => "Szenen",
            Tab::Network => "Netzwerk",
            Tab::Audio => "Audio",
            Tab::Training => "KI-Training",
            Tab::Midi => "MIDI",
            Tab::Ai => "KI / MCP",
        }
    }
}

enum Action {
    AddSongs,
    /// pack the training (+ music, + source code) for another computer
    PackTraining,
    /// take over the training from such a ZIP
    UnpackTraining,
    ImportGdtf,
    Open,
    SaveAs,
    NewDemo,
    NewEmpty,
    ExportScenes,
    ImportScenes,
    ImportMvr,
    ExportMvr,
}

const ACCENT: Color32 = Color32::from_rgb(150, 90, 255);

pub fn data_dir() -> PathBuf {
    let base = std::env::var_os("APPDATA").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    base.join("AutoLight")
}

pub fn default_show_path() -> PathBuf {
    data_dir().join("show.json")
}

pub fn load_show(path: &std::path::Path) -> Result<Show, String> {
    let s = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut show: Show = serde_json::from_str(&s).map_err(|e| e.to_string())?;
    for t in library::builtin_types() {
        if !show.types.iter().any(|x| x.id == t.id) {
            show.types.push(t);
        }
    }
    let max_id = show
        .fixtures
        .iter()
        .map(|f| f.id)
        .chain(show.points.iter().map(|p| p.id))
        .chain(show.scenes.iter().map(|s| s.id))
        .max()
        .unwrap_or(0);
    show.next_id = show.next_id.max(max_id + 1);
    // scenes and the newer built-in presets (added once, so deleted ones stay deleted)
    library::add_new_presets(&mut show);
    let max_id = show
        .fixtures
        .iter()
        .map(|f| f.id)
        .chain(show.points.iter().map(|p| p.id))
        .chain(show.scenes.iter().map(|s| s.id))
        .max()
        .unwrap_or(0);
    show.next_id = show.next_id.max(max_id + 1);
    Ok(show)
}

pub fn save_show(show: &Show, path: &std::path::Path) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let s = serde_json::to_string_pretty(show).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, s).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn type_label(t: &FixtureType) -> String {
    if t.manufacturer.is_empty() { t.name.clone() } else { format!("{} {}", t.manufacturer, t.name) }
}

pub struct AutoLightApp {
    shared: Shared,
    tab: Tab,
    cam_live: Camera,
    cam_stage: Camera,
    cam_align: Camera,
    /// selected fixtures on the stage / patch pages (the last one is the main one)
    sel_fixtures: Vec<u64>,
    /// spacing for "in Reihe" (m)
    arr_spacing: f32,
    sel_point: Option<u64>,
    sel_scene: Option<u64>,
    sel_type: Option<String>,
    add_count: u32,
    add_mode: usize,
    add_universe: u32,
    add_name: String,
    view_universe: u32,
    scene_filter: Option<Group>,
    align_point: Option<u64>,
    /// moving heads being aligned (the last one is shown on the faders)
    align_sel: Vec<u64>,
    /// a click into the alignment view aims the selected heads there
    align_click_aim: bool,
    screenshot: Option<PathBuf>,
    frames: u32,
    shot_requested: bool,
    shot_done: Arc<AtomicBool>,
    shot_error: Arc<Mutex<Option<String>>>,
    message: String,
    /// Art-Net port editor: (node ip, bind index, [net, sub, out1..out4])
    port_edit: Option<(String, u8, [u8; 6])>,
    /// KI-Training page: selected song, selected bar, playback
    train_song: Option<u64>,
    train_bar: u32,
    train_sel: Option<(u32, u32)>,
    /// beat-grid editor: visible bars, where the view starts (s), the selection it last
    /// followed, click on playback
    grid_zoom: f32,
    grid_pos: f32,
    grid_follow: Option<(u64, u32)>,
    grid_click: bool,
    /// moving the training to another computer: pack the music too, its size (checked now and
    /// then), the export/import running
    pack_music: bool,
    music_size: Option<(Instant, u64)>,
    transfer: Option<crate::transfer::JobRef>,
    player: crate::songs::Player,
    songs_saved: Instant,
    save_path: PathBuf,
    last_save: Instant,
    persist: bool,
    actions: Vec<Action>,
    mcp_started: bool,
    start: Instant,
    midi: midi_ui::MidiUi,
}

impl AutoLightApp {
    pub fn new(cc: &eframe::CreationContext<'_>, shared: Shared, screenshot: Option<PathBuf>, persist: bool, mcp_started: bool) -> Self {
        let mut v = egui::Visuals::dark();
        v.selection.bg_fill = ACCENT;
        v.panel_fill = Color32::from_rgb(20, 20, 28);
        v.window_fill = Color32::from_rgb(24, 24, 32);
        v.extreme_bg_color = Color32::from_rgb(12, 12, 18);
        v.widgets.inactive.weak_bg_fill = Color32::from_rgb(40, 40, 54);
        v.widgets.hovered.weak_bg_fill = Color32::from_rgb(58, 52, 80);
        cc.egui_ctx.set_visuals(v);
        let first_fixture = {
            let c = lock(&shared);
            c.show.fixtures.first().map(|f| f.id)
        };
        let cam_stage = Camera { mode: ViewMode::Top, labels: true, ..Default::default() };
        // screenshots: AL_PREVIEW_CAM="yaw,pitch,dist,x,y,z" for the Live view
        let mut cam_live = Camera::default();
        if let Some(v) = std::env::var("AL_PREVIEW_CAM").ok().filter(|_| screenshot.is_some()) {
            let n: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if n.len() == 6 {
                cam_live = Camera { yaw: n[0], pitch: n[1], dist: n[2], target: crate::math::V3::new(n[3], n[4], n[5]), ..Default::default() };
            }
        }
        let cam_align = Camera { labels: true, ..Default::default() };
        AutoLightApp {
            shared,
            tab: Tab::Live,
            cam_live,
            cam_stage,
            cam_align,
            sel_fixtures: first_fixture.into_iter().collect(),
            arr_spacing: 1.5,
            sel_point: None,
            sel_scene: None,
            sel_type: Some("builtin:moving-spot".into()),
            add_count: 4,
            add_mode: 0,
            add_universe: 1,
            add_name: String::new(),
            view_universe: 1,
            scene_filter: None,
            align_point: None,
            align_sel: vec![],
            align_click_aim: true,
            screenshot,
            frames: 0,
            shot_requested: false,
            shot_done: Arc::new(AtomicBool::new(false)),
            shot_error: Arc::new(Mutex::new(None)),
            message: String::new(),
            port_edit: None,
            train_song: None,
            train_bar: 0,
            train_sel: None,
            grid_zoom: 4.0,
            grid_pos: 0.0,
            grid_follow: None,
            grid_click: true,
            pack_music: true,
            music_size: None,
            transfer: None,
            player: crate::songs::Player::default(),
            songs_saved: Instant::now(),
            save_path: default_show_path(),
            last_save: Instant::now(),
            persist,
            actions: vec![],
            mcp_started,
            start: Instant::now(),
            midi: Default::default(),
        }
    }

    /// Open on a given page (used with --tab for screenshots).
    pub fn set_tab(&mut self, name: &str) {
        let n = name.to_lowercase();
        self.tab = match n.as_str() {
            "patch" | "geraete" => Tab::Patch,
            "stage" | "buehne" => Tab::Stage,
            "align" | "ausrichten" => Tab::Align,
            "scenes" | "szenen" => Tab::Scenes,
            "network" | "netzwerk" => Tab::Network,
            "audio" => Tab::Audio,
            "training" | "ki-training" => Tab::Training,
            "ai" | "mcp" => Tab::Ai,
            "midi" => Tab::Midi,
            _ => Tab::Live,
        };
        if self.tab == Tab::Scenes {
            let c = lock(&self.shared);
            self.sel_scene = c.show.scenes.iter().find(|s| s.group == Group::Position).map(|s| s.id);
        }
        if self.tab == Tab::Training {
            let c = lock(&self.shared);
            if let Some(s) = c.songs.songs.iter().find(|s| s.corrected_bars() > 0) {
                self.train_song = Some(s.id);
                let first = (0..s.bars()).find(|b| s.bar_auto[*b as usize] != s.bar_set[*b as usize]).unwrap_or(0);
                self.train_sel = Some(s.run_at(first));
            }
        }
    }

    fn handle_screenshot(&mut self, ctx: &egui::Context) {
        let Some(path) = self.screenshot.clone() else { return };
        if self.shot_done.load(Ordering::SeqCst) {
            if let Some(e) = self.shot_error.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                eprintln!("Screenshot fehlgeschlagen: {e}");
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if self.frames >= 120 && !self.shot_requested {
            self.shot_requested = true;
            let done = self.shot_done.clone();
            let err = self.shot_error.clone();
            ctx.request_screenshot(move |img: Arc<egui::ColorImage>| {
                let (w, h) = (img.width() as u32, img.height() as u32);
                let mut raw = Vec::with_capacity((w * h * 4) as usize);
                for p in img.pixels() {
                    raw.extend_from_slice(&p.to_srgba_unmultiplied());
                }
                if let Some(d) = path.parent() {
                    let _ = std::fs::create_dir_all(d);
                }
                if let Err(e) = image::save_buffer(&path, &raw, w, h, image::ColorType::Rgba8) {
                    *err.lock().unwrap_or_else(|e| e.into_inner()) = Some(e.to_string());
                }
                done.store(true, Ordering::SeqCst);
            });
        }
        if self.start.elapsed() > Duration::from_secs(90) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn run_actions(&mut self) {
        let actions = std::mem::take(&mut self.actions);
        for a in actions {
            match a {
                Action::AddSongs => {
                    if let Some(files) = rfd::FileDialog::new()
                        .add_filter("Musik", &["mp3", "wav", "flac", "ogg", "m4a", "aac", "aif", "aiff"])
                        .set_title("Songs zum Trainieren hinzufügen")
                        .pick_files()
                    {
                        let mut c = lock(&self.shared);
                        let mut first = None;
                        for f in &files {
                            let id = c.songs.add(f);
                            first.get_or_insert(id);
                        }
                        if self.train_song.is_none() {
                            self.train_song = first;
                        }
                        self.message = format!("{} Song(s) hinzugefügt – werden jetzt analysiert", files.len());
                        drop(c);
                        crate::songs::ensure_worker(&self.shared);
                    }
                }
                Action::PackTraining => {
                    if self.transfer.is_some() {
                        continue;
                    }
                    let Some(p) = rfd::FileDialog::new()
                        .add_filter("ZIP", &["zip"])
                        .set_title("Training für anderen Computer einpacken")
                        .set_file_name("AutoLight-Training.zip")
                        .save_file()
                    else {
                        continue;
                    };
                    let snap = {
                        let c = lock(&self.shared);
                        crate::transfer::Snapshot::take(&c.songs, &c.show)
                    };
                    match snap {
                        Ok(snap) => {
                            let job: crate::transfer::JobRef = Default::default();
                            self.transfer = Some(job.clone());
                            let music = self.pack_music;
                            std::thread::spawn(move || {
                                let r = crate::transfer::export(&p, snap, music, &job);
                                let r = r.map(|m| format!("{m} → {}", p.display()));
                                job.lock().unwrap_or_else(|e| e.into_inner()).finished = Some(r);
                            });
                        }
                        Err(e) => self.message = format!("Einpacken nicht möglich: {e}"),
                    }
                }
                Action::UnpackTraining => {
                    if self.transfer.is_some() {
                        continue;
                    }
                    let Some(p) = rfd::FileDialog::new().add_filter("ZIP", &["zip"]).set_title("Training von anderem Computer übernehmen").pick_file() else {
                        continue;
                    };
                    let ok = rfd::MessageDialog::new()
                        .set_title("Training übernehmen?")
                        .set_description("Songs, Korrekturen, KI-Modell, Beat-Raster und Show aus der ZIP-Datei ersetzen die jetzigen. Die jetzigen werden vorher in einen Sicherungsordner kopiert.")
                        .set_buttons(rfd::MessageButtons::OkCancel)
                        .show();
                    if !matches!(ok, rfd::MessageDialogResult::Ok | rfd::MessageDialogResult::Yes) {
                        continue;
                    }
                    self.player.stop();
                    let job: crate::transfer::JobRef = Arc::new(Mutex::new(crate::transfer::Job { import: true, ..Default::default() }));
                    self.transfer = Some(job.clone());
                    let shared = self.shared.clone();
                    std::thread::spawn(move || {
                        let r = crate::transfer::import(&p, &job);
                        let r = r.map(|got| {
                            {
                                let mut c = lock(&shared);
                                c.songs = got.songs;
                            }
                            crate::songs::ensure_worker(&shared);
                            job.lock().unwrap_or_else(|e| e.into_inner()).show = got.show;
                            got.message
                        });
                        job.lock().unwrap_or_else(|e| e.into_inner()).finished = Some(r);
                    });
                }
                Action::ImportGdtf => {
                    if let Some(files) = rfd::FileDialog::new().add_filter("GDTF", &["gdtf"]).set_title("GDTF-Dateien importieren").pick_files() {
                        let mut msgs = vec![];
                        for f in files {
                            match crate::gdtf::load_gdtf(&f) {
                                Ok(t) => {
                                    let mut c = lock(&self.shared);
                                    let id = t.id.clone();
                                    msgs.push(format!("{} importiert ({} Modi)", type_label(&t), t.modes.len()));
                                    c.show.types.retain(|x| x.id != id);
                                    c.show.types.push(t);
                                    self.sel_type = Some(id);
                                    self.add_mode = 0;
                                }
                                Err(e) => msgs.push(format!("{}: {e}", f.display())),
                            }
                        }
                        self.message = msgs.join(" · ");
                    }
                }
                Action::Open => {
                    if let Some(p) = rfd::FileDialog::new().add_filter("AutoLight-Show", &["json"]).pick_file() {
                        match load_show(&p) {
                            Ok(s) => {
                                self.replace_show(s);
                                self.save_path = p;
                                self.message = "Show geladen".into();
                            }
                            Err(e) => self.message = format!("Laden fehlgeschlagen: {e}"),
                        }
                    }
                }
                Action::SaveAs => {
                    if let Some(p) = rfd::FileDialog::new().add_filter("AutoLight-Show", &["json"]).set_file_name("show.json").save_file() {
                        let show = lock(&self.shared).show.clone();
                        match save_show(&show, &p) {
                            Ok(_) => {
                                self.save_path = p;
                                self.message = "Gespeichert".into();
                            }
                            Err(e) => self.message = format!("Speichern fehlgeschlagen: {e}"),
                        }
                    }
                }
                Action::NewDemo => self.replace_show(library::demo_show()),
                Action::NewEmpty => {
                    let mut s = Show { types: library::builtin_types(), ..Default::default() };
                    library::default_points(&mut s);
                    library::default_scenes(&mut s);
                    self.replace_show(s);
                }
                Action::ExportScenes => {
                    if let Some(p) = rfd::FileDialog::new().add_filter("Szenen", &["json"]).set_file_name("szenen.json").save_file() {
                        let scenes = lock(&self.shared).show.scenes.clone();
                        let r = serde_json::to_string_pretty(&scenes).map_err(|e| e.to_string()).and_then(|s| std::fs::write(&p, s).map_err(|e| e.to_string()));
                        self.message = match r {
                            Ok(_) => format!("{} Szenen exportiert", scenes.len()),
                            Err(e) => format!("Export fehlgeschlagen: {e}"),
                        };
                    }
                }
                Action::ImportMvr => {
                    let Some(p) = rfd::FileDialog::new().add_filter("MVR (My Virtual Rig)", &["mvr"]).set_title("MVR-Datei importieren").pick_file() else {
                        continue;
                    };
                    let has = !lock(&self.shared).show.fixtures.is_empty();
                    let replace = if has {
                        let r = rfd::MessageDialog::new()
                            .set_title("MVR importieren")
                            .set_description("Sollen die Lampen aus der MVR-Datei die jetzigen Lampen ersetzen oder dazukommen? (Bezugspunkte und Szenen bleiben.)")
                            .set_buttons(rfd::MessageButtons::YesNoCancelCustom("Ersetzen".into(), "Hinzufügen".into(), "Abbrechen".into()))
                            .show();
                        match r {
                            rfd::MessageDialogResult::Custom(s) if s == "Ersetzen" => true,
                            rfd::MessageDialogResult::Custom(s) if s == "Hinzufügen" => false,
                            rfd::MessageDialogResult::Yes => true,
                            rfd::MessageDialogResult::No => false,
                            _ => continue,
                        }
                    } else {
                        false
                    };
                    let mut c = lock(&self.shared);
                    match crate::mvr::import(&p, &mut c.show, replace, &data_dir().join("GDTF")) {
                        Ok(r) => {
                            c.show_rev += 1;
                            c.discover_now = true;
                            c.live.clear();
                            self.sel_fixtures = r.fixtures.clone();
                            self.cam_stage.fit = Some(view3d::Fit::All);
                            self.cam_live.fit = Some(view3d::Fit::All);
                            self.message = r.message;
                        }
                        Err(e) => self.message = format!("MVR-Import fehlgeschlagen: {e}"),
                    }
                }
                Action::ExportMvr => {
                    let name = { lock(&self.shared).show.name.clone() };
                    let Some(p) = rfd::FileDialog::new()
                        .add_filter("MVR (My Virtual Rig)", &["mvr"])
                        .set_title("Rig als MVR exportieren")
                        .set_file_name(format!("{}.mvr", if name.trim().is_empty() { "AutoLight" } else { name.trim() }))
                        .save_file()
                    else {
                        continue;
                    };
                    let show = lock(&self.shared).show.clone();
                    self.message = match crate::mvr::export(&show, &p) {
                        Ok(m) => m,
                        Err(e) => format!("MVR-Export fehlgeschlagen: {e}"),
                    };
                }
                Action::ImportScenes => {
                    if let Some(p) = rfd::FileDialog::new().add_filter("Szenen", &["json"]).pick_file() {
                        let r: Result<Vec<Scene>, String> = std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()));
                        match r {
                            Ok(list) => {
                                let mut c = lock(&self.shared);
                                let n = list.len();
                                for mut s in list {
                                    s.id = c.show.new_id();
                                    s.builtin = false;
                                    c.show.scenes.push(s);
                                }
                                self.message = format!("{n} Szenen importiert");
                            }
                            Err(e) => self.message = format!("Import fehlgeschlagen: {e}"),
                        }
                    }
                }
            }
        }
    }

    /// A finished export/import: say how it went; an import also opens the show it brought.
    fn poll_transfer(&mut self) {
        let Some(job) = self.transfer.clone() else { return };
        let (finished, show) = {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            match j.finished.take() {
                Some(r) => (r, j.show.take()),
                None => return,
            }
        };
        self.transfer = None;
        match finished {
            Ok(msg) => {
                if let Some(s) = show {
                    self.replace_show(s);
                    self.save_path = default_show_path();
                }
                if job.lock().unwrap_or_else(|e| e.into_inner()).import {
                    self.train_song = lock(&self.shared).songs.songs.first().map(|s| s.id);
                    self.train_sel = None;
                }
                self.message = msg;
            }
            Err(e) => self.message = format!("Hat nicht geklappt: {e}"),
        }
    }

    fn replace_show(&mut self, s: Show) {
        let mut c = lock(&self.shared);
        c.show = s;
        c.control.locks.clear();
        c.programmer = Programmer::default();
        c.live.clear();
        c.discover_now = true;
        c.audio_ctl.restart = true;
        c.show_rev += 1;
        self.sel_fixtures = c.show.fixtures.first().map(|f| f.id).into_iter().collect();
        self.sel_scene = None;
        self.align_sel.clear();
        self.align_point = None;
    }

    // -------------------------------------------------------------------
    // Top / bottom bars

    fn top_bar(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("AutoLight").size(22.0).strong().color(ACCENT));
            ui.add_space(8.0);
            ui.spacing_mut().item_spacing.x = 6.0;
            for t in Tab::ALL {
                // the training page only while the training aids are switched on
                if t == Tab::Training && !c.show.ai_training_ui && self.tab != Tab::Training {
                    continue;
                }
                let sel = self.tab == t;
                let txt = RichText::new(t.label()).size(14.0);
                if ui.selectable_label(sel, if sel { txt.strong() } else { txt }).clicked() {
                    self.tab = t;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Speichern unter…").clicked() {
                    self.actions.push(Action::SaveAs);
                }
                if ui.button("Speichern").clicked() {
                    match save_show(&c.show, &self.save_path) {
                        Ok(_) => self.message = format!("Gespeichert: {}", self.save_path.display()),
                        Err(e) => self.message = format!("Speichern fehlgeschlagen: {e}"),
                    }
                }
                if ui.button("Öffnen…").clicked() {
                    self.actions.push(Action::Open);
                }
                ui.menu_button("Neu", |ui| {
                    if ui.button("Demo-Show").clicked() {
                        self.actions.push(Action::NewDemo);
                        ui.close();
                    }
                    if ui.button("Leere Show").clicked() {
                        self.actions.push(Action::NewEmpty);
                        ui.close();
                    }
                });
                ui.separator();
                beat_leds(ui, c, 8.0);
                let (_, bar8) = c.analysis.meter_at(c.analysis.beat_now());
                ui.label(RichText::new(format!("Takt {}/8", bar8 + 1)).size(15.0))
                    .on_hover_text("Position in der 8-Takt-Phrase. Szenen wechseln immer auf der 1 – je nach Energie alle 4, 8 oder 16 Takte.");
                ui.label(RichText::new(format!("{:.1} BPM", c.analysis.bpm)).size(18.0).strong());
            });
        });
    }

    fn bottom_bar(&mut self, ui: &mut egui::Ui, c: &Core) {
        ui.horizontal(|ui| {
            let a = &c.analysis;
            ui.label(format!("Audio: {}", a.source));
            ui.separator();
            ui.label(format!("Stimmung: {}", a.mood.label()));
            ui.separator();
            ui.label(format!("Abschnitt: {}", a.section.label()));
            ui.separator();
            ui.label(format!("Ausgabe: {:.0} Pakete/s", c.net.pps));
            ui.separator();
            ui.label(format!("MCP: {}", c.mcp_status));
            if !self.message.is_empty() {
                ui.separator();
                ui.colored_label(Color32::from_rgb(255, 210, 120), &self.message);
            }
        });
    }

    // -------------------------------------------------------------------
    // Live

    /// Switching between saved camera views of the Live view: MIDI pads (any tab) and the
    /// number keys 1-9 (on the Live tab, while no text is being typed).
    fn camera_requests(&mut self, c: &mut Core, ctx: &egui::Context) {
        let n = c.show.camera_views.len();
        let cur = c.show.camera_views.iter().position(|v| self.cam_live.shows(v));
        let mut want: Option<usize> = match c.camera_request.take().as_deref() {
            None => None,
            Some(_) if n == 0 => None,
            Some("cam_next") => Some(cur.map(|i| (i + 1) % n).unwrap_or(0)),
            Some("cam_prev") => Some(cur.map(|i| (i + n - 1) % n).unwrap_or(n - 1)),
            Some(k) => k.strip_prefix("cam:").and_then(|x| x.parse::<u64>().ok()).and_then(|id| c.show.camera_views.iter().position(|v| v.id == id)),
        };
        if self.tab == Tab::Live && !ctx.egui_wants_keyboard_input() {
            const KEYS: [egui::Key; 9] =
                [egui::Key::Num1, egui::Key::Num2, egui::Key::Num3, egui::Key::Num4, egui::Key::Num5, egui::Key::Num6, egui::Key::Num7, egui::Key::Num8, egui::Key::Num9];
            ctx.input(|i| {
                for (k, key) in KEYS.iter().enumerate() {
                    if i.key_pressed(*key) && i.modifiers.is_none() {
                        want = Some(k);
                    }
                }
            });
        }
        if let Some(v) = want.and_then(|i| c.show.camera_views.get(i)) {
            self.cam_live.go_to(v);
        }
        c.camera_active = c.show.camera_views.iter().find(|v| self.cam_live.shows(v)).map(|v| v.id);
    }

    /// The row of saved camera views above the Live view.
    fn camera_row(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        let mut go: Option<usize> = None;
        let mut overwrite: Option<usize> = None;
        let mut remove: Option<usize> = None;
        let mut swap: Option<(usize, usize)> = None;
        let n = c.show.camera_views.len();
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Kamera").color(Color32::GRAY));
            for (i, v) in c.show.camera_views.iter_mut().enumerate() {
                let on = self.cam_live.shows(v);
                let text = if i < 9 { format!("{}  {}", i + 1, v.name) } else { v.name.clone() };
                let r = ui.add(egui::Button::new(text).selected(on)).on_hover_text(if i < 9 {
                    format!("Taste {} · Rechtsklick: umbenennen, neu speichern, verschieben, löschen", i + 1)
                } else {
                    "Rechtsklick: umbenennen, neu speichern, verschieben, löschen".to_string()
                });
                if r.clicked() {
                    go = Some(i);
                }
                r.context_menu(|ui| {
                    ui.label("Name");
                    ui.text_edit_singleline(&mut v.name);
                    if ui.button("Aktuelle Ansicht hier speichern").clicked() {
                        overwrite = Some(i);
                        ui.close();
                    }
                    ui.horizontal(|ui| {
                        if ui.add_enabled(i > 0, egui::Button::new("◀ nach vorne")).clicked() {
                            swap = Some((i, i - 1));
                        }
                        if ui.add_enabled(i + 1 < n, egui::Button::new("nach hinten ▶")).clicked() {
                            swap = Some((i, i + 1));
                        }
                    });
                    if ui.button("Löschen").clicked() {
                        remove = Some(i);
                        ui.close();
                    }
                });
            }
            let hint = if n == 0 {
                "Speichert, wie die Kamera gerade steht. Danach wechselst du per Klick, mit den Tasten 1–9 oder mit einem MIDI-Pad dorthin."
            } else {
                "Speichert, wie die Kamera gerade steht, als weitere Ansicht."
            };
            if ui.button(if n == 0 { "+ Ansicht speichern" } else { "+" }).on_hover_text(hint).clicked() {
                let id = c.show.new_id();
                let name = format!("Ansicht {}", n + 1);
                c.show.camera_views.push(self.cam_live.save_as(id, name));
            }
        });
        if let Some(i) = go {
            let v = c.show.camera_views[i].clone();
            self.cam_live.go_to(&v);
        }
        if let Some(i) = overwrite {
            let v = &c.show.camera_views[i];
            let new = self.cam_live.save_as(v.id, v.name.clone());
            c.show.camera_views[i] = new;
        }
        if let Some((a, b)) = swap {
            c.show.camera_views.swap(a, b);
        }
        if let Some(i) = remove {
            c.show.camera_views.remove(i);
        }
    }

    fn live_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        egui::Panel::left("live_left").resizable(false).exact_size(250.0).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("live_left_scroll").show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("Steuerung");
                ui.horizontal(|ui| {
                    ui.spacing_mut().slider_width = 220.0;
                    ui.vertical(|ui| {
                        ui.label(RichText::new("Intensität").strong());
                        ui.add(egui::Slider::new(&mut c.control.intensity, 0.0..=1.0).vertical().show_value(false));
                        ui.label(RichText::new(format!("{:.0} %", c.control.intensity * 100.0)).size(18.0).strong().color(ACCENT));
                        let auto = c.director.auto_level;
                        let now = c.director.level;
                        ui.label(format!("Musik will: {:.0} %", auto * 100.0));
                        ui.label(RichText::new(format!("Jetzt: {:.0} %", now * 100.0)).strong());
                    });
                    ui.add_space(16.0);
                    ui.vertical(|ui| {
                        ui.label(RichText::new("Master").strong());
                        ui.add(egui::Slider::new(&mut c.control.master, 0.0..=1.0).vertical().show_value(false));
                        ui.label(RichText::new(format!("{:.0} %", c.control.master * 100.0)).size(18.0));
                    });
                });
                ui.small("Das Programm entscheidet selbst, wie intensiv es zur Musik passt. Der Intensitäts-Regler skaliert das: Jetzt = Musik will × Regler (Musik 50 % bei Regler 20 % = 10 %). 0 % = Einfrieren: alles bleibt genau so stehen, wie es gerade ist (nur ein laufender Strobe hört auf), bis du wieder hochziehst. 100 % = genau so, wie die Musik es will (Strobes nur, wenn sie es hergibt). Die Helligkeit ändert der Regler nicht, dafür ist Master da.");
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.button("Hier ist die 1").on_hover_text("Auf den ersten Schlag eines Takts (am besten den Phrasenanfang) drücken, falls die Erkennung danebenliegt.").clicked() {
                        c.audio_ctl.set_one = true;
                    }
                    let conf = c.analysis.meter_conf;
                    ui.small(format!("Takt-Erkennung: {:.0} %", conf * 100.0));
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.toggle_value(&mut c.control.auto, RichText::new("Automatik").strong());
                    ui.toggle_value(&mut c.control.blackout, "Blackout");
                });
                ui.horizontal(|ui| {
                    let flash = ui.add(egui::Button::new("Flash (halten)").min_size(Vec2::new(110.0, 28.0)));
                    c.control.flash = flash.is_pointer_button_down_on();
                    let strobe = ui.add(egui::Button::new("Strobe (halten)").min_size(Vec2::new(110.0, 28.0)));
                    c.control.strobe_hold = strobe.is_pointer_button_down_on();
                });
                let rnd = ui
                    .add(egui::Button::new("Zufalls-Strobe (halten)").min_size(Vec2::new(226.0, 28.0)))
                    .on_hover_text("Zufällige Lampen blitzen, solange du drückst");
                c.control.random_strobe_hold = rnd.is_pointer_button_down_on();
                if ui.add(egui::Button::new("Tap Tempo").min_size(Vec2::new(226.0, 26.0))).clicked() {
                    c.audio_ctl.taps.push(Instant::now());
                }
                ui.separator();
                ui.label(RichText::new("Musik").strong());
                let a = c.analysis.clone();
                ui.label(RichText::new(format!("{:.1} BPM", a.bpm)).size(26.0).strong());
                beat_leds(ui, c, 10.0);
                ui.label(format!("Stimmung: {}", a.mood.label()));
                ui.label(format!("Abschnitt: {}", a.section.label()));
                meter(ui, "Energie", a.energy, Color32::from_rgb(255, 170, 60));
                meter(ui, "Bass", (a.bass * 1.6).min(1.0), Color32::from_rgb(255, 80, 120));
                meter(ui, "Höhen", (a.high * 4.0).min(1.0), Color32::from_rgb(90, 200, 255));
                meter(ui, "Regie-Pegel", c.director.level, ACCENT);
                if c.show.ai_training_ui {
                    ui.add_space(4.0);
                    teach_buttons(ui, c, true);
                }
                if let Some(e) = &a.error {
                    ui.colored_label(Color32::LIGHT_RED, e);
                }
            });
        });
        egui::Panel::right("live_right").resizable(true).default_size(340.0).show(ui, |ui| {
            ui.add_space(6.0);
            ui.heading("Aktive Szenen");
            ui.small("Je Funktion läuft eine Szene. Die Automatik wählt passend zu Musik und Intensität; hier kannst du eine Szene festhalten.");
            ui.add_space(4.0);
            let h = ui.available_height() * 0.65;
            egui::ScrollArea::vertical().id_salt("slots").max_height(h).show(ui, |ui| {
                for slot in SlotId::ALL {
                    self.slot_row(ui, c, slot);
                }
            });
            ui.separator();
            ui.label(RichText::new("Entscheidungen der Regie").strong());
            egui::ScrollArea::vertical().id_salt("dirlog").show(ui, |ui| {
                for l in c.director.log.iter().take(30) {
                    ui.small(l);
                }
            });
        });
        egui::CentralPanel::default().show(ui, |ui| {
            view3d::toolbar(ui, &mut self.cam_live, &[ViewMode::Persp, ViewMode::Top, ViewMode::Front], false, false);
            self.camera_row(ui, c);
            let opts = ViewOpts { selected: &[], highlight_point: None, edit: false, multi: false, aim: false };
            let t = self.start.elapsed().as_secs_f64();
            let live = c.live.clone();
            view3d::draw(ui, &mut self.cam_live, &mut c.show, &live, &opts, t);
        });
    }

    fn slot_row(&mut self, ui: &mut egui::Ui, c: &mut Core, slot: SlotId) {
        let cur_id = c.director.slots.get(&slot).and_then(|s| s.cur);
        let cur = cur_id.and_then(|id| c.show.scene(id)).map(|s| s.name.clone());
        let locked = c.control.locks.get(&slot).copied();
        let g = slot.group().color();
        egui::Frame::group(ui.style()).fill(Color32::from_rgb(28, 28, 38)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.colored_label(Color32::from_rgb(g[0], g[1], g[2]), RichText::new(slot.label()).strong());
                ui.label(RichText::new(cur.clone().unwrap_or_else(|| "– keine –".into())));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if locked.is_some() {
                        ui.colored_label(Color32::from_rgb(255, 200, 80), "festgehalten");
                    }
                });
            });
            let cands: Vec<(u64, String)> = c.show.scenes.iter().filter(|s| slot.accepts(s)).map(|s| (s.id, s.name.clone())).collect();
            let mut pick: Option<u64> = locked;
            egui::ComboBox::from_id_salt(("slotpick", slot.key()))
                .width(ui.available_width() - 8.0)
                .selected_text(match locked.and_then(|id| c.show.scene(id)) {
                    Some(s) => s.name.clone(),
                    None => "Automatisch wählen".into(),
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut pick, None, "Automatisch wählen");
                    for (id, n) in &cands {
                        ui.selectable_value(&mut pick, Some(*id), n);
                    }
                });
            if pick != locked {
                match pick {
                    Some(id) => {
                        c.control.locks.insert(slot, id);
                    }
                    None => {
                        c.control.locks.remove(&slot);
                    }
                }
            }
        });
    }

    // -------------------------------------------------------------------
    // Patch

    fn patch_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        egui::Panel::left("patch_left").resizable(true).default_size(340.0).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("patch_left_scroll").show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("Lampen-Bibliothek");
                if ui.button("GDTF-Dateien importieren…").clicked() {
                    self.actions.push(Action::ImportGdtf);
                }
                ui.small("GDTF-Dateien gibt es z. B. bei gdtf-share.com oder beim Hersteller. Gelesen werden Kanäle, Funktionen, Räder, Abstrahlwinkel und Maße.");
                ui.horizontal(|ui| {
                    if ui.button("MVR importieren…").on_hover_text("Ganzes Rig (Lampen mit Position, Patch und GDTF, Fokuspunkte) aus grandMA3, Vectorworks, Capture, Depence …").clicked() {
                        self.actions.push(Action::ImportMvr);
                    }
                    if ui.button("MVR exportieren…").on_hover_text("Rig als .mvr (mit GDTF-Dateien) für Visualizer und Pulte").clicked() {
                        self.actions.push(Action::ExportMvr);
                    }
                });
                ui.add_space(4.0);
                egui::ScrollArea::vertical().id_salt("types").max_height(180.0).show(ui, |ui| {
                    for t in &c.show.types {
                        let sel = self.sel_type.as_deref() == Some(t.id.as_str());
                        let label = format!("{}{}", type_label(t), if t.builtin { "  (eingebaut)" } else { "" });
                        if ui.selectable_label(sel, label).clicked() {
                            self.sel_type = Some(t.id.clone());
                            self.add_mode = 0;
                        }
                    }
                });
                ui.separator();
                let Some(t) = self.sel_type.as_ref().and_then(|id| c.show.ty(id)).cloned() else {
                    ui.label("Wähle einen Lampentyp.");
                    return;
                };
                if t.modes.is_empty() {
                    ui.label("Dieser Typ hat keine DMX-Modi.");
                    return;
                }
                ui.label(RichText::new(type_label(&t)).strong().size(16.0));
                ui.label(format!(
                    "Abstrahlwinkel {:.0}° · Größe {:.2} × {:.2} × {:.2} m",
                    t.physical.beam_angle, t.physical.size[0], t.physical.size[1], t.physical.size[2]
                ));
                for n in &t.notes {
                    ui.small(n);
                }
                if self.add_mode >= t.modes.len() {
                    self.add_mode = 0;
                }
                let fp = |m: &DmxMode| m.footprint;
                egui::ComboBox::from_label("Modus")
                    .selected_text(format!("{} ({} Kanäle)", t.modes[self.add_mode].name, fp(&t.modes[self.add_mode])))
                    .show_ui(ui, |ui| {
                        for (i, m) in t.modes.iter().enumerate() {
                            ui.selectable_value(&mut self.add_mode, i, format!("{} ({} Kanäle)", m.name, fp(m)));
                        }
                    });
                egui::CollapsingHeader::new("Kanäle dieses Modus").default_open(false).show(ui, |ui| {
                    egui::Grid::new("chgrid").striped(true).show(ui, |ui| {
                        for ch in &t.modes[self.add_mode].channels {
                            ui.label(ch.offsets.iter().map(|o| o.to_string()).collect::<Vec<_>>().join("/"));
                            ui.label(&ch.attribute);
                            let g = ch.group.color();
                            ui.colored_label(Color32::from_rgb(g[0], g[1], g[2]), ch.group.label());
                            ui.small(format!("{} Funktionen", ch.functions.len()));
                            ui.end_row();
                        }
                    });
                });
                ui.separator();
                ui.label(RichText::new("Hinzufügen").strong());
                egui::Grid::new("addgrid").show(ui, |ui| {
                    ui.label("Anzahl");
                    ui.add(egui::DragValue::new(&mut self.add_count).range(1..=256));
                    ui.end_row();
                    ui.label("ab Universum");
                    ui.add(egui::DragValue::new(&mut self.add_universe).range(1..=63999));
                    ui.end_row();
                    ui.label("Name");
                    ui.text_edit_singleline(&mut self.add_name);
                    ui.end_row();
                });
                if ui.add(egui::Button::new(RichText::new(format!("{} × {} hinzufügen", self.add_count, t.short_name)).strong()).fill(ACCENT.gamma_multiply(0.6))).clicked() {
                    let base = if self.add_name.trim().is_empty() { t.short_name.clone() } else { self.add_name.trim().to_string() };
                    let existing = c.show.fixtures.iter().filter(|f| f.type_id == t.id).count();
                    let moving = t.modes[self.add_mode].is_moving();
                    let n = self.add_count as usize;
                    self.sel_fixtures.clear();
                    for i in 0..n {
                        let x = (i as f32 - (n as f32 - 1.0) / 2.0) * 1.5;
                        let (pos, hanging) = if moving { ([x, 4.5, -1.0], true) } else { ([x, 0.2, -3.0], false) };
                        let id = library::add_fixture(&mut c.show, &t.id, self.add_mode, format!("{} {}", base, existing + i + 1), pos, [0.0, 0.0, 0.0], hanging, self.add_universe);
                        self.sel_fixtures.push(id);
                    }
                    self.message = format!("{n} Lampen hinzugefügt – auf der Seite „Bühne“ anordnen");
                }
            });
        });
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading(format!("Patch ({} Lampen)", c.show.fixtures.len()));
                if ui.button("Alle neu adressieren").on_hover_text("Lückenlos ab Universum 1 neu verteilen").clicked() {
                    let fx = std::mem::take(&mut c.show.fixtures);
                    for mut f in fx {
                        let fp = c.show.footprint(&f);
                        let (u, a) = c.show.next_free(1, fp);
                        f.universe = u;
                        f.address = a;
                        c.show.fixtures.push(f);
                    }
                }
            });
            let conflicts = c.show.conflicts();
            if !conflicts.is_empty() {
                ui.colored_label(Color32::LIGHT_RED, format!("{} Lampen überlappen oder passen nicht ins Universum (rot markiert).", conflicts.len()));
            }
            let zero = c.show.net.artnet_zero_based;
            let mut delete: Option<u64> = None;
            let h = ui.available_height() * 0.5;
            egui::ScrollArea::vertical().id_salt("patchlist").max_height(h).show(ui, |ui| {
                egui::Grid::new("patchgrid").striped(true).num_columns(8).show(ui, |ui| {
                    for h in ["Name", "Typ", "Modus", "Universum", "Adresse", "Kanäle", "Art-Net", ""] {
                        ui.label(RichText::new(h).strong());
                    }
                    ui.end_row();
                    let types = c.show.types.clone();
                    for f in c.show.fixtures.iter_mut() {
                        let ty = types.iter().find(|t| t.id == f.type_id);
                        let bad = conflicts.contains(&f.id);
                        let sel = self.sel_fixtures.contains(&f.id);
                        ui.add_sized([130.0, 20.0], egui::TextEdit::singleline(&mut f.name));
                        let tl = ty.map(type_label).unwrap_or_else(|| "?".into());
                        if ui.selectable_label(sel, tl).clicked() {
                            self.sel_fixtures = vec![f.id];
                        }
                        let fp = match ty {
                            Some(t) => {
                                let mut m = f.mode;
                                egui::ComboBox::from_id_salt(("mode", f.id)).width(110.0).selected_text(t.modes.get(m).map(|x| x.name.clone()).unwrap_or_default()).show_ui(ui, |ui| {
                                    for (i, md) in t.modes.iter().enumerate() {
                                        ui.selectable_value(&mut m, i, &md.name);
                                    }
                                });
                                f.mode = m;
                                t.modes.get(m).map(|x| x.footprint).unwrap_or(1)
                            }
                            None => {
                                ui.label("–");
                                1
                            }
                        };
                        ui.add(egui::DragValue::new(&mut f.universe).range(1..=63999));
                        let addr = ui.add(egui::DragValue::new(&mut f.address).range(1..=512));
                        if bad {
                            ui.painter().rect_stroke(addr.rect.expand(2.0), 3.0, Stroke::new(1.5, Color32::LIGHT_RED), egui::StrokeKind::Outside);
                        }
                        ui.label(format!("{fp}"));
                        ui.small(artnet_label(f.universe, zero));
                        if ui.small_button("Entfernen").clicked() {
                            delete = Some(f.id);
                        }
                        ui.end_row();
                    }
                });
            });
            if let Some(id) = delete {
                c.show.fixtures.retain(|f| f.id != id);
            }
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Universum").strong());
                ui.add(egui::DragValue::new(&mut self.view_universe).range(1..=63999));
                for u in c.show.universes() {
                    if ui.selectable_label(self.view_universe == u, format!("U{u}")).clicked() {
                        self.view_universe = u;
                    }
                }
                ui.small("(beliebig viele Universen)");
            });
            self.universe_map(ui, c);
        });
    }

    fn universe_map(&mut self, ui: &mut egui::Ui, c: &Core) {
        let cols = 32;
        let rows = 16;
        let w = ui.available_width().min(1100.0);
        let cell = (w / cols as f32).floor().max(8.0);
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(cell * cols as f32, cell * rows as f32), Sense::hover());
        let p = ui.painter();
        let mut owner: Vec<Option<(usize, usize)>> = vec![None; 512];
        for (fi, f) in c.show.fixtures.iter().enumerate() {
            if f.universe != self.view_universe {
                continue;
            }
            let fp = c.show.footprint(f) as usize;
            for k in 0..fp {
                let i = f.address as usize - 1 + k;
                if i < 512 {
                    owner[i] = Some((fi, k));
                }
            }
        }
        let data = c.dmx.get(&self.view_universe);
        for i in 0..512 {
            let r = egui::Rect::from_min_size(rect.min + Vec2::new((i % cols) as f32 * cell, (i / cols) as f32 * cell), Vec2::splat(cell - 1.0));
            let col = match owner[i] {
                Some((fi, _)) => {
                    let h = hash01(c.show.fixtures[fi].id, 7);
                    Color32::from(egui::ecolor::Hsva::new(h, 0.55, 0.55, 1.0))
                }
                None => Color32::from_rgb(32, 32, 42),
            };
            p.rect_filled(r, 2.0, col);
            if let Some(d) = data {
                let v = d[i] as f32 / 255.0;
                if v > 0.0 {
                    let hh = r.height() * v;
                    p.rect_filled(egui::Rect::from_min_max(egui::pos2(r.left(), r.bottom() - hh), r.right_bottom()), 0.0, Color32::from_white_alpha(60));
                }
            }
            if owner[i].map(|o| o.1 == 0).unwrap_or(false) {
                p.text(r.left_top() + Vec2::new(1.0, 0.0), egui::Align2::LEFT_TOP, format!("{}", i + 1), egui::FontId::proportional((cell * 0.38).max(7.0)), Color32::WHITE);
            }
        }
        if let Some(pos) = resp.hover_pos() {
            let rel = pos - rect.min;
            let i = (rel.y / cell) as usize * cols + (rel.x / cell) as usize;
            if i < 512 {
                let txt = match owner[i] {
                    Some((fi, k)) => {
                        let f = &c.show.fixtures[fi];
                        let attr = c.show.mode_of(f).and_then(|m| m.channels.iter().find(|ch| ch.offsets.iter().any(|o| *o as usize == k + 1))).map(|ch| ch.attribute.clone()).unwrap_or_default();
                        format!("Kanal {} – {} ({})", i + 1, f.name, attr)
                    }
                    None => format!("Kanal {} – frei", i + 1),
                };
                resp.on_hover_text(txt);
            }
        }
    }

    // -------------------------------------------------------------------
    // Stage

    fn stage_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        self.sel_fixtures.retain(|id| c.show.fixtures.iter().any(|f| f.id == *id));
        egui::Panel::left("stage_left").resizable(true).default_size(350.0).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("stage_scroll").show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("Lampen anordnen");
                ui.small("Klick wählt eine Lampe, ⇧-Klick einen Bereich, ⌘-Klick einzelne dazu. Im Bild: Lampen ziehen (die ganze Auswahl bewegt sich mit), leere Fläche aufziehen = Rahmen-Auswahl, Pfeiltasten schieben, ⌘A alle, Esc keine.");
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Alle").clicked() {
                        self.sel_fixtures = c.show.fixtures.iter().map(|f| f.id).collect();
                    }
                    if ui.small_button("Keine").clicked() {
                        self.sel_fixtures.clear();
                    }
                    let main_type = self.sel_fixtures.last().and_then(|id| c.show.fixtures.iter().find(|f| f.id == *id)).map(|f| f.type_id.clone());
                    if let Some(tid) = main_type {
                        if ui.small_button("Gleicher Typ").on_hover_text("Alle Lampen vom Typ der zuletzt gewählten").clicked() {
                            let mut v: Vec<u64> = c.show.fixtures.iter().filter(|f| f.type_id == tid).map(|f| f.id).collect();
                            if let Some(last) = self.sel_fixtures.last().copied() {
                                v.retain(|x| *x != last);
                                v.push(last);
                            }
                            self.sel_fixtures = v;
                        }
                    }
                    if ui.small_button("Moving Heads").clicked() {
                        self.sel_fixtures = c.show.fixtures.iter().filter(|f| c.show.is_moving(f)).map(|f| f.id).collect();
                    }
                    if ui.small_button("Feste Lampen").clicked() {
                        self.sel_fixtures = c.show.fixtures.iter().filter(|f| !c.show.is_moving(f)).map(|f| f.id).collect();
                    }
                });
                let mods = ui.input(|i| i.modifiers);
                egui::ScrollArea::vertical().id_salt("fxlist").max_height(200.0).show(ui, |ui| {
                    let ids: Vec<u64> = c.show.fixtures.iter().map(|f| f.id).collect();
                    for (k, f) in c.show.fixtures.iter().enumerate() {
                        let sel = self.sel_fixtures.contains(&f.id);
                        if ui.selectable_label(sel, format!("{}  (U{} / {})", f.name, f.universe, f.address)).clicked() {
                            list_click(&mut self.sel_fixtures, &ids, k, mods);
                        }
                    }
                });
                ui.separator();
                match self.sel_fixtures.len() {
                    0 => {
                        ui.label("Keine Lampe ausgewählt.");
                    }
                    1 => {
                        let id = self.sel_fixtures[0];
                        if let Some(f) = c.show.fixtures.iter_mut().find(|f| f.id == id) {
                            ui.label(RichText::new(&f.name).strong().size(16.0));
                            egui::Grid::new("posgrid").show(ui, |ui| {
                                ui.label("Position x / y / z");
                                ui.horizontal(|ui| {
                                    for k in 0..3 {
                                        ui.add(egui::DragValue::new(&mut f.pos[k]).speed(0.05).range(-50.0..=50.0).suffix(" m"));
                                    }
                                });
                                ui.end_row();
                                ui.label("Drehen / Neigen / Rollen");
                                ui.horizontal(|ui| {
                                    for k in 0..3 {
                                        ui.add(egui::DragValue::new(&mut f.rot[k]).speed(1.0).range(-180.0..=180.0).suffix("°"));
                                    }
                                });
                                ui.end_row();
                                ui.label("Montage");
                                ui.horizontal(|ui| {
                                    ui.radio_value(&mut f.hanging, true, "hängend");
                                    ui.radio_value(&mut f.hanging, false, "stehend");
                                });
                                ui.end_row();
                            });
                        }
                    }
                    _ => self.multi_editor(ui, c),
                }
                ui.separator();
                ui.heading("Bezugspunkte");
                ui.small("Punkte im Raum, auf die Moving Heads zielen (z. B. DJ, Publikum links/rechts).");
                let mut del = None;
                for p in c.show.points.iter_mut() {
                    ui.horizontal(|ui| {
                        if ui.selectable_label(self.sel_point == Some(p.id), "o").clicked() {
                            self.sel_point = Some(p.id);
                        }
                        ui.add(egui::TextEdit::singleline(&mut p.name).desired_width(105.0));
                        for k in 0..3 {
                            ui.add(egui::DragValue::new(&mut p.pos[k]).speed(0.05).range(-50.0..=50.0));
                        }
                        if ui.small_button("x").on_hover_text("Punkt löschen").clicked() {
                            del = Some(p.id);
                        }
                    });
                }
                if let Some(id) = del {
                    c.show.points.retain(|p| p.id != id);
                    for f in c.show.fixtures.iter_mut() {
                        f.calib.retain(|cb| cb.point != id);
                    }
                }
                if ui.button("Punkt hinzufügen").clicked() {
                    let id = c.show.new_id();
                    let n = c.show.points.len() + 1;
                    c.show.points.push(RefPoint { id, name: format!("Punkt {n}"), pos: [0.0, 0.0, 3.0] });
                    self.sel_point = Some(id);
                }
                ui.separator();
                ui.label(RichText::new("Bühne (Breite / Höhe / Tiefe)").strong());
                ui.horizontal(|ui| {
                    for k in 0..3 {
                        ui.add(egui::DragValue::new(&mut c.show.stage[k]).speed(0.1).range(2.0..=60.0).suffix(" m"));
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Wände:").on_hover_text("Hier enden die Lichtstrahlen in der Ansicht (der Boden immer).");
                    let w = &mut c.show.walls;
                    ui.checkbox(&mut w.sides, "Seiten");
                    ui.checkbox(&mut w.back, "hinter der Bühne/DJ");
                    ui.checkbox(&mut w.front, "gegenüber");
                    ui.checkbox(&mut w.ceiling, "Decke");
                });
                ui.separator();
                ui.label(RichText::new("Austausch mit Pult / Visualizer").strong());
                ui.horizontal(|ui| {
                    if ui.button("MVR importieren…").clicked() {
                        self.actions.push(Action::ImportMvr);
                    }
                    if ui.button("MVR exportieren…").clicked() {
                        self.actions.push(Action::ExportMvr);
                    }
                });
            });
        });
        egui::CentralPanel::default().show(ui, |ui| {
            let has_sel = !self.sel_fixtures.is_empty();
            view3d::toolbar(ui, &mut self.cam_stage, &[ViewMode::Top, ViewMode::Front, ViewMode::Persp], true, has_sel);
            let opts = ViewOpts { selected: &self.sel_fixtures, highlight_point: self.sel_point, edit: true, multi: true, aim: false };
            let t = self.start.elapsed().as_secs_f64();
            let live = c.live.clone();
            let r = view3d::draw(ui, &mut self.cam_stage, &mut c.show, &live, &opts, t);
            let all: Vec<u64> = c.show.fixtures.iter().map(|f| f.id).collect();
            view3d::update_selection(&mut self.sel_fixtures, &r, &all, |_| true);
            if r.clicked_point.is_some() {
                self.sel_point = r.clicked_point;
            }
        });
    }

    /// Tools for several selected fixtures at once.
    fn multi_editor(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        let ids = self.sel_fixtures.clone();
        let n = ids.len();
        let main = *ids.last().expect("selection");
        ui.label(RichText::new(format!("{n} Lampen ausgewählt")).strong().size(16.0));
        let pos: Vec<[f32; 3]> = c.show.fixtures.iter().filter(|f| ids.contains(&f.id)).map(|f| f.pos).collect();
        let mut center = [0.0f32; 3];
        for p in &pos {
            for k in 0..3 {
                center[k] += p[k] / pos.len().max(1) as f32;
            }
        }
        let Some(mainf) = c.show.fixtures.iter().find(|f| f.id == main).cloned() else { return };
        let sel_mut = |c: &mut Core| -> Vec<usize> { (0..c.show.fixtures.len()).filter(|i| ids.contains(&c.show.fixtures[*i].id)).collect() };
        egui::Grid::new("multigrid").show(ui, |ui| {
            ui.label("Mitte der Auswahl x / y / z");
            ui.horizontal(|ui| {
                let mut cp = center;
                let mut changed = false;
                for k in 0..3 {
                    changed |= ui.add(egui::DragValue::new(&mut cp[k]).speed(0.05).range(-50.0..=50.0).suffix(" m")).changed();
                }
                if changed {
                    for i in sel_mut(c) {
                        let f = &mut c.show.fixtures[i];
                        for k in 0..3 {
                            f.pos[k] += cp[k] - center[k];
                        }
                        f.pos[1] = f.pos[1].max(0.0);
                    }
                }
            });
            ui.end_row();
            ui.label("Drehen / Neigen / Rollen (alle)");
            ui.horizontal(|ui| {
                let mut rot = mainf.rot;
                for k in 0..3 {
                    if ui.add(egui::DragValue::new(&mut rot[k]).speed(1.0).range(-180.0..=180.0).suffix("°")).changed() {
                        for i in sel_mut(c) {
                            c.show.fixtures[i].rot[k] = rot[k];
                        }
                    }
                }
            });
            ui.end_row();
            ui.label("Montage (alle)");
            ui.horizontal(|ui| {
                for (v, l) in [(true, "hängend"), (false, "stehend")] {
                    let all_same = c.show.fixtures.iter().filter(|f| ids.contains(&f.id)).all(|f| f.hanging == v);
                    if ui.selectable_label(all_same, l).clicked() {
                        for i in sel_mut(c) {
                            c.show.fixtures[i].hanging = v;
                        }
                    }
                }
            });
            ui.end_row();
        });
        ui.add_space(4.0);
        ui.label(RichText::new("Angleichen an die zuletzt gewählte Lampe").small());
        ui.horizontal_wrapped(|ui| {
            if ui.button("Gleiche Höhe").clicked() {
                for i in sel_mut(c) {
                    c.show.fixtures[i].pos[1] = mainf.pos[1];
                }
            }
            if ui.button("Gleiche Tiefe").clicked() {
                for i in sel_mut(c) {
                    c.show.fixtures[i].pos[2] = mainf.pos[2];
                }
            }
            if ui.button("Gleiche Drehung").clicked() {
                for i in sel_mut(c) {
                    c.show.fixtures[i].rot = mainf.rot;
                    c.show.fixtures[i].hanging = mainf.hanging;
                }
            }
        });
        ui.add_space(4.0);
        ui.label(RichText::new("Anordnen (Reihenfolge von links nach rechts)").small());
        ui.horizontal(|ui| {
            ui.label("Abstand");
            ui.add(egui::DragValue::new(&mut self.arr_spacing).speed(0.05).range(0.1..=20.0).suffix(" m"));
        });
        ui.horizontal_wrapped(|ui| {
            let spacing = self.arr_spacing;
            if ui.button("In Reihe").on_hover_text("Gerade Linie mit festem Abstand, um die Mitte der Auswahl").clicked() {
                arrange(&mut c.show, &ids, Arrange::Row(spacing));
            }
            if ui.button("Im Bogen").on_hover_text("Bogen zum Publikum hin, Lampen leicht nach außen gedreht").clicked() {
                arrange(&mut c.show, &ids, Arrange::Arc(spacing));
            }
            if ui.button("Gleichmäßig verteilen").on_hover_text("Äußerste Lampen bleiben, die anderen bekommen gleiche Abstände").clicked() {
                arrange(&mut c.show, &ids, Arrange::Distribute);
            }
            if ui.button("Spiegeln").on_hover_text("Links und rechts tauschen").clicked() {
                arrange(&mut c.show, &ids, Arrange::Mirror);
            }
            if ui.button("Mittig").on_hover_text("Auswahl auf die Bühnenmitte (x = 0) schieben").clicked() {
                arrange(&mut c.show, &ids, Arrange::Center);
            }
        });
    }

    // -------------------------------------------------------------------
    // Alignment

    /// Faders of a fixture: full white, open, aimed at the point (or where it points now).
    fn prefill(c: &mut Core, fid: u64, point: Option<u64>) {
        let Some(f) = c.show.fixtures.iter().find(|f| f.id == fid).cloned() else { return };
        let Some(ty) = c.show.ty(&f.type_id).cloned() else { return };
        let Some(mode) = ty.modes.get(f.mode).cloned() else { return };
        let (pan, tilt) = match point.and_then(|p| c.show.point(p).map(|_| p)) {
            Some(p) => engine::aim(&c.show, &f, p),
            None => c.live.get(&fid).map(|v| (v.pan_deg, v.tilt_deg)).unwrap_or((0.0, 0.0)),
        };
        let v = Values { dimmer: 1.0, color: [1.0, 1.0, 1.0], pan_deg: pan, tilt_deg: tilt, zoom: 0.2, focus: 0.5, ..Default::default() };
        for (ci, ch) in mode.channels.iter().enumerate() {
            c.programmer.values.insert((fid, ci), channel_value(ch, &mode, &ty, &v));
        }
    }

    /// Point the pan/tilt faders of a fixture at a place in the room.
    fn aim_faders(c: &mut Core, fid: u64, target: V3) {
        let Some(f) = c.show.fixtures.iter().find(|f| f.id == fid).cloned() else { return };
        let ty = c.show.ty(&f.type_id).cloned();
        let (pan, tilt) = f.aim_at(ty.as_ref(), target);
        let (pr, tr) = ty.as_ref().map(|t| (t.physical.pan_range, t.physical.tilt_range)).unwrap_or((540.0, 270.0));
        if let Some((pi, pc, ti, tc)) = pan_tilt_channels(&c.show, &f).map(|(a, b, c2, d)| (a, b.clone(), c2, d.clone())) {
            c.programmer.values.insert((fid, pi), deg_to_dmx(&pc, pr, pan));
            c.programmer.values.insert((fid, ti), deg_to_dmx(&tc, tr, tilt));
        }
    }

    fn align_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        let heads: Vec<(u64, String, usize)> = c.show.fixtures.iter().filter(|f| c.show.is_moving(f)).map(|f| (f.id, f.name.clone(), f.calib.len())).collect();
        let head_ids: Vec<u64> = heads.iter().map(|h| h.0).collect();
        self.align_sel.retain(|id| head_ids.contains(id));
        if self.align_sel.is_empty() && !c.programmer.align {
            self.align_sel = head_ids.first().copied().into_iter().collect();
        }
        if self.align_point.and_then(|p| c.show.point(p)).is_none() {
            self.align_point = c.show.points.first().map(|p| p.id);
        }
        // the live show pauses: only the selected heads are lit, by the faders
        c.programmer.align = true;
        c.programmer.solo = self.align_sel.clone();
        c.programmer.values.retain(|k, _| self.align_sel.contains(&k.0));
        for fid in self.align_sel.clone() {
            if !c.programmer.values.keys().any(|k| k.0 == fid) {
                Self::prefill(c, fid, self.align_point);
            }
        }
        let npts = c.show.points.len();
        let nsel = self.align_sel.len();
        egui::Panel::left("align_left").resizable(true).default_size(300.0).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("align_left_scroll").show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("Moving Heads ausrichten");
                egui::Frame::group(ui.style()).fill(Color32::from_rgb(48, 38, 20)).show(ui, |ui| {
                    ui.colored_label(Color32::from_rgb(255, 210, 120), RichText::new("Live-Show pausiert").strong());
                    ui.small("Nur die ausgewählten Lampen leuchten – voll weiß, Shutter offen – und folgen nur deinen Eingaben (Fader, Klick ins Bild). Alle anderen sind dunkel. Beim Verlassen der Seite läuft die Show weiter.");
                });
                ui.add_space(4.0);
                ui.small("Stelle jeden Moving Head so ein, dass er in echt genau auf den Bezugspunkt zeigt, und speichere. Danach treffen alle Bewegungen die echte Bühne.");
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("1. Lampen").strong());
                    if ui.small_button("Alle").clicked() {
                        self.align_sel = head_ids.clone();
                    }
                    if ui.small_button("Keine").clicked() {
                        self.align_sel.clear();
                    }
                });
                ui.small("Klick: eine · ⌘-Klick: dazu/weg · ⇧-Klick: Bereich");
                let mods = ui.input(|i| i.modifiers);
                for (k, (id, name, n)) in heads.iter().enumerate() {
                    let done = *n >= npts && npts > 0;
                    let txt = format!("{}{}  ({}/{})", if done { "[fertig] " } else { "" }, name, (*n).min(npts), npts);
                    if ui.selectable_label(self.align_sel.contains(id), txt).clicked() {
                        list_click(&mut self.align_sel, &head_ids, k, mods);
                    }
                }
                if heads.is_empty() {
                    ui.colored_label(Color32::LIGHT_YELLOW, "Keine Moving Heads im Patch.");
                }
                ui.add_space(6.0);
                ui.label(RichText::new("2. Bezugspunkt").strong());
                let pts: Vec<(u64, String)> = c.show.points.iter().map(|p| (p.id, p.name.clone())).collect();
                for (pid, pname) in pts {
                    let calibrated = self.align_sel.last().and_then(|id| c.show.fixtures.iter().find(|f| f.id == *id)).map(|f| f.calib_for(pid).is_some()).unwrap_or(false);
                    if ui.selectable_label(self.align_point == Some(pid), format!("{}{}", if calibrated { "[gespeichert] " } else { "" }, pname)).clicked() {
                        self.align_point = Some(pid);
                        for fid in self.align_sel.clone() {
                            Self::prefill(c, fid, Some(pid));
                        }
                    }
                }
                ui.add_space(6.0);
                ui.label(RichText::new("3. Ausrichten & speichern").strong());
                ui.checkbox(&mut self.align_click_aim, "Klick ins Bild = Auswahl dorthin zielen");
                if ui.button("Vom 3D-Modell vorberechnen").on_hover_text("Setzt die Fader aller ausgewählten Lampen auf die berechnete Richtung – danach nur noch fein nachstellen").clicked() {
                    for fid in self.align_sel.clone() {
                        Self::prefill(c, fid, self.align_point);
                    }
                }
                let can = nsel > 0 && self.align_point.is_some();
                let label = if nsel > 1 { format!("Position für diesen Punkt speichern ({nsel} Lampen)") } else { "Position für diesen Punkt speichern".to_string() };
                if ui.add_enabled(can, egui::Button::new(RichText::new(label).strong()).fill(ACCENT.gamma_multiply(0.6))).clicked() {
                    if let Some(pid) = self.align_point {
                        self.store_calibration(c, pid);
                    }
                }
                if ui.add_enabled(nsel > 0, egui::Button::new("Kalibrierung der Auswahl löschen")).clicked() {
                    for f in c.show.fixtures.iter_mut().filter(|f| self.align_sel.contains(&f.id)) {
                        f.calib.clear();
                    }
                }
            });
        });
        egui::CentralPanel::default().show(ui, |ui| {
            if let Some(fid) = self.align_sel.last().copied() {
                self.faders(ui, c, fid);
            } else {
                ui.label("Wähle links oder im Bild einen oder mehrere Moving Heads.");
            }
            ui.separator();
            view3d::toolbar(ui, &mut self.cam_align, &[ViewMode::Persp, ViewMode::Top, ViewMode::Front], false, nsel > 0);
            let opts = ViewOpts { selected: &self.align_sel, highlight_point: self.align_point, edit: false, multi: true, aim: self.align_click_aim };
            let t = self.start.elapsed().as_secs_f64();
            let live = c.live.clone();
            let r = view3d::draw(ui, &mut self.cam_align, &mut c.show, &live, &opts, t);
            view3d::update_selection(&mut self.align_sel, &r, &head_ids, |id| head_ids.contains(&id));
            if let Some(p) = r.floor {
                for fid in self.align_sel.clone() {
                    Self::aim_faders(c, fid, p);
                }
                self.message = format!("{} Lampe(n) zielen auf {:.1} / {:.1} / {:.1} m", self.align_sel.len(), p.x, p.y, p.z);
            }
            if let Some(p) = r.clicked_point {
                self.align_point = Some(p);
                for fid in self.align_sel.clone() {
                    Self::prefill(c, fid, Some(p));
                }
            }
        });
        c.programmer.solo = self.align_sel.clone();
    }

    /// Save the current pan/tilt of every selected head for a point, then go to the next point
    /// that is still missing.
    fn store_calibration(&mut self, c: &mut Core, pid: u64) {
        let mut done = vec![];
        for fid in self.align_sel.clone() {
            let Some(f) = c.show.fixtures.iter().find(|f| f.id == fid).cloned() else { continue };
            let Some((pi, pc, ti, tc)) = pan_tilt_channels(&c.show, &f).map(|(a, b, c2, d)| (a, b.clone(), c2, d.clone())) else { continue };
            let (pr, tr) = c.show.ty(&f.type_id).map(|t| (t.physical.pan_range, t.physical.tilt_range)).unwrap_or((540.0, 270.0));
            let live = c.live.get(&fid).copied().unwrap_or_default();
            let pan = c.programmer.values.get(&(fid, pi)).copied().unwrap_or_else(|| deg_to_dmx(&pc, pr, live.pan_deg));
            let tilt = c.programmer.values.get(&(fid, ti)).copied().unwrap_or_else(|| deg_to_dmx(&tc, tr, live.tilt_deg));
            if let Some(fm) = c.show.fixtures.iter_mut().find(|x| x.id == fid) {
                fm.calib.retain(|x| x.point != pid);
                fm.calib.push(Calib { point: pid, pan, tilt });
            }
            done.push(f.name.clone());
        }
        if done.is_empty() {
            self.message = "Diese Lampen haben keine Pan/Tilt-Kanäle".into();
            return;
        }
        let pname = c.show.point(pid).map(|p| p.name.clone()).unwrap_or_default();
        self.message = format!("{} -> {} gespeichert", done.join(", "), pname);
        let sel = self.align_sel.clone();
        let next = c.show.points.iter().find(|p| c.show.fixtures.iter().filter(|f| sel.contains(&f.id)).any(|f| f.calib_for(p.id).is_none())).map(|p| p.id);
        match next {
            Some(next) => {
                self.align_point = Some(next);
                for fid in sel {
                    Self::prefill(c, fid, Some(next));
                }
            }
            None => self.message.push_str(" – alle Punkte der Auswahl fertig"),
        }
    }

    /// A fader moved on the main fixture: the other selected heads follow (pan/tilt by the
    /// same angle, so each keeps its own aim; everything else to the same value).
    fn fader_to_all(&self, c: &mut Core, fid: u64, ci: usize, old: f32, new: f32) {
        let Some(f) = c.show.fixtures.iter().find(|f| f.id == fid).cloned() else { return };
        let Some(ty) = c.show.ty(&f.type_id).cloned() else { return };
        let Some(ch) = ty.modes.get(f.mode).and_then(|m| m.channels.get(ci)).cloned() else { return };
        let angle = |t: &FixtureType, ch: &DmxChannel| -> Option<f32> {
            if ch.attr_is("Pan") {
                Some(t.physical.pan_range)
            } else if ch.attr_is("Tilt") {
                Some(t.physical.tilt_range)
            } else {
                None
            }
        };
        let delta_deg = angle(&ty, &ch).map(|r| engine::dmx_to_deg(&ch, r, new) - engine::dmx_to_deg(&ch, r, old));
        for other in self.align_sel.iter().copied().filter(|x| *x != fid) {
            let Some(of) = c.show.fixtures.iter().find(|f| f.id == other).cloned() else { continue };
            let Some(oty) = c.show.ty(&of.type_id).cloned() else { continue };
            let Some(omode) = oty.modes.get(of.mode) else { continue };
            let Some((oci, och)) = omode.channels.iter().enumerate().find(|(_, x)| x.attribute.eq_ignore_ascii_case(&ch.attribute)) else { continue };
            let v = match (delta_deg, angle(&oty, och)) {
                (Some(d), Some(r)) => {
                    let cur = c.programmer.values.get(&(other, oci)).copied().unwrap_or(och.default);
                    deg_to_dmx(och, r, engine::dmx_to_deg(och, r, cur) + d)
                }
                _ => new,
            };
            c.programmer.values.insert((other, oci), v);
        }
    }

    fn faders(&mut self, ui: &mut egui::Ui, c: &mut Core, fid: u64) {
        let Some(f) = c.show.fixtures.iter().find(|f| f.id == fid).cloned() else { return };
        let Some(ty) = c.show.ty(&f.type_id).cloned() else { return };
        let Some(mode) = ty.modes.get(f.mode).cloned() else { return };
        let others = self.align_sel.len().saturating_sub(1);
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Fader – {}", f.name)).strong().size(16.0));
            ui.small(format!("{} · {} · U{} / {}", type_label(&ty), mode.name, f.universe, f.address));
            if others > 0 {
                ui.colored_label(Color32::from_rgb(255, 210, 60), format!("+ {others} weitere folgen (Pan/Tilt relativ)"));
            }
        });
        let live = c.live.get(&fid).copied().unwrap_or_default();
        let mut changes: Vec<(usize, f32, f32)> = vec![];
        egui::ScrollArea::horizontal().id_salt("faders").show(ui, |ui| {
            ui.horizontal(|ui| {
                for (ci, ch) in mode.channels.iter().enumerate() {
                    let key = (fid, ci);
                    let current = c.programmer.values.get(&key).copied().unwrap_or_else(|| channel_value(ch, &mode, &ty, &live));
                    let maxr = ch.max_raw();
                    let mut raw = (current as f64 * (maxr as f64 + 1.0)).round().min(maxr as f64).max(0.0) as u32;
                    let g = ch.group.color();
                    ui.vertical(|ui| {
                        ui.set_width(78.0);
                        ui.colored_label(Color32::from_rgb(g[0], g[1], g[2]), RichText::new(&ch.attribute).small().strong());
                        ui.spacing_mut().slider_width = 140.0;
                        let r = ui.add(egui::Slider::new(&mut raw, 0..=maxr).vertical().show_value(false));
                        let r2 = ui.add(egui::DragValue::new(&mut raw).range(0..=maxr));
                        if r.changed() || r2.changed() {
                            changes.push((ci, current, raw as f32 / (maxr as f32 + 1.0)));
                        }
                        let v = raw as f32 / (maxr as f32 + 1.0);
                        let fname = ch.function_at(v).map(|f| f.name.clone()).unwrap_or_default();
                        let has_sets = ch.functions.iter().any(|f| !f.sets.is_empty());
                        if ch.functions.len() > 1 || has_sets {
                            egui::ComboBox::from_id_salt(("fn", fid, ci)).width(74.0).selected_text(RichText::new(fname).small()).show_ui(ui, |ui| {
                                for func in &ch.functions {
                                    if ui.selectable_label(false, &func.name).clicked() {
                                        changes.push((ci, current, func.from));
                                    }
                                    for s in &func.sets {
                                        if ui.selectable_label(false, format!("   {}", s.name)).clicked() {
                                            changes.push((ci, current, (s.from + s.to) / 2.0));
                                        }
                                    }
                                }
                            });
                        } else {
                            ui.small(fname);
                        }
                        if ch.attr_is("Pan") || ch.attr_is("Tilt") {
                            let range = if ch.attr_is("Pan") { ty.physical.pan_range } else { ty.physical.tilt_range };
                            ui.small(format!("{:.1}°", engine::dmx_to_deg(ch, range, v)));
                        }
                    });
                }
            });
        });
        for (ci, old, new) in changes {
            c.programmer.values.insert((fid, ci), new);
            self.fader_to_all(c, fid, ci, old, new);
        }
    }

    // -------------------------------------------------------------------
    // Scenes

    fn scenes_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        egui::Panel::left("scenes_left").resizable(true).default_size(380.0).show(ui, |ui| {
            ui.add_space(6.0);
            ui.heading(format!("Szenen ({})", c.show.scenes.len()));
            ui.small("Jede Szene steuert genau eine Funktion. Die Automatik kombiniert passende Szenen zu einem stimmigen Look.");
            ui.horizontal_wrapped(|ui| {
                if ui.selectable_label(self.scene_filter.is_none(), "Alle").clicked() {
                    self.scene_filter = None;
                }
                for g in Group::SCENE {
                    if ui.selectable_label(self.scene_filter == Some(g), g.label()).clicked() {
                        self.scene_filter = Some(g);
                    }
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Neu").clicked() {
                    let g = self.scene_filter.unwrap_or(Group::Dimmer);
                    let pattern = Pattern::for_group(g).first().copied().unwrap_or(Pattern::ALL[0]);
                    let id = c.show.new_id();
                    let mut s = Scene { id, name: format!("Neue {}-Szene", g.label()), group: g, pattern, ..Default::default() };
                    if g == Group::Color {
                        s.colors = vec![[255, 0, 120], [0, 160, 255]];
                    }
                    if g == Group::Position {
                        s.fits = Fits::Moving;
                    }
                    c.show.scenes.push(s);
                    self.sel_scene = Some(id);
                }
                if ui.button("Duplizieren").clicked() {
                    if let Some(s) = self.sel_scene.and_then(|id| c.show.scene(id)).cloned() {
                        let id = c.show.new_id();
                        c.show.scenes.push(Scene { id, name: format!("{} (Kopie)", s.name), builtin: false, ..s });
                        self.sel_scene = Some(id);
                    }
                }
                if ui.button("Löschen").clicked() {
                    if let Some(id) = self.sel_scene {
                        c.show.scenes.retain(|s| s.id != id);
                        c.control.locks.retain(|_, v| *v != id);
                        self.sel_scene = None;
                    }
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Exportieren…").clicked() {
                    self.actions.push(Action::ExportScenes);
                }
                if ui.button("Importieren…").clicked() {
                    self.actions.push(Action::ImportScenes);
                }
                if ui.button("Standard-Szenen ergänzen").clicked() {
                    let mut tmp = Show { next_id: c.show.next_id, ..Default::default() };
                    library::default_scenes(&mut tmp);
                    c.show.next_id = tmp.next_id;
                    for s in tmp.scenes {
                        if !c.show.scenes.iter().any(|x| x.name == s.name) {
                            c.show.scenes.push(s);
                        }
                    }
                }
            });
            ui.separator();
            let active: Vec<u64> = c.director.slots.values().filter_map(|s| s.cur).collect();
            egui::ScrollArea::vertical().id_salt("scenelist").show(ui, |ui| {
                for s in c.show.scenes.iter().filter(|s| self.scene_filter.map(|g| s.group == g).unwrap_or(true)) {
                    let g = s.group.color();
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::new(6.0, 16.0), Sense::hover());
                        ui.painter().rect_filled(r, 2.0, Color32::from_rgb(g[0], g[1], g[2]));
                        let live = active.contains(&s.id);
                        let txt = format!("{}{}", s.name, if live { "  (live)" } else { "" });
                        let col = if s.auto { Color32::from_gray(225) } else { Color32::from_gray(130) };
                        if ui.selectable_label(self.sel_scene == Some(s.id), RichText::new(txt).color(col)).clicked() {
                            self.sel_scene = Some(s.id);
                        }
                        ui.small(format!("{} · {}", s.pattern.label(), if s.builtin { "Standard" } else { "eigene" }));
                    });
                }
            });
        });
        egui::CentralPanel::default().show(ui, |ui| {
            let Some(id) = self.sel_scene else {
                ui.add_space(30.0);
                ui.vertical_centered(|ui| ui.label("Wähle links eine Szene oder lege eine neue an."));
                return;
            };
            let points: Vec<(u64, String)> = c.show.points.iter().map(|p| (p.id, p.name.clone())).collect();
            let mut test = false;
            let mut release = false;
            {
                let Some(s) = c.show.scenes.iter_mut().find(|s| s.id == id) else { return };
                egui::ScrollArea::vertical().id_salt("sceneedit").show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut s.name).font(egui::TextStyle::Heading).desired_width(360.0));
                        let g = s.group.color();
                        ui.colored_label(Color32::from_rgb(g[0], g[1], g[2]), RichText::new(s.group.label()).strong());
                    });
                    ui.add_space(6.0);
                    egui::Grid::new("scenegrid").num_columns(2).spacing([16.0, 8.0]).show(ui, |ui| {
                        ui.label("Funktion");
                        let mut g = s.group;
                        egui::ComboBox::from_id_salt("group").width(260.0).selected_text(g.label()).show_ui(ui, |ui| {
                            for gg in Group::SCENE {
                                ui.selectable_value(&mut g, gg, gg.label());
                            }
                        });
                        if g != s.group {
                            s.group = g;
                            if let Some(p) = Pattern::for_group(g).first() {
                                s.pattern = *p;
                            }
                        }
                        ui.end_row();
                        ui.label("Muster");
                        egui::ComboBox::from_id_salt("pattern").width(260.0).selected_text(s.pattern.label()).show_ui(ui, |ui| {
                            for p in Pattern::for_group(s.group) {
                                ui.selectable_value(&mut s.pattern, p, p.label());
                            }
                        });
                        ui.end_row();
                        ui.label("");
                        ui.small(s.pattern.help());
                        ui.end_row();
                        ui.label("Wellenform / Fade");
                        egui::ComboBox::from_id_salt("wave").width(260.0).selected_text(s.wave.label()).show_ui(ui, |ui| {
                            for w in [Wave::Auto, Wave::Linear, Wave::Sine, Wave::Square, Wave::RampUp, Wave::RampDown] {
                                ui.selectable_value(&mut s.wave, w, w.label());
                            }
                        });
                        ui.end_row();
                        ui.label("");
                        wave_preview(ui, if s.wave == Wave::Auto { Wave::Sine } else { s.wave });
                        ui.end_row();
                        ui.label("Tempo (Beats pro Durchlauf)");
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut s.rate).range(0.0625..=128.0).speed(0.25));
                            for r in [0.5f32, 1.0, 2.0, 4.0, 8.0, 16.0] {
                                if ui.selectable_label((s.rate - r).abs() < 0.001, format!("{r}")).clicked() {
                                    s.rate = r;
                                }
                            }
                        });
                        ui.end_row();
                        ui.label("Versatz über die Lampen");
                        ui.add(egui::Slider::new(&mut s.spread, 0.0..=1.0));
                        ui.end_row();
                        ui.label("Größe / Tiefe");
                        ui.add(egui::Slider::new(&mut s.size, 0.0..=1.0));
                        ui.end_row();
                        ui.label("Pegel");
                        ui.add(egui::Slider::new(&mut s.level, 0.0..=1.0));
                        ui.end_row();
                        ui.label("Zufall");
                        ui.vertical(|ui| {
                            ui.add(egui::Slider::new(&mut s.random, 0.0..=1.0));
                            ui.small("Mischt Reihenfolge und Timing der Lampen – bei jedem Start der Szene neu. Echte Zufalls-Effekte: Muster „Zufalls-Strobe“ (Effekte), „Zufällige Helligkeit“ (Dimmer), „Zufallsfarben“ (Farbe).");
                        });
                        ui.end_row();
                        ui.label("Lampen");
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut s.target, Target::All, "alle");
                            ui.selectable_value(&mut s.target, Target::Even, "gerade");
                            ui.selectable_value(&mut s.target, Target::Odd, "ungerade");
                        });
                        ui.end_row();
                        if s.group == Group::Dimmer {
                            ui.label("Gilt für");
                            ui.horizontal(|ui| {
                                ui.selectable_value(&mut s.fits, Fits::Any, "alle Lampen");
                                ui.selectable_value(&mut s.fits, Fits::Moving, "Moving Heads");
                                ui.selectable_value(&mut s.fits, Fits::Static, "feste Lampen");
                            });
                            ui.end_row();
                        }
                        ui.label("Passender Energiebereich");
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut s.energy[0]).range(0.0..=1.0).speed(0.01).prefix("von "));
                            ui.add(egui::DragValue::new(&mut s.energy[1]).range(0.0..=1.0).speed(0.01).prefix("bis "));
                        });
                        ui.end_row();
                        ui.label("Passende Stimmungen");
                        ui.horizontal_wrapped(|ui| {
                            for m in [Mood::Ruhig, Mood::Warm, Mood::Groovy, Mood::Energetisch, Mood::Euphorisch, Mood::Duester] {
                                let mut on = s.moods.contains(&m);
                                if ui.checkbox(&mut on, m.label()).changed() {
                                    if on {
                                        s.moods.push(m);
                                    } else {
                                        s.moods.retain(|x| *x != m);
                                    }
                                }
                            }
                        });
                        ui.end_row();
                        if s.group == Group::Color {
                            ui.label("Farbpalette");
                            ui.horizontal_wrapped(|ui| {
                                let mut del = None;
                                for (i, col) in s.colors.iter_mut().enumerate() {
                                    ui.color_edit_button_srgb(col);
                                    if ui.small_button("x").clicked() {
                                        del = Some(i);
                                    }
                                }
                                if let Some(i) = del {
                                    s.colors.remove(i);
                                }
                                if ui.button("+ Farbe").clicked() {
                                    s.colors.push([255, 255, 255]);
                                }
                            });
                            ui.end_row();
                        }
                        if s.group == Group::Position {
                            ui.label("Bezugspunkte");
                            ui.vertical(|ui| {
                                ui.small("Keine Auswahl = alle Punkte.");
                                ui.horizontal_wrapped(|ui| {
                                    for (pid, name) in &points {
                                        let mut on = s.points.contains(pid);
                                        if ui.checkbox(&mut on, name).changed() {
                                            if on {
                                                s.points.push(*pid);
                                            } else {
                                                s.points.retain(|x| x != pid);
                                            }
                                        }
                                    }
                                });
                            });
                            ui.end_row();
                        }
                        ui.label("Automatik");
                        ui.checkbox(&mut s.auto, "Die Automatik darf diese Szene verwenden");
                        ui.end_row();
                        ui.label("Notiz");
                        ui.text_edit_singleline(&mut s.note);
                        ui.end_row();
                    });
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.add(egui::Button::new(RichText::new("Jetzt live schalten").strong()).fill(ACCENT.gamma_multiply(0.6))).clicked() {
                            test = true;
                        }
                        if ui.button("Wieder Automatik").clicked() {
                            release = true;
                        }
                        if ui.button("Würfeln").on_hover_text("Muster, Wellenform, Tempo, Versatz, Größe und Zufall dieser Szene zufällig neu wählen (Funktion bleibt)").clicked() {
                            let seed = self.start.elapsed().as_nanos() as u64 ^ s.id.rotate_left(29);
                            roll_scene(s, seed);
                        }
                    });
                });
            }
            if let Some(s) = c.show.scene(id).cloned() {
                if test {
                    for sl in SlotId::ALL {
                        if sl.accepts(&s) {
                            c.control.locks.insert(sl, id);
                        }
                    }
                    self.message = format!("„{}“ ist live (festgehalten)", s.name);
                }
                if release {
                    c.control.locks.retain(|_, v| *v != id);
                }
            }
        });
    }

    // -------------------------------------------------------------------
    // Network

    fn network_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("net").show(ui, |ui| {
                ui.heading("DMX-Ausgabe");
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let txt = if c.output_enabled { "Ausgabe aktiv" } else { "Ausgabe gestoppt" };
                    ui.toggle_value(&mut c.output_enabled, RichText::new(txt).strong());
                    ui.label("Netzwerkkarte:");
                    let cur = c.show.net.iface_ip.clone();
                    let label = if cur.is_empty() {
                        "Alle Netzwerkkarten".to_string()
                    } else {
                        c.net.interfaces.iter().find(|i| i.ip.to_string() == cur).map(|i| format!("{} – {}", i.name, i.ip)).unwrap_or(cur.clone())
                    };
                    egui::ComboBox::from_id_salt("iface").width(320.0).selected_text(label).show_ui(ui, |ui| {
                        ui.selectable_value(&mut c.show.net.iface_ip, String::new(), "Alle Netzwerkkarten");
                        for i in &c.net.interfaces {
                            ui.selectable_value(&mut c.show.net.iface_ip, i.ip.to_string(), format!("{} – {} (Broadcast {})", i.name, i.ip, i.broadcast));
                        }
                    });
                    ui.label("Bilder/s");
                    ui.add(egui::DragValue::new(&mut c.show.net.fps).range(1..=44));
                });
                ui.add_space(6.0);
                ui.columns(2, |cols| {
                    let ui = &mut cols[0];
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.checkbox(&mut c.show.net.artnet, RichText::new("Art-Net").strong());
                        ui.horizontal(|ui| {
                            ui.radio_value(&mut c.show.net.artnet_broadcast, true, "Broadcast");
                            ui.radio_value(&mut c.show.net.artnet_broadcast, false, "Unicast an gefundene Nodes");
                        });
                        ui.checkbox(&mut c.show.net.artnet_zero_based, "Universum 1 = Art-Net 0:0:0");
                        ui.checkbox(&mut c.show.net.auto_discovery, "Discovery (ArtPoll) alle 3 s senden");
                        if ui.button("Discovery jetzt senden").clicked() {
                            c.discover_now = true;
                        }
                    });
                    let ui = &mut cols[1];
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.checkbox(&mut c.show.net.sacn, RichText::new("sACN (E1.31)").strong());
                        ui.checkbox(&mut c.show.net.sacn_multicast, "Multicast (239.255.x.y)");
                        ui.horizontal(|ui| {
                            ui.label("Priorität");
                            ui.add(egui::DragValue::new(&mut c.show.net.sacn_priority).range(0..=200));
                        });
                        ui.small("Universe-Discovery wird alle 10 s gesendet. sACN-Empfänger melden sich nicht von selbst – für Unicast unten manuell eintragen.");
                    });
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(format!("{} · {:.0} Pakete/s · gesendet: {}", c.net.bound, c.net.pps, c.net.packets));
                    if let Some(e) = &c.net.error {
                        ui.colored_label(Color32::LIGHT_RED, e);
                    }
                });
                let zero = c.show.net.artnet_zero_based;
                ui.small(format!(
                    "Universen in Benutzung: {}",
                    c.show.universes().iter().map(|u| format!("U{u} (Art-Net {}, sACN {u})", artnet_label(*u, zero))).collect::<Vec<_>>().join(", ")
                ));
                ui.separator();
                usb_and_osc(ui, c);
                ui.separator();
                ui.heading(format!("Gefundene Nodes ({})", c.net.nodes.len()));
                if c.net.nodes.is_empty() {
                    ui.label("Noch keine Antwort. Nodes, die auf ArtPoll antworten, erscheinen hier automatisch.");
                } else {
                    ui.small("Nodes mit mehr als 4 Ports melden sich mit mehreren Bind-Indexen (je 4 Ports). AutoLight sendet an alle Ports aller Bind-Indexe. Zahl = AutoLight-Universum, darunter die Art-Net-Adresse Net:Sub:Uni.");
                    let used = c.show.universes();
                    let mut edit_req: Option<(String, u8, [u8; 6])> = None;
                    egui::Grid::new("nodes").striped(true).min_col_width(44.0).show(ui, |ui| {
                        for h in ["IP", "Name / Bind-Index", "Net", "Sub-Net", "Out 1", "Out 2", "Out 3", "Out 4", "In 1", "In 2", "In 3", "In 4", ""] {
                            ui.label(RichText::new(h).strong());
                        }
                        ui.end_row();
                        for n in &c.net.nodes {
                            ui.label(RichText::new(n.ip.to_string()).strong());
                            let nports: usize = n.binds.iter().map(|b| b.ports.len()).sum();
                            ui.label(RichText::new(format!("{} ({} Bind-Index, {} Ports)", n.short_name, n.binds.len(), nports)).strong())
                                .on_hover_text(&n.long_name);
                            for _ in 0..11 {
                                ui.label("");
                            }
                            ui.end_row();
                            for b in &n.binds {
                                ui.label("");
                                ui.label(format!("BindIndex {}", b.index));
                                ui.label(b.net.to_string());
                                ui.label(b.sub.to_string());
                                for k in 0..4 {
                                    match b.ports.get(k).filter(|p| p.output) {
                                        Some(p) => {
                                            let u = universe_of(p.out_pa, zero);
                                            let col = if used.contains(&u) { ACCENT } else { Color32::GRAY };
                                            ui.vertical(|ui| {
                                                ui.label(RichText::new(format!("U{u}")).color(col).strong());
                                                ui.small(artnet_label(u, zero));
                                            })
                                            .response
                                            .on_hover_text(if used.contains(&u) { "Dieses Universum ist gepatcht und wird gesendet." } else { "Auf diesem Universum ist (noch) nichts gepatcht." });
                                        }
                                        None => {
                                            ui.label("–");
                                        }
                                    }
                                }
                                for k in 0..4 {
                                    match b.ports.get(k).filter(|p| p.input) {
                                        Some(p) => {
                                            ui.label(format!("U{}", universe_of(p.in_pa, zero)));
                                        }
                                        None => {
                                            ui.label("–");
                                        }
                                    }
                                }
                                if ui.small_button("Ports ändern…").clicked() {
                                    let mut sw = [0u8; 4];
                                    for (k, s) in sw.iter_mut().enumerate() {
                                        *s = b.ports.get(k).map(|p| (p.out_pa & 0x0F) as u8).unwrap_or(0);
                                    }
                                    edit_req = Some((n.ip.clone(), b.index, [b.net, b.sub, sw[0], sw[1], sw[2], sw[3]]));
                                }
                                ui.end_row();
                            }
                        }
                    });
                    if edit_req.is_some() {
                        self.port_edit = edit_req;
                    }
                    let mut close = false;
                    if let Some((ip, bind, v)) = &mut self.port_edit {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.label(RichText::new(format!("Ports von {ip}, BindIndex {bind} umstellen (ArtAddress)")).strong());
                            ui.small("Alle 4 Ports eines Bind-Index teilen sich Net und Sub-Net. Danach fragt AutoLight den Node neu ab.");
                            ui.horizontal(|ui| {
                                ui.label("Net");
                                ui.add(egui::DragValue::new(&mut v[0]).range(0..=127));
                                ui.label("Sub-Net");
                                ui.add(egui::DragValue::new(&mut v[1]).range(0..=15));
                                for k in 0..4 {
                                    ui.label(format!("Out {}", k + 1));
                                    ui.add(egui::DragValue::new(&mut v[2 + k]).range(0..=15));
                                }
                            });
                            let pas: Vec<String> = (0..4)
                                .map(|k| {
                                    let pa = ((v[0] as u16) << 8) | ((v[1] as u16) << 4) | v[2 + k] as u16;
                                    format!("Out {} → U{}", k + 1, universe_of(pa, zero))
                                })
                                .collect();
                            ui.small(pas.join(" · "));
                            ui.horizontal(|ui| {
                                if ui.button(RichText::new("An Node senden").strong()).clicked() {
                                    let p = art_address(*bind, Some(v[0]), Some(v[1]), [Some(v[2]), Some(v[3]), Some(v[4]), Some(v[5])]);
                                    c.net.to_send.push((ip.clone(), p));
                                    self.message = format!("Neue Port-Einstellung an {ip} (BindIndex {bind}) gesendet");
                                    close = true;
                                }
                                if ui.button("Abbrechen").clicked() {
                                    close = true;
                                }
                            });
                        });
                    }
                    if close {
                        self.port_edit = None;
                    }
                }
                ui.separator();
                ui.heading("Manuelle Nodes");
                let mut del = None;
                egui::Grid::new("manual").striped(true).show(ui, |ui| {
                    for h in ["aktiv", "Name", "IP-Adresse", "Protokoll", "Universen (z. B. 1-4, 7)", ""] {
                        ui.label(RichText::new(h).strong());
                    }
                    ui.end_row();
                    for (i, n) in c.show.net.manual_nodes.iter_mut().enumerate() {
                        ui.checkbox(&mut n.enabled, "");
                        ui.add(egui::TextEdit::singleline(&mut n.name).desired_width(120.0));
                        let ok = n.ip.trim().parse::<std::net::Ipv4Addr>().is_ok();
                        let r = ui.add(egui::TextEdit::singleline(&mut n.ip).desired_width(120.0));
                        if !ok {
                            ui.painter().rect_stroke(r.rect.expand(1.0), 2.0, Stroke::new(1.0, Color32::LIGHT_RED), egui::StrokeKind::Outside);
                        }
                        ui.horizontal(|ui| {
                            ui.radio_value(&mut n.proto, Proto::ArtNet, "Art-Net");
                            ui.radio_value(&mut n.proto, Proto::Sacn, "sACN");
                        });
                        ui.add(egui::TextEdit::singleline(&mut n.universes).desired_width(140.0));
                        if ui.small_button("Entfernen").clicked() {
                            del = Some(i);
                        }
                        ui.end_row();
                    }
                });
                if let Some(i) = del {
                    c.show.net.manual_nodes.remove(i);
                }
                if ui.button("Node manuell hinzufügen").clicked() {
                    c.show.net.manual_nodes.push(ManualNode { name: "Node".into(), ip: "2.0.0.10".into(), proto: Proto::ArtNet, universes: "1".into(), enabled: true });
                }
            });
        });
    }

    // -------------------------------------------------------------------
    // Audio

    fn audio_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("audio").show(ui, |ui| {
                ui.heading("Audio-Eingang & Musik-Analyse");
                ui.horizontal(|ui| {
                    ui.label("Eingang:");
                    let cur = c.show.audio.device.clone();
                    let txt = if cur.is_empty() { "Demo-Signal (eingebaut)".to_string() } else { cur.clone() };
                    egui::ComboBox::from_id_salt("audiodev").width(360.0).selected_text(txt).show_ui(ui, |ui| {
                        ui.selectable_value(&mut c.show.audio.device, String::new(), "Demo-Signal (eingebaut)");
                        for d in &c.audio_devices {
                            ui.selectable_value(&mut c.show.audio.device, d.clone(), d);
                        }
                    });
                    if ui.button("Geräte neu suchen").clicked() {
                        c.refresh_devices = true;
                    }
                    if ui.button("Neu starten").clicked() {
                        c.audio_ctl.restart = true;
                    }
                    ui.label("Verstärkung");
                    ui.add(egui::Slider::new(&mut c.show.audio.gain, 0.1..=8.0).logarithmic(true));
                });
                let a = c.analysis.clone();
                ui.horizontal(|ui| {
                    ui.label(format!("Quelle: {} · {} Hz · Pegel {:.0} dB", a.source, a.sample_rate, a.level_db));
                    if let Some(e) = &a.error {
                        ui.colored_label(Color32::LIGHT_RED, e);
                    }
                });
                ui.separator();
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new(format!("{:.1} BPM", a.bpm)).size(34.0).strong().color(ACCENT));
                        ui.add(egui::ProgressBar::new(a.bpm_confidence.clamp(0.0, 1.0)).desired_width(200.0).text(format!("Sicherheit {:.0} %", a.bpm_confidence * 100.0)));
                        beat_leds(ui, c, 11.0);
                    });
                    ui.add_space(20.0);
                    ui.vertical(|ui| {
                        if ui.add(egui::Button::new("Tap Tempo").min_size(Vec2::new(140.0, 34.0))).clicked() {
                            c.audio_ctl.taps.push(Instant::now());
                        }
                        let mut locked = c.audio_ctl.bpm_lock.is_some();
                        let mut val = c.audio_ctl.bpm_lock.unwrap_or(a.bpm);
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut locked, "BPM festhalten");
                            ui.add(egui::DragValue::new(&mut val).range(40.0..=220.0).speed(0.1));
                        });
                        c.audio_ctl.bpm_lock = if locked { Some(val) } else { None };
                        ui.horizontal(|ui| {
                            if ui.button("Beat früher").clicked() {
                                c.audio_ctl.nudge -= 0.05;
                            }
                            if ui.button("Beat später").clicked() {
                                c.audio_ctl.nudge += 0.05;
                            }
                        });
                        // EDM hardly ever goes below 100 BPM: a slower tempo is half-time detection
                        ui.horizontal(|ui| {
                            let mut on = c.show.audio.min_bpm > 1.0;
                            if ui.checkbox(&mut on, "Verdoppeln unter").on_hover_text("Ein erkanntes oder getapptes Tempo darunter wird verdoppelt: Dann wurde nur jeder zweite Beat erkannt (typisch bei EDM).").changed() {
                                c.show.audio.min_bpm = if on { crate::model::DEFAULT_MIN_BPM } else { 0.0 };
                            }
                            if on {
                                ui.add(egui::DragValue::new(&mut c.show.audio.min_bpm).range(60.0..=140.0).speed(0.5).suffix(" BPM"));
                            }
                        });
                    });
                    ui.add_space(20.0);
                    ui.vertical(|ui| {
                        ui.label(RichText::new(format!("Stimmung: {}", a.mood.label())).size(18.0));
                        ui.label(RichText::new(format!("Abschnitt: {}", a.section.label())).size(18.0));
                        meter(ui, "Energie (jetzt)", a.energy, Color32::from_rgb(255, 170, 60));
                        meter(ui, "Energie (Phrase)", a.energy_mid, Color32::from_rgb(255, 120, 60));
                        meter(ui, "Energie (Song)", a.energy_long, Color32::from_rgb(220, 90, 60));
                        meter(ui, "Klang-Helligkeit", a.brightness * 2.0, Color32::from_rgb(90, 200, 255));
                    });
                });
                ui.separator();
                ui.label(RichText::new(if c.show.ai_training_ui { "Eigenes KI-Modell (lernt von dir)" } else { "Eigenes KI-Modell" }).strong());
                let training = c.show.ai_training_ui;
                if training {
                    ui.small(
                        "Ein winziges neuronales Netz (ca. 300 Gewichte) läuft live mit und lernt, was du unter Drop, Breakdown usw. verstehst. \
                         Drück während der Musik, was gerade läuft – die letzten 4 Sekunden werden zum Beispiel, das Modell trainiert sofort im Hintergrund \
                         und wird auf diesem Rechner gespeichert. Sobald es zwei Abschnitte kennt und sich sicher ist, entscheidet es mit; \
                         für Abschnitte, die es noch nie gezeigt bekam, bleiben die eingebauten Regeln zuständig.",
                    );
                    teach_buttons(ui, c, false);
                }
                let b = c.brain.clone();
                if training {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(format!("Beispiele: {} aus {} Korrekturen", b.examples, b.labels));
                        for (k, s) in crate::brain::CLASSES.iter().enumerate() {
                            ui.small(format!("{}: {}", s.label(), b.counts[k]));
                        }
                    });
                }
                ui.horizontal(|ui| {
                    let rules = b.rules.map(|s| s.label()).unwrap_or("–");
                    ui.label(format!("Regeln sagen: {rules}"));
                    ui.separator();
                    match b.guess {
                        Some((s, p)) => ui.label(format!("Modell sagt: {} ({:.0} % sicher)", s.label(), p * 100.0)),
                        None if b.ready => ui.label("Modell sagt: – (wartet auf Musik)"),
                        None if training => ui.label("Modell sagt: – (braucht mindestens zwei verschiedene Abschnitte)"),
                        None => ui.label("Modell sagt: – (noch nicht trainiert)"),
                    };
                    ui.separator();
                    if training && b.tested > 0 {
                        ui.label(format!("lag bei deinen Korrekturen {} von {} Mal schon richtig", b.hits, b.tested));
                    }
                    if b.training {
                        ui.colored_label(ACCENT, "trainiert …");
                    }
                });
                ui.horizontal(|ui| {
                    let mut on = !c.audio_ctl.brain_off;
                    if ui.checkbox(&mut on, "KI-Modell mitentscheiden lassen").changed() {
                        c.audio_ctl.brain_off = !on;
                    }
                    if training && ui.button("Modell zurücksetzen").on_hover_text("Löscht alles, was das Modell gelernt hat.").clicked() {
                        c.audio_ctl.brain_reset = true;
                        self.message = "KI-Modell zurückgesetzt".into();
                    }
                });
                ui.separator();
                ui.label(RichText::new("Spektrum").strong());
                let w = ui.available_width();
                let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 110.0), Sense::hover());
                let p = ui.painter();
                p.rect_filled(rect, 4.0, Color32::from_rgb(14, 14, 20));
                let n = a.spectrum.len().max(1);
                let bw = rect.width() / n as f32;
                for (i, v) in a.spectrum.iter().enumerate() {
                    let h = rect.height() * v.clamp(0.0, 1.0);
                    let col = Color32::from(egui::ecolor::Hsva::new(0.75 - 0.6 * i as f32 / n as f32, 0.7, 0.9, 1.0));
                    p.rect_filled(
                        egui::Rect::from_min_max(egui::pos2(rect.left() + i as f32 * bw + 1.0, rect.bottom() - h), egui::pos2(rect.left() + (i + 1) as f32 * bw - 1.0, rect.bottom())),
                        2.0,
                        col,
                    );
                }
                ui.label(RichText::new("Anschläge (Onsets) – daraus wird das Tempo berechnet").strong());
                plot(ui, &a.onset_hist, 80.0, Color32::from_rgb(255, 80, 120));
                ui.label(RichText::new("Energieverlauf – daraus werden Aufbau, Drop und Breakdown erkannt").strong());
                plot(ui, &a.energy_hist, 80.0, Color32::from_rgb(255, 170, 60));
            });
        });
    }

    // -------------------------------------------------------------------
    // KI-Training: songs analysed, corrected by the person, trained on

    fn training_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        use crate::songs::SongStatus;
        if c.songs.waiting() > 0 {
            ui.ctx().request_repaint_after(Duration::from_millis(200));
        }
        if self.train_song.map_or(true, |id| c.songs.get(id).is_none()) {
            self.train_song = c.songs.songs.first().map(|s| s.id);
            self.train_sel = None;
        }
        egui::Panel::left("train_left").resizable(false).exact_size(300.0).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("train_left_scroll").show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("KI-Training");
                ui.label("1. Songs hinzufügen – AutoLight hört sie durch.");
                ui.label("2. Abschnitte prüfen und korrigieren (Drop, Aufbau, …).");
                ui.label("3. „Übernehmen & trainieren“ – das Modell lernt daraus.");
                ui.add_space(6.0);
                if ui.add(egui::Button::new(RichText::new("➕ Songs hinzufügen…").strong()).min_size(Vec2::new(280.0, 30.0))).clicked() {
                    self.actions.push(Action::AddSongs);
                }
                ui.small(format!("mp3, wav, flac, ogg, m4a/aac · bis zu {} Songs gleichzeitig (mehrere Prozessorkerne)", crate::songs::parallel_songs()));
                if ui.link("Lieber Claude trainieren lassen? → KI / MCP").clicked() {
                    self.tab = Tab::Ai;
                }
                let ready = c.songs.songs.iter().filter(|s| matches!(s.status, SongStatus::Ready | SongStatus::Failed(_))).count();
                if ready > 0
                    && ui
                        .button("↻ Alle neu analysieren")
                        .on_hover_text("Alle Songs mit dem aktuellen Modell noch einmal durchhören – deine Korrekturen bleiben.")
                        .clicked()
                {
                    for s in c.songs.songs.iter_mut().filter(|s| matches!(s.status, SongStatus::Ready | SongStatus::Failed(_))) {
                        s.status = SongStatus::Waiting;
                    }
                    crate::songs::ensure_worker(&self.shared);
                }
                ui.separator();
                if c.songs.songs.is_empty() {
                    ui.small("Noch keine Songs. Am besten Tracks, die du live spielst – je mehr Drops, Breakdowns und Aufbauten, desto besser.");
                }
                let mut select = None;
                for s in &c.songs.songs {
                    let sel = self.train_song == Some(s.id);
                    let state = match &s.status {
                        SongStatus::Waiting => "wartet auf Analyse".to_string(),
                        SongStatus::Analysing(p) => format!("wird analysiert … {:.0} %", p * 100.0),
                        SongStatus::Failed(e) => format!("Fehler: {e}"),
                        SongStatus::Ready if s.trained => match (s.accuracy_before, s.accuracy) {
                            (Some(b), Some(a)) => format!("✔ trainiert · Erkennung {:.0} % → {:.0} %", b * 100.0, a * 100.0),
                            _ => "✔ trainiert".to_string(),
                        },
                        SongStatus::Ready => {
                            let k = s.corrected_bars();
                            if k > 0 { format!("{k} Takte korrigiert – noch nicht trainiert") } else { "bereit zum Prüfen".to_string() }
                        }
                    };
                    let state = if s.ai_labeled && s.status == SongStatus::Ready { format!("{state} · per KI") } else { state };
                    let state = if s.status == SongStatus::Ready && !s.music_here() { format!("{state} · Musik fehlt") } else { state };
                    let text = RichText::new(format!("{}\n{}", s.name, state));
                    let r = ui.add_sized([280.0, 38.0], egui::Button::selectable(sel, text));
                    if r.clicked() {
                        select = Some(s.id);
                    }
                    if let SongStatus::Analysing(p) = s.status {
                        ui.add(egui::ProgressBar::new(p).desired_width(280.0).desired_height(4.0));
                    }
                }
                if let Some(id) = select {
                    if self.train_song != Some(id) {
                        self.train_song = Some(id);
                        self.train_sel = None;
                    }
                }
                ui.separator();
                ui.label(RichText::new("Dein KI-Modell").strong());
                let b = &c.brain;
                let kinds = b.counts.iter().filter(|n| **n > 0).count();
                ui.label(format!("{} Lernbeispiele · {} von {} Abschnitts-Arten bekannt", b.examples, kinds, crate::brain::K));
                ui.small(if b.training {
                    "lernt gerade …"
                } else if b.ready {
                    "aktiv – entscheidet live mit (siehe Audio-Seite)"
                } else {
                    "braucht noch Beispiele von mindestens zwei Abschnitts-Arten"
                });
                let trained = c.songs.songs.iter().filter(|s| s.trained).count();
                if trained > 0 && ui.button("Alle trainierten Songs neu einlernen").on_hover_text("Nützlich, nachdem das Modell zurückgesetzt wurde.").clicked() {
                    let mut n = 0;
                    for s in c.songs.songs.iter_mut().filter(|s| s.trained && s.status == SongStatus::Ready) {
                        n += crate::songs::train_song(s);
                    }
                    c.songs.dirty = true;
                    self.message = format!("{n} Beispiele aus {trained} Songs neu eingelernt");
                }
                ui.separator();
                ui.label(RichText::new("Auf anderem Computer weitermachen").strong());
                ui.small("Packt Songs mit deinen Korrekturen, KI-Modell, Beat-Raster, Show und AutoLights Quellcode (zum Bauen auf dem Mac) in eine ZIP-Datei – mit Anleitung.");
                if self.music_size.is_none_or(|(t, _)| t.elapsed() > Duration::from_secs(10)) {
                    self.music_size = Some((Instant::now(), crate::transfer::music_bytes(&c.songs)));
                }
                let mb = self.music_size.map(|m| m.1).unwrap_or(0) as f64 / 1e6;
                let size = if mb >= 1000.0 { format!("{:.1} GB", mb / 1000.0) } else { format!("{mb:.0} MB") };
                if let Some(job) = &self.transfer {
                    let j = job.lock().unwrap_or_else(|e| e.into_inner());
                    ui.label(if j.import { "Wird übernommen …" } else { "Wird eingepackt …" });
                    ui.add(egui::ProgressBar::new(j.done as f32 / j.total.max(1) as f32).show_percentage());
                    ui.small(&j.text);
                    ui.ctx().request_repaint_after(Duration::from_millis(200));
                } else {
                    ui.checkbox(&mut self.pack_music, format!("Musik mitpacken ({size})"))
                        .on_hover_text("Ohne Musik kannst du drüben trotzdem beschriften und trainieren – nur Anhören und neu Analysieren brauchen die Dateien.");
                    if ui.button("📦 Für anderen Computer einpacken…").clicked() {
                        self.actions.push(Action::PackTraining);
                    }
                    if ui.button("📥 Von anderem Computer übernehmen…").on_hover_text("Eine so eingepackte ZIP-Datei öffnen. Was jetzt hier ist, wird vorher gesichert.").clicked() {
                        self.actions.push(Action::UnpackTraining);
                    }
                }
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            let Some(id) = self.train_song else {
                ui.add_space(40.0);
                ui.vertical_centered(|ui| {
                    ui.heading("Bring dem KI-Modell deine Musik bei");
                    ui.label("Füge links Songs hinzu. AutoLight analysiert sie, du korrigierst, wo es falsch lag, und das Modell lernt daraus.");
                });
                return;
            };
            let playing = self.player.position();
            if playing.is_some() {
                ui.ctx().request_repaint_after(Duration::from_millis(30));
            }
            let mut remove = false;
            let mut reanalyse = false;
            let mut learn_grid = false;
            {
                let Some(song) = c.songs.get_mut(id) else { return };
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.heading(&song.name);
                    if song.status == SongStatus::Ready {
                        ui.label(format!(
                            "· {:.0} BPM · {} Takte · {}:{:02}",
                            song.bpm,
                            song.bars(),
                            song.duration as u32 / 60,
                            song.duration as u32 % 60
                        ));
                    }
                });
                ui.small(&song.path);
                if song.status == SongStatus::Ready && !song.music_here() {
                    ui.colored_label(
                        Color32::from_rgb(255, 200, 120),
                        "Die Musikdatei ist auf diesem Computer nicht da: beschriften und trainieren geht, anhören und neu analysieren nicht.",
                    );
                } else if let Some(e) = &song.error {
                    ui.colored_label(Color32::from_rgb(255, 200, 120), format!("Neu analysieren ging nicht ({e}) – die bisherige Analyse und deine Antworten bleiben."));
                }
                match &song.status {
                    SongStatus::Waiting => {
                        ui.label("Wartet auf die Analyse …");
                    }
                    SongStatus::Analysing(p) => {
                        ui.label("AutoLight hört den Song gerade durch (so wie live, nur schneller) …");
                        ui.add(egui::ProgressBar::new(*p).show_percentage());
                    }
                    SongStatus::Failed(e) => {
                        ui.colored_label(Color32::from_rgb(255, 120, 120), format!("Konnte nicht gelesen werden: {e}"));
                    }
                    SongStatus::Ready => {}
                }
                if song.status == SongStatus::Ready && song.bars() > 0 {
                    ui.add_space(8.0);
                    self.song_timeline(ui, song, playing);
                    ui.add_space(6.0);
                    // the selected part
                    let n = song.bars();
                    let (a, e) = self.train_sel.map(|(a, e)| (a.min(n), e.min(n))).unwrap_or((0, 0));
                    ui.group(|ui| {
                        if e > a {
                            let auto = song.bar_auto[a as usize];
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(format!("Takt {}–{}", a + 1, e)).strong());
                                ui.label(format!(
                                    "({} – {})  · erkannt: {}",
                                    fmt_time(song.bar_start(a)),
                                    fmt_time(song.bar_start(e)),
                                    auto.label()
                                ));
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Das ist in Wirklichkeit:");
                                for s in Section::SONG_ORDER {
                                    let all = (a..e).all(|b| song.bar_set[b as usize] == s);
                                    let btn = egui::Button::new(RichText::new(s.label()).color(section_text(s))).fill(section_color(s).gamma_multiply(if all { 1.0 } else { 0.55 }));
                                    let btn = if all { btn.stroke(Stroke::new(2.0, Color32::WHITE)) } else { btn };
                                    if ui.add(btn).on_hover_text(s.explain()).clicked() {
                                        for b in a..e {
                                            song.bar_set[b as usize] = s;
                                        }
                                        self.train_sel = Some(song.run_at(a));
                                        self.message = format!("Takt {}–{} ist jetzt „{}“", a + 1, e, s.label());
                                    }
                                }
                            });
                            ui.horizontal(|ui| {
                                let here = playing.is_some_and(|(sid, _)| sid == song.id);
                                if ui.button("▶ Ab hier anhören").clicked() {
                                    if let Err(err) = self.player.play(song.id, &song.path, song.bar_start(a)) {
                                        self.message = format!("Wiedergabe nicht möglich: {err}");
                                    }
                                }
                                if here && ui.button("■ Stopp").clicked() {
                                    self.player.stop();
                                }
                                if ui.button("Erkennung wiederherstellen").on_hover_text("Setzt diese Takte auf das zurück, was erkannt wurde.").clicked() {
                                    for b in a..e {
                                        song.bar_set[b as usize] = song.bar_auto[b as usize];
                                    }
                                }
                            });
                        } else {
                            ui.label("Klick auf einen Abschnitt in der Zeitleiste, um ihn zu prüfen – oder zieh über Takte, um genau diese Takte zu markieren.");
                            ui.horizontal(|ui| {
                                if ui.button("▶ Von vorne anhören").clicked() {
                                    if let Err(err) = self.player.play(song.id, &song.path, 0.0) {
                                        self.message = format!("Wiedergabe nicht möglich: {err}");
                                    }
                                }
                                if playing.is_some() && ui.button("■ Stopp").clicked() {
                                    self.player.stop();
                                }
                            });
                        }
                    });
                    if let Some(err) = self.player.error() {
                        ui.colored_label(Color32::from_rgb(255, 120, 120), format!("Wiedergabe: {err}"));
                    }
                    ui.add_space(6.0);
                    // result and training
                    let k = song.corrected_bars();
                    if let Some(acc) = song.agreement() {
                        ui.label(RichText::new(format!("Die Erkennung stimmt bei {:.0} % der Takte mit dir überein ({} Takte korrigiert).", acc * 100.0, k)).strong());
                    }
                    if let (Some(b), Some(a)) = (song.accuracy_before, song.accuracy) {
                        ui.label(format!("Nach dem Training: {:.0} % → {:.0} %", b * 100.0, a * 100.0));
                    } else if song.trained && song.accuracy.is_none() {
                        ui.small("Trainiert. „Neu analysieren“ zeigt, wie gut die Erkennung jetzt ist.");
                    }
                    ui.horizontal(|ui| {
                        let label = if k == 0 { "✔ Alles richtig – bestätigen & trainieren" } else { "✔ Korrekturen übernehmen & KI trainieren" };
                        if ui.add(egui::Button::new(RichText::new(label).strong()).fill(ACCENT.gamma_multiply(0.7))).clicked() {
                            let n = crate::songs::train_song(song);
                            self.message = format!("„{}“: {n} Beispiele gelernt – das Modell trainiert jetzt im Hintergrund", song.name);
                        }
                        if ui.button("↻ Neu analysieren").on_hover_text("Mit dem aktuellen Modell noch einmal durchhören. Deine Korrekturen bleiben.").clicked() {
                            reanalyse = true;
                        }
                        if ui.button("Korrekturen verwerfen").clicked() {
                            song.bar_set = song.bar_auto.clone();
                        }
                    });
                    learn_grid = self.grid_editor(ui, song, playing);
                }
                ui.add_space(12.0);
                if ui.button("🗑 Song entfernen").on_hover_text("Auch was das Modell aus diesem Song gelernt hat, wird vergessen.").clicked() {
                    remove = true;
                }
                if matches!(song.status, SongStatus::Failed(_)) && ui.button("Nochmal versuchen").clicked() {
                    reanalyse = true;
                }
                if reanalyse {
                    song.status = SongStatus::Waiting;
                }
            }
            c.songs.dirty = true;
            if reanalyse {
                crate::songs::ensure_worker(&self.shared);
            }
            if remove {
                crate::brain::lock_global().forget_song(id);
                let had_grid = c.songs.get_mut(id).is_some_and(|s| s.grid_confirmed);
                c.songs.songs.retain(|s| s.id != id);
                self.train_song = None;
                self.train_sel = None;
                self.player.stop();
                learn_grid |= had_grid;
            }
            if learn_grid {
                let m = crate::songs::retrain_grid(&c.songs);
                if m.songs > 0 {
                    self.message = format!(
                        "{} – Raster gelernt aus {} Songs: {:.0}–{:.0} BPM, Versatz {:+.0} ms, die 1 jetzt {:.0} % richtig",
                        self.message,
                        m.songs,
                        m.learned.tempo_lo,
                        m.learned.tempo_hi,
                        m.learned.offset_ms,
                        m.meter_after * 100.0
                    );
                }
            }
            });
        });
    }

    /// The beat grid of a song, zoomed in: what was heard (onsets), the grid (beat 1 thick) and
    /// the beats the analysis found. Drag it, set the tempo, confirm. Returns true when the grid
    /// model should learn again.
    fn grid_editor(&mut self, ui: &mut egui::Ui, song: &mut crate::songs::Song, playing: Option<(u64, Option<f32>)>) -> bool {
        use crate::grid::Grid;
        let mut learn = false;
        ui.add_space(14.0);
        ui.separator();
        ui.label(RichText::new("Beat-Raster (2. Training)").strong().size(17.0));
        ui.label("Prüf, ob die Linien auf den Schlägen liegen und die dicke Linie auf der „1“. Zieh das Raster mit der Maus, stell das Tempo ein und bestätige – AutoLight lernt daraus Tempo, Versatz und woran es die 1 erkennt.");
        if song.beats.is_empty() || song.env.is_empty() {
            ui.colored_label(
                Color32::from_rgb(255, 200, 120),
                "Dieser Song wurde mit einer älteren Version analysiert. Klick „↻ Neu analysieren“, dann kannst du sein Raster einstellen.",
            );
            return false;
        }
        let Some(mut g) = song.current_grid() else {
            ui.label("In diesem Song wurden zu wenige Schläge gefunden, um ein Raster zu legen.");
            return false;
        };
        let orig = g;
        // keep beat 1 near `around` where it is when the tempo changes
        let regrid = |g: Grid, bpm: f64, around: f64| -> Grid { g.with_bpm(bpm, around) };

        // what the view shows: follows playback, else the selected part
        let here = playing.and_then(|(sid, t)| if sid == song.id { t } else { None });
        let sel = self.train_sel.map(|(a, _)| a).unwrap_or(0);
        let key = (song.id, sel);
        let span = (self.grid_zoom as f64 * g.bar_len()) as f32;
        if let Some(t) = here {
            if t < self.grid_pos || t > self.grid_pos + span * 0.85 {
                self.grid_pos = t - span * 0.15;
            }
            self.grid_follow = Some(key);
        } else if self.grid_follow != Some(key) {
            self.grid_follow = Some(key);
            self.grid_pos = song.bar_start(sel) - (g.beat_len() * 0.5) as f32;
        }
        self.grid_pos = self.grid_pos.clamp(0.0, (song.duration - span).max(0.0));

        let w = ui.available_width();
        let h = 120.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click_and_drag());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 4.0, Color32::from_rgb(14, 14, 20));
        let t_a = self.grid_pos as f64;
        let t_b = t_a + span as f64;
        let px_per_s = rect.width() as f64 / (t_b - t_a).max(0.01);
        let x_of = |t: f64| rect.left() + ((t - t_a) * px_per_s) as f32;
        let top = rect.top() + 18.0;
        let base = rect.bottom() - 4.0;
        // what was heard: onset strength
        let rate = song.env_rate as f64;
        if rate > 0.0 {
            let i0 = (t_a * rate).floor().max(0.0) as usize;
            let i1 = ((t_b * rate).ceil().max(0.0) as usize).min(song.env.len());
            let bw = (px_per_s / rate) as f32;
            for i in i0..i1 {
                let v = (song.env[i] as f32 / 255.0).sqrt();
                if v < 0.12 {
                    continue;
                }
                let x = x_of(i as f64 / rate);
                p.rect_filled(
                    egui::Rect::from_min_max(egui::pos2(x, base - v * (base - top - 14.0)), egui::pos2(x + bw.max(1.0), base)),
                    0.0,
                    Color32::from_rgb(60, 105, 160),
                );
            }
        }
        // the beats the analysis found (small marks at the top; brighter where it thought "1")
        for b in song.beats.iter().filter(|b| (b.t as f64) >= t_a && (b.t as f64) <= t_b) {
            let x = x_of(b.t as f64);
            let c = if b.slot == 0 { Color32::from_rgb(255, 200, 90) } else { Color32::from_rgb(150, 130, 90) };
            p.line_segment([egui::pos2(x, top), egui::pos2(x, top + 10.0)], Stroke::new(2.0, c));
        }
        // the grid
        let font = egui::FontId::proportional(11.0);
        let k0 = g.beat_at(t_a).ceil() as i64;
        let k1 = g.beat_at(t_b).floor() as i64;
        for k in k0..=k1 {
            let t = g.t0 + k as f64 * g.beat_len();
            let x = x_of(t);
            if k.rem_euclid(4) == 0 {
                p.line_segment([egui::pos2(x, top + 12.0), egui::pos2(x, base)], Stroke::new(3.0, Color32::WHITE));
                p.text(egui::pos2(x + 3.0, rect.top() + 2.0), egui::Align2::LEFT_TOP, format!("1 · Takt {}", song.bar_at((t + g.beat_len() * 0.5) as f32) + 1), font.clone(), Color32::WHITE);
            } else {
                p.line_segment([egui::pos2(x, top + 12.0), egui::pos2(x, base)], Stroke::new(1.0, Color32::from_gray(150)));
                p.text(egui::pos2(x + 3.0, rect.top() + 2.0), egui::Align2::LEFT_TOP, format!("{}", k.rem_euclid(4) + 1), font.clone(), Color32::from_gray(150));
            }
        }
        if let Some(t) = here {
            let x = x_of(t as f64);
            p.line_segment([egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())], Stroke::new(2.0, Color32::from_rgb(255, 80, 80)));
        }
        p.text(rect.right_bottom() + Vec2::new(-6.0, -6.0), egui::Align2::RIGHT_BOTTOM, "← Raster ziehen →  · Klick: ab hier anhören", font, Color32::from_gray(120));
        if resp.dragged() {
            g.t0 += resp.drag_delta().x as f64 / px_per_s;
        }
        if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = (t_a + (pos.x - rect.left()) as f64 / px_per_s) as f32;
                if let Err(err) = self.player.play(song.id, &song.path, t.max(0.0)) {
                    self.message = format!("Wiedergabe nicht möglich: {err}");
                }
            }
        }
        if resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }

        // view: position and zoom
        ui.horizontal(|ui| {
            ui.label("Ansicht:");
            let max = (song.duration - span).max(0.0);
            ui.add(egui::Slider::new(&mut self.grid_pos, 0.0..=max).show_value(false));
            ui.add(egui::Slider::new(&mut self.grid_zoom, 1.0..=32.0).integer().suffix(" Takte").text("Zoom"));
        });
        // tempo and position of the grid
        let mid = t_a + span as f64 / 2.0;
        ui.horizontal_wrapped(|ui| {
            ui.label("Tempo:");
            let mut bpm = g.bpm;
            if ui.add(egui::DragValue::new(&mut bpm).range(40.0..=240.0).speed(0.02).fixed_decimals(2).suffix(" BPM")).changed() {
                g = regrid(g, bpm, mid);
            }
            if ui.button("×2").on_hover_text("Doppelt so schnell (die Analyse hat halbes Tempo gehört)").clicked() {
                g = regrid(g, g.bpm * 2.0, mid);
            }
            if ui.button("÷2").on_hover_text("Halb so schnell (die Analyse hat doppeltes Tempo gehört)").clicked() {
                g = regrid(g, g.bpm / 2.0, mid);
            }
            ui.separator();
            ui.label("Verschieben:");
            if ui.button("◀ 10 ms").clicked() {
                g.t0 -= 0.010;
            }
            if ui.button("10 ms ▶").clicked() {
                g.t0 += 0.010;
            }
            ui.separator();
            ui.label("Die „1“:");
            if ui.button("◀ einen Schlag früher").clicked() {
                g.t0 -= g.beat_len();
            }
            if ui.button("einen Schlag später ▶").clicked() {
                g.t0 += g.beat_len();
            }
        });
        ui.horizontal(|ui| {
            if ui.button("▶ Hier anhören").clicked() {
                if let Err(err) = self.player.play(song.id, &song.path, self.grid_pos) {
                    self.message = format!("Wiedergabe nicht möglich: {err}");
                }
            }
            if here.is_some() && ui.button("■ Stopp").clicked() {
                self.player.stop();
            }
            ui.checkbox(&mut self.grid_click, "Klick beim Abspielen").on_hover_text("Ein Metronom-Klick auf jedem Schlag des Rasters, höher auf der 1 – so hörst du, ob es passt.");
        });
        if g != orig {
            song.grid = Some(g);
            song.grid_confirmed = false;
        }
        self.player.set_click(if self.grid_click && here.is_some() { Some(g) } else { None });

        // confirm and what was learned
        ui.horizontal(|ui| {
            let btn = egui::Button::new(RichText::new("✔ Raster bestätigen & lernen").strong()).fill(ACCENT.gamma_multiply(0.7));
            if ui.add(btn).on_hover_text("Die Takte werden nach diesem Raster neu eingeteilt, und AutoLight lernt daraus.").clicked() {
                if let Some(st) = song.confirm_grid() {
                    song.grid_by = None;
                    learn = true;
                    self.message = format!("Raster für „{}“ bestätigt ({:.1} BPM), Takte neu eingeteilt", song.name, st.bpm_true);
                }
            }
            if song.grid.is_some() && ui.button("Raster der Analyse wiederherstellen").clicked() {
                let was = song.grid_confirmed;
                song.reset_grid();
                learn = was;
                self.message = format!("„{}“ nutzt wieder das Raster der Analyse", song.name);
            }
            if song.grid_confirmed && song.grid_by.is_some() {
                let by = song.grid_by.clone().unwrap_or_default();
                ui.colored_label(Color32::from_rgb(120, 200, 220), format!("✔ bestätigt von {by}"))
                    .on_hover_text("Ein Lehrer-Programm hat dieses Raster gesetzt. Prüfe es mit „Hier anhören“ und dem Klick; „Raster bestätigen & lernen“ macht es zu deinem.");
            } else if song.grid_confirmed {
                ui.colored_label(Color32::from_rgb(120, 220, 140), "✔ bestätigt");
            } else if song.grid.is_some() {
                ui.colored_label(Color32::from_rgb(255, 200, 120), "geändert – noch nicht bestätigt");
            } else {
                ui.label("Raster der Analyse (noch nicht geprüft)");
            }
        });
        if let (true, Some(st)) = (song.grid_confirmed, song.grid_stats) {
            ui.label(format!(
                "Die Analyse hörte {:.1} BPM (richtig: {:.1}) · Versatz {:+.0} ms · {:.0} % der Schläge lagen im Raster · die 1 war in {:.0} % der Takte richtig",
                st.bpm_detected,
                st.bpm_true,
                st.offset_ms,
                st.on_beat * 100.0,
                st.one_right * 100.0
            ));
        }
        let m = crate::grid::lock_global().clone();
        if m.songs > 0 {
            ui.small(format!(
                "Gelernt aus {} Song{}: Tempo {:.0}–{:.0} BPM · Versatz {:+.0} ms · die 1 wird jetzt in {:.0} % der Takte richtig erkannt (vorher {:.0} %). Gilt live und bei jeder Analyse.",
                m.songs,
                if m.songs == 1 { "" } else { "s" },
                m.learned.tempo_lo,
                m.learned.tempo_hi,
                m.learned.offset_ms,
                m.meter_after * 100.0,
                m.meter_before * 100.0
            ));
        } else {
            ui.small("Noch kein Raster bestätigt – AutoLight nutzt die Grundeinstellung (78–185 BPM, kein Versatz).");
        }
        if !song.phrase_starts.is_empty() {
            ui.small(format!(
                "Phrasen: {} Starts{} – gelernt wird daraus, wenn das Raster bestätigt ist{}",
                song.phrase_starts.len(),
                song.phrase_by.as_ref().map(|b| format!(" von {b}")).unwrap_or_default(),
                if song.trained && !song.ai_labeled && song.corrected_bars() > 0 { " (bei diesem Song zählen aber deine eigenen Abschnitte)" } else { "" }
            ));
        }
        if m.phrase_songs > 0 {
            ui.small(format!(
                "Phrasen gelernt aus {} Song{} ({} Takte): der Phrasenstart wird jetzt in {:.0} % der Takte richtig erkannt (vorher {:.0} %).",
                m.phrase_songs,
                if m.phrase_songs == 1 { "" } else { "s" },
                m.phrase_samples,
                m.phrase_after * 100.0,
                m.phrase_before * 100.0
            ));
        }
        match crate::beatone::latest() {
            Some(n) if n.in_use => {
                ui.small(format!(
                    "Die 1 erkennt jetzt eine kleine KI (Klang, Akzente, Akkord- und Basswechsel), gelernt aus {} Songs mit bestätigtem Raster: auf Songs, die sie nicht gelernt hat, {:.0} % richtig statt {:.0} % mit den Gewichten.",
                    n.songs,
                    n.right_net * 100.0,
                    n.right_rules * 100.0
                ));
            }
            Some(n) => {
                ui.small(format!(
                    "Die KI für die 1 (gelernt aus {} Songs) war auf Songs, die sie nicht gelernt hat, nicht klar besser ({:.0} % gegen {:.0} %) – AutoLight nimmt weiter die Gewichte.",
                    n.songs,
                    n.right_net * 100.0,
                    n.right_rules * 100.0
                ));
            }
            None if m.songs > 0 => {
                ui.small("Die KI für die 1 lernt, sobald 10 Songs mit bestätigtem Raster (neu) analysiert sind.");
            }
            None => {}
        }
        learn
    }

    /// Two lanes of bars: what was detected, and the person's answer (click a part, or drag
    /// over bars to mark them).
    fn song_timeline(&mut self, ui: &mut egui::Ui, song: &crate::songs::Song, playing: Option<(u64, Option<f32>)>) {
        let n = song.bars().max(1);
        let w = ui.available_width();
        let lane = 34.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, lane * 2.0 + 44.0), Sense::click_and_drag());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 4.0, Color32::from_rgb(14, 14, 20));
        let left = rect.left() + 92.0;
        let bw = (rect.right() - 4.0 - left) / n as f32;
        let x_of = |b: f32| left + b * bw;
        let top1 = rect.top() + 18.0;
        let top2 = top1 + lane + 8.0;
        let font = egui::FontId::proportional(12.0);
        p.text(egui::pos2(rect.left() + 6.0, top1 + lane / 2.0), egui::Align2::LEFT_CENTER, "Erkannt", font.clone(), Color32::GRAY);
        p.text(egui::pos2(rect.left() + 6.0, top2 + lane / 2.0), egui::Align2::LEFT_CENTER, "Deine Angabe", font.clone(), Color32::WHITE);
        for b in 0..n {
            let x0 = x_of(b as f32);
            let x1 = x_of(b as f32 + 1.0) - if bw > 4.0 { 1.0 } else { 0.0 };
            let auto = song.bar_auto[b as usize];
            let set = song.bar_set[b as usize];
            p.rect_filled(egui::Rect::from_min_max(egui::pos2(x0, top1), egui::pos2(x1, top1 + lane)), 1.0, section_color(auto).gamma_multiply(0.75));
            p.rect_filled(egui::Rect::from_min_max(egui::pos2(x0, top2), egui::pos2(x1, top2 + lane)), 1.0, section_color(set));
            if auto != set {
                // corrected bar: a white mark between the lanes
                p.rect_filled(egui::Rect::from_min_max(egui::pos2(x0, top1 + lane + 2.0), egui::pos2(x1, top1 + lane + 6.0)), 0.0, Color32::WHITE);
            }
        }
        // section names on the answer lane
        let mut b = 0;
        while b < n {
            let (a, e) = song.run_at(b);
            let wpx = (e - a) as f32 * bw;
            let s = song.bar_set[a as usize];
            let name = if wpx > s.label().len() as f32 * 6.5 { s.label() } else { s.short() };
            if wpx > name.len() as f32 * 6.5 {
                p.text(egui::pos2(x_of((a + e) as f32 / 2.0), top2 + lane / 2.0), egui::Align2::CENTER_CENTER, name, font.clone(), section_text(s));
            }
            b = e.max(b + 1);
        }
        // phrase grid: a line and number every 8 bars
        for b in (0..=n).step_by(8) {
            let x = x_of(b as f32);
            p.line_segment([egui::pos2(x - 0.5, top1 - 4.0), egui::pos2(x - 0.5, top2 + lane)], Stroke::new(2.0, Color32::from_white_alpha(110)));
            if b < n && (b % 32 == 0 || bw * 8.0 > 26.0) {
                p.text(egui::pos2(x + 2.0, rect.top() + 2.0), egui::Align2::LEFT_TOP, format!("{}", b + 1), egui::FontId::proportional(10.0), Color32::GRAY);
            }
        }
        // selection
        if let Some((a, e)) = self.train_sel {
            let r = egui::Rect::from_min_max(egui::pos2(x_of(a as f32), top1 - 3.0), egui::pos2(x_of(e as f32), top2 + lane + 3.0));
            p.rect_stroke(r, 2.0, Stroke::new(2.0, Color32::WHITE), egui::StrokeKind::Outside);
        }
        // playback position
        if let Some((sid, Some(t))) = playing {
            if sid == song.id {
                let b = song.bar_at(t);
                let (s0, s1) = (song.bar_start(b), song.bar_start(b + 1));
                let fr = if s1 > s0 { ((t - s0) / (s1 - s0)).clamp(0.0, 1.0) } else { 0.0 };
                let x = x_of(b as f32 + fr);
                p.line_segment([egui::pos2(x, top1 - 6.0), egui::pos2(x, top2 + lane + 6.0)], Stroke::new(2.0, Color32::from_rgb(255, 230, 80)));
            }
        }
        p.text(
            egui::pos2(rect.left() + 6.0, rect.bottom() - 4.0),
            egui::Align2::LEFT_BOTTOM,
            "Weiße Markierung = von dir korrigiert · Linien = 8-Takt-Phrasen",
            egui::FontId::proportional(10.0),
            Color32::GRAY,
        );
        let bar_at_pos = |pos: egui::Pos2| (((pos.x - left) / bw).floor().max(0.0) as u32).min(n - 1);
        if let Some(pos) = resp.interact_pointer_pos() {
            let b = bar_at_pos(pos);
            if resp.drag_started() {
                self.train_bar = b;
            }
            if resp.dragged() {
                self.train_sel = Some((self.train_bar.min(b), self.train_bar.max(b) + 1));
            }
            if resp.clicked() {
                self.train_sel = Some(song.run_at(b));
                if self.player.position().is_some_and(|(sid, _)| sid == song.id) {
                    let _ = self.player.play(song.id, &song.path, song.bar_start(song.run_at(b).0));
                }
            }
        }
        if let Some(pos) = resp.hover_pos() {
            let b = bar_at_pos(pos);
            resp.on_hover_text_at_pointer(format!(
                "Takt {} · {} · erkannt: {} · deine Angabe: {}",
                b + 1,
                fmt_time(song.bar_start(b)),
                song.bar_auto[b as usize].label(),
                song.bar_set[b as usize].label()
            ));
        }
    }

    // -------------------------------------------------------------------
    // AI / MCP

    fn ai_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("ai").show(ui, |ui| {
                ui.heading("KI-Training");
                egui::Frame::group(ui.style()).fill(Color32::from_rgb(28, 28, 38)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let on = c.show.ai_training_ui;
                    let txt = RichText::new(if on { "KI-Training eingeblendet" } else { "KI-Training ausgeblendet" }).size(15.0).strong();
                    if ui.add(egui::Button::new(txt).selected(on).min_size(Vec2::new(240.0, 30.0))).clicked() {
                        c.show.ai_training_ui = !on;
                        if on && self.tab == Tab::Training {
                            self.tab = Tab::Ai;
                        }
                    }
                    ui.small(
                        "Blendet im ganzen Programm alles ein, womit du dem KI-Modell etwas beibringst: den Tab „KI-Training“, die „Das ist gerade …“-Knöpfe \
                         in „Live“ und „Audio“, die Lern-Statistik, „Modell zurücksetzen“, die KI-Aktionen für die MIDI-Pads und die Anleitung, wie Claude trainiert. \
                         Ist die KI fertig trainiert, lass es aus – das Gelernte bleibt und das Modell entscheidet weiter mit (Schalter im Tab „Audio“).",
                    );
                });
                ui.add_space(8.0);
                ui.heading("KI-Anbindung (MCP)");
                ui.label("Über das Model Context Protocol kann eine KI (z. B. Claude) die Show lesen und Szenen erstellen, bearbeiten, löschen und live schalten.");
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut c.show.mcp_enabled, "MCP-Server aktiv");
                    ui.label("Port");
                    ui.add(egui::DragValue::new(&mut c.show.mcp_port).range(1024..=65535));
                    ui.label(format!("Status: {}", c.mcp_status));
                });
                if c.show.mcp_enabled && !self.mcp_started && self.screenshot.is_none() {
                    self.mcp_started = true;
                    crate::mcp::start_server(self.shared.clone(), c.show.mcp_port);
                }
                ui.small("Port-Änderungen und das Abschalten gelten nach einem Neustart von AutoLight.");
                ui.separator();
                let port = c.show.mcp_port;
                let url = format!("http://127.0.0.1:{port}/mcp");
                let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "autolight.exe".into());
                let code_cmd = format!("claude mcp add --transport http autolight {url}");
                let desktop = serde_json::to_string_pretty(&serde_json::json!({
                    "mcpServers": {"autolight": {"command": exe, "args": ["--mcp-stdio", "--port", port.to_string()]}}
                }))
                .unwrap_or_default();
                ui.label(RichText::new("Claude Code (HTTP):").strong());
                ui.horizontal(|ui| {
                    let mut s = code_cmd.as_str();
                    ui.add(egui::TextEdit::singleline(&mut s).font(egui::TextStyle::Monospace).desired_width(560.0));
                    if ui.button("Kopieren").clicked() {
                        ui.ctx().copy_text(code_cmd.clone());
                    }
                });
                ui.add_space(4.0);
                ui.label(RichText::new("Claude Desktop & andere (stdio) – in die MCP-Konfiguration eintragen:").strong());
                ui.horizontal(|ui| {
                    let mut s = desktop.as_str();
                    ui.add(egui::TextEdit::multiline(&mut s).font(egui::TextStyle::Monospace).desired_width(560.0).desired_rows(8));
                    if ui.button("Kopieren").clicked() {
                        ui.ctx().copy_text(desktop.clone());
                    }
                });
                ui.small("AutoLight muss dabei laufen; der stdio-Aufruf leitet die Anfragen an das laufende Programm weiter.");
                if c.show.ai_training_ui {
                ui.separator();
                ui.label(RichText::new("Claude trainiert deine KI").strong().size(16.0));
                ui.label("Ist Claude (oder eine andere KI) wie oben verbunden, kann sie das KI-Training für dich übernehmen: Songs hinzufügen, für jeden Takt sagen, was er ist (Intro, Build-Up, Drop …), das Beat-Raster korrigieren und das Modell trainieren – genau wie im Tab „KI-Training“.");
                ui.label("Claude hört die Musik dabei nicht selbst: Es urteilt nach den Messwerten je Takt (Energie, Bass, Höhen, Rhythmus), dem Songnamen und seinem Wissen über den Aufbau von Songs. Alles, was es ändert, siehst du im KI-Training (mit „per KI“ markiert) und kannst es dort prüfen oder verwerfen.");
                let prompt = "Trainiere die KI von AutoLight mit meinen Songs im Ordner <Ordner mit Musik>: füge sie hinzu, warte auf die Analyse, beschrifte für jeden Song die Takte (Intro, Strophe, Build-Up, Fake-Drop, Drop, Refrain, Breakdown, Outro), korrigiere wenn nötig das Beat-Raster und trainiere danach. Sag mir am Ende, wo du dir unsicher warst.";
                ui.horizontal(|ui| {
                    let mut s = prompt;
                    ui.add(egui::TextEdit::multiline(&mut s).desired_width(560.0).desired_rows(3));
                    if ui.button("Auftrag kopieren").clicked() {
                        ui.ctx().copy_text(prompt.to_string());
                        self.message = "Auftrag kopiert – in Claude einfügen und den Ordner eintragen".into();
                    }
                });
                if !c.show.mcp_enabled {
                    ui.colored_label(Color32::from_rgb(255, 200, 120), "Dafür oben „MCP-Server aktiv“ einschalten.");
                }
                }
                ui.separator();
                ui.label(RichText::new("Werkzeuge für die KI").strong());
                for (n, d) in [
                    ("get_status", "BPM, Stimmung, Abschnitt, Intensität, aktive Szenen"),
                    ("list_fixtures / list_points", "Lampen und Bezugspunkte lesen"),
                    ("scene_schema", "Muster, Wellenformen und Felder erklärt"),
                    ("list_scenes / get_scene", "Szenen lesen"),
                    ("create_scene / update_scene / delete_scene", "Szenen erstellen, ändern, löschen"),
                    ("activate_scene / release_scene", "Szene live schalten oder der Automatik zurückgeben"),
                    ("set_intensity / set_auto", "Intensität, Master und Automatik steuern"),
                    ("training_overview / add_songs", "KI-Training: Überblick, Songs hinzufügen"),
                    ("get_song / label_bars / train_song", "Takte lesen, beschriften, Modell trainieren"),
                    ("set_grid / reanalyse_song", "Beat-Raster korrigieren, Song neu analysieren"),
                ] {
                    if !c.show.ai_training_ui && (d.starts_with("KI-Training") || d.contains("trainieren") || d.contains("Beat-Raster")) {
                        continue;
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(n).monospace().color(ACCENT));
                        ui.label(d);
                    });
                }
                ui.separator();
                ui.label(RichText::new("Protokoll").strong());
                if c.mcp_log.is_empty() {
                    ui.small("Noch keine Aufrufe.");
                }
                for l in c.mcp_log.iter().take(50) {
                    ui.small(l);
                }
            });
        });
    }
}

/// "Das ist gerade: …" buttons that teach the small AI model the current section.
fn teach_buttons(ui: &mut egui::Ui, c: &mut Core, compact: bool) {
    if compact {
        ui.small("Stimmt der Abschnitt nicht? Sag es dem KI-Modell:");
    } else {
        ui.label("Das ist gerade:");
    }
    let last = c.brain.last_taught;
    ui.horizontal_wrapped(|ui| {
        for s in Section::SONG_ORDER.into_iter().filter(|s| crate::brain::class_index(*s).is_some()) {
            let name = if compact { s.short() } else { s.label() };
            let mut b = egui::Button::new(name);
            if last == Some(s) {
                b = b.stroke(Stroke::new(1.0, ACCENT));
            }
            let secs = if s == Section::FakeDrop { "2" } else { "4" };
            if ui.add(b).on_hover_text(format!("{}\nDie letzten {secs} Sekunden waren „{}“ – das Modell lernt daraus.", s.explain(), s.label())).clicked() {
                c.audio_ctl.teach = Some(s);
            }
        }
    });
}

fn section_color(s: Section) -> Color32 {
    match s {
        Section::Stille => Color32::from_rgb(70, 70, 80),
        Section::Ruhig => Color32::from_rgb(60, 110, 200),
        Section::Groove => Color32::from_rgb(40, 160, 110),
        Section::Aufbau => Color32::from_rgb(230, 150, 40),
        Section::Drop => Color32::from_rgb(230, 50, 90),
        Section::Breakdown => Color32::from_rgb(130, 80, 210),
        Section::Intro => Color32::from_rgb(40, 150, 170),
        Section::Strophe => Color32::from_rgb(110, 150, 60),
        Section::FakeDrop => Color32::from_rgb(215, 225, 240),
        Section::Refrain => Color32::from_rgb(220, 60, 180),
        Section::Outro => Color32::from_rgb(60, 90, 140),
    }
}

fn section_text(s: Section) -> Color32 {
    if s == Section::FakeDrop { Color32::BLACK } else { Color32::WHITE }
}

fn fmt_time(t: f32) -> String {
    let t = t.max(0.0) as u32;
    format!("{}:{:02}", t / 60, t % 60)
}

fn beat_leds(ui: &mut egui::Ui, c: &Core, r: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(r * 2.6 * 4.0, r * 2.2), Sense::hover());
    let beat = c.analysis.beat_now();
    // counted from the detected beat 1 (the red LED is the 1)
    let (idx, _) = c.analysis.meter_at(beat);
    let fr = fract(beat) as f32;
    for i in 0..4 {
        let center = egui::pos2(rect.left() + r * 1.3 + i as f32 * r * 2.6, rect.center().y);
        let on = i as i64 == idx;
        let a = if on { 1.0 - fr * 0.7 } else { 0.15 };
        let col = if i == 0 { Color32::from_rgb(255, 80, 120) } else { ACCENT };
        ui.painter().circle_filled(center, r, col.gamma_multiply(a));
    }
}

enum Arrange {
    Row(f32),
    Arc(f32),
    Distribute,
    Mirror,
    Center,
}

/// Arrange the given fixtures (ordered left to right as they stand now).
fn arrange(show: &mut Show, ids: &[u64], how: Arrange) {
    let mut idx: Vec<usize> = (0..show.fixtures.len()).filter(|i| ids.contains(&show.fixtures[*i].id)).collect();
    let n = idx.len();
    if n == 0 {
        return;
    }
    idx.sort_by(|a, b| {
        let (fa, fb) = (&show.fixtures[*a], &show.fixtures[*b]);
        fa.pos[0].partial_cmp(&fb.pos[0]).unwrap_or(std::cmp::Ordering::Equal).then(fa.name.cmp(&fb.name))
    });
    let avg = |k: usize| idx.iter().map(|i| show.fixtures[*i].pos[k]).sum::<f32>() / n as f32;
    let (cx, cy, cz) = (avg(0), avg(1), avg(2));
    let xmin = show.fixtures[idx[0]].pos[0];
    let xmax = show.fixtures[idx[n - 1]].pos[0];
    let round = |v: f32| (v * 1000.0).round() / 1000.0;
    for (k, i) in idx.iter().enumerate() {
        let t = if n > 1 { k as f32 / (n - 1) as f32 } else { 0.5 };
        let f = &mut show.fixtures[*i];
        match how {
            Arrange::Row(sp) | Arrange::Arc(sp) => {
                let x = cx + (k as f32 - (n as f32 - 1.0) / 2.0) * sp;
                let arc = matches!(how, Arrange::Arc(_));
                let depth = (sp * (n as f32 - 1.0) * 0.2).clamp(0.5, 3.0);
                f.pos = [round(x), cy, round(if arc { cz - (1.0 - (2.0 * t - 1.0).powi(2)) * depth } else { cz })];
                f.rot[0] = if arc { round((0.5 - t) * 50.0) } else { 0.0 };
            }
            Arrange::Distribute => f.pos[0] = round(xmin + t * (xmax - xmin)),
            Arrange::Mirror => f.pos[0] = round(2.0 * cx - f.pos[0]),
            Arrange::Center => f.pos[0] = round(f.pos[0] - cx),
        }
    }
}

/// Click in a list: plain = only this, Cmd = toggle, Shift = range from the last selected.
fn list_click(sel: &mut Vec<u64>, ids: &[u64], k: usize, mods: egui::Modifiers) {
    let id = ids[k];
    if mods.shift {
        if let Some(from) = sel.last().and_then(|l| ids.iter().position(|x| x == l)) {
            let (a, b) = (from.min(k), from.max(k));
            for x in &ids[a..=b] {
                if !sel.contains(x) {
                    sel.push(*x);
                }
            }
            sel.retain(|x| *x != id);
            sel.push(id);
            return;
        }
    }
    if mods.command {
        match sel.iter().position(|x| *x == id) {
            Some(p) => {
                sel.remove(p);
            }
            None => sel.push(id),
        }
    } else {
        *sel = vec![id];
    }
}

/// "Würfeln": a random new look for a scene within its group.
fn roll_scene(s: &mut Scene, seed: u64) {
    let mut r = Rng(seed | 1);
    let pick = |r: &mut Rng, n: usize| ((r.f32() * n as f32) as usize).min(n.saturating_sub(1));
    let pats = Pattern::for_group(s.group);
    s.pattern = pats[pick(&mut r, pats.len())];
    s.wave = Wave::ALL[pick(&mut r, Wave::ALL.len())];
    let rates: &[f32] = if s.pattern == Pattern::FxStrobeRandom { &[0.125, 0.25, 0.5] } else { &[0.5, 1.0, 2.0, 4.0, 8.0, 16.0] };
    s.rate = rates[pick(&mut r, rates.len())];
    s.spread = (r.f32() * 10.0).round() / 10.0;
    s.size = (0.2 + r.f32() * 0.8 * 10.0).round() / 10.0;
    s.size = s.size.clamp(0.1, 1.0);
    s.random = if r.f32() < 0.5 { 0.0 } else { (r.f32() * 10.0).round() / 10.0 };
    match s.group {
        Group::Gobo => s.level = (1 + pick(&mut r, 5)) as f32,
        Group::Dimmer => s.level = 0.7 + 0.3 * r.f32(),
        Group::Effect => s.level = 0.4 + 0.6 * r.f32(),
        Group::Color => {
            let n = 2 + pick(&mut r, 3);
            let h0 = r.f32();
            s.colors = (0..n)
                .map(|k| {
                    let h = (h0 + k as f32 / n as f32 + (r.f32() - 0.5) * 0.15).rem_euclid(1.0);
                    let c = egui::Color32::from(egui::ecolor::Hsva::new(h, 1.0, 1.0, 1.0));
                    [c.r(), c.g(), c.b()]
                })
                .collect();
        }
        _ => {}
    }
}

fn meter(ui: &mut egui::Ui, label: &str, v: f32, col: Color32) {
    ui.horizontal(|ui| {
        ui.add_sized([100.0, 16.0], egui::Label::new(RichText::new(label).small()));
        let (rect, _) = ui.allocate_exact_size(Vec2::new(120.0, 10.0), Sense::hover());
        ui.painter().rect_filled(rect, 3.0, Color32::from_rgb(40, 40, 52));
        let mut r = rect;
        r.set_width(rect.width() * v.clamp(0.0, 1.0));
        ui.painter().rect_filled(r, 3.0, col);
    });
}

fn plot(ui: &mut egui::Ui, data: &[f32], h: f32, col: Color32) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 4.0, Color32::from_rgb(14, 14, 20));
    if data.len() < 2 {
        return;
    }
    let max = data.iter().cloned().fold(1e-6f32, f32::max);
    let pts: Vec<egui::Pos2> = data
        .iter()
        .enumerate()
        .map(|(i, v)| egui::pos2(rect.left() + i as f32 / (data.len() - 1) as f32 * rect.width(), rect.bottom() - 4.0 - (v / max) * (rect.height() - 8.0)))
        .collect();
    p.add(egui::Shape::line(pts, Stroke::new(1.5, col)));
}

fn wave_preview(ui: &mut egui::Ui, w: Wave) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(260.0, 44.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 4.0, Color32::from_rgb(14, 14, 20));
    let pts: Vec<egui::Pos2> = (0..=200)
        .map(|i| {
            let t = (i as f32 / 200.0 * 2.0).fract();
            egui::pos2(rect.left() + 4.0 + (rect.width() - 8.0) * i as f32 / 200.0, rect.bottom() - 4.0 - w.shape(t) * (rect.height() - 8.0))
        })
        .collect();
    p.add(egui::Shape::line(pts, Stroke::new(2.0, ACCENT)));
}

impl eframe::App for AutoLightApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        ctx.request_repaint_after(Duration::from_millis(16));
        self.frames += 1;
        self.handle_screenshot(&ctx);
        let shared = self.shared.clone();
        {
            let mut c = lock(&shared);
            if self.tab != Tab::Align && (!c.programmer.values.is_empty() || c.programmer.align) {
                c.programmer.values.clear();
                c.programmer.solo.clear();
                c.programmer.align = false;
            }
            self.camera_requests(&mut c, ui.ctx());
            egui::Panel::top("top").show(ui, |ui| {
                ui.add_space(4.0);
                self.top_bar(ui, &mut c);
                ui.add_space(2.0);
            });
            egui::Panel::bottom("bottom").show(ui, |ui| {
                self.bottom_bar(ui, &c);
            });
            if self.tab != Tab::Midi {
                // learning a MIDI key only while the MIDI tab is open
                c.midi.learn = None;
            }
            match self.tab {
                Tab::Live => self.live_tab(ui, &mut c),
                Tab::Patch => self.patch_tab(ui, &mut c),
                Tab::Stage => self.stage_tab(ui, &mut c),
                Tab::Align => self.align_tab(ui, &mut c),
                Tab::Scenes => self.scenes_tab(ui, &mut c),
                Tab::Network => self.network_tab(ui, &mut c),
                Tab::Audio => self.audio_tab(ui, &mut c),
                Tab::Training => self.training_tab(ui, &mut c),
                Tab::Ai => self.ai_tab(ui, &mut c),
                Tab::Midi => self.midi_tab(ui, &mut c),
            }
            if c.songs.dirty && self.persist && self.songs_saved.elapsed() > Duration::from_secs(2) {
                self.songs_saved = Instant::now();
                c.songs.save();
            }
        }
        self.poll_transfer();
        self.run_actions();
        if self.persist && self.last_save.elapsed() > Duration::from_secs(30) {
            self.last_save = Instant::now();
            let show = lock(&self.shared).show.clone();
            let _ = save_show(&show, &self.save_path);
        }
    }

    fn on_exit(&mut self) {
        self.player.stop();
        // USB: one black frame before the program ends (wait a moment for it)
        crate::usbdmx::SHUTDOWN.store(true, std::sync::atomic::Ordering::SeqCst);
        let t0 = Instant::now();
        while t0.elapsed() < std::time::Duration::from_millis(600) && !crate::usbdmx::USB_DONE.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if self.persist {
            let mut c = lock(&self.shared);
            if c.songs.dirty {
                c.songs.save();
            }
            drop(c);
            let show = lock(&self.shared).show.clone();
            let _ = save_show(&show, &self.save_path);
        }
    }
}

/// Network tab: the USB-DMX interface and OSC to a console.
fn usb_and_osc(ui: &mut egui::Ui, c: &mut Core) {
    ui.columns(2, |cols| {
        let ui = &mut cols[0];
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.label(RichText::new("USB-DMX-Interface").strong());
            ui.horizontal(|ui| {
                ui.label("Gerät");
                egui::ComboBox::from_id_salt("usb_driver").width(220.0).selected_text(c.show.net.usb.driver.label()).show_ui(ui, |ui| {
                    for d in crate::model::UsbDriver::ALL {
                        ui.selectable_value(&mut c.show.net.usb.driver, d, d.label());
                    }
                });
            });
            ui.horizontal(|ui| {
                ui.label("Anschluss");
                let cur = c.show.net.usb.port.clone();
                let label = if cur.is_empty() { "Automatisch".to_string() } else { cur.clone() };
                egui::ComboBox::from_id_salt("usb_port").width(260.0).selected_text(label).show_ui(ui, |ui| {
                    ui.selectable_value(&mut c.show.net.usb.port, String::new(), "Automatisch");
                    for p in &c.net.usb_ports {
                        ui.selectable_value(&mut c.show.net.usb.port, p.clone(), p);
                    }
                });
                if ui.small_button("⟳").on_hover_text("Nach USB-Geräten suchen").clicked() {
                    c.net.usb_rescan = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Universum");
                ui.add(egui::DragValue::new(&mut c.show.net.usb.universe).range(1..=32768));
            });
            if c.show.net.usb.driver != crate::model::UsbDriver::Aus {
                let col = if c.net.usb_ok { Color32::LIGHT_GREEN } else { Color32::from_rgb(255, 190, 90) };
                ui.colored_label(col, &c.net.usb_status);
            }
            ui.small("Sendet ein Universum direkt über das USB-Kabel (bis 40 Bilder/s, feste Taktung). Andere Licht-Programme müssen dafür geschlossen sein – nur eines kann das Interface benutzen. Beim Beenden wird schwarz gesendet.");
            if c.show.net.usb.driver == crate::model::UsbDriver::OpenDmx {
                ui.small("FTDI-Adapter: einfache USB-Seriell-Kabel mit RS-485-Treiber (Enttec Open DMX USB und Nachbauten). AutoLight erzeugt das DMX-Signal selbst (Break, 250 000 Baud, 8N2). Auf dem Mac erscheinen sie als /dev/cu.usbserial-…, unter Linux als /dev/ttyUSB…");
            }
        });
        let ui = &mut cols[1];
        egui::Frame::group(ui.style()).show(ui, |ui| {
            let o = &mut c.show.net.osc;
            ui.checkbox(&mut o.enabled, RichText::new("OSC senden (grandMA3 oder andere)").strong());
            ui.horizontal(|ui| {
                ui.label("Art");
                let before = o.mode;
                egui::ComboBox::from_id_salt("osc_mode").width(180.0).selected_text(o.mode.label()).show_ui(ui, |ui| {
                    for m in crate::osc::OscMode::ALL {
                        ui.selectable_value(&mut o.mode, m, m.label());
                    }
                });
                // the usual prefix comes along unless it was changed by hand
                if o.mode != before && o.prefix == before.default_prefix() {
                    o.prefix = o.mode.default_prefix().into();
                }
                ui.label("Präfix");
                ui.add(egui::TextEdit::singleline(&mut o.prefix).desired_width(80.0)).on_hover_text("Erster Teil jeder Adresse (gma3 → /gma3/cmd). Leer = ohne.");
            });
            ui.horizontal(|ui| {
                ui.label("Rechner");
                ui.add(egui::TextEdit::singleline(&mut o.host).desired_width(120.0));
                ui.label("Port");
                ui.add(egui::DragValue::new(&mut o.port).range(1..=65535));
            });
            match o.mode {
                crate::osc::OscMode::GrandMa3 => {
                    egui::Grid::new("osc_ma_cmds").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                        ui.label("Tempo ändert sich");
                        ui.add(egui::TextEdit::singleline(&mut o.bpm_cmd).desired_width(220.0).hint_text("z. B. Master 3.1 At BPM {bpm}"));
                        ui.end_row();
                        ui.label("Jeder Takt (Schlag 1)");
                        ui.add(egui::TextEdit::singleline(&mut o.bar_cmd).desired_width(220.0).hint_text("z. B. Go+ Sequence 2"));
                        ui.end_row();
                        ui.label("Jeder Schlag");
                        ui.add(egui::TextEdit::singleline(&mut o.beat_cmd).desired_width(220.0).hint_text("z. B. Go+ Sequence 1"));
                        ui.end_row();
                        ui.label("Fader = Musik-Stärke");
                        ui.add(egui::TextEdit::singleline(&mut o.level_fader).desired_width(220.0).hint_text("z. B. Page1/Fader201"))
                            .on_hover_text("Dieser Executor-Fader folgt der Stärke, mit der AutoLight gerade fährt (0–100).");
                        ui.end_row();
                    });
                    egui::CollapsingHeader::new("Befehle beim Wechsel in einen Songteil").id_salt("osc_sections").show(ui, |ui| {
                        egui::Grid::new("osc_ma_sections").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                            for sec in Section::SONG_ORDER {
                                let key = crate::osc::section_key(sec);
                                let mut text = o.section_cmds.get(&key).cloned().unwrap_or_default();
                                ui.label(sec.label());
                                if ui.add(egui::TextEdit::singleline(&mut text).desired_width(220.0).hint_text("z. B. Go Sequence 10")).changed() {
                                    if text.trim().is_empty() {
                                        o.section_cmds.remove(&key);
                                    } else {
                                        o.section_cmds.insert(key, text);
                                    }
                                }
                                ui.end_row();
                            }
                        });
                    });
                    let p = o.prefix.trim().trim_matches('/');
                    let cmd_addr = if p.is_empty() { "/cmd".to_string() } else { format!("/{p}/cmd") };
                    ui.small(format!("Jeder Befehl geht als Kommandozeile an {cmd_addr}. Platzhalter: {{bpm}}, {{bar}}, {{beat}}, {{section}}. Leere Felder senden nichts. In grandMA3: Menu › In & Out › OSC – eine Zeile mit der IP dieses Rechners und dem Port anlegen, Präfix wie hier, „Receive“ und „Receive Command“ einschalten, OSC aktivieren."));
                }
                crate::osc::OscMode::Generic => {
                    let p = o.prefix.trim().trim_matches('/');
                    let p = if p.is_empty() { String::new() } else { format!("/{p}") };
                    ui.small(format!(
                        "Sendet {p}/bpm (f), {p}/beat (i, 1–4, auf jeden Schlag), {p}/bar (i, auf jede Eins), {p}/section (s, z. B. drop) und {p}/level (f, 0–1). Für Resolume, TouchDesigner, QLC+, Chataigne und andere OSC-Empfänger."
                    ));
                }
            }
            if o.enabled {
                ui.label(&c.net.osc_status);
            }
        });
    });
}
