#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! AutoLight – automatic, music-driven light show for DMX fixtures (Art-Net / sACN).

mod app;
mod audio;
mod beatone;
mod brain;
mod engine;
mod gdtf;
mod grid;
mod library;
mod math;
mod mcp;
mod model;
mod mvr;
mod output;
mod songs;
mod state;
mod train_mcp;
mod transfer;
mod view3d;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// The icon of the window (taskbar, Dock). The one for macOS has the margin icons have there.
fn window_icon() -> Option<eframe::egui::IconData> {
    let name = if cfg!(target_os = "macos") { "assets/icon-mac.png" } else { "assets/icon.png" };
    eframe::icon_data::from_png_bytes(transfer::source(name)?).ok()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut screenshot: Option<PathBuf> = None;
    let mut stdio = false;
    let mut tab: Option<String> = None;
    let mut port: u16 = 3917;
    let mut pack: Option<PathBuf> = None;
    let mut unpack: Option<PathBuf> = None;
    let mut beat_export: Option<PathBuf> = None;
    let mut beat_cv = false;
    let mut with_music = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--screenshot" if i + 1 < args.len() => {
                screenshot = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--tab" if i + 1 < args.len() => {
                tab = Some(args[i + 1].clone());
                i += 1;
            }
            "--mcp-stdio" => stdio = true,
            "--pack" if i + 1 < args.len() => {
                pack = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--beat-export" if i + 1 < args.len() => {
                beat_export = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--beat-cv" => beat_cv = true,
            "--import" if i + 1 < args.len() => {
                unpack = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--with-music" => with_music = true,
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(3917);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    if stdio {
        mcp::stdio_bridge(port);
        return;
    }
    // `autolight --pack <zip> [--with-music]`: pack the training for another computer, no window
    if let Some(zip) = pack {
        let lib = songs::SongLib::load();
        let show = app::load_show(&app::default_show_path()).unwrap_or_else(|_| library::demo_show());
        let job: transfer::JobRef = Default::default();
        let r = transfer::Snapshot::take(&lib, &show).and_then(|snap| transfer::export(&zip, snap, with_music, &job));
        let log = zip.with_extension("txt");
        match r {
            Ok(msg) => {
                let _ = std::fs::write(&log, &msg);
                println!("{msg}");
            }
            Err(e) => {
                let _ = std::fs::write(&log, format!("Fehler: {e}"));
                eprintln!("Fehler: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // `autolight --beat-export <json>`: analyse every song with a confirmed grid and write what was
    // heard on each beat, for working on the beat-1 recognition. Changes nothing.
    if let Some(out) = beat_export {
        brain::set_read_only();
        match songs::export_beats(&out) {
            Ok(n) => println!("{n} Songs nach {} geschrieben", out.display()),
            Err(e) => {
                eprintln!("Fehler: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // `autolight --beat-cv`: how well beat 1 is found live, with and without the learned model
    if beat_cv {
        brain::set_read_only();
        match songs::beat_cv() {
            Ok(msg) => println!("{msg}"),
            Err(e) => {
                eprintln!("Fehler: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // `autolight --import <zip>`: take over the training from another computer, no window.
    // Unlike the menu, the songs that were here before stay (the window must be closed).
    if let Some(zip) = unpack {
        let old = songs::SongLib::load();
        let job: transfer::JobRef = Default::default();
        match transfer::import(&zip, &job) {
            Ok(mut got) => {
                let kept = transfer::keep_songs(&mut got.songs, old);
                got.songs.save();
                println!("{}{}", got.message, if kept > 0 { format!(" · {kept} Songs von hier behalten") } else { String::new() });
            }
            Err(e) => {
                eprintln!("Fehler: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // In screenshot mode: demo show, nothing saved, no network output, no MCP server.
    let shot = screenshot.is_some();
    let show = if shot {
        library::demo_show()
    } else {
        app::load_show(&app::default_show_path()).unwrap_or_else(|_| library::demo_show())
    };
    let mcp_enabled = show.mcp_enabled && !shot;
    let mcp_port = show.mcp_port;
    let mut core = state::Core::new(show);
    // screenshot preview of the node list: an 8-port node answering with two bind indexes
    let preview_nodes = shot && std::env::var("AL_PREVIEW_NODES").is_ok();
    if shot {
        // nothing the preview does may change the person's own AI model or training songs
        brain::set_read_only();
        core.output_enabled = false;
        core.control.intensity = 0.8;
        core.songs = songs::demo_library();
    } else {
        core.songs = songs::SongLib::load();
    }
    if preview_nodes {
        for (bind, sw) in [(1u8, [0u8, 1, 2, 3]), (2, [4, 5, 6, 7])] {
            let raw = output::fake_poll_reply([10, 168, 1, 201], "ArtNet To DMX-8", bind, 0, 0, sw);
            if let Some(r) = output::parse_poll_reply(&raw) {
                output::merge_reply(&mut core.net.nodes, r, true);
            }
        }
    }
    let shared = Arc::new(Mutex::new(core));

    engine::spawn(shared.clone());
    audio::spawn(shared.clone());
    songs::ensure_worker(&shared);
    if !preview_nodes {
        output::spawn(shared.clone());
    }
    if mcp_enabled {
        mcp::start_server(shared.clone(), mcp_port);
    }

    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_title("AutoLight")
        .with_inner_size([1500.0, 920.0])
        .with_min_inner_size([1000.0, 640.0]);
    if let Some(icon) = window_icon() {
        viewport = viewport.with_icon(icon);
    }
    if shot {
        viewport = viewport.with_active(false);
        #[cfg(target_os = "windows")]
        {
            viewport = viewport.with_window_level(eframe::egui::WindowLevel::AlwaysOnBottom);
        }
    }
    let mut options = eframe::NativeOptions { viewport, ..Default::default() };
    if shot {
        options.run_and_return = true;
        #[cfg(target_os = "macos")]
        {
            options.event_loop_builder = Some(Box::new(|b| {
                use winit::platform::macos::EventLoopBuilderExtMacOS;
                b.with_activate_ignoring_other_apps(false);
            }));
        }
    }

    let sh = shared.clone();
    let result = eframe::run_native(
        "AutoLight",
        options,
        Box::new(move |cc| {
            let mut a = app::AutoLightApp::new(cc, sh, screenshot, !shot, mcp_enabled);
            if let Some(t) = &tab {
                a.set_tab(t);
            }
            Ok(Box::new(a))
        }),
    );
    if let Err(e) = result {
        eprintln!("AutoLight konnte nicht starten: {e}");
    }
}
