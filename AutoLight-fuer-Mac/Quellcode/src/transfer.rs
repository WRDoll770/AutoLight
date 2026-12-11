//! Carry on training on another computer (e.g. a Mac): one ZIP with the training songs and
//! answers, the AI model, the learned beat grid, the show, optionally the music files, and
//! AutoLight's own source code to build it there. The other computer takes it over with
//! "Von anderem Computer übernehmen" (what it had before is kept in a backup folder).

use crate::app::data_dir;
use crate::songs::SongLib;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use zip::write::SimpleFileOptions;
use zip::CompressionMethod;

include!(concat!(env!("OUT_DIR"), "/sources.rs"));

const DATA: &str = "AutoLight-Daten";
const MUSIC: &str = "Musik";
const SONGS: &str = "ki_songs.json";
const MODEL: &str = "ki_modell.json";
const GRID: &str = "ki_raster.json";
const ONE: &str = "ki_eins.json";
const SHOW: &str = "show.json";
const MANIFEST: &str = "inhalt.json";

pub const README: &str = "AutoLight – auf einem anderen Computer weitertrainieren
=======================================================

In dieser ZIP-Datei ist alles, was du brauchst:
  Quellcode/         AutoLight selbst (zum Bauen auf dem Mac oder einem anderen PC)
  AutoLight-Daten/   deine Trainings-Songs mit allen Korrekturen, das KI-Modell,
                     das gelernte Beat-Raster, deine Show und (falls mitgepackt) die Musik

Auf dem Mac (einmalig, ca. 10 Minuten)
--------------------------------------
1. Diese ZIP-Datei an einen festen Ort legen (z. B. Dokumente) und mit Doppelklick entpacken.
2. Das Programm „Terminal“ öffnen (Spotlight: Cmd+Leertaste, „Terminal“).
3. Apples Entwicklerwerkzeuge installieren (falls noch nicht da):
       xcode-select --install
4. Rust installieren (die Programmiersprache von AutoLight), dann das Terminal neu öffnen:
       curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
5. In den Quellcode-Ordner wechseln: „cd “ tippen (mit Leerzeichen), den Ordner „Quellcode“
   aus dem Finder ins Terminal ziehen, Enter drücken.
6. AutoLight bauen (beim ersten Mal ein paar Minuten):
       cargo build --release
7. AutoLight starten:
       ./target/release/autolight
   Der Mac fragt, ob das Terminal das Mikrofon benutzen darf: erlauben (sonst hört AutoLight
   nichts). Später startest du AutoLight wieder mit Schritt 5 und 7.

Training übernehmen
-------------------
8. In AutoLight: Tab „KI-Training“ → links „📥 Von anderem Computer übernehmen…“ → diese
   ZIP-Datei auswählen.
   Danach sind alle Songs mit deinen Korrekturen, das KI-Modell, das Beat-Raster und die Show
   da. Die Musik landet in deinem Benutzerordner unter AutoLight/Musik. Was vorher auf dem
   Mac war, liegt sicherheitshalber in AutoLight/Sicherung-….

Ohne Musik eingepackt? Dann kannst du trotzdem beschriften und trainieren (die Analyse ist
dabei). Nur Anhören, Klick-Metronom und neu Analysieren brauchen die Musikdatei – füge den
Song dafür auf dem Mac neu hinzu.

Zurück auf den Windows-PC: auf dem Mac „📦 Für anderen Computer einpacken…“, auf dem PC
„Von anderem Computer übernehmen…“.
";

/// One of the files AutoLight was built from, e.g. "assets/icon.png".
pub fn source(name: &str) -> Option<&'static [u8]> {
    SOURCES.iter().find(|(n, _)| *n == name).map(|(_, b)| *b)
}

/// A file of the trained AI that AutoLight ships with. It is what a computer starts with that
/// has no training of its own yet. The song ids in it are far above those of new songs, so
/// training a song here never replaces what came along.
pub fn starter(name: &str) -> Option<String> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(source("assets/ki-start.zip")?)).ok()?;
    let mut s = String::new();
    z.by_name(name).ok()?.read_to_string(&mut s).ok()?;
    Some(s)
}

/// A running export or import, watched by the window.
#[derive(Default)]
pub struct Job {
    pub import: bool,
    pub done: u64,
    pub total: u64,
    pub text: String,
    /// Ok(message) or Err(problem) when finished
    pub finished: Option<Result<String, String>>,
    /// an imported show, for the window to open
    pub show: Option<crate::model::Show>,
}

pub type JobRef = Arc<Mutex<Job>>;

fn job(j: &JobRef) -> std::sync::MutexGuard<'_, Job> {
    j.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Serialize, Deserialize, Default)]
struct Manifest {
    version: u32,
    from: String,
    songs: Vec<MusicEntry>,
}

#[derive(Serialize, Deserialize)]
struct MusicEntry {
    id: u64,
    original: String,
    /// where the music file is in the ZIP (under AutoLight-Daten/), if packed
    music: Option<String>,
}

/// The file name of a path written on any system (Windows paths read on a Mac, too).
pub fn file_name_of(p: &str) -> String {
    p.rsplit(['/', '\\']).find(|s| !s.is_empty()).unwrap_or(p).to_string()
}

/// A file name that is safe on Windows and macOS.
fn safe_name(s: &str) -> String {
    s.chars().map(|c| if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control() { '_' } else { c }).collect()
}

/// Bytes of music the songs need that is on this computer.
pub fn music_bytes(lib: &SongLib) -> u64 {
    lib.songs.iter().filter_map(|s| std::fs::metadata(&s.path).ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()
}

/// What goes into the ZIP, taken from the running program (so the newest answers are in it).
pub struct Snapshot {
    songs_json: String,
    model_json: String,
    grid_json: String,
    /// the beat-1 model, if there is one
    one_json: Option<String>,
    show_json: String,
    music: Vec<(u64, String)>,
}

impl Snapshot {
    pub fn take(lib: &SongLib, show: &crate::model::Show) -> Result<Snapshot, String> {
        let e = |e: serde_json::Error| e.to_string();
        Ok(Snapshot {
            songs_json: serde_json::to_string(lib).map_err(e)?,
            model_json: serde_json::to_string(&*crate::brain::lock_global()).map_err(e)?,
            grid_json: serde_json::to_string_pretty(&*crate::grid::lock_global()).map_err(e)?,
            one_json: crate::beatone::latest().map(|n| serde_json::to_string(&*n)).transpose().map_err(e)?,
            show_json: serde_json::to_string_pretty(show).map_err(e)?,
            music: lib.songs.iter().map(|s| (s.id, s.path.clone())).collect(),
        })
    }
}

/// Write the ZIP. `with_music` also packs the music files (stored as they are).
pub fn export(path: &Path, snap: Snapshot, with_music: bool, j: &JobRef) -> Result<String, String> {
    let tmp = path.with_extension("zip.part");
    let r = write_zip(&tmp, snap, with_music, j);
    match r {
        Ok(msg) => {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path).map_err(|e| format!("ZIP konnte nicht gespeichert werden: {e}"))?;
            Ok(msg)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn write_zip(path: &Path, snap: Snapshot, with_music: bool, j: &JobRef) -> Result<String, String> {
    let ze = |e: zip::result::ZipError| e.to_string();
    let ie = |e: std::io::Error| e.to_string();
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut z = zip::ZipWriter::new(std::io::BufWriter::new(file));
    let text = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored).large_file(true);

    // music first decided, so the manifest can say where each file is
    let mut manifest = Manifest { version: 1, from: std::env::consts::OS.into(), songs: vec![] };
    let mut music_files = vec![];
    let mut used = std::collections::HashSet::new();
    for (id, p) in &snap.music {
        let here = Path::new(p).is_file();
        let name = if with_music && here {
            let mut n = format!("{MUSIC}/{}", safe_name(&file_name_of(p)));
            if !used.insert(n.to_lowercase()) {
                n = format!("{MUSIC}/{id} - {}", safe_name(&file_name_of(p)));
                used.insert(n.to_lowercase());
            }
            music_files.push((PathBuf::from(p), n.clone()));
            Some(n)
        } else {
            None
        };
        manifest.songs.push(MusicEntry { id: *id, original: p.clone(), music: name });
    }
    let total: u64 = music_files.iter().filter_map(|(p, _)| std::fs::metadata(p).ok()).map(|m| m.len()).sum::<u64>()
        + (snap.songs_json.len() + snap.model_json.len()) as u64;
    {
        let mut g = job(j);
        g.total = total.max(1);
        g.text = "Training und Quellcode …".into();
    }

    z.start_file("LIES-MICH.txt", text).map_err(ze)?;
    z.write_all(README.as_bytes()).map_err(ie)?;
    for (name, bytes) in SOURCES {
        z.start_file(format!("Quellcode/{name}"), text).map_err(ze)?;
        z.write_all(bytes).map_err(ie)?;
    }
    for (name, body) in [
        (SONGS, &snap.songs_json),
        (MODEL, &snap.model_json),
        (GRID, &snap.grid_json),
        (SHOW, &snap.show_json),
        (MANIFEST, &serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?),
    ] {
        z.start_file(format!("{DATA}/{name}"), text).map_err(ze)?;
        z.write_all(body.as_bytes()).map_err(ie)?;
    }
    if let Some(body) = &snap.one_json {
        z.start_file(format!("{DATA}/{ONE}"), text).map_err(ze)?;
        z.write_all(body.as_bytes()).map_err(ie)?;
    }
    job(j).done = (snap.songs_json.len() + snap.model_json.len()) as u64;

    let mut buf = vec![0u8; 1 << 20];
    for (i, (src, name)) in music_files.iter().enumerate() {
        job(j).text = format!("Musik {}/{}: {}", i + 1, music_files.len(), file_name_of(&src.to_string_lossy()));
        let mut f = std::fs::File::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
        z.start_file(format!("{DATA}/{name}"), stored).map_err(ze)?;
        loop {
            let n = f.read(&mut buf).map_err(ie)?;
            if n == 0 {
                break;
            }
            z.write_all(&buf[..n]).map_err(ie)?;
            job(j).done += n as u64;
        }
    }
    z.finish().map_err(ze)?.flush().map_err(ie)?;
    let n_songs = manifest.songs.len();
    let missing = manifest.songs.iter().filter(|s| !Path::new(&s.original).is_file()).count();
    Ok(if with_music {
        format!(
            "Eingepackt: {n_songs} Songs, {} Musikdateien, KI-Modell, Raster, Show und Quellcode{}",
            music_files.len(),
            if missing > 0 { format!(" ({missing} Musikdateien waren hier nicht zu finden)") } else { String::new() }
        )
    } else {
        format!("Eingepackt: {n_songs} Songs (ohne Musik), KI-Modell, Raster, Show und Quellcode")
    })
}

/// What an import brought.
pub struct Imported {
    pub songs: SongLib,
    pub show: Option<crate::model::Show>,
    pub message: String,
}

/// Take over the training from a ZIP made by `export`. What was here before goes to a backup
/// folder; the music goes to `<data>/Musik` and the songs point to it.
pub fn import(path: &Path, j: &JobRef) -> Result<Imported, String> {
    import_into(path, &data_dir(), j)
}

fn import_into(path: &Path, dir: &Path, j: &JobRef) -> Result<Imported, String> {
    let ze = |e: zip::result::ZipError| e.to_string();
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut z = zip::ZipArchive::new(std::io::BufReader::new(file)).map_err(|e| format!("Keine gültige ZIP-Datei: {e}"))?;
    let read_text = |z: &mut zip::ZipArchive<std::io::BufReader<std::fs::File>>, name: &str| -> Result<Option<String>, String> {
        match z.by_name(&format!("{DATA}/{name}")) {
            Ok(mut f) => {
                let mut s = String::new();
                f.read_to_string(&mut s).map_err(|e| e.to_string())?;
                Ok(Some(s))
            }
            Err(zip::result::ZipError::FileNotFound) => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    };
    let songs_json = read_text(&mut z, SONGS)?.ok_or("Das ist keine AutoLight-Trainings-ZIP (ki_songs.json fehlt).")?;
    let mut lib: SongLib = serde_json::from_str(&songs_json).map_err(|e| format!("ki_songs.json unlesbar: {e}"))?;
    let model_json = read_text(&mut z, MODEL)?;
    if let Some(m) = &model_json {
        serde_json::from_str::<serde_json::Value>(m).map_err(|e| format!("ki_modell.json unlesbar: {e}"))?;
    }
    let grid_json = read_text(&mut z, GRID)?;
    let grid = match &grid_json {
        Some(g) => Some(serde_json::from_str::<crate::grid::GridModel>(g).map_err(|e| format!("ki_raster.json unlesbar: {e}"))?),
        None => None,
    };
    // not in ZIPs from older versions
    let one = match read_text(&mut z, ONE)? {
        Some(o) => Some((serde_json::from_str::<crate::beatone::OneNet>(&o).map_err(|e| format!("{ONE} unlesbar: {e}"))?, o)),
        None => None,
    };
    let show_json = read_text(&mut z, SHOW)?;
    let manifest: Manifest = read_text(&mut z, MANIFEST)?.and_then(|m| serde_json::from_str(&m).ok()).unwrap_or_default();

    // back up what is here now
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let backup = dir.join(format!("Sicherung-{stamp}"));
    let mut backed = 0;
    for name in [SONGS, MODEL, GRID, ONE, SHOW] {
        let p = dir.join(name);
        if p.is_file() {
            std::fs::create_dir_all(&backup).map_err(|e| e.to_string())?;
            std::fs::copy(&p, backup.join(name)).map_err(|e| format!("Sicherung von {name}: {e}"))?;
            backed += 1;
        }
    }

    // the music
    let music_dir = dir.join(MUSIC);
    let entries: Vec<(usize, String, u64)> = (0..z.len())
        .filter_map(|i| {
            let f = z.by_index(i).ok()?;
            let name = f.name().ok()?.to_string();
            let rel = name.strip_prefix(&format!("{DATA}/"))?.to_string();
            (rel.starts_with(&format!("{MUSIC}/")) && !f.is_dir()).then(|| (i, rel, f.size()))
        })
        .collect();
    {
        let mut g = job(j);
        g.total = entries.iter().map(|e| e.2).sum::<u64>().max(1);
        g.done = 0;
    }
    let mut placed = std::collections::HashMap::new();
    let mut buf = vec![0u8; 1 << 20];
    for (n, (i, rel, size)) in entries.iter().enumerate() {
        // only the file name: nothing may land outside the music folder
        let fname = safe_name(&file_name_of(rel));
        if fname.is_empty() || fname == "." || fname == ".." {
            continue;
        }
        let dest = music_dir.join(&fname);
        job(j).text = format!("Musik {}/{}: {fname}", n + 1, entries.len());
        if dest.metadata().map(|m| m.len() == *size).unwrap_or(false) {
            job(j).done += size;
        } else {
            std::fs::create_dir_all(&music_dir).map_err(|e| e.to_string())?;
            let mut f = z.by_index(*i).map_err(ze)?;
            let part = dest.with_extension("part");
            let mut out = std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
            loop {
                let k = f.read(&mut buf).map_err(|e| e.to_string())?;
                if k == 0 {
                    break;
                }
                out.write_all(&buf[..k]).map_err(|e| e.to_string())?;
                job(j).done += k as u64;
            }
            drop(out);
            std::fs::rename(&part, &dest).map_err(|e| e.to_string())?;
        }
        placed.insert(rel.clone(), dest);
    }
    // point the songs at their music on this computer
    let mut linked = 0;
    let mut missing = 0;
    for s in &mut lib.songs {
        let packed = manifest.songs.iter().find(|m| m.id == s.id).and_then(|m| m.music.as_ref()).and_then(|m| placed.get(m));
        if let Some(p) = packed {
            s.path = p.to_string_lossy().to_string();
            linked += 1;
        } else if !Path::new(&s.path).is_file() {
            // brought over by hand into the music folder?
            let guess = music_dir.join(safe_name(&file_name_of(&s.path)));
            if guess.is_file() {
                s.path = guess.to_string_lossy().to_string();
                linked += 1;
            } else {
                missing += 1;
            }
        }
        // a song half analysed there is analysed again here
        if matches!(s.status, crate::songs::SongStatus::Analysing(_)) {
            s.status = crate::songs::SongStatus::Waiting;
        }
    }
    lib.next_id = lib.next_id.max(lib.songs.iter().map(|s| s.id).max().unwrap_or(0) + 1);

    // write the data and load it into the running program
    job(j).text = "KI-Modell und Songs übernehmen …".into();
    let write = |name: &str, body: &str| std::fs::write(dir.join(name), body).map_err(|e| format!("{name}: {e}"));
    write(SONGS, &serde_json::to_string(&lib).map_err(|e| e.to_string())?)?;
    if let Some(m) = &model_json {
        // under the model's lock, so nothing saves the old one over it meanwhile
        let mut b = crate::brain::lock_global();
        write(MODEL, m)?;
        if dir == data_dir() {
            *b = crate::brain::Brain::load(&dir.join(MODEL));
        }
    }
    if let (Some(g), Some(model)) = (&grid_json, grid) {
        write(GRID, g)?;
        if dir == data_dir() {
            *crate::grid::lock_global() = model;
        }
    }
    if let Some((net, o)) = one {
        write(ONE, &o)?;
        if dir == data_dir() {
            crate::beatone::set(net);
        }
    }
    let show = match &show_json {
        Some(s) => {
            write(SHOW, s)?;
            crate::app::load_show(&dir.join(SHOW)).ok()
        }
        None => None,
    };
    let message = format!(
        "Übernommen: {} Songs{}, KI-Modell, Raster{}{}",
        lib.songs.len(),
        if linked > 0 { format!(" ({linked} mit Musik)") } else { String::new() },
        if show.is_some() { ", Show" } else { "" },
        if backed > 0 { format!(" · das Bisherige liegt in {}", backup.display()) } else { String::new() }
    ) + &if missing > 0 { format!(" · {missing} Songs ohne Musikdatei: beschriften und trainieren geht, anhören nicht") } else { String::new() };
    Ok(Imported { songs: lib, show, message })
}

/// After an import: put back the songs that were here before and did not come with the ZIP
/// (same music file = same song), under new ids. Returns how many came back.
pub fn keep_songs(lib: &mut SongLib, old: SongLib) -> usize {
    let mut kept = 0;
    for mut s in old.songs {
        if lib.songs.iter().any(|x| x.path == s.path) {
            continue;
        }
        s.id = lib.next_id.max(lib.songs.iter().map(|x| x.id).max().unwrap_or(0) + 1);
        lib.next_id = s.id + 1;
        if matches!(s.status, crate::songs::SongStatus::Analysing(_)) {
            s.status = crate::songs::SongStatus::Waiting;
        }
        lib.songs.push(s);
        kept += 1;
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::songs::{Song, SongStatus};

    #[test]
    fn songs_from_before_stay_after_import() {
        let mut lib = SongLib::default();
        lib.add(Path::new("/a/one.mp3"));
        lib.add(Path::new("/a/two.mp3"));
        let mut old = SongLib::default();
        old.add(Path::new("/a/two.mp3"));
        old.add(Path::new("/b/three.mp3"));
        assert_eq!(keep_songs(&mut lib, old), 1);
        assert_eq!(lib.songs.len(), 3);
        let three = lib.songs.iter().find(|s| s.path.ends_with("three.mp3")).unwrap();
        assert_eq!(three.id, 3);
        assert_eq!(lib.next_id, 4);
    }

    #[test]
    fn windows_paths_on_any_system() {
        assert_eq!(file_name_of(r"C:\Users\x\Music\Song [Mix].flac"), "Song [Mix].flac");
        assert_eq!(file_name_of("/Users/x/AutoLight/Musik/a.mp3"), "a.mp3");
        assert_eq!(safe_name("a:b?.flac"), "a_b_.flac");
    }

    #[test]
    fn source_code_is_inside() {
        let names: Vec<&str> = SOURCES.iter().map(|(n, _)| *n).collect();
        for need in [
            "Cargo.toml",
            "Cargo.lock",
            "build.rs",
            "src/main.rs",
            "src/transfer.rs",
            "assets/icon.png",
            "assets/icon.ico",
            "assets/ki-start.zip",
            "CHANGELOG.md",
            "docs/ERWEITERUNGEN.md",
        ] {
            assert!(names.contains(&need), "{need} missing from {names:?}");
        }
    }

    /// The trained AI that comes along is complete, and new songs don't replace what it knows.
    #[test]
    fn starter_is_trained() {
        let mut b = crate::brain::Brain::starter().expect("ki_modell.json");
        assert!(b.ready() && b.data.len() > 10_000, "{}", b.data.len());
        assert!(b.data.iter().all(|e| e.src == 0 || e.src > 1_000_000));
        let n = b.data.len();
        b.teach_song(1, &[([0.5; crate::brain::NF], crate::model::Section::Drop)], false);
        assert_eq!(b.data.len(), n + 1);
        let g = crate::grid::GridModel::starter().expect("ki_raster.json");
        assert!(g.shipped && g.songs > 10);
        assert!(serde_json::from_str::<crate::beatone::OneNet>(&starter(ONE).unwrap()).unwrap().songs > 10);
    }

    /// Pack two songs (one with music, one whose music is gone) and unpack them into another
    /// folder: answers, model, show and music arrive, the song points at the unpacked music.
    #[test]
    fn pack_and_unpack() {
        crate::brain::set_read_only();
        let base = std::env::temp_dir().join(format!("autolight_transfer_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let music = base.join("Mein Lied.wav");
        std::fs::write(&music, vec![7u8; 300_000]).unwrap();
        let mut lib = SongLib::default();
        let mut a = Song::new(1, &music);
        a.status = SongStatus::Ready;
        a.bar_times = vec![0.0, 2.0];
        a.bar_auto = vec![crate::model::Section::Groove; 2];
        a.bar_set = vec![crate::model::Section::Drop; 2];
        let b = Song::new(2, Path::new(r"C:\gibt\es\nicht\Weg.flac"));
        lib.songs = vec![a, b];
        lib.next_id = 3;
        let mut show = crate::library::demo_show();
        show.name = "Meine Show".into();
        let zip = base.join("mit.zip");
        let j: JobRef = Default::default();
        let msg = export(&zip, Snapshot::take(&lib, &show).unwrap(), true, &j).unwrap();
        assert!(msg.contains("2 Songs"), "{msg}");
        assert!(job(&j).done >= 300_000);

        // the beat-1 model travels too
        let one = starter(ONE).unwrap();
        let mut snap = Snapshot::take(&lib, &show).unwrap();
        snap.one_json = Some(one.clone());
        export(&zip, snap, true, &j).unwrap();

        let other = base.join("mac");
        let got = import_into(&zip, &other, &j).unwrap();
        assert_eq!(got.songs.songs.len(), 2);
        let s1 = &got.songs.songs[0];
        assert_eq!(s1.bar_set, vec![crate::model::Section::Drop; 2]);
        assert_eq!(Path::new(&s1.path), other.join(MUSIC).join("Mein Lied.wav"));
        assert_eq!(std::fs::read(&s1.path).unwrap().len(), 300_000);
        assert!(got.message.contains("1 Songs ohne Musikdatei"), "{}", got.message);
        assert_eq!(got.show.unwrap().name, "Meine Show");
        for f in [SONGS, MODEL, GRID, SHOW] {
            assert!(other.join(f).is_file(), "{f}");
        }
        assert_eq!(std::fs::read_to_string(other.join(ONE)).unwrap(), one);
        // a second import keeps a backup of the first
        import_into(&zip, &other, &j).unwrap();
        assert!(std::fs::read_dir(&other).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with("Sicherung-")));
        // not a training ZIP
        let bad = base.join("bad.zip");
        let mut zw = zip::ZipWriter::new(std::fs::File::create(&bad).unwrap());
        zw.start_file("x.txt", SimpleFileOptions::default()).unwrap();
        zw.write_all(b"x").unwrap();
        zw.finish().unwrap();
        assert!(import_into(&bad, &base.join("leer"), &j).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }
}
