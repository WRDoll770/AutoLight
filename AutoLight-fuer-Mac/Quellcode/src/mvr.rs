//! MVR ("My Virtual Rig", the GDTF sister format): exchange a whole rig – fixtures with
//! position, rotation, patch and their GDTF files, plus focus points – with consoles and
//! visualizers (grandMA3, Vectorworks, Capture, Depence, …).
//!
//! An .mvr file is a ZIP with `GeneralSceneDescription.xml` and the GDTF files it uses.
//! MVR coordinates: millimetres, Z up, Y away from the audience. AutoLight: metres, Y up,
//! Z towards the audience. A GDTF fixture with an identity matrix hangs with its beam down.

use crate::math::{M3, V3};
use crate::model::*;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;
use zip::write::SimpleFileOptions;

/// MVR axes -> AutoLight axes: (x, y, z) -> (x, z, -y).
fn c_mat() -> M3 {
    M3([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
}

/// A 4x3 MVR transform: rotation (columns = local axes) and offset in mm.
#[derive(Clone, Copy, Debug)]
struct Xf {
    r: M3,
    o: V3,
}

impl Xf {
    fn identity() -> Xf {
        Xf { r: M3::identity(), o: V3::default() }
    }
    fn then(&self, local: &Xf) -> Xf {
        Xf { r: self.r.mul(&local.r), o: self.r.apply(local.o) + self.o }
    }
}

/// "{u1,u2,u3}{v1,v2,v3}{w1,w2,w3}{o1,o2,o3}"
fn parse_matrix(s: &str) -> Option<Xf> {
    let nums: Vec<f32> = s
        .split(|c: char| c == '{' || c == '}' || c == ',' || c.is_whitespace())
        .filter(|x| !x.is_empty())
        .map(|x| x.parse::<f32>())
        .collect::<Result<_, _>>()
        .ok()?;
    if nums.len() != 12 {
        return None;
    }
    let col = |k: usize| V3::new(nums[3 * k], nums[3 * k + 1], nums[3 * k + 2]);
    // drop any scale: only rotation and position matter here
    let (u, v, w) = (col(0).norm(), col(1).norm(), col(2).norm());
    Some(Xf { r: M3([[u.x, v.x, w.x], [u.y, v.y, w.y], [u.z, v.z, w.z]]), o: col(3) })
}

fn fmt_matrix(x: &Xf) -> String {
    let m = &x.r.0;
    let f = |v: f32| {
        let v = if v.abs() < 1e-6 { 0.0 } else { v };
        let s = format!("{v:.6}");
        let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
        if s == "-0" { "0".into() } else { s }
    };
    format!(
        "{{{},{},{}}}{{{},{},{}}}{{{},{},{}}}{{{},{},{}}}",
        f(m[0][0]),
        f(m[1][0]),
        f(m[2][0]),
        f(m[0][1]),
        f(m[1][1]),
        f(m[2][1]),
        f(m[0][2]),
        f(m[1][2]),
        f(m[2][2]),
        f(x.o.x),
        f(x.o.y),
        f(x.o.z)
    )
}

/// Split a rotation into AutoLight's yaw / pitch / roll (R = Ry · Rx · Rz), degrees.
fn to_euler(r: &M3) -> [f32; 3] {
    let m = &r.0;
    let deg = 180.0 / std::f32::consts::PI;
    let sb = (-m[1][2]).clamp(-1.0, 1.0);
    let b = sb.asin();
    let (a, c) = if sb.abs() > 0.9999 { ((-m[2][0]).atan2(m[0][0]), 0.0) } else { (m[0][2].atan2(m[2][2]), m[1][0].atan2(m[1][1])) };
    let tidy = |v: f32| {
        let v = (v * deg * 100.0).round() / 100.0;
        if v <= -180.0 { v + 360.0 } else if v == -0.0 { 0.0 } else { v }
    };
    [tidy(a), tidy(b), tidy(c)]
}

/// AutoLight fixture -> MVR transform.
fn fixture_xf(f: &Fixture) -> Xf {
    let c = c_mat();
    let w = f.rotation().mul(&M3::rot_z(std::f32::consts::PI));
    let r = c.transpose().mul(&w).mul(&c);
    Xf { r, o: c.transpose().apply(V3::from_arr(f.pos)) * 1000.0 }
}

/// MVR transform -> AutoLight position, rotation and mounting.
fn from_xf(x: &Xf) -> ([f32; 3], [f32; 3], bool) {
    let c = c_mat();
    let w = c.mul(&x.r).mul(&c.transpose());
    let p = c.apply(x.o) * 0.001;
    let beam = w.apply(V3::new(0.0, -1.0, 0.0));
    let hanging = beam.y <= 0.0;
    let base = if hanging { w } else { w.mul(&M3::rot_z(std::f32::consts::PI)) };
    let round = |v: f32| (v * 1000.0).round() / 1000.0;
    ([round(p.x), round(p.y), round(p.z)], to_euler(&base), hanging)
}

// ---------------------------------------------------------------------------
// Import

pub struct Imported {
    pub fixtures: Vec<u64>,
    pub message: String,
}

struct RawFixture {
    name: String,
    spec: String,
    mode: String,
    address: Option<(u32, u16)>,
    xf: Xf,
    fid: String,
}

struct RawPoint {
    name: String,
    xf: Xf,
}

fn child_text<'a>(n: roxmltree::Node<'a, 'a>, tag: &str) -> Option<&'a str> {
    n.children().find(|c| c.has_tag_name(tag)).and_then(|c| c.text()).map(|t| t.trim())
}

fn parse_address(s: &str) -> Option<(u32, u16)> {
    let s = s.trim();
    if let Some((u, a)) = s.split_once('.') {
        let u: u32 = u.trim().parse().ok()?;
        let a: u16 = a.trim().parse().ok()?;
        return Some((u.max(1), a.clamp(1, 512)));
    }
    let n: u32 = s.parse().ok()?;
    let n = n.max(1);
    Some(((n - 1) / 512 + 1, ((n - 1) % 512 + 1) as u16))
}

fn walk(node: roxmltree::Node, parent: &Xf, fixtures: &mut Vec<RawFixture>, points: &mut Vec<RawPoint>, others: &mut usize) {
    for obj in node.children().filter(|n| n.is_element()) {
        let local = child_text(obj, "Matrix").and_then(parse_matrix).unwrap_or_else(Xf::identity);
        let xf = parent.then(&local);
        match obj.tag_name().name() {
            "Fixture" => {
                let address = obj
                    .children()
                    .find(|c| c.has_tag_name("Addresses"))
                    .and_then(|a| a.children().find(|c| c.has_tag_name("Address")))
                    .and_then(|a| a.text())
                    .and_then(parse_address);
                fixtures.push(RawFixture {
                    name: obj.attribute("name").unwrap_or("").trim().to_string(),
                    spec: child_text(obj, "GDTFSpec").unwrap_or("").to_string(),
                    mode: child_text(obj, "GDTFMode").unwrap_or("").to_string(),
                    address,
                    xf,
                    fid: child_text(obj, "FixtureID").unwrap_or("").to_string(),
                });
            }
            "FocusPoint" => points.push(RawPoint { name: obj.attribute("name").unwrap_or("Fokuspunkt").trim().to_string(), xf }),
            "ChildList" => {}
            _ => *others += 1,
        }
        if let Some(cl) = obj.children().find(|c| c.has_tag_name("ChildList")) {
            walk(cl, &xf, fixtures, points, others);
        }
    }
}

fn base_name(s: &str) -> String {
    let s = s.rsplit(['/', '\\']).next().unwrap_or(s);
    s.strip_suffix(".gdtf").or_else(|| s.strip_suffix(".GDTF")).unwrap_or(s).to_string()
}

/// Read an .mvr file into the show. `replace` removes the current fixtures first; focus points
/// are added (or moved, if one with that name exists). GDTF files from the MVR are kept in
/// `gdtf_dir`, so a later export can include them again.
pub fn import(path: &Path, show: &mut Show, replace: bool, gdtf_dir: &Path) -> Result<Imported, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Datei kann nicht gelesen werden: {e}"))?;
    import_bytes(&bytes, show, replace, gdtf_dir)
}

pub fn import_bytes(bytes: &[u8], show: &mut Show, replace: bool, gdtf_dir: &Path) -> Result<Imported, String> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| format!("Keine gültige MVR-Datei (ZIP): {e}"))?;
    let names: Vec<String> = zip.file_names().filter_map(|s| s.ok().map(|s| s.to_string())).collect();
    let desc = names
        .iter()
        .find(|n| n.rsplit('/').next().map(|b| b.eq_ignore_ascii_case("GeneralSceneDescription.xml")).unwrap_or(false))
        .cloned()
        .ok_or("GeneralSceneDescription.xml fehlt in der MVR-Datei")?;
    let mut xml = String::new();
    zip.by_name(&desc).map_err(|e| e.to_string())?.read_to_string(&mut xml).map_err(|e| format!("Beschreibung unlesbar: {e}"))?;
    let xml = xml.trim_start_matches('\u{feff}');
    let doc = roxmltree::Document::parse(xml).map_err(|e| format!("XML-Fehler: {e}"))?;
    let mut raw = vec![];
    let mut raw_points = vec![];
    let mut others = 0usize;
    let layers = doc.descendants().filter(|n| n.has_tag_name("Layer"));
    for layer in layers {
        let lx = child_text(layer, "Matrix").and_then(parse_matrix).unwrap_or_else(Xf::identity);
        if let Some(cl) = layer.children().find(|c| c.has_tag_name("ChildList")) {
            walk(cl, &lx, &mut raw, &mut raw_points, &mut others);
        }
    }
    if raw.is_empty() && raw_points.is_empty() {
        return Err("Die MVR-Datei enthält keine Lampen".into());
    }

    // fixture types: from the GDTF files inside, else known ones, else a built-in stand-in
    let builtins = crate::library::builtin_types();
    let mut type_of: HashMap<String, String> = HashMap::new();
    let mut notes: Vec<String> = vec![];
    let mut new_types = 0;
    let mut stand_ins: Vec<String> = vec![];
    let mut specs: Vec<String> = raw.iter().map(|r| r.spec.clone()).collect();
    specs.sort();
    specs.dedup();
    for spec in specs {
        let file = if spec.to_ascii_lowercase().ends_with(".gdtf") { spec.clone() } else { format!("{spec}.gdtf") };
        let entry = names.iter().find(|n| n.rsplit('/').next().map(|b| b.eq_ignore_ascii_case(&file)).unwrap_or(false)).cloned();
        let mut found: Option<String> = None;
        if let Some(entry) = entry {
            let mut data = vec![];
            zip.by_name(&entry).map_err(|e| e.to_string())?.read_to_end(&mut data).map_err(|e| e.to_string())?;
            match crate::gdtf::load_gdtf_bytes(&data) {
                Ok(mut t) => {
                    if let Some(b) = builtins.iter().find(|b| b.display() == t.display()) {
                        // a file AutoLight wrote for one of its built-in types
                        found = Some(b.id.clone());
                    } else {
                        let _ = std::fs::create_dir_all(gdtf_dir);
                        let dest = gdtf_dir.join(&file);
                        if std::fs::write(&dest, &data).is_ok() {
                            t.source_file = Some(dest.display().to_string());
                        }
                        let id = t.id.clone();
                        if !show.types.iter().any(|x| x.id == id) {
                            new_types += 1;
                        }
                        show.types.retain(|x| x.id != id);
                        show.types.push(t);
                        found = Some(id);
                    }
                }
                Err(e) => notes.push(format!("{file}: {e}")),
            }
        }
        if found.is_none() {
            let b = base_name(&spec);
            found = show
                .types
                .iter()
                .find(|t| {
                    t.source_file.as_deref().map(|s| base_name(s).eq_ignore_ascii_case(&b)).unwrap_or(false)
                        || b.to_lowercase().starts_with(&format!("{}@{}", t.manufacturer, t.name).to_lowercase())
                        || t.display().eq_ignore_ascii_case(&b)
                })
                .map(|t| t.id.clone());
        }
        let id = match found {
            Some(id) => id,
            None => {
                let l = spec.to_lowercase();
                let id = if l.contains("strobe") || l.contains("blinder") {
                    "builtin:strobe"
                } else if l.contains("wash") && !l.contains("par") {
                    "builtin:moving-wash"
                } else if l.contains("spot") || l.contains("beam") || l.contains("profile") || l.contains("moving") || l.contains("hybrid") {
                    "builtin:moving-spot"
                } else {
                    "builtin:led-par-rgbw"
                };
                stand_ins.push(format!("{} → {}", if spec.is_empty() { "(ohne GDTF)".into() } else { base_name(&spec) }, builtins.iter().find(|b| b.id == id).map(|b| b.name.clone()).unwrap_or_default()));
                for t in &builtins {
                    if t.id == id && !show.types.iter().any(|x| x.id == id) {
                        show.types.push(t.clone());
                    }
                }
                id.to_string()
            }
        };
        type_of.insert(spec, id);
    }

    if replace {
        show.fixtures.clear();
    }
    let mut ids = vec![];
    for r in raw {
        let tid = type_of.get(&r.spec).cloned().unwrap_or_else(|| "builtin:led-par-rgbw".into());
        let ty = show.ty(&tid).cloned();
        let mode = ty.as_ref().and_then(|t| t.modes.iter().position(|m| m.name.eq_ignore_ascii_case(&r.mode))).unwrap_or(0);
        let fp = ty.as_ref().and_then(|t| t.modes.get(mode)).map(|m| m.footprint).unwrap_or(1);
        let (universe, address) = match r.address {
            Some(a) => a,
            None => show.next_free(1, fp),
        };
        let (pos, rot, hanging) = from_xf(&r.xf);
        let name = if !r.name.is_empty() {
            r.name
        } else {
            let short = ty.as_ref().map(|t| t.short_name.clone()).unwrap_or_else(|| "Lampe".into());
            if r.fid.is_empty() { format!("{} {}", short, ids.len() + 1) } else { format!("{short} {}", r.fid) }
        };
        let id = show.new_id();
        show.fixtures.push(Fixture { id, name, type_id: tid, mode, universe, address, pos, rot, hanging, calib: vec![] });
        ids.push(id);
    }
    let mut new_points = 0;
    for p in raw_points {
        let (pos, _, _) = from_xf(&p.xf);
        match show.points.iter_mut().find(|x| x.name == p.name) {
            Some(x) => x.pos = pos,
            None => {
                let id = show.new_id();
                show.points.push(RefPoint { id, name: p.name, pos });
                new_points += 1;
            }
        }
    }
    let mut msg = format!("MVR: {} Lampen {}", ids.len(), if replace { "übernommen (alte ersetzt)" } else { "hinzugefügt" });
    if new_types > 0 {
        msg += &format!(", {new_types} neue Lampentypen aus GDTF");
    }
    if new_points > 0 {
        msg += &format!(", {new_points} Fokuspunkte als Bezugspunkte");
    }
    if !stand_ins.is_empty() {
        msg += &format!(" · ohne GDTF-Datei, ersetzt durch eingebaute Typen: {}", stand_ins.join(", "));
    }
    if others > 0 {
        msg += &format!(" · {others} andere Objekte (Traversen, Deko …) übersprungen");
    }
    if !notes.is_empty() {
        msg += &format!(" · {}", notes.join(" · "));
    }
    let conflicts = show.conflicts().len();
    if conflicts > 0 {
        msg += &format!(" · Achtung: {conflicts} Adress-Überschneidungen (Seite „Geräte & Patch“)");
    }
    Ok(Imported { fixtures: ids, message: msg })
}

// ---------------------------------------------------------------------------
// Export

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn hash_str(s: &str) -> u64 {
    s.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01B3))
}

/// A stable UUID (version 4 layout) from a text key, so re-exports keep the same ids.
fn uuid(key: &str) -> String {
    let a = splitmix(hash_str(key));
    let b = splitmix(a ^ 0x5151_5151);
    let a = (a & 0xFFFF_FFFF_FFFF_0FFF) | 0x4000;
    let b = (b & 0x3FFF_FFFF_FFFF_FFFF) | 0x8000_0000_0000_0000;
    format!("{:08X}-{:04X}-{:04X}-{:04X}-{:012X}", a >> 32, (a >> 16) & 0xFFFF, a & 0xFFFF, b >> 48, b & 0xFFFF_FFFF_FFFF)
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&apos;")
}

/// GDTF Name: no . , ! $ & ? [ ] \ ^ { } ~ |
fn gname(s: &str) -> String {
    let t: String = s.chars().map(|c| if ".,!$&?[]\\^{}~|".contains(c) { '-' } else { c }).collect();
    if t.trim().is_empty() { "Unbenannt".into() } else { t.trim().to_string() }
}

fn file_safe(s: &str) -> String {
    s.chars().map(|c| if c.is_alphanumeric() || " -_()".contains(c) { c } else { '_' }).collect::<String>().trim().to_string()
}

/// File name of a type inside the MVR.
fn spec_name(t: &FixtureType) -> String {
    if let Some(src) = t.source_file.as_deref().filter(|p| Path::new(p).is_file()) {
        if let Some(n) = Path::new(src).file_name() {
            return n.to_string_lossy().to_string();
        }
    }
    format!("{}@{}@AutoLight.gdtf", file_safe(&t.manufacturer), file_safe(&t.name))
}

/// Write the rig as an .mvr file. GDTF files that were imported are included as they are; for
/// built-in types AutoLight writes a GDTF file of its own.
pub fn export(show: &Show, path: &Path) -> Result<String, String> {
    let bytes = export_bytes(show)?;
    std::fs::write(path, bytes).map_err(|e| format!("Speichern fehlgeschlagen: {e}"))?;
    let used: Vec<&FixtureType> = used_types(show);
    let own = used.iter().filter(|t| !t.source_file.as_deref().map(|p| Path::new(p).is_file()).unwrap_or(false)).count();
    let mut m = format!("MVR exportiert: {} Lampen, {} Lampentypen → {}", show.fixtures.len(), used.len(), path.display());
    if own > 0 {
        m += &format!(" ({own} davon als von AutoLight erzeugte GDTF-Dateien)");
    }
    Ok(m)
}

fn used_types(show: &Show) -> Vec<&FixtureType> {
    let mut out: Vec<&FixtureType> = vec![];
    for f in &show.fixtures {
        if let Some(t) = show.ty(&f.type_id) {
            if !out.iter().any(|x| x.id == t.id) {
                out.push(t);
            }
        }
    }
    out
}

pub fn export_bytes(show: &Show) -> Result<Vec<u8>, String> {
    let key = if show.name.is_empty() { "AutoLight".to_string() } else { show.name.clone() };
    let mut x = String::new();
    x += "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"no\" ?>\n";
    x += &format!("<GeneralSceneDescription verMajor=\"1\" verMinor=\"6\" provider=\"AutoLight\" providerVersion=\"{}\">\n", env!("CARGO_PKG_VERSION"));
    x += "  <UserData/>\n  <Scene>\n    <AUXData/>\n    <Layers>\n";
    x += &format!("      <Layer name=\"{}\" uuid=\"{}\">\n        <ChildList>\n", esc(&key), uuid(&format!("{key}/layer")));
    for p in &show.points {
        let o = c_mat().transpose().apply(V3::from_arr(p.pos)) * 1000.0;
        x += &format!(
            "          <FocusPoint name=\"{}\" uuid=\"{}\">\n            <Matrix>{}</Matrix>\n          </FocusPoint>\n",
            esc(&p.name),
            uuid(&format!("{key}/point/{}", p.id)),
            fmt_matrix(&Xf { r: M3::identity(), o })
        );
    }
    for (k, f) in show.fixtures.iter().enumerate() {
        let Some(t) = show.ty(&f.type_id) else { continue };
        let mode = t.modes.get(f.mode).map(|m| m.name.clone()).unwrap_or_default();
        let abs = (f.universe.max(1) - 1) * 512 + f.address as u32;
        x += &format!("          <Fixture name=\"{}\" uuid=\"{}\">\n", esc(&f.name), uuid(&format!("{key}/fixture/{}", f.id)));
        x += &format!("            <Matrix>{}</Matrix>\n", fmt_matrix(&fixture_xf(f)));
        x += &format!("            <GDTFSpec>{}</GDTFSpec>\n", esc(&spec_name(t)));
        x += &format!("            <GDTFMode>{}</GDTFMode>\n", esc(&if t.source_file.is_some() { mode } else { gname(&mode) }));
        x += &format!("            <FixtureID>{}</FixtureID>\n            <FixtureIDNumeric>{}</FixtureIDNumeric>\n            <UnitNumber>0</UnitNumber>\n", k + 1, k + 1);
        x += &format!("            <Addresses>\n              <Address break=\"0\">{abs}</Address>\n            </Addresses>\n");
        x += "          </Fixture>\n";
    }
    x += "        </ChildList>\n      </Layer>\n    </Layers>\n  </Scene>\n</GeneralSceneDescription>\n";

    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut z = zip::ZipWriter::new(&mut buf);
        let opt = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        let ze = |e: zip::result::ZipError| e.to_string();
        z.start_file("GeneralSceneDescription.xml", opt).map_err(ze)?;
        z.write_all(x.as_bytes()).map_err(|e| e.to_string())?;
        for t in used_types(show) {
            let data = match t.source_file.as_deref().filter(|p| Path::new(p).is_file()) {
                Some(p) => std::fs::read(p).map_err(|e| format!("{p}: {e}"))?,
                None => gdtf_file(t)?,
            };
            z.start_file(spec_name(t), opt).map_err(ze)?;
            z.write_all(&data).map_err(|e| e.to_string())?;
        }
        z.finish().map_err(ze)?;
    }
    Ok(buf.into_inner())
}

// ---------------------------------------------------------------------------
// GDTF writer (for fixture types that have no GDTF file, i.e. AutoLight's built-in ones)

fn feature_of(attr: &str) -> (&'static str, &'static str) {
    let a = attr.to_ascii_lowercase();
    if a.starts_with("zoom") || a.starts_with("focus") {
        return ("Focus", "Focus");
    }
    match Group::classify(attr, "") {
        Group::Dimmer => ("Dimmer", "Dimmer"),
        Group::Position => ("Position", "PanTilt"),
        Group::Color => {
            if a.starts_with("coloradd") || a.starts_with("colorsub") || a.starts_with("colorrgb") || a.starts_with("colormacro") {
                ("Color", "RGB")
            } else {
                ("Color", "Color")
            }
        }
        Group::Gobo => ("Gobo", "Gobo"),
        Group::Beam | Group::Effect => ("Beam", "Beam"),
        Group::Focus => ("Focus", "Focus"),
        Group::Shaper => ("Shapers", "Shapers"),
        _ => ("Control", "Control"),
    }
}

/// sRGB (0..1) -> CIE xyY with Y in 0..100.
fn xyy(c: [f32; 3]) -> String {
    let (r, g, b) = (c[0], c[1], c[2]);
    let xx = 0.4124 * r + 0.3576 * g + 0.1805 * b;
    let yy = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let zz = 0.0193 * r + 0.1192 * g + 0.9505 * b;
    let s = xx + yy + zz;
    if s < 1e-6 {
        return "0.3127,0.3290,0".into();
    }
    format!("{:.4},{:.4},{:.2}", xx / s, yy / s, yy * 100.0)
}

fn dmx(v: f32, bytes: usize) -> (u64, String) {
    let n = bytes.clamp(1, 3);
    let full = 1u64 << (8 * n);
    let raw = ((v.clamp(0.0, 1.0) as f64) * full as f64).round().min((full - 1) as f64) as u64;
    (raw, format!("{raw}/{n}"))
}

fn num(v: f32) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    if s.is_empty() || s == "-0" { "0".into() } else { s }
}

/// A GDTF 1.2 file (ZIP with description.xml) for a fixture type.
pub fn gdtf_file(t: &FixtureType) -> Result<Vec<u8>, String> {
    let xml = gdtf_description(t);
    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut z = zip::ZipWriter::new(&mut buf);
        let opt = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        z.start_file("description.xml", opt).map_err(|e| e.to_string())?;
        z.write_all(xml.as_bytes()).map_err(|e| e.to_string())?;
        z.finish().map_err(|e| e.to_string())?;
    }
    Ok(buf.into_inner())
}

pub fn gdtf_description(t: &FixtureType) -> String {
    let moving = t.modes.iter().any(|m| m.is_moving());
    // attributes in use
    let mut attrs: Vec<String> = vec![];
    for m in &t.modes {
        for ch in &m.channels {
            for a in std::iter::once(&ch.attribute).chain(ch.functions.iter().map(|f| &f.attribute)) {
                let a = gname(a).replace(' ', "_");
                if !a.is_empty() && !attrs.contains(&a) {
                    attrs.push(a);
                }
            }
        }
    }
    let mut feats: Vec<(&str, &str)> = attrs.iter().map(|a| feature_of(a)).collect();
    feats.sort();
    feats.dedup();
    let mut x = String::new();
    x += "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"no\"?>\n<GDTF DataVersion=\"1.2\">\n";
    x += &format!(
        "  <FixtureType Name=\"{}\" ShortName=\"{}\" LongName=\"{}\" Manufacturer=\"{}\" Description=\"Von AutoLight erzeugt\" FixtureTypeID=\"{}\" Thumbnail=\"\" RefFT=\"\" CanHaveChildren=\"No\">\n",
        esc(&gname(&t.name)),
        esc(&gname(&t.short_name)),
        esc(&gname(&t.name)),
        esc(&gname(&t.manufacturer)),
        uuid(&format!("gdtf/{}", t.id))
    );
    x += "    <AttributeDefinitions>\n      <ActivationGroups>\n        <ActivationGroup Name=\"PanTilt\"/>\n        <ActivationGroup Name=\"ColorRGB\"/>\n      </ActivationGroups>\n      <FeatureGroups>\n";
    let mut groups: Vec<&str> = feats.iter().map(|f| f.0).collect();
    groups.dedup();
    for g in groups {
        x += &format!("        <FeatureGroup Name=\"{g}\" Pretty=\"{g}\">");
        for f in feats.iter().filter(|f| f.0 == g) {
            x += &format!("<Feature Name=\"{}\"/>", f.1);
        }
        x += "</FeatureGroup>\n";
    }
    x += "      </FeatureGroups>\n      <Attributes>\n";
    for a in &attrs {
        let (g, f) = feature_of(a);
        let lower = a.to_ascii_lowercase();
        let mut extra = String::new();
        if lower == "pan" || lower == "tilt" {
            extra += " ActivationGroup=\"PanTilt\" PhysicalUnit=\"Angle\"";
        } else if lower.starts_with("coloradd_") || lower.starts_with("colorsub_") {
            extra += " ActivationGroup=\"ColorRGB\" PhysicalUnit=\"ColorComponent\"";
        }
        if let Some(main) = a.strip_suffix("Strobe").filter(|m| attrs.iter().any(|x| x == m)) {
            extra += &format!(" MainAttribute=\"{main}\" PhysicalUnit=\"Frequency\"");
        }
        x += &format!("        <Attribute Name=\"{a}\" Pretty=\"{a}\" Feature=\"{g}.{f}\"{extra}/>\n");
    }
    x += "      </Attributes>\n    </AttributeDefinitions>\n";
    // wheels
    if t.wheels.is_empty() {
        x += "    <Wheels/>\n";
    } else {
        x += "    <Wheels>\n";
        for w in &t.wheels {
            x += &format!("      <Wheel Name=\"{}\">\n", esc(&gname(&w.name)));
            let mut seen: Vec<String> = vec![];
            for (k, s) in w.slots.iter().enumerate() {
                let mut n = gname(&s.name);
                if seen.contains(&n) {
                    n = format!("{n} {}", k + 1);
                }
                seen.push(n.clone());
                match s.color {
                    Some(c) => x += &format!("        <Slot Name=\"{}\" Color=\"{}\"/>\n", esc(&n), xyy(c)),
                    None => x += &format!("        <Slot Name=\"{}\"/>\n", esc(&n)),
                }
            }
            x += "      </Wheel>\n";
        }
        x += "    </Wheels>\n";
    }
    x += "    <PhysicalDescriptions/>\n    <Models>\n";
    let [w, h, d] = t.physical.size;
    let (w, h, d) = (w.max(0.05), h.max(0.05), d.max(0.05));
    let lens = (w.min(d) * 0.7).max(0.04);
    if moving {
        x += &format!("      <Model Name=\"Base\" Length=\"{}\" Width=\"{}\" Height=\"{}\" PrimitiveType=\"Base\"/>\n", num(w), num(d), num(h * 0.2));
        x += &format!("      <Model Name=\"Yoke\" Length=\"{}\" Width=\"{}\" Height=\"{}\" PrimitiveType=\"Yoke\"/>\n", num(w * 0.9), num(d * 0.4), num(h * 0.5));
        x += &format!("      <Model Name=\"Head\" Length=\"{}\" Width=\"{}\" Height=\"{}\" PrimitiveType=\"Head\"/>\n", num(w * 0.7), num(d * 0.8), num(h * 0.5));
    } else {
        x += &format!("      <Model Name=\"Body\" Length=\"{}\" Width=\"{}\" Height=\"{}\" PrimitiveType=\"Cube\"/>\n", num(w), num(d), num(h));
    }
    x += &format!("      <Model Name=\"Lens\" Length=\"{}\" Width=\"{}\" Height=\"0.01\" PrimitiveType=\"Cylinder\"/>\n", num(lens), num(lens));
    x += "    </Models>\n    <Geometries>\n";
    let id4 = |z: f32| format!("{{1,0,0,0}}{{0,1,0,0}}{{0,0,1,{}}}{{0,0,0,1}}", num(z));
    let beam_type = match t.physical.kind {
        FixtureKind::MovingHead if t.wheels.iter().any(|w| w.slots.iter().any(|s| s.color.is_none())) => "Spot",
        _ => "Wash",
    };
    let beam = format!(
        "<Beam Name=\"Beam\" Model=\"Lens\" Position=\"{}\" LampType=\"LED\" PowerConsumption=\"100\" LuminousFlux=\"5000\" ColorTemperature=\"6500\" BeamAngle=\"{}\" FieldAngle=\"{}\" BeamRadius=\"{}\" BeamType=\"{}\" ColorRenderingIndex=\"90\"/>",
        id4(if moving { -h * 0.26 } else { -h * 0.5 }),
        num(t.physical.beam_angle),
        num(t.physical.beam_angle * 1.2),
        num(lens / 2.0),
        beam_type
    );
    let top = if moving { "Base" } else { "Body" };
    if moving {
        x += &format!("      <Geometry Name=\"Base\" Model=\"Base\" Position=\"{}\">\n", id4(0.0));
        x += &format!("        <Axis Name=\"Yoke\" Model=\"Yoke\" Position=\"{}\">\n", id4(-h * 0.2));
        x += &format!("          <Axis Name=\"Head\" Model=\"Head\" Position=\"{}\">\n", id4(-h * 0.4));
        x += &format!("            {beam}\n          </Axis>\n        </Axis>\n      </Geometry>\n");
    } else {
        x += &format!("      <Geometry Name=\"Body\" Model=\"Body\" Position=\"{}\">\n        {beam}\n      </Geometry>\n", id4(0.0));
    }
    x += "    </Geometries>\n    <DMXModes>\n";
    let geos: &[&str] = if moving { &["Beam", "Head", "Yoke", "Base"] } else { &["Beam", "Body"] };
    for m in &t.modes {
        x += &format!("      <DMXMode Name=\"{}\" Description=\"\" Geometry=\"{top}\">\n        <DMXChannels>\n", esc(&gname(&m.name)));
        let mut used_names: Vec<String> = vec![];
        for ch in &m.channels {
            let attr = gname(&ch.attribute).replace(' ', "_");
            let pref = if moving && ch.attr_is("Pan") {
                "Yoke"
            } else if moving && ch.attr_is("Tilt") {
                "Head"
            } else {
                "Beam"
            };
            let geo = std::iter::once(pref)
                .chain(geos.iter().copied())
                .find(|g| !used_names.contains(&format!("{g}_{attr}")))
                .unwrap_or(pref);
            used_names.push(format!("{geo}_{attr}"));
            let bytes = ch.offsets.len().max(1);
            // functions with strictly rising DMX starts, the first at 0
            let mut funcs: Vec<(String, String, u64, &ChannelFunction)> = vec![];
            let mut fnames: Vec<String> = vec![];
            for (k, f) in ch.functions.iter().enumerate() {
                let (mut raw, _) = dmx(f.from, bytes);
                if k == 0 {
                    raw = 0;
                }
                if funcs.last().map(|p| raw <= p.2).unwrap_or(false) {
                    continue;
                }
                let mut name = gname(if f.name.is_empty() { &attr } else { &f.name });
                if fnames.contains(&name) {
                    name = format!("{name} {}", k + 1);
                }
                fnames.push(name.clone());
                let fa = gname(&f.attribute).replace(' ', "_");
                let fa = if attrs.contains(&fa) { fa } else { attr.clone() };
                funcs.push((name, fa, raw, f));
            }
            if funcs.is_empty() {
                continue;
            }
            let offs = ch.offsets.iter().map(|o| o.to_string()).collect::<Vec<_>>().join(",");
            x += &format!(
                "          <DMXChannel DMXBreak=\"1\" Offset=\"{offs}\" InitialFunction=\"{geo}_{attr}.{attr}.{}\" Highlight=\"None\" Geometry=\"{geo}\">\n",
                esc(&funcs[0].0)
            );
            x += &format!(
                "            <LogicalChannel Attribute=\"{attr}\" Snap=\"No\" Master=\"{}\" MibFade=\"0\" DMXChangeTimeLimit=\"0\">\n",
                if ch.attr_is("Dimmer") { "Grand" } else { "None" }
            );
            let nf = funcs.len();
            for (k, (name, fa, raw, f)) in funcs.iter().enumerate() {
                let next = if k + 1 < nf { funcs[k + 1].2 } else { u64::MAX };
                let (dr, _) = dmx(ch.default, bytes);
                let def = if dr >= *raw && dr < next { format!("{dr}/{}", bytes.min(3)) } else { format!("{raw}/{}", bytes.min(3)) };
                let wheel = f.wheel.as_ref().filter(|w| t.wheel(w).is_some()).map(|w| format!(" Wheel=\"{}\"", esc(&gname(w)))).unwrap_or_default();
                x += &format!(
                    "              <ChannelFunction Name=\"{}\" Attribute=\"{fa}\" OriginalAttribute=\"{}\" DMXFrom=\"{raw}/{}\" Default=\"{def}\" PhysicalFrom=\"{}\" PhysicalTo=\"{}\" RealFade=\"0\" RealAcceleration=\"0\"{wheel}",
                    esc(name),
                    esc(&f.name),
                    bytes.min(3),
                    num(f.phys_from),
                    num(f.phys_to)
                );
                // channel sets: rising, inside the function
                let mut sets = String::new();
                let mut last: Option<u64> = None;
                let nslots = f.wheel.as_ref().and_then(|w| t.wheel(w)).map(|w| w.slots.len()).unwrap_or(0);
                let mut snames: Vec<String> = vec![];
                for s in &f.sets {
                    let (sr, _) = dmx(s.from, bytes);
                    let sr = sr.max(*raw);
                    if sr >= next || last.map(|l| sr <= l).unwrap_or(false) {
                        continue;
                    }
                    last = Some(sr);
                    let mut sn = gname(&s.name);
                    if snames.contains(&sn) {
                        sn = format!("{sn} {}", snames.len() + 1);
                    }
                    snames.push(sn.clone());
                    let slot = s.slot.filter(|k| *k >= 1 && *k <= nslots).map(|k| format!(" WheelSlotIndex=\"{k}\"")).unwrap_or_default();
                    sets += &format!("                <ChannelSet Name=\"{}\" DMXFrom=\"{sr}/{}\"{slot}/>\n", esc(&sn), bytes.min(3));
                }
                if sets.is_empty() {
                    x += "/>\n";
                } else {
                    x += &format!(">\n{sets}              </ChannelFunction>\n");
                }
            }
            x += "            </LogicalChannel>\n          </DMXChannel>\n";
        }
        x += "        </DMXChannels>\n        <Relations/>\n        <FTMacros/>\n      </DMXMode>\n";
    }
    x += "    </DMXModes>\n    <Revisions>\n      <Revision Text=\"Von AutoLight erzeugt\" Date=\"2026-01-01T00:00:00\" UserID=\"0\" ModifiedBy=\"AutoLight\"/>\n    </Revisions>\n    <FTPresets/>\n    <Protocols/>\n  </FixtureType>\n</GDTF>\n";
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("autolight-mvr-test-{name}-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&d);
        d
    }

    #[test]
    fn matrix_round_trip_keeps_position_rotation_and_mounting() {
        let mut show = crate::library::demo_show();
        // some odd orientations
        show.fixtures[0].rot = [30.0, -20.0, 10.0];
        show.fixtures[1].rot = [-120.0, 45.0, 0.0];
        for f in &show.fixtures {
            let (pos, rot, hanging) = from_xf(&fixture_xf(f));
            let g = Fixture { pos, rot, hanging, ..f.clone() };
            for k in 0..3 {
                assert!((g.pos[k] - f.pos[k]).abs() < 1e-3, "{}: pos {:?} vs {:?}", f.name, g.pos, f.pos);
            }
            let (a, b) = (f.rotation(), g.rotation());
            for i in 0..3 {
                for j in 0..3 {
                    assert!((a.0[i][j] - b.0[i][j]).abs() < 1e-3, "{}: rot {:?}/{} vs {:?}/{}", f.name, g.rot, g.hanging, f.rot, f.hanging);
                }
            }
            assert_eq!(g.hanging, f.hanging, "{}", f.name);
        }
    }

    #[test]
    fn hanging_fixture_is_identity_in_mvr() {
        let show = crate::library::demo_show();
        let f = show.fixtures.iter().find(|f| f.hanging && f.rot == [0.0, 0.0, 0.0]).unwrap();
        let x = fixture_xf(f);
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((x.r.0[i][j] - want).abs() < 1e-5, "{:?}", x.r);
            }
        }
        // 4.5 m high in AutoLight = 4500 mm on MVR's Z axis; z = -1.5 (upstage) = +1500 mm on Y
        assert!((x.o.z - 4500.0).abs() < 0.5 && (x.o.y - 1500.0).abs() < 0.5, "{:?}", x.o);
    }

    #[test]
    fn parses_addresses() {
        assert_eq!(parse_address("1.1"), Some((1, 1)));
        assert_eq!(parse_address("513"), Some((2, 1)));
        assert_eq!(parse_address("512"), Some((1, 512)));
        assert_eq!(parse_address("3.17"), Some((3, 17)));
    }

    #[test]
    fn export_then_import_gives_the_same_rig() {
        let show = crate::library::demo_show();
        let bytes = export_bytes(&show).unwrap();
        let mut back = Show { types: crate::library::builtin_types(), ..Default::default() };
        let r = import_bytes(&bytes, &mut back, true, &tmp("rt")).unwrap();
        assert_eq!(r.fixtures.len(), show.fixtures.len(), "{}", r.message);
        assert_eq!(back.points.len(), show.points.len());
        for (a, b) in show.fixtures.iter().zip(&back.fixtures) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.type_id, b.type_id, "{} should map back to the built-in type", a.name);
            assert_eq!((a.universe, a.address, a.mode, a.hanging), (b.universe, b.address, b.mode, b.hanging), "{}", a.name);
            for k in 0..3 {
                assert!((a.pos[k] - b.pos[k]).abs() < 1e-3);
                assert!((a.rot[k] - b.rot[k]).abs() < 0.05, "{}: {:?} vs {:?}", a.name, a.rot, b.rot);
            }
        }
        assert!(!r.message.contains("ersetzt durch"), "{}", r.message);
    }

    #[test]
    fn generated_gdtf_reads_back() {
        for t in crate::library::builtin_types() {
            let bytes = gdtf_file(&t).unwrap();
            let back = crate::gdtf::load_gdtf_bytes(&bytes).unwrap_or_else(|e| panic!("{}: {e}", t.name));
            assert_eq!(back.modes.len(), t.modes.len(), "{}", t.name);
            for (a, b) in t.modes.iter().zip(&back.modes) {
                assert_eq!(a.footprint, b.footprint, "{} {}", t.name, a.name);
                assert_eq!(a.channels.len(), b.channels.len(), "{} {}", t.name, a.name);
                assert_eq!(a.is_moving(), b.is_moving());
            }
            assert_eq!(back.wheels.len(), t.wheels.len());
            if std::env::var("AUTOLIGHT_DUMP_GDTF").is_ok() {
                let dir = tmp("gdtf");
                std::fs::write(dir.join(spec_name(&t)), &bytes).unwrap();
                eprintln!("GDTF: {}", dir.join(spec_name(&t)).display());
            }
        }
    }

    #[test]
    fn imports_nested_groups_focus_points_and_unknown_specs() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<GeneralSceneDescription verMajor="1" verMinor="5"><Scene><Layers>
<Layer name="Rig" uuid="A"><ChildList>
  <FocusPoint name="DJ" uuid="F1"><Matrix>{1,0,0}{0,1,0}{0,0,1}{0,1000,1200}</Matrix></FocusPoint>
  <GroupObject name="Truss" uuid="G"><Matrix>{1,0,0}{0,1,0}{0,0,1}{1000,0,5000}</Matrix><ChildList>
    <Fixture name="Spot L" uuid="X1"><Matrix>{1,0,0}{0,1,0}{0,0,1}{-500,0,0}</Matrix>
      <GDTFSpec>Acme@Super Spot</GDTFSpec><GDTFMode>Mode 1</GDTFMode><FixtureID>101</FixtureID>
      <Addresses><Address break="0">2.33</Address></Addresses></Fixture>
  </ChildList></GroupObject>
  <Truss name="T1" uuid="T"><Matrix>{1,0,0}{0,1,0}{0,0,1}{0,0,0}</Matrix></Truss>
</ChildList></Layer></Layers></Scene></GeneralSceneDescription>"#;
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            z.start_file("GeneralSceneDescription.xml", SimpleFileOptions::default()).unwrap();
            z.write_all(xml.as_bytes()).unwrap();
            z.finish().unwrap();
        }
        let mut show = crate::library::demo_show();
        let before = show.fixtures.len();
        let r = import_bytes(&buf.into_inner(), &mut show, false, &tmp("nested")).unwrap();
        assert_eq!(show.fixtures.len(), before + 1);
        let f = show.fixtures.last().unwrap();
        assert_eq!(f.name, "Spot L");
        assert_eq!(f.type_id, "builtin:moving-spot");
        assert_eq!((f.universe, f.address), (2, 33));
        assert!(f.hanging);
        assert!((f.pos[0] - 0.5).abs() < 1e-3 && (f.pos[1] - 5.0).abs() < 1e-3 && f.pos[2].abs() < 1e-3, "{:?}", f.pos);
        let dj = show.points.iter().find(|p| p.name == "DJ").unwrap();
        assert!((dj.pos[1] - 1.2).abs() < 1e-3 && (dj.pos[2] + 1.0).abs() < 1e-3, "{:?}", dj.pos);
        assert!(r.message.contains("übersprungen"), "{}", r.message);
        assert!(r.message.contains("ersetzt durch"), "{}", r.message);
    }
}
