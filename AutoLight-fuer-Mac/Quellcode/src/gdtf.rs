//! Reader for GDTF fixture files (a zip archive holding description.xml).

use crate::model::*;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

pub fn load_gdtf(path: &Path) -> Result<FixtureType, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Datei kann nicht geöffnet werden: {e}"))?;
    let mut ty = load_gdtf_bytes(&bytes)?;
    ty.source_file = Some(path.display().to_string());
    Ok(ty)
}

/// A GDTF file already in memory (e.g. from inside an MVR file).
pub fn load_gdtf_bytes(bytes: &[u8]) -> Result<FixtureType, String> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| format!("Keine gültige GDTF-Datei (ZIP): {e}"))?;
    let mut xml = String::new();
    {
        let mut entry = zip
            .by_name("description.xml")
            .map_err(|_| "description.xml fehlt in der GDTF-Datei".to_string())?;
        entry.read_to_string(&mut xml).map_err(|e| format!("description.xml unlesbar: {e}"))?;
    }
    parse_description(&xml)
}

/// Parse "128/1" style DMX values to a 0..1 fraction (byte-shift semantics).
fn dmx_frac(s: Option<&str>) -> Option<f32> {
    let s = s?.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("none") {
        return None;
    }
    let (v, n) = match s.split_once('/') {
        Some((v, n)) => (v.trim().parse::<f64>().ok()?, n.trim().parse::<u32>().ok()?),
        None => (s.parse::<f64>().ok()?, 1),
    };
    let n = n.clamp(1, 4);
    let full = 256f64.powi(n as i32);
    Some((v / full).clamp(0.0, 1.0) as f32)
}

fn num(s: Option<&str>, d: f32) -> f32 {
    s.and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(d)
}

/// CIE xyY -> linear sRGB, normalised to max 1.
pub fn cie_to_rgb(x: f32, y: f32, yy: f32) -> [f32; 3] {
    if y <= 1e-6 {
        return [1.0, 1.0, 1.0];
    }
    let yy = if yy <= 0.0 { 1.0 } else { yy };
    let cx = x * yy / y;
    let cz = (1.0 - x - y) * yy / y;
    let r = 3.2406 * cx - 1.5372 * yy - 0.4986 * cz;
    let g = -0.9689 * cx + 1.8758 * yy + 0.0415 * cz;
    let b = 0.0557 * cx - 0.2040 * yy + 1.0570 * cz;
    let (r, g, b) = (r.max(0.0), g.max(0.0), b.max(0.0));
    let m = r.max(g).max(b).max(1e-6);
    [r / m, g / m, b / m]
}

pub fn parse_description(xml: &str) -> Result<FixtureType, String> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| format!("XML-Fehler: {e}"))?;
    let ft = doc
        .descendants()
        .find(|n| n.has_tag_name("FixtureType"))
        .ok_or("Kein <FixtureType> gefunden")?;
    let name = ft.attribute("LongName").filter(|s| !s.is_empty()).or(ft.attribute("Name")).unwrap_or("Unbenannt").to_string();
    let short_name = ft.attribute("ShortName").or(ft.attribute("Name")).unwrap_or("").to_string();
    let manufacturer = ft.attribute("Manufacturer").unwrap_or("").to_string();
    let mut notes = vec![];

    // Attribute definitions -> feature group
    let mut feature_of: HashMap<String, String> = HashMap::new();
    for a in ft.descendants().filter(|n| n.has_tag_name("Attribute")) {
        if let Some(n) = a.attribute("Name") {
            feature_of.insert(n.to_string(), a.attribute("Feature").unwrap_or("").to_string());
        }
    }

    // Wheels
    let mut wheels = vec![];
    for w in ft.descendants().filter(|n| n.has_tag_name("Wheel")) {
        let mut slots = vec![];
        for s in w.children().filter(|n| n.has_tag_name("Slot")) {
            let color = s.attribute("Color").and_then(|c| {
                let v: Vec<f32> = c.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if v.len() == 3 { Some(cie_to_rgb(v[0], v[1], v[2])) } else { None }
            });
            slots.push(WheelSlot { name: s.attribute("Name").unwrap_or("").to_string(), color });
        }
        wheels.push(Wheel { name: w.attribute("Name").unwrap_or("").to_string(), slots });
    }

    // Physical description
    let beam_angle = ft
        .descendants()
        .find(|n| n.has_tag_name("Beam"))
        .map(|b| num(b.attribute("BeamAngle"), 25.0))
        .unwrap_or(25.0);
    let mut size = [0.3f32, 0.4, 0.3];
    let models: Vec<_> = ft.descendants().filter(|n| n.has_tag_name("Model")).collect();
    let root_geo = ft.descendants().find(|n| n.has_tag_name("Geometries")).and_then(|g| g.children().find(|c| c.is_element()));
    let root_model = root_geo.and_then(|g| g.attribute("Model"));
    // Use the biggest model as the body size (base + yoke + head stack).
    let mut best = 0.0f32;
    for m in &models {
        let l = num(m.attribute("Length"), 0.0);
        let w = num(m.attribute("Width"), 0.0);
        let h = num(m.attribute("Height"), 0.0);
        let vol = l.max(0.01) * w.max(0.01) * h.max(0.01);
        let is_root = root_model.is_some() && m.attribute("Name") == root_model;
        if (vol > best || is_root) && l > 0.0 && h > 0.0 {
            best = if is_root { f32::MAX } else { vol };
            size = [l.clamp(0.05, 3.0), h.clamp(0.05, 3.0), w.clamp(0.05, 3.0)];
        }
    }

    // DMX modes
    let mut modes = vec![];
    let mut pan_range: f32 = 0.0;
    let mut tilt_range: f32 = 0.0;
    for m in ft.descendants().filter(|n| n.has_tag_name("DMXMode")) {
        let mode_name = m.attribute("Name").unwrap_or("Mode").to_string();
        let mut channels: Vec<DmxChannel> = vec![];
        for c in m.descendants().filter(|n| n.has_tag_name("DMXChannel")) {
            let offs: Vec<u16> = c
                .attribute("Offset")
                .unwrap_or("")
                .split(',')
                .filter_map(|x| x.trim().parse::<u16>().ok())
                .collect();
            if offs.is_empty() {
                continue; // virtual channel
            }
            if c.attribute("DMXBreak").map(|b| b.trim() != "1" && b.trim() != "Overwrite").unwrap_or(false) {
                notes.push(format!("Modus '{mode_name}': Kanal mit DMXBreak {} wird wie Break 1 behandelt", c.attribute("DMXBreak").unwrap_or("")));
            }
            let geometry = c.attribute("Geometry").unwrap_or("").to_string();
            let mut functions = vec![];
            let mut attribute = String::new();
            let mut default = dmx_frac(c.attribute("Default"));
            for lc in c.children().filter(|n| n.has_tag_name("LogicalChannel")) {
                if attribute.is_empty() {
                    attribute = lc.attribute("Attribute").unwrap_or("").to_string();
                }
                for cf in lc.children().filter(|n| n.has_tag_name("ChannelFunction")) {
                    let fattr = cf.attribute("Attribute").unwrap_or("").to_string();
                    if fattr.eq_ignore_ascii_case("NoFeature") && cf.attribute("Name").is_none() {
                        continue;
                    }
                    let from = dmx_frac(cf.attribute("DMXFrom")).unwrap_or(0.0);
                    if default.is_none() {
                        default = dmx_frac(cf.attribute("Default"));
                    }
                    let mut sets = vec![];
                    for s in cf.children().filter(|n| n.has_tag_name("ChannelSet")) {
                        sets.push(ChannelSet {
                            name: s.attribute("Name").unwrap_or("").to_string(),
                            from: dmx_frac(s.attribute("DMXFrom")).unwrap_or(from),
                            to: 1.0,
                            slot: s.attribute("WheelSlotIndex").and_then(|v| v.trim().parse::<usize>().ok()),
                        });
                    }
                    let phys_from = num(cf.attribute("PhysicalFrom"), 0.0);
                    let phys_to = num(cf.attribute("PhysicalTo"), 1.0);
                    if fattr == "Pan" {
                        pan_range = pan_range.max((phys_to - phys_from).abs());
                    }
                    if fattr == "Tilt" {
                        tilt_range = tilt_range.max((phys_to - phys_from).abs());
                    }
                    functions.push(ChannelFunction {
                        name: cf.attribute("Name").unwrap_or(&fattr).to_string(),
                        attribute: fattr,
                        from,
                        to: 1.0,
                        phys_from,
                        phys_to,
                        wheel: cf.attribute("Wheel").map(|s| s.to_string()),
                        sets,
                    });
                }
            }
            functions.sort_by(|a, b| a.from.partial_cmp(&b.from).unwrap_or(std::cmp::Ordering::Equal));
            let step = 1.0 / 256f32.powi(offs.len() as i32);
            let n = functions.len();
            for i in 0..n {
                let to = if i + 1 < n { (functions[i + 1].from - step).max(functions[i].from) } else { 1.0 };
                functions[i].to = to;
                let fto = to;
                let k = functions[i].sets.len();
                functions[i].sets.sort_by(|a, b| a.from.partial_cmp(&b.from).unwrap_or(std::cmp::Ordering::Equal));
                for j in 0..k {
                    let sto = if j + 1 < k { (functions[i].sets[j + 1].from - step).max(functions[i].sets[j].from) } else { fto };
                    functions[i].sets[j].to = sto;
                }
            }
            if attribute.is_empty() {
                attribute = functions.first().map(|f| f.attribute.clone()).unwrap_or_else(|| "Unknown".into());
            }
            let feature = feature_of.get(&attribute).cloned().unwrap_or_default();
            channels.push(DmxChannel {
                offsets: offs,
                group: Group::classify(&attribute, &feature),
                attribute,
                default: default.unwrap_or(0.0),
                geometry,
                functions,
            });
        }
        let footprint = channels.iter().flat_map(|c| c.offsets.iter().copied()).max().unwrap_or(1);
        channels.sort_by_key(|c| c.offsets.first().copied().unwrap_or(0));
        modes.push(DmxMode { name: mode_name, channels, footprint });
    }
    if modes.is_empty() {
        return Err("Die GDTF-Datei enthält keinen DMX-Modus".into());
    }

    let moving = modes.iter().any(|m| m.is_moving());
    let lname = format!("{} {}", name, short_name).to_ascii_lowercase();
    let kind = if moving {
        FixtureKind::MovingHead
    } else if lname.contains("strobe") || lname.contains("blinder") && !modes[0].has_attr("ColorAdd_R") {
        FixtureKind::Strobe
    } else if modes.iter().any(|m| m.channels.iter().any(|c| c.group == Group::Color)) {
        FixtureKind::Par
    } else if modes.iter().any(|m| m.has_attr("Dimmer")) {
        FixtureKind::Dimmer
    } else {
        FixtureKind::Other
    };

    Ok(FixtureType {
        id: format!("gdtf:{}:{}", manufacturer, name),
        name,
        manufacturer,
        short_name,
        builtin: false,
        source_file: None,
        modes,
        wheels,
        physical: Physical {
            kind,
            size,
            beam_angle: beam_angle.clamp(1.0, 120.0),
            pan_range: if pan_range > 1.0 { pan_range } else { 540.0 },
            tilt_range: if tilt_range > 1.0 { tilt_range } else { 270.0 },
        },
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_small_description() {
        let xml = r#"<?xml version="1.0"?>
<GDTF DataVersion="1.1"><FixtureType Name="Test Spot" Manufacturer="ACME" ShortName="TS">
<AttributeDefinitions><Attributes>
<Attribute Name="Dimmer" Feature="Dimmer.Dimmer"/><Attribute Name="Pan" Feature="Position.PanTilt"/>
<Attribute Name="Tilt" Feature="Position.PanTilt"/><Attribute Name="Color1" Feature="Color.Color"/>
</Attributes></AttributeDefinitions>
<Wheels><Wheel Name="Color1"><Slot Name="Open" Color="0.3127,0.3290,100"/><Slot Name="Red" Color="0.64,0.33,21"/></Wheel></Wheels>
<Models><Model Name="Body" Length="0.3" Width="0.25" Height="0.5"/></Models>
<Geometries><Geometry Name="Base" Model="Body"><Beam Name="Beam" BeamAngle="18"/></Geometry></Geometries>
<DMXModes><DMXMode Name="Standard" Geometry="Base"><DMXChannels>
<DMXChannel Offset="1,2" Geometry="Base"><LogicalChannel Attribute="Pan"><ChannelFunction Name="Pan" Attribute="Pan" DMXFrom="0/1" PhysicalFrom="-270" PhysicalTo="270" Default="32768/2"/></LogicalChannel></DMXChannel>
<DMXChannel Offset="3,4" Geometry="Base"><LogicalChannel Attribute="Tilt"><ChannelFunction Name="Tilt" Attribute="Tilt" DMXFrom="0/1" PhysicalFrom="-135" PhysicalTo="135"/></LogicalChannel></DMXChannel>
<DMXChannel Offset="5" Geometry="Base"><LogicalChannel Attribute="Dimmer"><ChannelFunction Name="Dim" Attribute="Dimmer" DMXFrom="0/1"/></LogicalChannel></DMXChannel>
<DMXChannel Offset="6" Geometry="Base"><LogicalChannel Attribute="Color1"><ChannelFunction Name="Wheel" Attribute="Color1" DMXFrom="0/1" Wheel="Color1">
<ChannelSet Name="Open" DMXFrom="0/1" WheelSlotIndex="1"/><ChannelSet Name="Red" DMXFrom="10/1" WheelSlotIndex="2"/></ChannelFunction></LogicalChannel></DMXChannel>
</DMXChannels></DMXMode></DMXModes></FixtureType></GDTF>"#;
        let t = parse_description(xml).unwrap();
        assert_eq!(t.modes[0].footprint, 6);
        assert_eq!(t.modes[0].channels.len(), 4);
        assert_eq!(t.physical.kind, FixtureKind::MovingHead);
        assert!((t.physical.pan_range - 540.0).abs() < 0.1);
        assert_eq!(t.modes[0].channels[0].group, Group::Position);
        assert_eq!(t.modes[0].channels[3].functions[0].sets.len(), 2);
        assert!((t.physical.beam_angle - 18.0).abs() < 0.01);
    }
}
