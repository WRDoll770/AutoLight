//! The MIDI page: the MIDI input, the keys and knobs of the controller (learned by pressing
//! them, or added by hand) and the list of actions that are put on them.

use super::{ACCENT, AutoLightApp};
use crate::midi::{self, Learn, MidiConfig};
use crate::state::Core;
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Id, LayerId, Order, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// What is dragged or picked on the page.
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Action(String),
    Fader(String),
    /// a key of the controller (MIDI note)
    Key(u8),
    /// a fader, knob or button that sends a controller (MIDI CC)
    Knob(u8),
    /// the action list (to clear a key)
    List,
}

pub struct MidiUi {
    /// picked by a click: the next key on the device, or a click on a field, gets it
    sel: Option<Item>,
    filter: String,
    /// `MidiStatus::learned` as last seen (a change ends the learn mode)
    learned_seen: u64,
    /// fields added by hand (before the device was ever pressed)
    extra_notes: BTreeSet<u8>,
    extra_cc: BTreeSet<u8>,
    new_note: u8,
    new_cc: u8,
}

impl Default for MidiUi {
    fn default() -> Self {
        MidiUi { sel: None, filter: String::new(), learned_seen: 0, extra_notes: BTreeSet::new(), extra_cc: BTreeSet::new(), new_note: 36, new_cc: 1 }
    }
}

/// Apply a drop (or click pair) to the mapping. True if something changed.
pub fn assign(cfg: &mut MidiConfig, from: &Item, to: &Item) -> bool {
    use Item::*;
    fn swap(m: &mut BTreeMap<u8, String>, a: u8, b: u8) {
        let (x, y) = (m.remove(&a), m.remove(&b));
        if let Some(x) = x {
            m.insert(b, x);
        }
        if let Some(y) = y {
            m.insert(a, y);
        }
    }
    match (from, to) {
        (Action(k), Key(n)) | (Key(n), Action(k)) => cfg.notes.insert(*n, k.clone()).as_ref() != Some(k),
        // a fader, or an action on a button that sends a controller
        (Fader(k), Knob(c)) | (Knob(c), Fader(k)) | (Action(k), Knob(c)) | (Knob(c), Action(k)) => cfg.cc.insert(*c, k.clone()).as_ref() != Some(k),
        (Key(a), Key(b)) if a != b => {
            swap(&mut cfg.notes, *a, *b);
            true
        }
        (Knob(a), Knob(b)) if a != b => {
            swap(&mut cfg.cc, *a, *b);
            true
        }
        (Key(n), List) => cfg.notes.remove(n).is_some(),
        (Knob(c), List) => cfg.cc.remove(c).is_some(),
        _ => false,
    }
}

fn rgb(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

/// A colour darkened towards the tile background.
fn tile_fill(c: [u8; 3], lit: bool) -> Color32 {
    let k = if lit { 0.85 } else { 0.42 };
    let base = [44.0, 48.0, 58.0];
    Color32::from_rgb(
        (base[0] + (c[0] as f32 - base[0]) * k) as u8,
        (base[1] + (c[1] as f32 - base[1]) * k) as u8,
        (base[2] + (c[2] as f32 - base[2]) * k) as u8,
    )
}

/// The label that follows the mouse while something is dragged.
fn ghost(ctx: &egui::Context, text: &str, color: Color32) {
    let Some(p) = ctx.pointer_interact_pos() else { return };
    let painter = ctx.layer_painter(LayerId::new(Order::Tooltip, Id::unique("midi_ghost")));
    let g = painter.layout_no_wrap(text.to_string(), FontId::proportional(13.0), Color32::WHITE);
    let r = Rect::from_min_size(p + Vec2::new(12.0, 6.0), g.size() + Vec2::new(16.0, 10.0));
    painter.rect_filled(r, 6.0, color);
    painter.rect_stroke(r, 6.0, Stroke::new(1.0, Color32::WHITE), StrokeKind::Inside);
    painter.galley(r.min + Vec2::new(8.0, 5.0), g, Color32::WHITE);
}

fn dashed(painter: &egui::Painter, r: Rect) {
    let s = Stroke::new(2.0, Color32::from_rgb(255, 210, 120));
    let pts = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()];
    painter.add(egui::Shape::dashed_line(&pts, s, 6.0, 4.0));
}

/// "C3" style name of a note (middle C = 60 = C3, as most controllers print it).
fn note_name(n: u8) -> String {
    const NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    format!("{}{}", NAMES[n as usize % 12], n as i32 / 12 - 2)
}

impl AutoLightApp {
    pub(super) fn midi_tab(&mut self, ui: &mut egui::Ui, c: &mut Core) {
        let before = c.show.midi.clone();
        let actions = midi::actions(&c.show);
        let by_key: BTreeMap<String, midi::Action> = actions.iter().map(|a| (a.key.clone(), a.clone())).collect();
        // the device was pressed in learn mode: done
        if c.midi.learned != self.midi.learned_seen {
            self.midi.learned_seen = c.midi.learned;
            if matches!(self.midi.sel, Some(Item::Action(_) | Item::Fader(_))) {
                self.midi.sel = None;
            }
        }
        // anything dropped somewhere this frame
        let mut drop: Option<(Item, Item)> = None;
        // a click on a key / an action / a knob
        let mut clicked: Option<Item> = None;

        egui::Panel::left("midi_left").resizable(true).default_size(300.0).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("midi_left_scroll").show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("MIDI-Gerät");
                ui.checkbox(&mut c.show.midi.enabled, "MIDI-Eingang benutzen");
                ui.add_enabled_ui(c.show.midi.enabled, |ui| {
                    let ports = c.midi.ports.clone();
                    let shown = if c.show.midi.port.is_empty() { "Automatisch (erstes Gerät)".to_string() } else { c.show.midi.port.clone() };
                    egui::ComboBox::from_id_salt("midi_port").width(260.0).selected_text(shown).show_ui(ui, |ui| {
                        ui.selectable_value(&mut c.show.midi.port, String::new(), "Automatisch (erstes Gerät)");
                        for p in &ports {
                            ui.selectable_value(&mut c.show.midi.port, p.clone(), p);
                        }
                    });
                    if ui.button("Geräte neu suchen").clicked() {
                        c.midi.rescan = true;
                    }
                });
                let ok = c.midi.connected.is_some();
                ui.colored_label(if ok { Color32::from_rgb(120, 220, 140) } else { Color32::from_rgb(255, 200, 120) }, if c.midi.status.is_empty() { "Suche MIDI-Geräte …" } else { &c.midi.status });
                if !c.midi.ports.is_empty() {
                    ui.small(format!("Gefunden: {}", c.midi.ports.join(", ")));
                }
                ui.add_space(6.0);
                ui.label(RichText::new("Zuletzt empfangen").strong());
                match &c.midi.last {
                    Some((t, s)) if t.elapsed() < Duration::from_secs(20) => {
                        ui.label(s);
                    }
                    _ => {
                        ui.small("– noch nichts –");
                    }
                }
                ui.separator();
                ui.label(RichText::new("So geht's").strong());
                ui.small("• Lernen: rechts eine Aktion anklicken, dann am Gerät die Taste drücken (oder für Master/Intensität einen Fader bewegen). Fertig.");
                ui.small("• Jede Taste und jeder Regler, die am Gerät benutzt wurden, erscheinen in der Mitte als Feld. Aktionen lassen sich auch darauf ziehen; Felder lassen sich untereinander tauschen.");
                ui.small("• Ein Feld zurück in die Liste ziehen (oder Rechtsklick → Leeren) macht es frei.");
                ui.small("• „halten“-Aktionen wirken nur, solange die Taste gedrückt ist; Schalter wechseln bei jedem Druck. Der kleine Punkt zeigt, ob ein Schalter gerade an ist.");
                ui.small("• Tasten, die einen Controller (CC) statt einer Note senden, gehen auch: gedrückt = Wert ab 64.");
                ui.small("Jede Änderung gilt sofort und wird mit der Show gespeichert.");
                ui.separator();
                if ui.button("Alle Belegungen löschen").clicked() {
                    c.show.midi.notes.clear();
                    c.show.midi.cc.clear();
                }
            });
        });

        egui::Panel::right("midi_right").resizable(true).default_size(380.0).show(ui, |ui| {
            ui.add_space(6.0);
            ui.heading("Aktionen");
            ui.small("Anklicken und dann am Gerät drücken – oder auf ein Feld ziehen. Ein Feld hierher ziehen = Feld leeren.");
            ui.add(egui::TextEdit::singleline(&mut self.midi.filter).hint_text("Suchen …").desired_width(f32::INFINITY));
            ui.add_space(4.0);
            // where each action sits now
            let mut uses: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for (n, k) in &c.show.midi.notes {
                uses.entry(k.clone()).or_default().push(format!("Note {n}"));
            }
            for (cc, k) in &c.show.midi.cc {
                let key = if midi::fader_label(k).is_some() { format!("fader:{k}") } else { k.clone() };
                uses.entry(key).or_default().push(format!("CC {cc}"));
            }
            let filter = self.midi.filter.to_lowercase();
            let sel = self.midi.sel.clone();
            let list = egui::ScrollArea::vertical().id_salt("midi_actions").show(ui, |ui| {
                ui.set_width(ui.available_width());
                let mut group = "";
                let mut chips: Vec<(Item, String, Color32, Option<String>, &'static str)> = vec![];
                let mut flush = |ui: &mut egui::Ui, group: &str, chips: &mut Vec<(Item, String, Color32, Option<String>, &'static str)>| {
                    if chips.is_empty() {
                        return;
                    }
                    ui.add_space(4.0);
                    ui.label(RichText::new(group).strong());
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                        for (item, label, color, used, help) in chips.drain(..) {
                            if let Some(r) = chip(ui, &item, &label, color, used.as_deref(), sel.as_ref() == Some(&item), help) {
                                clicked = Some(r);
                            }
                        }
                    });
                };
                for (k, l) in midi::FADERS {
                    if filter.is_empty() || l.to_lowercase().contains(&filter) || "regler fader".contains(&filter) {
                        chips.push((Item::Fader(k.into()), l.into(), Color32::from_rgb(190, 130, 50), uses.get(&format!("fader:{k}")).map(|u| u.join(", ")), "Folgt einem Fader oder Drehregler."));
                    }
                }
                flush(ui, "Regler (Fader, Drehregler)", &mut chips);
                for a in &actions {
                    // teaching the AI only while the training aids are on (assigned keys keep working)
                    if a.group == "KI beibringen" && !c.show.ai_training_ui {
                        continue;
                    }
                    if !filter.is_empty() && !a.label.to_lowercase().contains(&filter) && !a.group.to_lowercase().contains(&filter) {
                        continue;
                    }
                    if a.group != group {
                        flush(ui, group, &mut chips);
                        group = a.group;
                    }
                    let label = if a.hold && !a.label.contains("halten") { format!("{} (halten)", a.label) } else { a.label.clone() };
                    chips.push((Item::Action(a.key.clone()), label, rgb(a.color), uses.get(&a.key).map(|u| u.join(", ")), a.help));
                }
                flush(ui, group, &mut chips);
            });
            // the list takes fields back
            let r = ui.interact(list.inner_rect, Id::unique("midi_list_drop"), Sense::hover());
            if let Some(p) = r.dnd_hover_payload::<Item>() {
                if matches!(*p, Item::Key(_) | Item::Knob(_)) {
                    dashed(ui.painter(), list.inner_rect.shrink(2.0));
                }
            }
            if let Some(p) = r.dnd_release_payload::<Item>() {
                drop = Some(((*p).clone(), Item::List));
            }
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("midi_center").show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("Belegung");
                // learn mode
                let learning = match &self.midi.sel {
                    Some(Item::Action(k)) => by_key.get(k).map(|a| (a.label.clone(), "die Taste drücken")),
                    Some(Item::Fader(k)) => midi::fader_label(k).map(|l| (l.to_string(), "den Fader oder Drehregler bewegen")),
                    _ => None,
                };
                if let Some((label, how)) = learning {
                    egui::Frame::new().fill(ACCENT.gamma_multiply(0.35)).corner_radius(8.0).inner_margin(10.0).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("Lernen: {label}")).strong().color(Color32::WHITE));
                            ui.label(format!("– jetzt am Gerät {how}, oder unten ein Feld anklicken."));
                            if ui.button("Abbrechen").clicked() {
                                self.midi.sel = None;
                            }
                        });
                    });
                    ui.add_space(6.0);
                }
                // keys: mapped, pressed at some time, or added by hand
                let mut notes: BTreeSet<u8> = c.show.midi.notes.keys().copied().collect();
                notes.extend(c.midi.seen_notes.iter().copied());
                notes.extend(c.midi.held.iter().copied());
                notes.extend(self.midi.extra_notes.iter().copied());
                ui.label(RichText::new("Tasten").strong());
                if notes.is_empty() {
                    ui.small("Noch keine – eine Taste am Gerät drücken, dann erscheint sie hier.");
                } else {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                        for n in notes {
                            let (r, _) = ui.allocate_exact_size(Vec2::new(96.0, 96.0), Sense::hover());
                            self.key_tile(ui, c, r, n, &by_key, &mut drop, &mut clicked);
                        }
                    });
                }
                ui.add_space(10.0);
                let mut ccs: BTreeSet<u8> = c.show.midi.cc.keys().copied().collect();
                ccs.extend(c.midi.cc.keys().copied());
                ccs.extend(self.midi.extra_cc.iter().copied());
                ui.label(RichText::new("Regler und CC-Tasten").strong());
                if ccs.is_empty() {
                    ui.small("Noch keine – einen Fader oder Drehregler am Gerät bewegen.");
                } else {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                        for cc in ccs {
                            let (r, _) = ui.allocate_exact_size(Vec2::new(230.0, 36.0), Sense::hover());
                            self.knob_slot(ui, c, r, cc, &by_key, &mut drop, &mut clicked);
                        }
                    });
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.small("Von Hand anlegen:");
                    ui.add(egui::DragValue::new(&mut self.midi.new_note).range(0..=127).prefix("Note "));
                    if ui.small_button("+ Taste").clicked() {
                        self.midi.extra_notes.insert(self.midi.new_note);
                    }
                    ui.add(egui::DragValue::new(&mut self.midi.new_cc).range(0..=127).prefix("CC "));
                    if ui.small_button("+ Regler").clicked() {
                        self.midi.extra_cc.insert(self.midi.new_cc);
                    }
                });
                ui.add_space(8.0);
                // details of what is picked
                match &self.midi.sel {
                    Some(Item::Key(n)) => {
                        let a = c.show.midi.notes.get(n).and_then(|k| by_key.get(k));
                        ui.label(RichText::new(format!("Note {n} ({})", note_name(*n))).strong());
                        match a {
                            Some(a) => {
                                ui.label(format!("{} – {}", a.label, if a.hold { "wirkt, solange gedrückt" } else { "bei jedem Druck" }));
                                if !a.help.is_empty() {
                                    ui.small(a.help);
                                }
                            }
                            None => {
                                ui.label("frei – jetzt eine Aktion rechts anklicken");
                            }
                        }
                    }
                    Some(Item::Action(k)) => {
                        if let Some(a) = by_key.get(k) {
                            if !a.help.is_empty() {
                                ui.small(a.help);
                            }
                        }
                    }
                    Some(Item::Knob(cc)) => {
                        ui.label(format!("CC {cc} – jetzt einen Regler oder eine Aktion rechts anklicken."));
                    }
                    _ => {}
                }
            });
        });

        // a click completes (or starts) an assignment
        if let Some(item) = clicked {
            let prev = self.midi.sel.take();
            match prev {
                Some(p) if p != item && assign(&mut c.show.midi, &p, &item) => {}
                Some(p) if p == item => {}
                _ => self.midi.sel = Some(item),
            }
        }
        if let Some((from, to)) = drop {
            if assign(&mut c.show.midi, &from, &to) {
                self.midi.sel = None;
            }
        }
        if egui::DragAndDrop::has_any_payload(ui.ctx()) && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            egui::DragAndDrop::clear_payload(ui.ctx());
        }
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.midi.sel = None;
        }
        // the device learns what is picked in the list
        c.midi.learn = match &self.midi.sel {
            Some(Item::Action(k)) => Some(Learn::Action(k.clone())),
            Some(Item::Fader(k)) => Some(Learn::Fader(k.clone())),
            _ => None,
        };
        if c.show.midi.notes != before.notes || c.show.midi.cc != before.cc {
            // a key that was held may do something else now
            midi::release_all(c);
        }
        if c.show.midi.port != before.port || c.show.midi.enabled != before.enabled {
            c.midi.rescan = true;
        }
        ui.ctx().request_repaint_after(Duration::from_millis(50));
    }

    /// One key of the controller: shows its action, takes drops, can be dragged.
    #[allow(clippy::too_many_arguments)]
    fn key_tile(&mut self, ui: &mut egui::Ui, c: &mut Core, r: Rect, note: u8, by_key: &BTreeMap<String, midi::Action>, drop: &mut Option<(Item, Item)>, clicked: &mut Option<Item>) {
        let key = c.show.midi.notes.get(&note).cloned();
        let act = key.as_ref().and_then(|k| by_key.get(k));
        let resp = ui.interact(r, Id::unique(("midi_key", note)), Sense::click_and_drag());
        resp.dnd_set_drag_payload(Item::Key(note));
        if resp.dragged() {
            if let Some(a) = act {
                ghost(ui.ctx(), &a.label, rgb(a.color).gamma_multiply(0.85));
            }
        }
        if resp.clicked() {
            *clicked = Some(Item::Key(note));
        }
        if let Some(pl) = resp.dnd_release_payload::<Item>() {
            *drop = Some(((*pl).clone(), Item::Key(note)));
        }
        let held = c.midi.held.contains(&note);
        let p = ui.painter();
        let color = act.map(|a| a.color).unwrap_or([50, 54, 64]);
        let fill = if act.is_some() { tile_fill(color, held) } else if held { Color32::from_rgb(90, 90, 100) } else { Color32::from_rgb(45, 50, 61) };
        if held {
            p.rect_filled(r.expand(5.0), 12.0, Color32::from_rgba_unmultiplied(255, 176, 46, 60));
        }
        p.rect_filled(r, 9.0, fill);
        let border = if held {
            Stroke::new(3.0, Color32::from_rgb(255, 176, 46))
        } else if self.midi.sel == Some(Item::Key(note)) {
            Stroke::new(2.5, Color32::from_rgb(160, 216, 255))
        } else if resp.hovered() {
            Stroke::new(2.0, Color32::from_rgb(120, 128, 145))
        } else {
            Stroke::new(2.0, if act.is_some() { rgb(color).gamma_multiply(0.7) } else { Color32::from_rgb(68, 75, 89) })
        };
        p.rect_stroke(r, 9.0, border, StrokeKind::Inside);
        if let Some(pl) = resp.dnd_hover_payload::<Item>() {
            if matches!(*pl, Item::Action(_)) || matches!(*pl, Item::Key(n) if n != note) {
                dashed(p, r.expand(3.0));
            }
        }
        // note number and name, LED for switches, the action
        let small = 11.0;
        p.text(r.min + Vec2::new(7.0, 5.0), Align2::LEFT_TOP, format!("{note} · {}", note_name(note)), FontId::proportional(small), Color32::from_rgb(170, 178, 195));
        if let Some(k) = &key {
            if let Some(on) = midi::is_on(c, k) {
                let led = r.right_top() + Vec2::new(-11.0, 11.0);
                p.circle_filled(led, 4.5, if on { Color32::from_rgb(120, 255, 140) } else { Color32::from_rgb(40, 50, 44) });
                p.circle_stroke(led, 4.5, Stroke::new(1.0, Color32::from_rgb(20, 20, 20)));
            }
        }
        let (text, tc) = match act {
            Some(a) => (a.short.clone(), Color32::WHITE),
            None if key.is_some() => ("(unbekannt)".to_string(), Color32::from_rgb(200, 120, 120)),
            None => ("frei".to_string(), Color32::from_rgb(107, 115, 133)),
        };
        let size = fit_size(p, &text, r.width() - 12.0, r.height() - small - 14.0);
        let g = p.layout(text, FontId::proportional(size), tc, r.width() - 12.0);
        let pos = Pos2::new(r.min.x + 6.0, (r.max.y - 6.0 - g.size().y).max(r.min.y + small + 8.0));
        p.with_clip_rect(r.shrink(2.0)).galley(pos, g, tc);
        let tip = match act {
            Some(a) => format!("{} · Note {note} ({})\n{}{}", a.label, note_name(note), a.help, if a.hold { "\nWirkt, solange gedrückt." } else { "" }),
            None => format!("Note {note} ({}) – frei", note_name(note)),
        };
        resp.context_menu(|ui| {
            if ui.button("Leeren").clicked() {
                *drop = Some((Item::Key(note), Item::List));
                ui.close();
            }
            if let Some(k) = &key {
                if ui.button("Auslösen (testen)").clicked() {
                    midi::run(c, k, true);
                    if act.is_some_and(|a| a.hold) {
                        midi::run(c, k, false);
                    }
                    ui.close();
                }
            }
            if ui.button("Ausblenden").on_hover_text("Nur bis zum nächsten Druck auf die Taste; eine Belegung bleibt.").clicked() {
                self.midi.extra_notes.remove(&note);
                c.midi.seen_notes.remove(&note);
                ui.close();
            }
        });
        resp.on_hover_text(tip);
    }

    /// A fader / knob / CC button: which fader or action it drives, and its value.
    #[allow(clippy::too_many_arguments)]
    fn knob_slot(&mut self, ui: &mut egui::Ui, c: &mut Core, r: Rect, cc: u8, by_key: &BTreeMap<String, midi::Action>, drop: &mut Option<(Item, Item)>, clicked: &mut Option<Item>) {
        let key = c.show.midi.cc.get(&cc).cloned();
        let fader = key.as_deref().and_then(midi::fader_label);
        let act = key.as_ref().and_then(|k| by_key.get(k));
        let label: Option<String> = fader.map(str::to_string).or_else(|| act.map(|a| format!("{} (Taste)", a.short)));
        let resp = ui.interact(r, Id::unique(("midi_knob", cc)), Sense::click_and_drag());
        resp.dnd_set_drag_payload(Item::Knob(cc));
        if resp.dragged() {
            if let Some(l) = &label {
                ghost(ui.ctx(), l, Color32::from_rgb(150, 100, 40));
            }
        }
        if resp.clicked() {
            *clicked = Some(Item::Knob(cc));
        }
        if let Some(pl) = resp.dnd_release_payload::<Item>() {
            *drop = Some(((*pl).clone(), Item::Knob(cc)));
        }
        let p = ui.painter();
        let fill = match (fader, act) {
            (Some(_), _) => Color32::from_rgb(110, 78, 30),
            (None, Some(a)) => tile_fill(a.color, false),
            _ => Color32::from_rgb(45, 50, 61),
        };
        p.rect_filled(r, 8.0, fill);
        let st = if self.midi.sel == Some(Item::Knob(cc)) { Stroke::new(2.5, Color32::from_rgb(160, 216, 255)) } else { Stroke::new(2.0, Color32::from_rgb(68, 75, 89)) };
        p.rect_stroke(r, 8.0, st, StrokeKind::Inside);
        if let Some(pl) = resp.dnd_hover_payload::<Item>() {
            if matches!(*pl, Item::Fader(_) | Item::Action(_)) || matches!(*pl, Item::Knob(n) if n != cc) {
                dashed(p, r.expand(3.0));
            }
        }
        // value bar
        if let Some(v) = c.midi.cc.get(&cc) {
            let w = (r.width() - 8.0) * *v as f32 / 127.0;
            p.rect_filled(Rect::from_min_size(Pos2::new(r.min.x + 4.0, r.max.y - 6.0), Vec2::new(w, 3.0)), 1.0, Color32::from_rgb(255, 176, 46));
        }
        let text = format!("CC {cc}: {}", label.as_deref().unwrap_or("frei"));
        p.with_clip_rect(r.shrink(2.0)).text(r.left_center() + Vec2::new(9.0, -1.0), Align2::LEFT_CENTER, text, FontId::proportional(12.5), if label.is_some() { Color32::WHITE } else { Color32::from_rgb(130, 138, 155) });
        resp.context_menu(|ui| {
            if ui.button("Leeren").clicked() {
                *drop = Some((Item::Knob(cc), Item::List));
                ui.close();
            }
            if ui.button("Ausblenden").on_hover_text("Nur bis zur nächsten Bewegung; eine Belegung bleibt.").clicked() {
                self.midi.extra_cc.remove(&cc);
                c.midi.cc.remove(&cc);
                ui.close();
            }
        });
    }
}

/// The biggest font (13.5 … 8.5) at which every word fits on a line and the text fits the tile.
fn fit_size(p: &egui::Painter, text: &str, width: f32, height: f32) -> f32 {
    let mut size = 13.5f32;
    while size > 8.5 {
        let font = FontId::proportional(size);
        let words_fit = text.split_whitespace().all(|w| p.layout_no_wrap(w.to_string(), font.clone(), Color32::WHITE).size().x <= width);
        if words_fit && p.layout(text.to_string(), font, Color32::WHITE, width).size().y <= height {
            break;
        }
        size -= 0.5;
    }
    size
}

/// An entry of the action list: click it (then press the key), or drag it onto a field.
fn chip(ui: &mut egui::Ui, item: &Item, label: &str, color: Color32, used: Option<&str>, selected: bool, help: &str) -> Option<Item> {
    let font = FontId::proportional(13.0);
    let g = ui.painter().layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let ug = used.map(|u| ui.painter().layout_no_wrap(format!("· {u}"), FontId::proportional(11.0), Color32::from_rgb(255, 214, 140)));
    let w = 22.0 + g.size().x + ug.as_ref().map(|u| u.size().x + 6.0).unwrap_or(0.0);
    let (r, resp) = ui.allocate_exact_size(Vec2::new(w.min(ui.available_width().max(60.0)), 26.0), Sense::click_and_drag());
    resp.dnd_set_drag_payload(item.clone());
    if resp.dragged() {
        ghost(ui.ctx(), label, color.gamma_multiply(0.85));
    }
    let p = ui.painter().with_clip_rect(r);
    let fill = if selected { color.gamma_multiply(0.75) } else if resp.hovered() { color.gamma_multiply(0.5) } else { color.gamma_multiply(0.32) };
    p.rect_filled(r, 6.0, fill);
    p.rect_filled(Rect::from_min_size(r.min, Vec2::new(5.0, r.height())), CornerRadius { nw: 6, sw: 6, ne: 0, se: 0 }, color);
    p.rect_stroke(r, 6.0, Stroke::new(if selected { 2.0 } else { 1.0 }, if selected { Color32::from_rgb(160, 216, 255) } else { color.gamma_multiply(0.6) }), StrokeKind::Inside);
    let ty = r.center().y - g.size().y / 2.0;
    let gx = g.size().x;
    p.galley(Pos2::new(r.min.x + 12.0, ty), g, Color32::WHITE);
    if let Some(u) = ug {
        let uy = r.center().y - u.size().y / 2.0;
        p.galley(Pos2::new(r.min.x + 18.0 + gx, uy), u, Color32::WHITE);
    }
    let clicked = resp.clicked();
    if !help.is_empty() {
        resp.on_hover_text(help);
    }
    clicked.then(|| item.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drag_and_drop_rules() {
        let mut m = MidiConfig::default();
        let (a, b) = (36u8, 51u8);
        // an action onto a key, either way round (click order)
        assert!(assign(&mut m, &Item::Action("tap".into()), &Item::Key(a)));
        assert_eq!(m.notes[&a], "tap");
        assert!(assign(&mut m, &Item::Key(b), &Item::Action("one".into())));
        assert_eq!(m.notes[&b], "one");
        // swap two keys; a key onto itself changes nothing
        assert!(assign(&mut m, &Item::Key(a), &Item::Key(b)));
        assert_eq!((m.notes[&a].as_str(), m.notes[&b].as_str()), ("one", "tap"));
        assert!(!assign(&mut m, &Item::Key(a), &Item::Key(a)));
        // back into the list = free
        assert!(assign(&mut m, &Item::Key(a), &Item::List));
        assert!(!m.notes.contains_key(&a));
        // moving onto a free key moves it
        assert!(assign(&mut m, &Item::Key(b), &Item::Key(a)));
        assert_eq!(m.notes[&a], "tap");
        assert!(!m.notes.contains_key(&b));
        // faders only go onto knobs, actions onto knobs too (CC buttons)
        assert!(!assign(&mut m, &Item::Fader("master".into()), &Item::Key(a)));
        assert!(assign(&mut m, &Item::Fader("master".into()), &Item::Knob(7)));
        assert!(assign(&mut m, &Item::Action("auto".into()), &Item::Knob(20)));
        assert!(assign(&mut m, &Item::Knob(7), &Item::Knob(20)));
        assert_eq!((m.cc[&7].as_str(), m.cc[&20].as_str()), ("auto", "master"));
        assert!(assign(&mut m, &Item::Knob(7), &Item::List));
        assert!(!m.cc.contains_key(&7));
    }

    #[test]
    fn note_names() {
        assert_eq!(note_name(60), "C3");
        assert_eq!(note_name(36), "C1");
        assert_eq!(note_name(37), "C#1");
    }
}
