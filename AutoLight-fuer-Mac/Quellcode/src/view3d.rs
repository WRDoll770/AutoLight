//! 2D/3D stage view drawn with the egui painter: floor, truss, fixtures,
//! reference points and live beams (colour, intensity, direction, zoom, strobe, prism, gobo).

use crate::math::*;
use crate::model::*;
use crate::state::Values;
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewMode {
    Persp,
    Top,
    Front,
}

impl ViewMode {
    pub fn label(self) -> &'static str {
        match self {
            ViewMode::Persp => "3D",
            ViewMode::Top => "2D Draufsicht",
            ViewMode::Front => "2D Vorderansicht",
        }
    }
}

pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub target: V3,
    pub mode: ViewMode,
    pub dragging: Option<Drag>,
    /// grid the dragged fixtures snap to (metres, 0 = off)
    pub snap: f32,
    pub labels: bool,
    /// frame the whole rig / the selection on the next draw
    pub fit: Option<Fit>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    All,
    Selection,
}

/// What the primary mouse button is doing right now.
#[derive(Clone, Copy, Debug)]
pub enum Drag {
    /// a fixture is moved (with the whole selection when `group`); `off` = grabbed position -
    /// pointer on the drag plane, `level` = height (top/3D) or depth (front) of that plane
    Fixture { id: u64, group: bool, off: (f32, f32), level: f32 },
    Point { id: u64, off: (f32, f32), level: f32 },
    /// rubber-band selection from this screen point
    Box(Pos2),
    /// rotate / pan the view
    View,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            yaw: 0.55,
            pitch: 0.42,
            dist: 17.0,
            target: V3::new(0.0, 1.6, 1.0),
            mode: ViewMode::Persp,
            dragging: None,
            snap: 0.1,
            labels: false,
            fit: None,
        }
    }
}

/// The row above a view: view modes, names, snapping (when editing), framing.
pub fn toolbar(ui: &mut egui::Ui, cam: &mut Camera, modes: &[ViewMode], edit: bool, has_selection: bool) {
    ui.horizontal_wrapped(|ui| {
        for m in modes {
            ui.selectable_value(&mut cam.mode, *m, m.label());
        }
        ui.separator();
        ui.toggle_value(&mut cam.labels, "Namen");
        if edit {
            egui::ComboBox::from_id_salt(("snap", modes.first().map(|m| m.label()).unwrap_or(""), edit))
                .width(110.0)
                .selected_text(match cam.snap {
                    x if x <= 0.0 => "Raster: aus".to_string(),
                    x => format!("Raster: {:.0} cm", x * 100.0),
                })
                .show_ui(ui, |ui| {
                    for (v, l) in [(0.0, "aus"), (0.05, "5 cm"), (0.1, "10 cm"), (0.25, "25 cm"), (0.5, "50 cm"), (1.0, "1 m")] {
                        ui.selectable_value(&mut cam.snap, v, l);
                    }
                })
                .response
                .on_hover_text("Beim Ziehen rasten die Lampen auf diesem Raster ein");
        }
        if ui.button("Alles zeigen").on_hover_text("Taste F").clicked() {
            cam.fit = Some(Fit::All);
        }
        if has_selection && ui.button("Auswahl zeigen").clicked() {
            cam.fit = Some(Fit::Selection);
        }
    });
}

struct Proj {
    eye: V3,
    right: V3,
    up: V3,
    fwd: V3,
    center: Pos2,
    f: f32,
    scale: f32,
    mode: ViewMode,
    target: V3,
}

impl Proj {
    fn new(cam: &Camera, rect: Rect) -> Proj {
        let (cp, sp) = (cam.pitch.cos(), cam.pitch.sin());
        let eye = cam.target + V3::new(cp * cam.yaw.sin(), sp, cp * cam.yaw.cos()) * cam.dist;
        let fwd = (cam.target - eye).norm();
        let right = fwd.cross(V3::new(0.0, 1.0, 0.0)).norm();
        let up = right.cross(fwd);
        let f = rect.height() * 0.5 / (25.0f32.to_radians()).tan();
        let scale = rect.height() / (cam.dist * 0.9);
        Proj { eye, right, up, fwd, center: rect.center(), f, scale, mode: cam.mode, target: cam.target }
    }

    fn cam_space(&self, p: V3) -> V3 {
        let d = p - self.eye;
        V3::new(d.dot(self.right), d.dot(self.up), d.dot(self.fwd))
    }

    fn from_cam(&self, c: V3) -> Pos2 {
        Pos2::new(self.center.x + c.x * self.f / c.z, self.center.y - c.y * self.f / c.z)
    }

    fn project(&self, p: V3) -> Option<(Pos2, f32)> {
        match self.mode {
            ViewMode::Persp => {
                let c = self.cam_space(p);
                if c.z < 0.15 {
                    return None;
                }
                Some((self.from_cam(c), c.z))
            }
            ViewMode::Top => Some((
                Pos2::new(self.center.x + (p.x - self.target.x) * self.scale, self.center.y + (p.z - self.target.z) * self.scale),
                -p.y,
            )),
            ViewMode::Front => Some((
                Pos2::new(self.center.x + (p.x - self.target.x) * self.scale, self.center.y - (p.y - self.target.y) * self.scale),
                -p.z,
            )),
        }
    }

    fn segment(&self, a: V3, b: V3) -> Option<(Pos2, Pos2)> {
        if self.mode != ViewMode::Persp {
            return Some((self.project(a)?.0, self.project(b)?.0));
        }
        let mut ca = self.cam_space(a);
        let mut cb = self.cam_space(b);
        let near = 0.15;
        if ca.z < near && cb.z < near {
            return None;
        }
        if ca.z < near {
            let t = (near - ca.z) / (cb.z - ca.z);
            ca = ca.lerp(cb, t);
        } else if cb.z < near {
            let t = (near - cb.z) / (ca.z - cb.z);
            cb = cb.lerp(ca, t);
        }
        Some((self.from_cam(ca), self.from_cam(cb)))
    }

    /// Where the ray under screen point `p` meets the horizontal plane y = level (`horizontal`)
    /// or the vertical plane z = level.
    fn hit(&self, p: Pos2, horizontal: bool, level: f32) -> Option<V3> {
        let (o, d) = match self.mode {
            ViewMode::Persp => {
                let x = (p.x - self.center.x) / self.f;
                let y = -(p.y - self.center.y) / self.f;
                (self.eye, (self.right * x + self.up * y + self.fwd).norm())
            }
            ViewMode::Top => {
                let (x, z) = self.unproject_plane(p);
                (V3::new(x, 1000.0, z), V3::new(0.0, -1.0, 0.0))
            }
            ViewMode::Front => {
                let (x, y) = self.unproject_plane(p);
                (V3::new(x, y, 1000.0), V3::new(0.0, 0.0, -1.0))
            }
        };
        let (od, dd) = if horizontal { (o.y, d.y) } else { (o.z, d.z) };
        if dd.abs() < 1e-4 {
            return None;
        }
        let t = (level - od) / dd;
        if !(0.0..=500.0).contains(&t) {
            return None;
        }
        Some(o + d * t)
    }

    fn unproject_plane(&self, p: Pos2) -> (f32, f32) {
        let x = self.target.x + (p.x - self.center.x) / self.scale;
        let y = match self.mode {
            ViewMode::Top => self.target.z + (p.y - self.center.y) / self.scale,
            _ => self.target.y - (p.y - self.center.y) / self.scale,
        };
        (x, y)
    }
}

fn hull(mut pts: Vec<Pos2>) -> Vec<Pos2> {
    pts.sort_by(|a, b| (a.x, a.y).partial_cmp(&(b.x, b.y)).unwrap_or(std::cmp::Ordering::Equal));
    pts.dedup_by(|a, b| (a.x - b.x).abs() < 0.01 && (a.y - b.y).abs() < 0.01);
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: Pos2, a: Pos2, b: Pos2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower: Vec<Pos2> = vec![];
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0.0 {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Vec<Pos2> = vec![];
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0.0 {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn rgba(c: [f32; 3], a: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0) as u8,
        (a.clamp(0.0, 1.0) * 255.0) as u8,
    )
}

pub struct ViewOpts<'a> {
    /// selected fixtures (the last one is the "main" one)
    pub selected: &'a [u64],
    pub highlight_point: Option<u64>,
    /// fixtures and points can be moved with the mouse / arrow keys
    pub edit: bool,
    /// rubber-band selection, Cmd+A, Esc
    pub multi: bool,
    /// a click on empty space reports the floor point there (to aim fixtures at it)
    pub aim: bool,
}

#[derive(Default)]
pub struct ViewResult {
    pub clicked_fixture: Option<u64>,
    pub clicked_point: Option<u64>,
    /// Shift or Cmd/Ctrl was held: add to / toggle in the selection
    pub additive: bool,
    pub clicked_empty: bool,
    /// where a click on empty space hit the floor (front view: the plane z = 0)
    pub floor: Option<V3>,
    pub box_selected: Option<Vec<u64>>,
    pub select_all: bool,
    pub clear_selection: bool,
    pub moved: bool,
}

/// Apply a view result to a selection list (click, Shift/Cmd-click, rubber band, Cmd+A, Esc).
/// `allowed` filters what may be selected.
pub fn update_selection(sel: &mut Vec<u64>, r: &ViewResult, all: &[u64], allowed: impl Fn(u64) -> bool) {
    if r.select_all {
        *sel = all.iter().copied().filter(|id| allowed(*id)).collect();
    }
    if r.clear_selection {
        sel.clear();
    }
    if let Some(id) = r.clicked_fixture.filter(|id| allowed(*id)) {
        if r.additive {
            if let Some(k) = sel.iter().position(|x| *x == id) {
                sel.remove(k);
            } else {
                sel.push(id);
            }
        } else if !(r.moved && sel.contains(&id)) {
            *sel = vec![id];
        }
    }
    if r.clicked_empty && !r.additive && r.floor.is_none() {
        sel.clear();
    }
    if let Some(b) = &r.box_selected {
        if !r.additive {
            sel.clear();
        }
        for id in b.iter().copied().filter(|id| allowed(*id)) {
            if !sel.contains(&id) {
                sel.push(id);
            }
        }
    }
}

struct Beam {
    depth: f32,
    cone: Vec<Pos2>,
    core: Vec<Pos2>,
    spot: Vec<Pos2>,
    color: [f32; 3],
    strength: f32,
    gobo: bool,
    spot_center: Option<Pos2>,
}

pub fn draw(ui: &mut egui::Ui, cam: &mut Camera, show: &mut Show, live: &HashMap<u64, Values>, opts: &ViewOpts, time: f64) -> ViewResult {
    let size = ui.available_size().max(Vec2::new(200.0, 160.0));
    let (resp, painter) = ui.allocate_painter(size, Sense::click_and_drag());
    let rect = resp.rect;
    let painter = painter.with_clip_rect(rect);
    let mut result = ViewResult::default();
    if let Some(fit) = cam.fit.take() {
        frame(cam, show, if fit == Fit::Selection { opts.selected } else { &[] }, rect);
    }

    // ---- interaction
    let proj0 = Proj::new(cam, rect);
    let mods = ui.input(|i| i.modifiers);
    let additive = mods.shift || mods.command;
    let pick = |p: Pos2, show: &Show| -> Option<(bool, u64)> {
        let mut best: Option<((bool, u64), f32)> = None;
        for f in &show.fixtures {
            let ty = show.ty(&f.type_id);
            if let Some((s, _)) = proj0.project(f.head_pos(ty)) {
                let d = s.distance(p);
                if d < 16.0 && best.map(|b| d < b.1).unwrap_or(true) {
                    best = Some(((true, f.id), d));
                }
            }
        }
        for pt in &show.points {
            if let Some((s, _)) = proj0.project(V3::from_arr(pt.pos)) {
                let d = s.distance(p);
                if d < 12.0 && best.map(|b| d < b.1).unwrap_or(true) {
                    best = Some(((false, pt.id), d));
                }
            }
        }
        best.map(|b| b.0)
    };
    // plane the mouse moves things on: horizontal (top view, 3D) or vertical (front view)
    let horizontal = cam.mode != ViewMode::Front;
    let plane_ab = |v: V3| if horizontal { (v.x, v.z) } else { (v.x, v.y) };
    let level_of = |pos: [f32; 3]| if horizontal { pos[1] } else { pos[2] };

    if resp.clicked() {
        if let Some(p) = resp.interact_pointer_pos() {
            result.additive = additive;
            match pick(p, show) {
                Some((true, id)) => result.clicked_fixture = Some(id),
                Some((false, id)) => result.clicked_point = Some(id),
                None => {
                    result.clicked_empty = true;
                    if opts.aim {
                        result.floor = proj0.hit(p, horizontal, 0.0);
                    }
                }
            }
        }
    }
    if resp.double_clicked() {
        match resp.interact_pointer_pos().and_then(|p| pick(p, show)) {
            Some((true, id)) => {
                if let Some(f) = show.fixtures.iter().find(|f| f.id == id) {
                    cam.target = f.head_pos(show.ty(&f.type_id));
                    if cam.mode == ViewMode::Persp {
                        cam.dist = cam.dist.min(9.0);
                    }
                }
            }
            Some((false, id)) => {
                if let Some(pt) = show.point(id) {
                    cam.target = V3::from_arr(pt.pos);
                }
            }
            None => frame(cam, show, &[], rect),
        }
    }
    if resp.drag_started_by(egui::PointerButton::Primary) {
        let start = resp.interact_pointer_pos();
        let hit = start.and_then(|p| pick(p, show));
        cam.dragging = match (hit, start) {
            (Some((true, id)), Some(p)) if opts.edit => {
                let f = show.fixtures.iter().find(|f| f.id == id);
                let level = f.map(|f| level_of(f.pos)).unwrap_or(0.0);
                let group = opts.selected.contains(&id) && opts.selected.len() > 1;
                match (f, proj0.hit(p, horizontal, level)) {
                    (Some(f), Some(h)) => {
                        let (a, b) = plane_ab(h);
                        let (fa, fb) = plane_ab(V3::from_arr(f.pos));
                        Some(Drag::Fixture { id, group, off: (fa - a, fb - b), level })
                    }
                    _ => Some(Drag::View),
                }
            }
            (Some((false, id)), Some(p)) if opts.edit => {
                let pt = show.point(id).map(|x| x.pos);
                let level = pt.map(level_of).unwrap_or(0.0);
                match (pt, proj0.hit(p, horizontal, level)) {
                    (Some(pos), Some(h)) => {
                        let (a, b) = plane_ab(h);
                        let (pa, pb) = plane_ab(V3::from_arr(pos));
                        Some(Drag::Point { id, off: (pa - a, pb - b), level })
                    }
                    _ => Some(Drag::View),
                }
            }
            (None, Some(p)) if opts.multi && (cam.mode != ViewMode::Persp || mods.shift) => Some(Drag::Box(p)),
            _ => Some(Drag::View),
        };
    }
    let delta = resp.drag_delta();
    if resp.dragged_by(egui::PointerButton::Primary) {
        let ptr = resp.interact_pointer_pos();
        match (cam.dragging, ptr) {
            (Some(Drag::Fixture { id, group, off, level }), Some(p)) => {
                if let Some(h) = proj0.hit(p, horizontal, level) {
                    let (a, b) = plane_ab(h);
                    let snap = |v: f32| if cam.snap > 0.0 { (v / cam.snap).round() * cam.snap } else { v };
                    let (na, nb) = (snap(a + off.0), snap(b + off.1));
                    if let Some(f) = show.fixtures.iter().find(|f| f.id == id) {
                        let (fa, fb) = plane_ab(V3::from_arr(f.pos));
                        let (da, db) = (na - fa, nb - fb);
                        if da != 0.0 || db != 0.0 {
                            let moving: Vec<u64> = if group { opts.selected.to_vec() } else { vec![id] };
                            for f in show.fixtures.iter_mut().filter(|f| moving.contains(&f.id)) {
                                shift_pos(&mut f.pos, horizontal, da, db);
                            }
                            result.moved = true;
                        }
                    }
                    if !group && !opts.selected.contains(&id) {
                        result.clicked_fixture = Some(id);
                        result.additive = false;
                    }
                    result.moved = true;
                }
            }
            (Some(Drag::Point { id, off, level }), Some(p)) => {
                if let Some(h) = proj0.hit(p, horizontal, level) {
                    let (a, b) = plane_ab(h);
                    let snap = |v: f32| if cam.snap > 0.0 { (v / cam.snap).round() * cam.snap } else { v };
                    if let Some(pt) = show.points.iter_mut().find(|x| x.id == id) {
                        let (pa, pb) = plane_ab(V3::from_arr(pt.pos));
                        shift_pos(&mut pt.pos, horizontal, snap(a + off.0) - pa, snap(b + off.1) - pb);
                    }
                    result.clicked_point = Some(id);
                }
            }
            (Some(Drag::Box(_)), _) => {}
            _ => {
                if cam.mode == ViewMode::Persp {
                    cam.yaw -= delta.x * 0.008;
                    cam.pitch = (cam.pitch + delta.y * 0.006).clamp(-0.2, 1.5);
                } else {
                    pan_2d(cam, delta, proj0.scale);
                }
            }
        }
    }
    if resp.drag_stopped() {
        if let (Some(Drag::Box(a)), Some(b)) = (cam.dragging, resp.interact_pointer_pos().or(ui.input(|i| i.pointer.latest_pos()))) {
            let r = Rect::from_two_pos(a, b);
            if r.width() > 4.0 || r.height() > 4.0 {
                let ids = show
                    .fixtures
                    .iter()
                    .filter(|f| proj0.project(f.head_pos(show.ty(&f.type_id))).map(|(s, _)| r.contains(s)).unwrap_or(false))
                    .map(|f| f.id)
                    .collect();
                result.box_selected = Some(ids);
                result.additive = additive;
            }
        }
        cam.dragging = None;
    }
    if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) {
        if cam.mode == ViewMode::Persp {
            let s = cam.dist / rect.height() * 0.9;
            cam.target = cam.target - proj0.right * (delta.x * s) + proj0.up * (delta.y * s);
        } else {
            pan_2d(cam, delta, proj0.scale);
        }
    }
    if resp.hovered() {
        let (scroll, pinch, hover) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta(), i.pointer.hover_pos()));
        let factor = pinch * (scroll * 0.0015).exp();
        if (factor - 1.0).abs() > 1e-4 {
            let before = hover.map(|p| proj0.unproject_plane(p));
            cam.dist = (cam.dist / factor).clamp(1.5, 120.0);
            // 2D: zoom towards the mouse
            if let (Some(p), Some((a, b)), true) = (hover, before, cam.mode != ViewMode::Persp) {
                let new = rect.height() / (cam.dist * 0.9);
                cam.target.x = a - (p.x - proj0.center.x) / new;
                if cam.mode == ViewMode::Top {
                    cam.target.z = b - (p.y - proj0.center.y) / new;
                } else {
                    cam.target.y = b + (p.y - proj0.center.y) / new;
                }
            }
        }
        // keyboard (only while the mouse is over the view and no text field is being typed in)
        if !ui.ctx().egui_wants_keyboard_input() {
            ui.input(|i| {
                if i.key_pressed(egui::Key::F) {
                    cam.fit = Some(if opts.selected.is_empty() { Fit::All } else { Fit::Selection });
                }
                if opts.multi {
                    if i.key_pressed(egui::Key::Escape) {
                        result.clear_selection = true;
                    }
                    if i.modifiers.command && i.key_pressed(egui::Key::A) {
                        result.select_all = true;
                    }
                }
                if opts.edit && !opts.selected.is_empty() {
                    let step = if i.modifiers.shift { 1.0 } else if cam.snap > 0.0 { cam.snap } else { 0.1 };
                    let mut d = [0.0f32; 3];
                    if i.key_pressed(egui::Key::ArrowLeft) {
                        d[0] -= step;
                    }
                    if i.key_pressed(egui::Key::ArrowRight) {
                        d[0] += step;
                    }
                    let vert = if cam.mode == ViewMode::Front { 1 } else { 2 };
                    let sign = if cam.mode == ViewMode::Front { 1.0 } else { -1.0 };
                    if i.key_pressed(egui::Key::ArrowUp) {
                        d[vert] += step * sign;
                    }
                    if i.key_pressed(egui::Key::ArrowDown) {
                        d[vert] -= step * sign;
                    }
                    if i.key_pressed(egui::Key::PageUp) {
                        d[1] += step;
                    }
                    if i.key_pressed(egui::Key::PageDown) {
                        d[1] -= step;
                    }
                    if d != [0.0; 3] {
                        for f in show.fixtures.iter_mut().filter(|f| opts.selected.contains(&f.id)) {
                            for k in 0..3 {
                                f.pos[k] = ((f.pos[k] + d[k]) * 1000.0).round() / 1000.0;
                            }
                            f.pos[1] = f.pos[1].max(0.0);
                        }
                        result.moved = true;
                    }
                }
            });
        }
    }
    if opts.multi && resp.hovered() {
        resp.ctx.set_cursor_icon(match cam.dragging {
            Some(Drag::Fixture { .. }) | Some(Drag::Point { .. }) => egui::CursorIcon::Grabbing,
            Some(Drag::Box(_)) => egui::CursorIcon::Crosshair,
            _ => egui::CursorIcon::Default,
        });
    }
    let hovered: Option<(bool, u64)> = if cam.dragging.is_none() { resp.hover_pos().and_then(|p| pick(p, show)) } else { None };

    let proj = Proj::new(cam, rect);

    // ---- background & floor
    let bg_top = Color32::from_rgb(10, 11, 20);
    let bg_bottom = Color32::from_rgb(22, 20, 34);
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), bg_top);
    mesh.colored_vertex(rect.right_top(), bg_top);
    mesh.colored_vertex(rect.right_bottom(), bg_bottom);
    mesh.colored_vertex(rect.left_bottom(), bg_bottom);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(Shape::mesh(mesh));

    let [sw, sh, sd] = show.stage;
    let x0 = -(sw / 2.0 + 3.0);
    let x1 = sw / 2.0 + 3.0;
    let z0 = -sd / 2.0;
    let z1 = sd / 2.0 + 5.0;
    // stage platform
    let stage_poly: Vec<Pos2> = [V3::new(-sw / 2.0, 0.0, z0), V3::new(sw / 2.0, 0.0, z0), V3::new(sw / 2.0, 0.0, sd / 4.0), V3::new(-sw / 2.0, 0.0, sd / 4.0)]
        .iter()
        .filter_map(|p| proj.project(*p).map(|x| x.0))
        .collect();
    if stage_poly.len() == 4 && cam.mode != ViewMode::Front {
        painter.add(Shape::convex_polygon(stage_poly, Color32::from_rgb(28, 28, 40), Stroke::new(1.0, Color32::from_rgb(60, 60, 85))));
    }
    let grid = Stroke::new(1.0, Color32::from_rgba_unmultiplied(90, 90, 130, 50));
    let mut x = x0.floor();
    while x <= x1 {
        if let Some((a, b)) = proj.segment(V3::new(x, 0.0, z0), V3::new(x, 0.0, z1)) {
            painter.line_segment([a, b], grid);
        }
        x += 1.0;
    }
    let mut z = z0.floor();
    while z <= z1 {
        if let Some((a, b)) = proj.segment(V3::new(x0, 0.0, z), V3::new(x1, 0.0, z)) {
            painter.line_segment([a, b], grid);
        }
        z += 1.0;
    }
    // back wall outline
    for (a, b) in [
        (V3::new(-sw / 2.0, 0.0, z0), V3::new(-sw / 2.0, sh, z0)),
        (V3::new(sw / 2.0, 0.0, z0), V3::new(sw / 2.0, sh, z0)),
        (V3::new(-sw / 2.0, sh, z0), V3::new(sw / 2.0, sh, z0)),
    ] {
        if let Some((a, b)) = proj.segment(a, b) {
            painter.line_segment([a, b], Stroke::new(1.0, Color32::from_rgb(50, 50, 75)));
        }
    }

    // truss: one bar per hanging row
    let mut rows: Vec<(f32, f32, f32, f32)> = vec![];
    for f in show.fixtures.iter().filter(|f| f.hanging) {
        let key = ((f.pos[1] * 4.0).round() / 4.0, (f.pos[2] * 4.0).round() / 4.0);
        match rows.iter_mut().find(|r| (r.0 - key.0).abs() < 0.01 && (r.1 - key.1).abs() < 0.01) {
            Some(r) => {
                r.2 = r.2.min(f.pos[0]);
                r.3 = r.3.max(f.pos[0]);
            }
            None => rows.push((key.0, key.1, f.pos[0], f.pos[0])),
        }
    }
    for (y, z, xa, xb) in rows {
        for dy in [0.05f32, 0.3] {
            if let Some((a, b)) = proj.segment(V3::new(xa - 0.8, y + dy, z), V3::new(xb + 0.8, y + dy, z)) {
                painter.line_segment([a, b], Stroke::new(2.0, Color32::from_rgb(95, 95, 110)));
            }
        }
    }

    // ---- beams
    let mut beams: Vec<Beam> = vec![];
    for f in &show.fixtures {
        let Some(v) = live.get(&f.id) else { continue };
        let ty = show.ty(&f.type_id);
        let moving = show.is_moving(f);
        let mut dim = v.dimmer;
        let has_light_color = v.color.iter().any(|c| *c > 0.02);
        if !has_light_color {
            dim = 0.0;
        }
        if v.strobe > 0.01 {
            let hz = 2.0 + 13.0 * v.strobe as f64;
            if fract(time * hz) > 0.3 {
                dim = 0.0;
            }
        }
        if dim < 0.02 {
            continue;
        }
        let head = f.head_pos(ty);
        let (pan, tilt) = if moving { (v.pan_deg, v.tilt_deg) } else { (0.0, 0.0) };
        let dir = f.beam_dir(pan, tilt);
        let base_angle = ty.map(|t| t.physical.beam_angle).unwrap_or(25.0);
        let angle = if moving { base_angle * (0.45 + 1.1 * v.zoom) * (1.0 - 0.6 * v.iris) } else { base_angle };
        let half = (angle * 0.5).to_radians().clamp(0.01, 1.2);
        const MAX_LEN: f32 = 12.0;
        // distance along a ray until it meets the floor or the back wall
        let ray_len = |d: V3| -> (f32, bool) {
            let mut len = MAX_LEN;
            let mut hit = false;
            if d.y < -0.02 {
                let t = -head.y / d.y;
                if t > 0.0 && t < len {
                    len = t;
                    hit = true;
                }
            }
            if d.z < -0.02 {
                let t = (z0 - head.z) / d.z;
                if t > 0.0 && t < len {
                    len = t;
                    hit = true;
                }
            }
            (len, hit)
        };
        let prism_n = if v.prism > 0.5 { 3 } else { 1 };
        for k in 0..prism_n {
            let mut d = dir;
            if prism_n > 1 {
                let helper = if d.y.abs() < 0.9 { V3::new(0.0, 1.0, 0.0) } else { V3::new(1.0, 0.0, 0.0) };
                let u = d.cross(helper).norm();
                let w = d.cross(u).norm();
                let a = std::f32::consts::TAU * k as f32 / 3.0 + (time as f32) * v.prism_rot * 3.0;
                d = (d + (u * a.cos() + w * a.sin()) * 0.12).norm();
            }
            let helper = if d.y.abs() < 0.9 { V3::new(0.0, 1.0, 0.0) } else { V3::new(1.0, 0.0, 0.0) };
            let u = d.cross(helper).norm();
            let w = d.cross(u).norm();
            let (len, hits_floor) = ray_len(d);
            let end = head + d * len;
            let tan_h = half.tan();
            let mut ring = vec![];
            let mut core_ring = vec![];
            let mut spot = vec![];
            let mut all_hit = hits_floor;
            for i in 0..24 {
                let a = std::f32::consts::TAU * i as f32 / 24.0;
                let off = u * a.cos() + w * a.sin();
                // each edge ray of the cone ends where it meets the floor / back wall
                let edge = (d + off * tan_h).norm();
                let (el, eh) = ray_len(edge);
                all_hit &= eh;
                let p = head + edge * el;
                if let Some((s, _)) = proj.project(p) {
                    ring.push(s);
                    spot.push(s);
                }
                let inner = (d + off * (tan_h * 0.45)).norm();
                let (il, _) = ray_len(inner);
                if let Some((s, _)) = proj.project(head + inner * il) {
                    core_ring.push(s);
                }
            }
            if !all_hit {
                spot.clear();
            }
            let Some((apex, depth)) = proj.project(head) else { continue };
            let mut cone = ring.clone();
            cone.push(apex);
            let mut core_pts = core_ring.clone();
            core_pts.push(apex);
            beams.push(Beam {
                depth,
                cone: hull(cone),
                core: hull(core_pts),
                spot: hull(spot),
                color: v.color,
                // wide beams spread their light over a bigger area
                strength: dim / prism_n as f32 * (28.0 / angle.max(1.0)).clamp(0.25, 1.0),
                gobo: v.gobo > 0,
                spot_center: if hits_floor { proj.project(end).map(|x| x.0) } else { None },
            });
        }
    }
    beams.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));
    for b in &beams {
        if b.spot.len() >= 3 {
            painter.add(Shape::convex_polygon(b.spot.clone(), rgba(b.color, 0.35 * b.strength), Stroke::NONE));
            if b.gobo {
                if let Some(c) = b.spot_center {
                    for i in 0..6 {
                        let a = std::f32::consts::TAU * i as f32 / 6.0 + time as f32;
                        let p = c + Vec2::new(a.cos(), a.sin() * 0.5) * 9.0;
                        painter.circle_filled(p, 2.5, Color32::from_rgba_unmultiplied(0, 0, 0, 160));
                    }
                }
            }
        }
        if b.cone.len() >= 3 {
            painter.add(Shape::convex_polygon(b.cone.clone(), rgba(b.color, 0.10 * b.strength), Stroke::NONE));
        }
        if b.core.len() >= 3 {
            painter.add(Shape::convex_polygon(b.core.clone(), rgba(b.color, 0.16 * b.strength), Stroke::NONE));
        }
    }

    // ---- reference points
    for pt in &show.points {
        if let Some((s, _)) = proj.project(V3::from_arr(pt.pos)) {
            let hl = opts.highlight_point == Some(pt.id);
            let c = if hl { Color32::from_rgb(255, 220, 60) } else { Color32::from_rgb(90, 200, 255) };
            let r = if hl { 7.0 } else { 5.0 };
            painter.add(Shape::convex_polygon(
                vec![s + Vec2::new(0.0, -r), s + Vec2::new(r, 0.0), s + Vec2::new(0.0, r), s + Vec2::new(-r, 0.0)],
                c,
                Stroke::new(1.0, Color32::BLACK),
            ));
            if cam.labels || hl || hovered == Some((false, pt.id)) {
                painter.text(s + Vec2::new(8.0, -8.0), egui::Align2::LEFT_BOTTOM, &pt.name, egui::FontId::proportional(11.0), c);
            }
        }
    }

    // ---- fixtures
    let mut order: Vec<&Fixture> = show.fixtures.iter().collect();
    order.sort_by(|a, b| {
        let da = proj.project(V3::from_arr(a.pos)).map(|x| x.1).unwrap_or(0.0);
        let db = proj.project(V3::from_arr(b.pos)).map(|x| x.1).unwrap_or(0.0);
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });
    for f in order {
        let ty = show.ty(&f.type_id);
        let head = f.head_pos(ty);
        let Some((hs, depth)) = proj.project(head) else { continue };
        let body = ty.map(|t| t.physical.size).unwrap_or([0.3, 0.3, 0.3]);
        let px = match cam.mode {
            ViewMode::Persp => (body[0].max(body[2]) * 0.5 * proj.f / depth).clamp(3.0, 30.0),
            _ => (body[0].max(body[2]) * 0.5 * proj.scale).clamp(4.0, 30.0),
        };
        let v = live.get(&f.id).copied().unwrap_or_default();
        let lit = rgba(v.color, 0.25 + 0.75 * v.dimmer);
        let moving = show.is_moving(f);
        if let Some((bs, _)) = proj.project(V3::from_arr(f.pos)) {
            if moving {
                painter.line_segment([bs, hs], Stroke::new((px * 0.5).max(2.0), Color32::from_rgb(45, 45, 52)));
                painter.rect_filled(Rect::from_center_size(bs, Vec2::new(px * 1.8, px * 0.6)), 2.0, Color32::from_rgb(38, 38, 46));
            }
        }
        if moving {
            painter.circle_filled(hs, px, Color32::from_rgb(30, 30, 38));
            painter.circle_stroke(hs, px, Stroke::new(1.0, Color32::from_rgb(90, 90, 105)));
            painter.circle_filled(hs, px * 0.55, lit);
        } else {
            let r = Rect::from_center_size(hs, Vec2::new(px * 2.0, px * 1.4));
            painter.rect_filled(r, 3.0, Color32::from_rgb(30, 30, 38));
            painter.rect_stroke(r, 3.0, Stroke::new(1.0, Color32::from_rgb(90, 90, 105)), egui::StrokeKind::Inside);
            painter.circle_filled(hs, px * 0.5, lit);
        }
        if opts.selected.contains(&f.id) {
            let main = opts.selected.last() == Some(&f.id);
            painter.circle_stroke(hs, px + 4.0, Stroke::new(if main { 2.5 } else { 1.8 }, Color32::from_rgb(255, 210, 60)));
        }
        if hovered == Some((true, f.id)) {
            painter.circle_stroke(hs, px + 7.0, Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 140)));
        }
        if cam.labels {
            painter.text(hs + Vec2::new(0.0, px + 3.0), egui::Align2::CENTER_TOP, &f.name, egui::FontId::proportional(10.0), Color32::from_gray(170));
        }
    }

    // ---- rubber band
    if let (Some(Drag::Box(a)), Some(b)) = (cam.dragging, ui.input(|i| i.pointer.latest_pos())) {
        let r = Rect::from_two_pos(a, b);
        painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(255, 210, 60, 25));
        painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_rgb(255, 210, 60)), egui::StrokeKind::Inside);
    }

    // ---- hover info
    if let (Some((true, id)), Some(p)) = (hovered, resp.hover_pos()) {
        if let Some(f) = show.fixtures.iter().find(|f| f.id == id) {
            let txt = format!("{}  ·  U{} / {}  ·  {:.1} / {:.1} / {:.1} m", f.name, f.universe, f.address, f.pos[0], f.pos[1], f.pos[2]);
            let galley = painter.layout_no_wrap(txt, egui::FontId::proportional(12.0), Color32::from_gray(235));
            let at = p + Vec2::new(14.0, 10.0);
            let r = Rect::from_min_size(at, galley.size()).expand(4.0);
            painter.rect_filled(r, 4.0, Color32::from_rgba_unmultiplied(15, 15, 22, 220));
            painter.galley(at, galley, Color32::WHITE);
        }
    }

    // ---- legend
    let hint = match cam.mode {
        ViewMode::Persp if opts.edit => "Ziehen: drehen · Lampe ziehen: verschieben · ⇧ ziehen: Rahmen · Klick/⇧-Klick: auswählen · F: alles zeigen",
        ViewMode::Persp if opts.multi => "Ziehen: drehen · Rechts ziehen: verschieben · ⇧ ziehen: Rahmen · ⇧/⌘-Klick: mehrere · F: alles zeigen",
        ViewMode::Persp => "Ziehen: drehen · Rechts ziehen: verschieben · Mausrad: Zoom · Doppelklick: fokussieren · F: alles zeigen",
        _ if opts.edit => "Lampen ziehen: verschieben · Leer ziehen: Rahmen-Auswahl · ⇧/⌘-Klick: mehrere · Pfeile: schieben (⇧ = 1 m) · Rechts ziehen: Ansicht",
        _ if opts.multi => "Leer ziehen: Rahmen-Auswahl · ⇧/⌘-Klick: mehrere · Rechts ziehen: Ansicht · Mausrad: Zoom",
        _ => "Ziehen: Ansicht verschieben · Mausrad: Zoom · F: alles zeigen",
    };
    painter.text(rect.left_bottom() + Vec2::new(8.0, -6.0), egui::Align2::LEFT_BOTTOM, hint, egui::FontId::proportional(11.0), Color32::from_gray(120));
    painter.text(rect.left_top() + Vec2::new(8.0, 6.0), egui::Align2::LEFT_TOP, cam.mode.label(), egui::FontId::proportional(12.0), Color32::from_gray(150));
    if opts.multi && !opts.selected.is_empty() {
        painter.text(
            rect.right_top() + Vec2::new(-8.0, 6.0),
            egui::Align2::RIGHT_TOP,
            format!("{} ausgewählt", opts.selected.len()),
            egui::FontId::proportional(12.0),
            Color32::from_rgb(255, 210, 60),
        );
    }
    if cam.mode == ViewMode::Top {
        if let Some((s, _)) = proj.project(V3::new(0.0, 0.0, z1 - 1.0)) {
            painter.text(s, egui::Align2::CENTER_CENTER, "Publikum", egui::FontId::proportional(12.0), Color32::from_gray(110));
        }
    }
    result
}

fn shift_pos(pos: &mut [f32; 3], horizontal: bool, da: f32, db: f32) {
    pos[0] += da;
    if horizontal {
        pos[2] += db;
    } else {
        pos[1] = (pos[1] + db).max(0.0);
    }
}

fn pan_2d(cam: &mut Camera, delta: Vec2, scale: f32) {
    cam.target.x -= delta.x / scale;
    if cam.mode == ViewMode::Top {
        cam.target.z -= delta.y / scale;
    } else {
        cam.target.y += delta.y / scale;
    }
}

/// Point the camera at all fixtures and points (or only `ids`) so they fill the view.
fn frame(cam: &mut Camera, show: &Show, ids: &[u64], rect: Rect) {
    let mut pts: Vec<V3> = vec![];
    for f in show.fixtures.iter().filter(|f| ids.is_empty() || ids.contains(&f.id)) {
        pts.push(V3::from_arr(f.pos));
        pts.push(f.head_pos(show.ty(&f.type_id)));
    }
    if ids.is_empty() {
        pts.extend(show.points.iter().map(|p| V3::from_arr(p.pos)));
    }
    if pts.is_empty() {
        let [w, h, d] = show.stage;
        pts = vec![V3::new(-w / 2.0, 0.0, -d / 2.0), V3::new(w / 2.0, h, d / 2.0)];
    }
    let mut lo = pts[0];
    let mut hi = pts[0];
    for p in &pts {
        lo = V3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = V3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    let margin = V3::new(1.0, 1.0, 1.0);
    let (lo, hi) = (lo - margin, hi + margin);
    let c = (lo + hi) * 0.5;
    let ext = hi - lo;
    let aspect = (rect.width() / rect.height().max(1.0)).max(0.2);
    cam.target = c;
    cam.dist = match cam.mode {
        ViewMode::Persp => {
            let r = (ext.len() * 0.5).max(1.5);
            r / 22f32.to_radians().tan() * if aspect < 1.0 { 1.0 / aspect } else { 1.0 }
        }
        ViewMode::Top => ext.z.max(ext.x / aspect) / 0.9,
        ViewMode::Front => ext.y.max(ext.x / aspect) / 0.9,
    }
    .clamp(1.5, 120.0);
}
