//! FilmCraft Pro: what a transition looks like as a picture, drawn the same in the Effects panel
//! (its icon) and on the timeline (its block): a dissolve is the outgoing picture's light half
//! handing over to the incoming one along a diagonal, a dip falls to its colour and rises again,
//! a push or slide is an arrow, a wipe an edge sweeping over, an iris a shape opening, and so on.
//! Drawn from the transition's id, so a new transition finds its family by its name.

use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, pos2, vec2};

/// The picture families transitions are drawn in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Glyph {
    /// A cross-fade: the diagonal from the outgoing picture to the incoming one.
    Dissolve,
    /// Down to a colour (`Some(white)`), then up: `Some(false)` black, `Some(true)` white.
    Dip(Option<bool>),
    /// The incoming picture moving in: an arrow.
    Slide,
    /// An edge sweeping across.
    Wipe,
    /// A shape opening from the middle.
    Iris,
    /// A sweep around the centre.
    Clock,
    /// Nested frames.
    Zoom,
    /// A burst of light.
    Light,
    /// A turn in depth.
    Turn,
    /// A broken, shaking line.
    Grunge,
    /// Two fades crossing (an audio crossfade).
    Crossfade,
}

/// The family transition `id` is drawn in.
pub(crate) fn glyph_for(id: &str, audio: bool) -> Glyph {
    let has = |w: &str| id.contains(w);
    if audio {
        Glyph::Crossfade
    } else if has("dip_to") {
        Glyph::Dip(if has("white") {
            Some(true)
        } else if has("black") {
            Some(false)
        } else {
            None
        })
    } else if has("iris") || has("inset") {
        Glyph::Iris
    } else if has("clock") || has("radial_wipe") {
        Glyph::Clock
    } else if has("wipe") || has("barn") || has("center_split") || has("checker") || has("louver") || has("slice") {
        Glyph::Wipe
    } else if has("push") || has("slide") || has("whip") || has("split") || has("stretch") || has("travel") || has("pull") || (has("roll") && !has("3d")) {
        Glyph::Slide
    } else if has("zoom") {
        Glyph::Zoom
    } else if ["flash", "glow", "flare", "light", "leak", "ray", "burn", "chroma", "phosphor", "solarize"].iter().any(|w| has(w)) {
        Glyph::Light
    } else if ["3d", "spin", "flip", "fold", "mirror", "cube", "page"].iter().any(|w| has(w)) {
        Glyph::Turn
    } else if ["glitch", "chaos", "earthquake", "flicker", "vhs", "tv_power", "glass", "kaleidoscope"].iter().any(|w| has(w)) {
        Glyph::Grunge
    } else {
        Glyph::Dissolve
    }
}

/// The fade across a whole timeline block, for the families whose picture is a fade over time
/// (a dissolve, a dip, a crossfade): `shade` fills the incoming (or dipped) part, `line` traces
/// the fade. Others draw nothing here; their icon goes next to the name.
pub(crate) fn fade_across(p: &Painter, r: Rect, g: Glyph, line: Stroke, shade: Color32) -> bool {
    match g {
        Glyph::Dissolve => {
            p.add(Shape::convex_polygon(vec![r.left_bottom(), r.right_top(), r.right_bottom()], shade, Stroke::NONE));
            p.line_segment([r.left_bottom(), r.right_top()], line);
            true
        }
        Glyph::Dip(white) => {
            let fill = match white {
                Some(true) => Color32::from_white_alpha(150),
                Some(false) => Color32::from_black_alpha(110),
                None => shade,
            };
            let mid = pos2(r.center().x, r.max.y);
            p.add(Shape::convex_polygon(vec![r.left_top(), mid, r.left_bottom()], fill, Stroke::NONE));
            p.add(Shape::convex_polygon(vec![r.right_top(), r.right_bottom(), mid], fill, Stroke::NONE));
            p.add(Shape::line(vec![r.left_top(), mid, r.right_top()], line));
            true
        }
        _ => false,
    }
}

/// The family's icon inside `r` (a square, a few pixels to a timeline block's height).
pub(crate) fn icon(p: &Painter, r: Rect, g: Glyph, line: Stroke, fill: Color32) {
    let c = r.center();
    let (w, h) = (r.width(), r.height());
    let at = |u: f32, v: f32| pos2(r.min.x + w * u, r.min.y + h * v);
    match g {
        Glyph::Dissolve | Glyph::Dip(_) => {
            p.rect_stroke(r, 1.5, line, egui::StrokeKind::Inside);
            fade_across(p, r.shrink(1.0), g, line, fill);
        }
        Glyph::Crossfade => {
            let n = 10;
            let curve = |rise: bool| -> Vec<Pos2> {
                (0..=n)
                    .map(|i| {
                        let u = i as f32 / n as f32;
                        let k = u * std::f32::consts::FRAC_PI_2;
                        at(u, 1.0 - if rise { k.sin() } else { k.cos() })
                    })
                    .collect()
            };
            p.add(Shape::line(curve(true), line));
            p.add(Shape::line(curve(false), line));
        }
        Glyph::Slide => {
            p.rect_stroke(r, 1.5, line, egui::StrokeKind::Inside);
            p.line_segment([at(0.2, 0.5), at(0.8, 0.5)], line);
            p.add(Shape::line(vec![at(0.55, 0.25), at(0.8, 0.5), at(0.55, 0.75)], line));
        }
        Glyph::Wipe => {
            p.rect_stroke(r, 1.5, line, egui::StrokeKind::Inside);
            p.rect_filled(Rect::from_min_max(r.min, at(0.55, 1.0)), 1.5, fill);
            p.line_segment([at(0.55, 0.0), at(0.55, 1.0)], line);
        }
        Glyph::Iris => {
            p.rect_stroke(r, 1.5, line, egui::StrokeKind::Inside);
            p.circle(c, w.min(h) * 0.28, fill, line);
        }
        Glyph::Clock => {
            p.circle_stroke(c, w.min(h) * 0.45, line);
            let rad = w.min(h) * 0.45;
            let pie: Vec<Pos2> = std::iter::once(c)
                .chain((0..=8).map(|i| {
                    let a = -std::f32::consts::FRAC_PI_2 + i as f32 / 8.0 * std::f32::consts::PI * 1.25;
                    c + vec2(a.cos(), a.sin()) * rad
                }))
                .collect();
            p.add(Shape::convex_polygon(pie, fill, Stroke::NONE));
        }
        Glyph::Zoom => {
            p.rect_stroke(r, 1.5, line, egui::StrokeKind::Inside);
            p.rect_stroke(Rect::from_center_size(c, r.size() * 0.5), 1.0, line, egui::StrokeKind::Inside);
            for corner in [r.left_top(), r.right_top(), r.left_bottom(), r.right_bottom()] {
                p.line_segment([corner, c + (corner - c) * 0.5], line);
            }
        }
        Glyph::Light => {
            let rad = w.min(h) * 0.48;
            for i in 0..8 {
                let a = i as f32 / 8.0 * std::f32::consts::TAU;
                let d = vec2(a.cos(), a.sin());
                p.line_segment([c + d * rad * 0.45, c + d * rad], line);
            }
            p.circle_filled(c, rad * 0.28, fill);
        }
        Glyph::Turn => {
            let quad = vec![at(0.15, 0.2), at(0.7, 0.05), at(0.7, 0.95), at(0.15, 0.8)];
            p.add(Shape::convex_polygon(quad.clone(), fill, Stroke::NONE));
            p.add(Shape::closed_line(quad, line));
            p.line_segment([at(0.82, 0.2), at(0.82, 0.8)], line);
        }
        Glyph::Grunge => {
            p.rect_stroke(r, 1.5, line, egui::StrokeKind::Inside);
            p.add(Shape::line(vec![at(0.1, 0.6), at(0.3, 0.3), at(0.45, 0.7), at(0.6, 0.25), at(0.75, 0.65), at(0.9, 0.4)], line));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_family_finds_its_transitions() {
        assert_eq!(glyph_for("cross_dissolve", false), Glyph::Dissolve);
        assert_eq!(glyph_for("film_dissolve_legacy", false), Glyph::Dissolve);
        assert_eq!(glyph_for("dip_to_black", false), Glyph::Dip(Some(false)));
        assert_eq!(glyph_for("dip_to_white_legacy", false), Glyph::Dip(Some(true)));
        assert_eq!(glyph_for("dip_to_color", false), Glyph::Dip(None));
        assert_eq!(glyph_for("push", false), Glyph::Slide);
        assert_eq!(glyph_for("roll_3d", false), Glyph::Turn);
        assert_eq!(glyph_for("linear_wipe", false), Glyph::Wipe);
        assert_eq!(glyph_for("clock_wipe", false), Glyph::Clock);
        assert_eq!(glyph_for("iris_round", false), Glyph::Iris);
        assert_eq!(glyph_for("cross_zoom", false), Glyph::Zoom);
        assert_eq!(glyph_for("light_leak", false), Glyph::Light);
        assert_eq!(glyph_for("glitch", false), Glyph::Grunge);
        assert_eq!(glyph_for("constant_power", true), Glyph::Crossfade);
    }
}
