//! The Trim Monitor for an edge drag with the Selection tool (and the Ripple tool): while the
//! edge of a clip is dragged, the Program monitor shows two pictures side by side, the trimmed
//! clip's new last frame on the left and the next clip's first frame on the right (for an In
//! edge: the previous clip's last frame and the trimmed clip's new first frame), each with its
//! source timecode large over it. Under them the signed offset replaces the left timecode and
//! the clip's new duration the right one. The Timeline marks the moving edge, and the edges of
//! its linked clips, with a red bracket.
//!
//! The frames come from the trim's own numbers: [`Drag::Trim`] holds the delta the release will
//! apply (already held back at the end of the media or at a neighbour), so what is shown is what
//! is committed. The project is not touched while dragging; releasing commits and Escape drops
//! the drag (#580), and either way the Program monitor is back the next frame.
//!
//! Automation ids: `edgeTrim.outgoing`, `edgeTrim.incoming`, `edgeTrim.outgoingTimecode`,
//! `edgeTrim.incomingTimecode`, `edgeTrim.offset`, `edgeTrim.duration`.

use egui::{Align2, Color32, Rect, Stroke, StrokeKind, pos2, vec2};
use filmcraft_edit::Edge;
use filmcraft_project::{ClipId, Sequence, Track, TrackItem};
use filmcraft_time::{Tick, TimeDisplay, format_time};
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::panels::slip_monitor::{overlay_text, signed_timecode};
use crate::panels::timeline::{Drag, Layout, Row};
use crate::panels::trim_monitor::{RIPPLE_RED, ROLL_YELLOW, paint_bracket, picture};
use crate::theme::Tokens;

const VIEW_LEFT: u32 = 7;
const VIEW_RIGHT: u32 = 8;

/// What an edge drag shows: the two pictures, the offset, the clip's new duration.
pub struct Preview {
    pub outgoing: Value,
    pub incoming: Value,
    pub offset: Tick,
    /// The trimmed clip's new duration; for a roll the outgoing clip's.
    pub duration: Tick,
    /// A roll's incoming clip's new duration.
    pub incoming_duration: Option<Tick>,
}

/// Red for a regular trim and a roll, yellow for a ripple, as the bracket on the edge.
fn colour(app: &FilmcraftApp) -> Color32 {
    match &app.tl.drag {
        Some(Drag::Trim { mode: filmcraft_edit::TrimMode::Ripple, .. }) => ROLL_YELLOW,
        _ => RIPPLE_RED,
    }
}

/// True while an edge drag replaces the Program monitor with the trim two-up.
pub fn active(app: &FilmcraftApp) -> bool {
    matches!(app.tl.drag, Some(Drag::Trim { .. } | Drag::Roll { .. })) && preview(app).is_some()
}

/// One side's picture: `it` at timeline time `at`, as the Trim Monitor describes a side.
fn side(app: &FilmcraftApp, seq: &Sequence, it: &TrackItem, at: Tick) -> Value {
    let at = at.clamp(it.start, (it.end() - Tick(1)).max(it.start));
    let media_time = it.source_time_at(at);
    let video = seq.find_item(it.id).and_then(|(tid, _)| seq.track(tid)).is_some_and(|t| t.kind == filmcraft_project::TrackKind::Video);
    let tc = app
        .session
        .project
        .item(it.item)
        .map(|pi| {
            let rate = pi.frame_rate();
            let start = pi.as_media().and_then(|m| m.info.start_timecode).map(|f| rate.tick_of(f)).unwrap_or_default();
            format_time(start + media_time, rate, false, TimeDisplay::Timecode, 48000)
        })
        .unwrap_or_default();
    json!({"clip": it.id.0, "item": it.item.0, "name": it.name, "video": video, "mediaTime": media_time.0, "sourceTimecode": tc})
}

/// The preview of the Trim drag in progress.
pub fn preview(app: &FilmcraftApp) -> Option<Preview> {
    let seq = app.session.active_sequence()?;
    let fd = seq.settings.frame_rate.frame_duration();
    if let Some(Drag::Roll { left, right, delta, .. }) = &app.tl.drag {
        let (_, l) = seq.find_item(*left)?;
        let (_, r) = seq.find_item(*right)?;
        return Some(Preview {
            outgoing: side(app, seq, l, l.end() + *delta - fd),
            incoming: side(app, seq, r, r.start + *delta),
            offset: *delta,
            duration: l.duration + *delta,
            incoming_duration: Some(r.duration - *delta),
        });
    }
    let Some(Drag::Trim { clip, edge, delta, .. }) = &app.tl.drag else { return None };
    let (tid, it) = seq.find_item(*clip)?;
    let track = seq.track(tid)?;
    let touching = |o: &&TrackItem, e: Tick, at_start: bool| o.id != it.id && if at_start { o.start == e } else { o.end() == e };
    let (outgoing, incoming) = match edge {
        Edge::Out => {
            let own = side(app, seq, it, it.end() + *delta - fd);
            let next = track.items.iter().find(|o| touching(o, it.end(), true)).map(|o| side(app, seq, o, o.start)).unwrap_or(Value::Null);
            (own, next)
        }
        Edge::In => {
            let prev = track.items.iter().find(|o| touching(o, it.start, false)).map(|o| side(app, seq, o, o.end() - fd)).unwrap_or(Value::Null);
            let own = side(app, seq, it, it.start + *delta);
            (prev, own)
        }
    };
    let duration = if *edge == Edge::Out { it.duration + *delta } else { it.duration - *delta };
    Some(Preview { outgoing, incoming, offset: *delta, duration, incoming_duration: None })
}

/// The brackets on the edges a drag moves: the dragged clip's and its linked clips' for a trim,
/// both sides of the cut for a roll.
pub fn paint_brackets(app: &FilmcraftApp, p: &egui::Painter, tr: &Track, row: &Row, layout: &Layout) {
    let col = colour(app);
    match &app.tl.drag {
        Some(Drag::Trim { clip, edge, delta, linked, .. }) => {
            let ids: Vec<ClipId> = if *linked { filmcraft_engine::commands::with_links(&app.session, &[*clip]) } else { vec![*clip] };
            for id in ids {
                let Some(it) = tr.item(id) else { continue };
                let at = if *edge == Edge::Out { it.end() } else { it.start } + *delta;
                paint_bracket(p, layout.x_of(at), row, *edge == Edge::Out, col);
            }
        }
        Some(Drag::Roll { left, right, delta, .. }) => {
            if let Some(it) = tr.item(*left) {
                paint_bracket(p, layout.x_of(it.end() + *delta), row, true, col);
            }
            if let Some(it) = tr.item(*right) {
                paint_bracket(p, layout.x_of(it.start + *delta), row, false, col);
            }
        }
        _ => {}
    }
}

/// The two-up in the Program monitor's `rect`.
pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let Some(info) = preview(app) else { return };
    let t = app.tokens;
    let (rate, df) = app.session.active_sequence().map(|q| (q.settings.frame_rate, q.settings.drop_frame)).unwrap_or_default();
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let bar_h = 34.0;
    let gap = 14.0;
    let area = Rect::from_min_max(rect.min + vec2(8.0, 8.0), pos2(rect.max.x - 8.0, rect.max.y - bar_h));
    let half = (area.width() - gap) / 2.0;
    let slots =
        [Rect::from_min_size(area.min, vec2(half, area.height())), Rect::from_min_size(pos2(area.min.x + half + gap, area.min.y), vec2(half, area.height()))];
    let sides = [&info.outgoing, &info.incoming];
    let (ids, views, texs) = (["edgeTrim.outgoing", "edgeTrim.incoming"], [VIEW_LEFT, VIEW_RIGHT], ["edge-trim-outgoing", "edge-trim-incoming"]);
    let mut pics = slots;
    for i in 0..2 {
        pics[i] = if sides[i].is_null() {
            let p = crate::panels::trim_monitor::fit(slots[i], 16.0, 9.0);
            ui.painter().rect_filled(p, 0.0, Color32::BLACK);
            ui.painter().text(p.center(), Align2::CENTER_CENTER, tl!("(gap)"), Tokens::ui(12.0), t.text_faint);
            p
        } else {
            picture(app, ui, slots[i], sides[i], texs[i], views[i]).0
        };
        app.auto.add(ids[i], pics[i], sides[i]["sourceTimecode"].as_str().unwrap_or(""));
    }
    // the moving side is outlined in red
    let col = colour(app);
    let moving: &[usize] = match app.tl.drag {
        Some(Drag::Trim { edge: Edge::In, .. }) => &[1],
        Some(Drag::Roll { .. }) => &[0, 1],
        _ => &[0],
    };
    for m in moving {
        ui.painter().rect_stroke(pics[*m], 0.0, Stroke::new(2.0, col), StrokeKind::Outside);
    }
    // source timecodes, large and white with a dark outline, centred low on each picture
    for i in 0..2 {
        let Some(tc) = sides[i]["sourceTimecode"].as_str() else { continue };
        let size = (pics[i].height() * 0.11).clamp(11.0, 40.0);
        let r = overlay_text(ui.painter(), pos2(pics[i].center().x, pics[i].max.y - size * 0.6), Align2::CENTER_BOTTOM, tc, Tokens::semibold(size));
        app.auto.add(&format!("{}Timecode", ids[i]), r, tc);
    }
    // under them: the signed offset where the left timecode was, the new duration where the right was
    let row_y = rect.max.y - bar_h / 2.0;
    let offset = signed_timecode(app, info.offset);
    let r = ui.painter().text(pos2(pics[0].min.x, row_y), Align2::LEFT_CENTER, &offset, Tokens::semibold(14.0), col);
    app.auto.add("edgeTrim.offset", r, &offset);
    let fmt = |d: Tick| format_time(d, rate, df, TimeDisplay::Timecode, 48000);
    let dur = match info.incoming_duration {
        Some(inc) => format!("{}  |  {}", fmt(info.duration), fmt(inc)),
        None => fmt(info.duration),
    };
    let r = ui.painter().text(pos2(pics[1].max.x, row_y), Align2::RIGHT_CENTER, &dur, Tokens::semibold(14.0), t.hot_text);
    app.auto.add("edgeTrim.duration", r, &dur);
}
