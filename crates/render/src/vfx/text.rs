//! Text burn-ins: Simple Text and Metadata & Timecode Burn-in.

use filmcraft_project::EffectInstance;
use filmcraft_text::{Align, ParagraphStyle, TextStyle, layout, render};
use filmcraft_time::TimeDisplay;

use super::{FxCtx, Image, Vec2, bv, chv, cv, fv, pv, tv};
use crate::graphics::{bounded_raster_size, paint_mask};

/// Where and how [`draw_text`] sets its text: font family, anchor, pixel size, alignment code
/// (0 left, 1 centre, 2 right), colour and opacity of the black box behind it.
#[derive(Clone, Copy)]
pub(crate) struct TextLook<'a> {
    pub family: &'a str,
    pub pos: Vec2,
    pub px: f32,
    pub align: u32,
    pub color: [f32; 4],
    pub box_alpha: f32,
}

/// Draw `text` with its first baseline's cap height centred on `pos` (layer pixels), aligned
/// left/centre/right on `pos.x`, over an optional black box.
pub(crate) fn draw_text(img: &mut Image, text: &str, look: TextLook<'_>) {
    let TextLook { family, pos, px, align, color, box_alpha } = look;
    if text.is_empty() || !pos.x.is_finite() || !pos.y.is_finite() || !px.is_finite() || px <= 0.0 {
        return;
    }
    let al = match align {
        0 => Align::Left,
        2 => Align::Right,
        _ => Align::Center,
    };
    let st = TextStyle { family: family.into(), style: "Regular".into(), size: px, ..Default::default() };
    let l = layout(text, &st, &ParagraphStyle { align: al, ..Default::default() });
    let vm = filmcraft_text::fonts::face(filmcraft_text::resolve(family, "Regular").face).metrics(px);
    let (bx, by) = (pos.x as f32, pos.y as f32 + vm.cap_height / 2.0);
    let b = l.bounds;
    // `rasterize` works in `i32` device pixels (plus a margin): a position near the limit would overflow it
    const MAX_DEVICE_COORD: f32 = (1u32 << 29) as f32;
    if ![bx + b[0], by + b[1], bx + b[2], by + b[3]].iter().all(|v| v.is_finite() && v.abs() < MAX_DEVICE_COORD) {
        return;
    }
    // checked before the box is painted: text that cannot be drawn leaves nothing behind
    // the dimensions `rasterize` allocates: its floor/ceil rounding and one-pixel margins included
    let db = render::device_bounds(&l, &render::at(bx, by.round()));
    let (rx0, ry0) = (f64::from(db[0]).floor() - 1.0, f64::from(db[1]).floor() - 1.0);
    if bounded_raster_size((f64::from(db[2]).ceil() + 1.0 - rx0).max(1.0) as f32, (f64::from(db[3]).ceil() + 1.0 - ry0).max(1.0) as f32).is_none() {
        return;
    }
    if box_alpha > 0.0 {
        let pad = px * 0.25;
        let boxp = filmcraft_text::Path::rect(bx + b[0] - pad, by + b[1] - pad, bx + b[2] + pad, by + b[3] + pad);
        if let Some(bb) = boxp.bounds() {
            let (x0, y0) = (bb.0.floor() as i32, bb.1.floor() as i32);
            // the size comes from the project: an oversized box is skipped, not allocated
            if let Some((w, h)) = bounded_raster_size(bb.2.ceil() - x0 as f32, bb.3.ceil() - y0 as f32) {
                let m = filmcraft_text::raster::fill(&boxp, w, h, -x0 as f32, -y0 as f32);
                paint_mask(img, &m, x0, y0, [0.0, 0.0, 0.0, 1.0], box_alpha.clamp(0.0, 1.0));
            }
        }
    }
    let (m, x0, y0) = render::rasterize(&l, &render::at(bx, by.round()));
    paint_mask(img, &m, x0, y0, crate::graphics::premul_linear(color), 1.0);
}

/// Simple Text: a single block of text burned into the clip.
pub fn simple_text(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let text = tv(e, "text");
    let pos = pv(e, "position", cx, img);
    let size = (fv(e, "size", cx) * cx.px_scale).max(2.0);
    let family = ["Inter", "JetBrains Mono"][chv(e, "font").min(1) as usize];
    let color = cv(e, "color", cx);
    let bg = fv(e, "bg_opacity", cx) / 100.0;
    draw_text(img, &text, TextLook { family, pos, px: size, align: chv(e, "alignment"), color, box_alpha: bg });
}

/// The burn-in's Time Format choices, in the order of the effect's `time_format` list.
const TIME_FORMATS: [TimeDisplay; 4] = [TimeDisplay::Timecode, TimeDisplay::Feet35, TimeDisplay::Feet16, TimeDisplay::Frames];

/// The film time format (not Timecode) of a burn-in's timecode sources, which the host formats.
pub(crate) fn film_time_format(e: &EffectInstance) -> Option<TimeDisplay> {
    let display = TIME_FORMATS[(chv(e, "time_format") as usize).min(TIME_FORMATS.len() - 1)];
    (e.effect == "metadata_burnin" && display != TimeDisplay::Timecode && matches!(chv(e, "source"), 0 | 1)).then_some(display)
}

/// The text a Metadata & Timecode Burn-in shows.
pub(crate) fn burnin_text(e: &EffectInstance, cx: &FxCtx) -> String {
    // Time Format applies to the two timecode sources; Timecode keeps the precomputed string
    // (drop-frame aware), the film formats are formatted by the host
    let display = TIME_FORMATS[(chv(e, "time_format") as usize).min(TIME_FORMATS.len() - 1)];
    let body = match chv(e, "source") {
        0 if display != TimeDisplay::Timecode => cx.env.and_then(|env| env.sequence_time(display)).unwrap_or_else(|| cx.timecode.to_string()),
        0 => cx.timecode.to_string(),
        1 if display != TimeDisplay::Timecode => {
            cx.env.and_then(|env| env.media_time(display)).unwrap_or_else(|| cx.env.map_or_else(|| cx.timecode.to_string(), |env| env.media_timecode()))
        }
        1 => cx.env.map_or_else(|| cx.timecode.to_string(), |env| env.media_timecode()),
        2 => cx.clip_name.to_string(),
        3 => cx.env.map_or_else(|| cx.clip_name.to_string(), |env| env.file_name()),
        4 => {
            let fps = cx.env.map_or(30.0, |env| env.frame_rate());
            format!("{}", (cx.seconds * fps).round() as i64)
        }
        5 => cx.env.map(|env| env.sequence_name()).unwrap_or_default(),
        _ => elapsed_text(cx.seconds),
    };
    let prefix = tv(e, "prefix");
    if prefix.is_empty() { body } else { format!("{prefix} {body}") }
}

/// The stopwatch source: time since the clip began as `mm:ss.cc` (hundredths), with hours when there
/// are some, so the burn-in counts up like a stopwatch.
pub(crate) fn elapsed_text(seconds: f64) -> String {
    let cs = (seconds.max(0.0) * 100.0).floor() as u64;
    let (h, m, s, c) = (cs / 360_000, cs / 6000 % 60, cs / 100 % 60, cs % 100);
    if h > 0 { format!("{h}:{m:02}:{s:02}.{c:02}") } else { format!("{m:02}:{s:02}.{c:02}") }
}

/// What the Timer effect shows, apart from where and how it is drawn.
pub(crate) struct TimerSpec {
    /// 0 count up, 1 count down, 2 frames.
    pub mode: u32,
    pub start: f64,
    pub end: f64,
    pub speed: f64,
    /// 0 h:mm:ss, 1 mm:ss, 2 ss, 3 mm:ss.cc, 4 mm:ss:ff, 5 custom pattern.
    pub format: u32,
    pub pattern: String,
    pub leading_zeros: bool,
    pub hide_hours: bool,
    pub fps: f64,
}

/// Seconds of `from..to` (ticks) during which the timer runs: its switch holds each keyframe's value
/// until the next one, and before the first keyframe has that first value.
pub(crate) fn running_seconds(switch: &[(i64, bool)], fixed: bool, from: i64, to: i64) -> f64 {
    if to <= from {
        return 0.0;
    }
    let state_at = |t: i64| switch.iter().rev().find(|(k, _)| *k <= t).or(switch.first()).map_or(fixed, |(_, on)| *on);
    let mut cuts: Vec<i64> = switch.iter().map(|(k, _)| *k).filter(|k| *k > from && *k < to).collect();
    cuts.insert(0, from);
    cuts.push(to);
    let on: i64 = cuts.windows(2).filter(|w| state_at(w[0])).map(|w| w[1] - w[0]).sum();
    on as f64 / filmcraft_time::TICKS_PER_SECOND as f64
}

/// The timer's value in seconds after `seconds` of the clip: counting up from `start` (holding at
/// `end` when that is later), or down from `start` (holding at `end`, never below zero).
pub(crate) fn timer_value(t: &TimerSpec, seconds: f64) -> f64 {
    let run = seconds.max(0.0) * t.speed.max(0.0);
    match t.mode {
        1 => (t.start - run).max(t.end.max(0.0)),
        _ if t.end > t.start => (t.start + run).min(t.end),
        _ => t.start + run,
    }
}

/// The timer's text for a value in seconds.
pub(crate) fn timer_text(t: &TimerSpec, value: f64) -> String {
    let fps = if t.fps.is_finite() && t.fps > 0.0 { t.fps } else { 30.0 };
    let v = if value.is_finite() { value.max(0.0) } else { 0.0 };
    if t.mode == 2 {
        return format!("{}", (v * fps + 1e-6).floor() as u64);
    }
    let cs = (v * 100.0 + 1e-6).floor() as u64;
    let secs = cs / 100;
    let (h, m, s, c) = (secs / 3600, secs / 60 % 60, secs % 60, cs % 100);
    let ff = ((v - secs as f64) * fps + 1e-6).floor() as u64;
    let first = |n: u64| if t.leading_zeros { format!("{n:02}") } else { n.to_string() };
    match t.format {
        0 if h > 0 || !t.hide_hours => format!("{}:{m:02}:{s:02}", first(h)),
        0 => format!("{}:{s:02}", first(m)),
        1 => format!("{}:{s:02}", first(secs / 60)),
        2 => first(secs),
        3 => format!("{}:{s:02}.{c:02}", first(secs / 60)),
        4 => format!("{}:{s:02}:{ff:02}", first(secs / 60)),
        _ => apply_pattern(&t.pattern, [h, m, s, c, ff]),
    }
}

/// A custom pattern: `hh` `h` `mm` `ss` `cc` `ff` become the zero-padded hours (`h`: unpadded), minutes,
/// seconds, hundredths and frames; any other character is kept.
fn apply_pattern(pattern: &str, [h, m, s, c, ff]: [u64; 5]) -> String {
    let mut out = String::new();
    let mut rest = pattern;
    while let Some(ch) = rest.chars().next() {
        let two = |tok: &str| rest.starts_with(tok);
        let (text, used) = if two("hh") {
            (format!("{h:02}"), 2)
        } else if two("mm") {
            (format!("{m:02}"), 2)
        } else if two("ss") {
            (format!("{s:02}"), 2)
        } else if two("cc") {
            (format!("{c:02}"), 2)
        } else if two("ff") {
            (format!("{ff:02}"), 2)
        } else if ch == 'h' {
            (h.to_string(), 1)
        } else {
            (ch.to_string(), ch.len_utf8())
        };
        out.push_str(&text);
        rest = &rest[used..];
    }
    out
}

/// Timer: a stopwatch or countdown set as text, with its own number format, speed and colours.
pub fn timer(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let spec = TimerSpec {
        mode: chv(e, "mode"),
        start: f64::from(fv(e, "start", cx)),
        end: f64::from(fv(e, "end", cx)),
        speed: f64::from(fv(e, "speed", cx)),
        format: chv(e, "format"),
        pattern: tv(e, "pattern"),
        leading_zeros: bv(e, "leading_zeros"),
        hide_hours: bv(e, "hide_hours"),
        fps: cx.env.map_or(30.0, |env| env.frame_rate()),
    };
    // time counts only while the Running switch is on, so keyframing it pauses and resumes the timer
    let switch: Vec<(i64, bool)> =
        e.param("running").map_or_else(Vec::new, |p| p.keyframes.iter().filter_map(|k| Some((k.time.0, k.value.as_bool()?))).collect());
    let fixed = bv(e, "running");
    let to = cx.t.0;
    let from = to - (cx.seconds * filmcraft_time::TICKS_PER_SECOND as f64).round() as i64;
    let value = timer_value(&spec, running_seconds(&switch, fixed, from, to));
    let body = timer_text(&spec, value);
    let text = format!("{}{body}{}", tv(e, "prefix"), tv(e, "suffix"));
    let warn = f64::from(fv(e, "warn_below", cx));
    let color = if warn > 0.0 && spec.mode != 2 && value < warn { cv(e, "warn_color", cx) } else { cv(e, "color", cx) };
    let family = if bv(e, "mono") { "JetBrains Mono" } else { "Inter" };
    let pos = pv(e, "position", cx, img);
    let size = (fv(e, "size", cx) * cx.px_scale).max(2.0);
    draw_text(img, &text, TextLook { family, pos, px: size, align: chv(e, "alignment"), color, box_alpha: fv(e, "bg_opacity", cx) / 100.0 });
}

/// The Number Counter's value at `progress` (0 = start, 1 = end; outside that range it carries on
/// past either end, so a keyframed overshoot shows).
pub(crate) fn counter_value(start: f64, end: f64, progress: f64) -> f64 {
    start + (end - start) * progress
}

/// A number with `decimals` places and, when asked, commas between thousands.
pub(crate) fn counter_text(value: f64, decimals: usize, separator: bool) -> String {
    let v = if value.is_finite() { value } else { 0.0 };
    let s = format!("{:.*}", decimals.min(6), v.abs());
    let (whole, frac) = s.split_once('.').map_or((s.as_str(), None), |(w, f)| (w, Some(f)));
    let mut grouped = String::new();
    for (i, c) in whole.chars().enumerate() {
        if separator && i > 0 && (whole.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(c);
    }
    // no "-0" once rounded
    let neg = v < 0.0 && s.chars().any(|c| c.is_ascii_digit() && c != '0');
    format!("{}{grouped}{}", if neg { "-" } else { "" }, frac.map(|f| format!(".{f}")).unwrap_or_default())
}

/// Number Counter: counts from Start to End, straight across the clip or along a keyframed (and
/// eased) Progress.
pub fn number_counter(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let keyed = e.param("progress").is_some_and(|p| !p.keyframes.is_empty());
    let progress = if keyed || chv(e, "timing") == 1 {
        f64::from(fv(e, "progress", cx)) / 100.0
    } else {
        cx.env.map_or(0.0, |env| (env.clip_offset() / env.clip_seconds().max(1e-9)).clamp(0.0, 1.0))
    };
    let value = counter_value(f64::from(fv(e, "start", cx)), f64::from(fv(e, "end", cx)), progress);
    let decimals = fv(e, "decimals", cx).round().clamp(0.0, 6.0) as usize;
    let text = format!("{}{}{}", tv(e, "prefix"), counter_text(value, decimals, bv(e, "separator")), tv(e, "suffix"));
    let family = if bv(e, "mono") { "JetBrains Mono" } else { "Inter" };
    let pos = pv(e, "position", cx, img);
    let size = (fv(e, "size", cx) * cx.px_scale).max(2.0);
    draw_text(
        img,
        &text,
        TextLook { family, pos, px: size, align: chv(e, "alignment"), color: cv(e, "color", cx), box_alpha: fv(e, "bg_opacity", cx) / 100.0 },
    );
}

#[cfg(test)]
mod counter_tests {
    use super::{counter_text, counter_value};

    /// Either end can be anything: counting up, down, or from 20 to 50, progress runs between them.
    #[test]
    fn the_count_runs_between_any_two_values() {
        assert_eq!(counter_value(20.0, 50.0, 0.0), 20.0);
        assert_eq!(counter_value(20.0, 50.0, 1.0), 50.0);
        let mid = counter_value(20.0, 50.0, 0.5);
        assert!(mid > 20.0 && mid < 50.0);
        assert!(counter_value(1_000_000.0, 0.0, 0.25) > counter_value(1_000_000.0, 0.0, 0.75), "counts down too");
    }

    #[test]
    fn numbers_are_grouped_and_rounded_as_asked() {
        assert_eq!(counter_text(1_000_000.0, 0, true), "1,000,000");
        assert_eq!(counter_text(1_000_000.0, 0, false), "1000000");
        assert_eq!(counter_text(-1234.567, 2, true), "-1,234.57");
        assert_eq!(counter_text(999.4, 0, true), "999");
        assert_eq!(counter_text(-0.2, 0, true), "0", "no minus on a zero");
    }
}

#[cfg(test)]
mod timer_tests {
    use super::{TimerSpec, running_seconds, timer_text, timer_value};

    /// Switching Running off holds the time and switching it on again carries on from there, so the
    /// total is shorter than the clip by the paused stretch.
    #[test]
    fn a_keyframed_running_switch_pauses_and_resumes() {
        let s = filmcraft_time::TICKS_PER_SECOND;
        let switch = [(0, true), (2 * s, false), (5 * s, true)];
        assert!((running_seconds(&switch, true, 0, 2 * s) - 2.0).abs() < 1e-9);
        assert!((running_seconds(&switch, true, 0, 4 * s) - 2.0).abs() < 1e-9, "held while paused");
        assert!((running_seconds(&switch, true, 0, 7 * s) - 4.0).abs() < 1e-9, "carries on after");
        assert!((running_seconds(&[], false, 0, 3 * s)).abs() < 1e-9, "an unkeyframed switch off never runs");
        assert!((running_seconds(&[], true, 0, 3 * s) - 3.0).abs() < 1e-9);
    }

    fn spec(mode: u32, format: u32) -> TimerSpec {
        TimerSpec { mode, start: 0.0, end: 0.0, speed: 1.0, format, pattern: String::new(), leading_zeros: true, hide_hours: true, fps: 25.0 }
    }

    /// A stopwatch grows with the clip and a countdown shrinks, each faster at a higher speed, and a
    /// countdown holds at its end value instead of going negative.
    #[test]
    fn counting_up_grows_counting_down_shrinks_and_holds() {
        let up = spec(0, 1);
        assert!(timer_value(&up, 5.0) > timer_value(&up, 2.0));
        let mut fast = spec(0, 1);
        fast.speed = 2.0;
        assert!(timer_value(&fast, 5.0) > timer_value(&up, 5.0));
        let mut down = spec(1, 1);
        down.start = 10.0;
        assert!(timer_value(&down, 6.0) < timer_value(&down, 2.0));
        assert!(timer_value(&down, 100.0) >= 0.0 && timer_value(&down, 100.0) == timer_value(&down, 200.0), "holds at the end");
        down.end = 3.0;
        assert!(timer_value(&down, 100.0) == 3.0);
    }

    /// Each format reads the same moment differently; none shows a field the format leaves out.
    #[test]
    fn formats_show_the_fields_they_name() {
        let v = 3725.46; // 1 h 2 min 5 s 46 hundredths
        let text = |format| timer_text(&spec(0, format), v);
        assert!(text(0).starts_with("01:") && text(0).matches(':').count() == 2, "h:mm:ss shows the hour");
        assert!(!text(1).contains('.') && text(1).starts_with("62:"), "mm:ss counts the hour as minutes");
        assert!(!text(2).contains(':'), "ss is one number");
        assert!(text(3).ends_with(".46"), "hundredths");
        assert!(text(4).ends_with(":11"), "frames at 25 fps: {}", text(4));
        let mut s = spec(0, 0);
        assert!(timer_text(&s, 65.0).matches(':').count() == 1, "the hour hides while it is zero");
        s.hide_hours = false;
        assert!(timer_text(&s, 65.0).matches(':').count() == 2, "and shows when asked");
        s.leading_zeros = false;
        assert!(timer_text(&s, 65.0).len() < "00:01:05".len(), "no padding on the first field");
        assert_eq!(timer_text(&spec(2, 1), 2.0), "50", "frames mode counts frames");
    }

    #[test]
    fn a_custom_pattern_replaces_its_tokens_and_keeps_other_text() {
        let mut s = spec(0, 5);
        s.pattern = "T-mm min ss s".into();
        let out = timer_text(&s, 125.0);
        assert!(out.starts_with("T-02") && out.contains("05"), "{out}");
        assert!(out.ends_with(" s") && out.contains("min"), "{out}");
    }
}

/// Metadata & Timecode Burn-in: sequence / media timecode, names or frame count in a box.
pub fn metadata_burnin(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let text = burnin_text(e, cx);
    let size = (fv(e, "size", cx) / 100.0 * img.h as f32).max(6.0);
    let (w, h) = (img.w as f64, img.h as f64);
    let margin = (size as f64) * 1.2;
    let (pos, align) = match chv(e, "alignment") {
        0 => (Vec2::new(w / 2.0, h - margin), 1),
        1 => (Vec2::new(margin, h - margin), 0),
        2 => (Vec2::new(w - margin, h - margin), 2),
        3 => (Vec2::new(w / 2.0, margin), 1),
        4 => (Vec2::new(margin, margin), 0),
        5 => (Vec2::new(w - margin, margin), 2),
        _ => (pv(e, "position", cx, img), 1),
    };
    let family = if matches!(chv(e, "source"), 0 | 1 | 4 | 6) { "JetBrains Mono" } else { "Inter" };
    draw_text(img, &text, TextLook { family, pos, px: size, align, color: cv(e, "color", cx), box_alpha: fv(e, "opacity", cx) / 100.0 });
}

#[cfg(test)]
mod elapsed_tests {
    use super::elapsed_text;

    /// The Elapsed Time source counts up with the clip: each moment reads differently and later, minutes
    /// roll over at 60 s, and an hour shows as a leading hours field.
    #[test]
    fn the_stopwatch_source_counts_up() {
        let at: Vec<String> = [0.0, 0.5, 1.0, 59.99, 60.0, 61.5].iter().map(|s| elapsed_text(*s)).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "reads later each time: {at:?}");
        assert!(elapsed_text(61.5).starts_with("01:"), "a minute in");
        assert!(elapsed_text(3700.0).starts_with("1:"), "an hour in shows the hour");
        assert_eq!(elapsed_text(-3.0), elapsed_text(0.0), "never negative");
    }
}
