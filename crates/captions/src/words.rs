//! FilmCraft Pro: word-by-word captions. [`render_caption_at`] draws a caption at a moment of it,
//! with the track style's word animation ([`WordAnimation`]): the spoken word highlighted (its own
//! colour, an optional box behind it, a size, a pop as it starts), words revealed as they are
//! spoken, or only the spoken word. It also draws the Pro style extras that need no timing:
//! capitals, hidden punctuation, a drop shadow and an offset.
//!
//! Word times come from [`Caption::words`] (made from the transcript); a caption whose words were
//! edited since, or one imported from a caption file, gets times spread over its duration by
//! length, so every caption can animate.

use filmcraft_project::{Caption, CaptionAlign, CaptionAnchor, CaptionStyle, WordAnimation};
use filmcraft_text::{ParagraphStyle, layout, render};
use filmcraft_time::{TICKS_PER_SECOND, Tick};

use crate::burn::{MAX_CAPTION_SIZE_1080, MAX_OUTLINE_RADIUS, MAX_OVERLAY_PIXELS, Overlay, caption_style, dilate, lin, vtt_overrides, wrap};

/// The time a word takes to grow into place with [`CaptionStyle::pop`].
const POP: Tick = Tick(TICKS_PER_SECOND / 10);
const MAX_SHADOW: f32 = 64.0;

/// Whether the style needs this renderer (anything beyond the plain caption look).
pub fn wants_words(style: &CaptionStyle) -> bool {
    style.words != WordAnimation::Off || style.uppercase || style.hide_punctuation || style.shadow > 0.0 || style.offset != [0.0, 0.0]
}

/// The text as shown: capitals and hidden punctuation applied.
pub fn display_word(word: &str, style: &CaptionStyle) -> String {
    let mut s: String =
        if style.hide_punctuation { word.chars().filter(|c| !matches!(c, ',' | '.' | ';' | ':' | '"' | '“' | '”')).collect() } else { word.to_string() };
    if style.uppercase {
        s = s.to_uppercase();
    }
    s
}

/// When each of the caption's `n` shown words is spoken, relative to its start: the transcript's
/// times when they still match the words, otherwise spread over the caption by length.
pub fn word_times(c: &Caption, shown: &[String]) -> Vec<(Tick, Tick)> {
    if c.words.len() == shown.len() && !shown.is_empty() {
        return c.words.iter().map(|w| (w.start.max(Tick(0)), w.end.max(w.start))).collect();
    }
    let weights: Vec<i64> = shown.iter().map(|w| w.chars().count() as i64 + 1).collect();
    let total: i64 = weights.iter().sum::<i64>().max(1);
    let dur = c.duration.0.max(0);
    let mut at = 0i64;
    weights
        .iter()
        .map(|w| {
            let a = (dur as i128 * at as i128 / total as i128) as i64;
            at += w;
            let b = (dur as i128 * at as i128 / total as i128) as i64;
            (Tick(a), Tick(b))
        })
        .collect()
}

/// The word being spoken at `at` (the last one that has started), or None before the first.
fn active(times: &[(Tick, Tick)], at: Tick) -> Option<usize> {
    times.iter().rposition(|(s, _)| *s <= at)
}

/// A word on a line: its index among the caption's words and its byte range in the line.
struct Placed {
    index: usize,
    range: std::ops::Range<usize>,
}

/// Lay out and rasterise caption `c` at `at` (relative to its start) for a `w`×`h` frame.
pub fn render_caption_at(c: &Caption, style: &CaptionStyle, w: usize, h: usize, at: Tick) -> Option<Overlay> {
    if w == 0 || h == 0 {
        return None;
    }
    let scale = h as f32 / 1080.0;
    let px = (style.size.clamp(4.0, MAX_CAPTION_SIZE_1080) * scale).clamp(4.0, h as f32);
    let max_w = w as f32 * 0.9;
    let ts = caption_style(&style.font, &style.font_style, px);
    // the words as shown, by source line
    let src_lines: Vec<Vec<String>> =
        c.plain_lines().iter().map(|l| l.split_whitespace().map(|wd| display_word(wd, style)).filter(|wd| !wd.is_empty()).collect::<Vec<_>>()).collect();
    let shown: Vec<String> = src_lines.iter().flatten().cloned().collect();
    if shown.is_empty() {
        return None;
    }
    let times = word_times(c, &shown);
    let animated = style.words != WordAnimation::Off;
    let current = if animated { active(&times, at) } else { None };
    // lines of placed words
    let mut lines: Vec<(String, Vec<Placed>)> = Vec::new();
    if style.words == WordAnimation::OneWord {
        let k = current?;
        let text = shown[k].clone();
        let len = text.len();
        lines.push((text, vec![Placed { index: k, range: 0..len }]));
    } else {
        let mut index = 0;
        for words in &src_lines {
            for line in wrap(&words.join(" "), &ts, max_w) {
                let mut placed = Vec::new();
                let mut off = 0;
                for wd in line.split(' ') {
                    if !wd.is_empty() {
                        placed.push(Placed { index, range: off..off + wd.len() });
                        index += 1;
                    }
                    off += wd.len() + 1;
                }
                if !line.is_empty() {
                    lines.push((line, placed));
                }
            }
        }
    }
    if lines.is_empty() {
        return None;
    }
    if style.words == WordAnimation::Reveal && current.is_none() {
        return None;
    }
    let vm = filmcraft_text::fonts::face(filmcraft_text::resolve(&ts.family, &ts.style).face).metrics(px);
    let (asc, desc) = (vm.ascent, vm.descent);
    let lh = px * style.line_spacing.clamp(0.8, 4.0);
    let pad_x = (px * 0.3).round();
    let block_h = lh * lines.len() as f32;
    let (line_override, align_override) = vtt_overrides(&c.settings);
    let align = align_override.unwrap_or(style.align);
    let margin = style.margin.clamp(0.0, 0.45) * h as f32;
    let [off_x, off_y] = [style.offset[0].clamp(-1.0, 1.0) * w as f32, style.offset[1].clamp(-1.0, 1.0) * h as f32];
    let top = match (line_override, style.anchor) {
        (Some(f), _) => (f * h as f32).min(h as f32 - block_h),
        (None, CaptionAnchor::Top) => margin,
        (None, CaptionAnchor::Middle) => (h as f32 - block_h) / 2.0,
        (None, CaptionAnchor::Bottom) => h as f32 - margin - block_h,
    }
    .max(0.0);
    let top = (top + off_y).round();
    let side = w as f32 * 0.05;
    let widths: Vec<f32> = lines.iter().map(|(l, _)| filmcraft_text::measure(l, &ts)).collect();
    let xs: Vec<f32> = widths
        .iter()
        .map(|&lw| match align {
            CaptionAlign::Left => side + pad_x,
            CaptionAlign::Right => w as f32 - side - pad_x - lw,
            CaptionAlign::Center => (w as f32 - lw) / 2.0,
        } + off_x)
        .collect();
    let outline = (style.outline * scale).clamp(0.0, MAX_OUTLINE_RADIUS);
    let shadow = (style.shadow * scale).clamp(0.0, MAX_SHADOW);
    let hi_scale = if animated { style.highlight_scale.clamp(0.5, 3.0) } else { 1.0 };
    let grow = outline.ceil() + 1.0 + shadow.ceil() + px * (hi_scale - 1.0).max(0.0) + pad_x;
    let bx0 = xs.iter().map(|x| x - pad_x - grow).fold(f32::MAX, f32::min).floor();
    let bx1 = xs.iter().zip(&widths).map(|(x, lw)| x + lw + pad_x + grow).fold(f32::MIN, f32::max).ceil();
    let by0 = (top - grow).floor();
    let by1 = (top + block_h + grow).ceil();
    let (left, top_c) = (bx0.clamp(0.0, w as f32), by0.clamp(0.0, h as f32));
    let (right, bottom) = (bx1.clamp(0.0, w as f32), by1.clamp(0.0, h as f32));
    if right <= left || bottom <= top_c {
        return None;
    }
    let (ox, oy) = (left as i32, top_c as i32);
    let (ow, oh) = ((right - left) as usize, (bottom - top_c) as usize);
    if ow.checked_mul(oh).is_none_or(|pixels| pixels > MAX_OVERLAY_PIXELS) {
        return None;
    }
    let mut cover = vec![0.0f32; ow * oh];
    let mut hi = vec![0.0f32; ow * oh];
    let mut bg = vec![0.0f32; ow * oh];
    let mut hbg = vec![0.0f32; ow * oh];
    let fill_rect = |m: &mut [f32], x0: f32, x1: f32, y0: f32, y1: f32| {
        for y in (y0.floor() as i32).max(oy)..(y1.ceil() as i32).min(oy + oh as i32) {
            let fy = ((y as f32 + 1.0).min(y1) - (y as f32).max(y0)).clamp(0.0, 1.0);
            for x in (x0.floor() as i32).max(ox)..(x1.ceil() as i32).min(ox + ow as i32) {
                let fx = ((x as f32 + 1.0).min(x1) - (x as f32).max(x0)).clamp(0.0, 1.0);
                let j = (y - oy) as usize * ow + (x - ox) as usize;
                m[j] = (m[j] + fx * fy).min(1.0);
            }
        }
    };
    let draw_text = |m: &mut Vec<f32>, text: &str, size: f32, x: f32, baseline: f32| {
        let st = caption_style(&style.font, &style.font_style, size);
        let l = layout(text, &st, &ParagraphStyle::default());
        let mut mask = filmcraft_text::Mask { w: ow, h: oh, a: std::mem::take(m) };
        render::draw(&l, &render::at(x, baseline.round()), &mut mask, (ox, oy));
        *m = mask.a;
    };
    let reveal = style.words == WordAnimation::Reveal;
    for (i, (line, placed)) in lines.iter().enumerate() {
        let lt = top + lh * i as f32;
        let baseline = lt + (lh - (asc + desc)) / 2.0 + asc;
        let visible: Vec<&Placed> = placed.iter().filter(|p| !reveal || current.is_some_and(|k| p.index <= k)).collect();
        if visible.is_empty() {
            continue;
        }
        if style.background && style.background_color[3] > 0 {
            // in Reveal the box grows with the words
            let end = visible.last().map(|p| p.range.end).unwrap_or(line.len());
            let x1 = xs[i] + filmcraft_text::measure(&line[..end], &ts);
            fill_rect(&mut bg, xs[i] - pad_x, x1 + pad_x, lt, lt + lh);
        }
        for p in visible {
            let word = &line[p.range.clone()];
            let x = xs[i] + filmcraft_text::measure(&line[..p.range.start], &ts);
            let ww = filmcraft_text::measure(word, &ts);
            if Some(p.index) != current {
                draw_text(&mut cover, word, px, x, baseline);
                continue;
            }
            let (start, _) = times[p.index];
            let mut s = hi_scale;
            if style.pop {
                let t = ((at - start).0 as f64 / POP.0 as f64).clamp(0.0, 1.0) as f32;
                s *= 0.7 + 0.3 * (1.0 - (1.0 - t) * (1.0 - t));
            }
            let size = px * s;
            let sw = ww * s;
            let cx = x + ww / 2.0;
            let mid = baseline - (asc - desc) / 2.0;
            let sb = mid + (asc - desc) * s / 2.0;
            if style.highlight_box && style.highlight_box_color[3] > 0 {
                let pad = px * 0.18 * s;
                fill_rect(&mut hbg, cx - sw / 2.0 - pad, cx + sw / 2.0 + pad, sb - asc * s - pad * 0.5, sb + desc * s + pad * 0.5);
            }
            draw_text(&mut hi, word, size, cx - sw / 2.0, sb);
        }
    }
    let text_mask: Vec<f32> = cover.iter().zip(&hi).map(|(a, b)| a.max(*b)).collect();
    let stroke = if outline > 0.0 { dilate(&text_mask, ow, oh, outline) } else { Vec::new() };
    let shadow_mask: Vec<f32> = if shadow > 0.0 {
        let src: Vec<f32> = if stroke.is_empty() { text_mask.clone() } else { text_mask.iter().zip(&stroke).map(|(a, b)| a.max(*b)).collect() };
        let d = shadow.round() as usize;
        let mut m = vec![0.0f32; ow * oh];
        for y in d..oh {
            for x in d..ow {
                m[y * ow + x] = src[(y - d) * ow + (x - d)];
            }
        }
        m
    } else {
        Vec::new()
    };
    let (tc, bc, oc) = (lin(style.color), lin(style.background_color), lin(style.outline_color));
    let (hc, hbc, sc) = (lin(style.highlight_color), lin(style.highlight_box_color), lin(style.shadow_color));
    let mut out = vec![0.0f32; ow * oh * 4];
    for j in 0..ow * oh {
        let mut p = [0.0f32; 4];
        let over = |p: &mut [f32; 4], c: [f32; 4], a: f32| {
            if a > 0.0 {
                for k in 0..4 {
                    p[k] = c[k] * a + p[k] * (1.0 - c[3] * a);
                }
            }
        };
        over(&mut p, bc, bg[j]);
        if !shadow_mask.is_empty() {
            over(&mut p, sc, shadow_mask[j]);
        }
        over(&mut p, hbc, hbg[j]);
        if !stroke.is_empty() {
            over(&mut p, oc, stroke[j]);
        }
        over(&mut p, tc, cover[j]);
        over(&mut p, hc, hi[j]);
        out[j * 4..j * 4 + 4].copy_from_slice(&p);
    }
    Some(Overlay { x: ox, y: oy, w: ow, h: oh, px: out })
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_project::{CaptionWord, ClipId};

    fn sec(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }

    fn cap(text: &str, words: &[(f64, f64)]) -> Caption {
        let ws: Vec<&str> = text.split_whitespace().collect();
        Caption {
            id: ClipId(1),
            start: Tick(0),
            duration: sec(2.0),
            text: text.into(),
            speaker: None,
            cue_id: None,
            settings: String::new(),
            words: words.iter().zip(&ws).map(|((a, b), t)| CaptionWord { text: (*t).into(), start: sec(*a), end: sec(*b) }).collect(),
        }
    }

    /// Covered pixels of the overlay in a colour channel's direction: (count of mostly-red, count of mostly-white).
    fn red_and_white(o: &Overlay) -> (usize, usize) {
        let (mut r, mut wh) = (0, 0);
        for p in o.px.chunks(4) {
            if p[3] > 0.5 {
                if p[0] > 0.3 && p[1] < 0.05 {
                    r += 1;
                } else if p[1] > 0.3 {
                    wh += 1;
                }
            }
        }
        (r, wh)
    }

    fn style(words: WordAnimation) -> CaptionStyle {
        CaptionStyle { words, background: false, highlight_color: [255, 0, 0, 255], ..Default::default() }
    }

    #[test]
    fn the_spoken_word_moves_along_the_caption() {
        let c = cap("one two three", &[(0.0, 0.5), (0.5, 1.0), (1.0, 2.0)]);
        let s = style(WordAnimation::Highlight);
        let first = render_caption_at(&c, &s, 640, 360, sec(0.1)).unwrap();
        let last = render_caption_at(&c, &s, 640, 360, sec(1.5)).unwrap();
        let red_x = |o: &Overlay| {
            let xs: Vec<usize> = o.px.chunks(4).enumerate().filter(|(_, p)| p[3] > 0.5 && p[0] > 0.3 && p[1] < 0.05).map(|(i, _)| i % o.w).collect();
            xs.iter().sum::<usize>() as f64 / xs.len().max(1) as f64
        };
        assert!(red_and_white(&first).0 > 0 && red_and_white(&first).1 > 0, "one word highlighted, the rest plain");
        assert!(red_x(&last) > red_x(&first), "the highlight is further right for a later word");
    }

    #[test]
    fn reveal_shows_more_words_as_they_are_spoken() {
        let c = cap("one two three", &[(0.0, 0.5), (0.5, 1.0), (1.0, 2.0)]);
        let s = style(WordAnimation::Reveal);
        let ink = |o: Option<Overlay>| o.map(|o| o.px.chunks(4).filter(|p| p[3] > 0.5).count()).unwrap_or(0);
        let early = ink(render_caption_at(&c, &s, 640, 360, sec(0.1)));
        let late = ink(render_caption_at(&c, &s, 640, 360, sec(1.5)));
        assert!(early > 0 && late > early, "{early} then {late}");
    }

    #[test]
    fn one_word_shows_only_the_spoken_word() {
        let c = cap("supercalifragilistic a", &[(0.0, 1.0), (1.0, 2.0)]);
        let s = style(WordAnimation::OneWord);
        let long = render_caption_at(&c, &s, 640, 360, sec(0.5)).unwrap();
        let short = render_caption_at(&c, &s, 640, 360, sec(1.5)).unwrap();
        assert!(short.w < long.w, "only the short word is drawn");
    }

    #[test]
    fn captions_without_word_times_still_animate() {
        let mut c = cap("one two three", &[]);
        c.words.clear();
        let times = word_times(&c, &["one".into(), "two".into(), "three".into()]);
        assert!(times.windows(2).all(|p| p[0].1 <= p[1].0 && p[0].0 < p[1].0), "{times:?}");
        assert!(times.last().is_some_and(|t| t.1 <= c.duration));
    }

    #[test]
    fn capitals_and_punctuation() {
        let s = CaptionStyle { uppercase: true, hide_punctuation: true, ..Default::default() };
        assert_eq!(display_word("well,", &s), "WELL");
        assert_eq!(display_word("don't?", &s), "DON'T?");
    }

    #[test]
    fn shadow_and_offset_move_ink() {
        let c = cap("shadow", &[]);
        let plain = CaptionStyle { background: false, ..Default::default() };
        let moved = CaptionStyle { offset: [0.0, -0.3], ..plain.clone() };
        let a = render_caption_at(&c, &plain, 640, 360, Tick(0)).unwrap();
        let b = render_caption_at(&c, &moved, 640, 360, Tick(0)).unwrap();
        assert!(b.y < a.y, "a negative offset moves the caption up");
        let shadowed = CaptionStyle { shadow: 6.0, ..plain };
        let s = render_caption_at(&c, &shadowed, 640, 360, Tick(0)).unwrap();
        let ink = |o: &Overlay| o.px.chunks(4).filter(|p| p[3] > 0.1).count();
        assert!(ink(&s) > ink(&a), "the shadow adds ink");
    }

    #[test]
    fn hostile_styles_are_bounded() {
        let c = cap("x y", &[(0.0, 1.0), (1.0, 2.0)]);
        let s = CaptionStyle {
            words: WordAnimation::Highlight,
            highlight_scale: f32::INFINITY,
            shadow: 1e9,
            offset: [f32::NAN, 9.0],
            pop: true,
            ..Default::default()
        };
        let _ = render_caption_at(&c, &s, 320, 180, sec(1.0));
        let _ = render_caption_at(&c, &s, 320, 180, Tick(i64::MIN));
    }
}
