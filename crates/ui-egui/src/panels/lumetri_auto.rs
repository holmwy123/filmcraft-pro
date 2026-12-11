//! Basic Correction's Auto and Reset: Auto reads the picture's brightness histogram and nudges the
//! Light sliders (Exposure, Contrast, Highlights, Shadows, Whites, Blacks) toward a balanced image;
//! the Intensity slider then blends between the values the clip had before Auto and Auto's result.
//! Reset puts every Basic Correction slider back to its default.
//!
//! The histogram is what `scopes.read` reports for the frame at the playhead, with the grade already
//! applied, so Auto adds to the current values instead of starting from nothing.

use serde::{Deserialize, Serialize};

/// The Basic Correction sliders and their defaults, as Reset restores them.
pub const BASIC: [(&str, f64); 9] = [
    ("temperature", 0.0),
    ("tint", 0.0),
    ("saturation", 100.0),
    ("exposure", 0.0),
    ("contrast", 0.0),
    ("highlights", 0.0),
    ("shadows", 0.0),
    ("whites", 0.0),
    ("blacks", 0.0),
];

/// The eyedropper target that means "white balance" rather than a colour parameter.
pub const WHITE_BALANCE_PICK: &str = "@whiteBalance";
/// Eyedropper target prefix of a Hue / Luma / Saturation curve: `@curve:<curve param>`.
pub const CURVE_PICK: &str = "@curve:";

/// Where a picked colour sits along the horizontal axis of a secondary curve: its hue for the Hue
/// curves, its brightness for Luma vs Sat, its saturation for Sat vs Sat.
pub fn curve_axis(curve: &str, rgb: [u8; 3]) -> f32 {
    let [r, g, b] = rgb.map(|v| f32::from(v) / 255.0);
    let [h, s, l] = filmcraft_color::rgb_to_hsl(r, g, b);
    match curve {
        "luma_vs_sat" => l,
        "sat_vs_sat" => s,
        _ => h,
    }
}

/// Temperature and Tint (-100..100) that turn the picked sRGB pixel neutral grey, from the gains
/// the Basic Correction render applies (red 1+.35t, green 1-.3s, blue 1-.35t, in linear light).
/// `None` for a black pixel, which says nothing about the light.
pub fn white_balance(rgb: [u8; 3]) -> Option<(f64, f64)> {
    let lin = |v: u8| {
        let c = f64::from(v) / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let (r, g, b) = (lin(rgb[0]), lin(rgb[1]), lin(rgb[2]));
    if r.min(g).min(b) < 1e-4 {
        return None;
    }
    // gains that equalise the channels are proportional to 1/channel
    let (k0, k1, k2) = (1.0 / r, 1.0 / g, 1.0 / b);
    let ratio = k0 / k2;
    let temp = ((ratio - 1.0) / (0.35 * (ratio + 1.0))).clamp(-1.0, 1.0);
    // red and blue gains average 1, so the common scale is 2 / (k0 + k2) and green follows it
    let tint = ((1.0 - k1 * 2.0 / (k0 + k2)) / 0.3).clamp(-1.0, 1.0);
    Some((temp * 100.0, tint * 100.0))
}

/// What Auto was last run with on a clip: the values before it, the result, and the blend between.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AutoState {
    pub clip: u64,
    pub before: Vec<(String, f64)>,
    pub target: Vec<(String, f64)>,
    /// 0 to 100: how much of Auto's change is applied.
    pub amount: f64,
}

impl AutoState {
    /// The value of each slider at the current `amount`.
    pub fn blended(&self) -> Vec<(String, f64)> {
        self.before.iter().zip(&self.target).map(|((name, from), (_, to))| (name.clone(), from + (to - from) * self.amount / 100.0)).collect()
    }
}

/// The level (0 to 1) below which `share` of the samples lie, from a histogram of any bin count.
fn percentile(hist: &[u64], share: f64) -> f64 {
    let total: u64 = hist.iter().sum();
    if total == 0 || hist.is_empty() {
        return 0.5;
    }
    let want = (total as f64 * share).ceil() as u64;
    let mut seen = 0;
    for (i, n) in hist.iter().enumerate() {
        seen += n;
        if seen >= want {
            return (i as f64 + 0.5) / hist.len() as f64;
        }
    }
    1.0
}

/// How the Light sliders should change for a picture with this luma histogram: Exposure to bring
/// the middle of the picture toward mid grey, Blacks and Whites to open up a range that stops short
/// of either end, Shadows and Highlights to lift crushed darks and tame blown lights, Contrast
/// where the whole range is narrow. Returns `(slider, change)`; empty when there is no picture.
pub fn suggest(luma: &[u64]) -> Vec<(&'static str, f64)> {
    if luma.iter().sum::<u64>() == 0 {
        return Vec::new();
    }
    let (p1, p10, p50, p90, p99) = (percentile(luma, 0.01), percentile(luma, 0.10), percentile(luma, 0.50), percentile(luma, 0.90), percentile(luma, 0.99));
    // a middle already near mid grey is left where it is
    let exposure = if (0.35..=0.6).contains(&p50) { 0.0 } else { (1.2 * (0.45 / p50.max(0.02)).log2()).clamp(-3.0, 3.0) };
    // judge the range as it will be once the exposure is applied
    let gain = 2f64.powf(exposure / 1.2);
    let (lo, hi, dark, light) = ((p1 * gain).min(1.0), (p99 * gain).min(1.0), (p10 * gain).min(1.0), (p90 * gain).min(1.0));
    let blacks = if lo > 0.04 { -((lo - 0.02) * 400.0).min(60.0) } else { 0.0 };
    let whites = if hi < 0.95 { ((0.97 - hi) * 300.0).min(60.0) } else { 0.0 };
    let shadows = if dark < 0.10 { ((0.12 - dark) * 300.0).min(50.0) } else { 0.0 };
    let highlights = if light > 0.92 { -((light - 0.9) * 400.0).min(50.0) } else { 0.0 };
    let contrast = if hi - lo < 0.8 { ((0.85 - (hi - lo)) * 100.0).min(40.0) } else { 0.0 };
    let round = |v: f64| (v * 10.0).round() / 10.0;
    vec![
        ("exposure", round(exposure)),
        ("contrast", round(contrast)),
        ("highlights", round(highlights)),
        ("shadows", round(shadows)),
        ("whites", round(whites)),
        ("blacks", round(blacks)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picked colour lands further along the Hue axis as its hue turns from red to blue, and a
    /// grey sits at the same place on the Luma axis as a brighter grey does lower.
    #[test]
    fn a_picked_colour_maps_to_each_curves_own_axis() {
        let (red, green, blue) = ([220, 30, 30], [30, 220, 30], [30, 30, 220]);
        assert!(curve_axis("hue_vs_sat", red) < curve_axis("hue_vs_sat", green));
        assert!(curve_axis("hue_vs_sat", green) < curve_axis("hue_vs_sat", blue));
        assert!(curve_axis("luma_vs_sat", [200, 200, 200]) > curve_axis("luma_vs_sat", [40, 40, 40]));
        assert!(curve_axis("sat_vs_sat", red) > curve_axis("sat_vs_sat", [120, 110, 110]));
    }

    /// A histogram with all its samples between two levels (0 to 1).
    fn between(lo: f64, hi: f64) -> Vec<u64> {
        (0..256).map(|i| u64::from((i as f64 / 255.0) >= lo && (i as f64 / 255.0) <= hi) * 100).collect()
    }

    fn get(s: &[(&str, f64)], k: &str) -> f64 {
        s.iter().find(|(n, _)| *n == k).map(|(_, v)| *v).unwrap_or(f64::NAN)
    }

    #[test]
    fn a_dark_picture_is_brightened_and_a_bright_one_darkened() {
        assert!(get(&suggest(&between(0.0, 0.25)), "exposure") > 0.0);
        assert!(get(&suggest(&between(0.7, 1.0)), "exposure") < 0.0);
    }

    #[test]
    fn a_picture_with_a_full_range_is_left_alone() {
        let s = suggest(&between(0.0, 1.0));
        for k in ["contrast", "whites", "blacks"] {
            assert_eq!(get(&s, k), 0.0, "{k}");
        }
        assert!(get(&s, "exposure").abs() < 0.5);
    }

    #[test]
    fn a_flat_picture_gets_more_contrast_and_a_wider_range() {
        let s = suggest(&between(0.35, 0.6));
        assert!(get(&s, "contrast") > 0.0 && get(&s, "whites") > 0.0 && get(&s, "blacks") < 0.0, "{s:?}");
    }

    #[test]
    fn an_empty_histogram_suggests_nothing() {
        assert!(suggest(&[0; 256]).is_empty());
    }

    #[test]
    fn the_blend_moves_from_before_to_the_result() {
        let mut a = AutoState { clip: 1, before: vec![("exposure".into(), 1.0)], target: vec![("exposure".into(), 3.0)], amount: 0.0 };
        assert_eq!(a.blended()[0].1, 1.0);
        a.amount = 50.0;
        assert_eq!(a.blended()[0].1, 2.0);
        a.amount = 100.0;
        assert_eq!(a.blended()[0].1, 3.0);
    }

    /// Applying the suggested gains to the picked pixel leaves its three channels level, and a
    /// warm cast is cooled (negative temperature) while a cool one is warmed.
    #[test]
    fn white_balance_levels_the_picked_pixel() {
        let lin = |v: u8| {
            let c = f64::from(v) / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        };
        for px in [[180u8, 170, 160], [150, 160, 180], [100, 110, 100]] {
            let (t, s) = white_balance(px).unwrap();
            let (t, s) = (t / 100.0, s / 100.0);
            let out = [lin(px[0]) * (1.0 + 0.35 * t), lin(px[1]) * (1.0 - 0.3 * s), lin(px[2]) * (1.0 - 0.35 * t)];
            let (lo, hi) = (out.iter().cloned().fold(f64::MAX, f64::min), out.iter().cloned().fold(f64::MIN, f64::max));
            assert!((hi - lo) / hi < 0.02, "{px:?} -> {out:?}");
        }
        assert!(white_balance([180, 170, 160]).unwrap().0 < 0.0, "warm pixel is cooled");
        assert!(white_balance([150, 160, 180]).unwrap().0 > 0.0, "cool pixel is warmed");
        assert!(white_balance([0, 0, 0]).is_none());
    }
}
