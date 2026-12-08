//! Mask edges snapped to the picture: a guided filter (He et al.) on the mask probability with the
//! frame's luminance as the guide, so a soft model edge follows the real edge in the frame
//! (hair, fingers, a shoulder against the background). Plus light smoothing from frame to frame
//! of the uncertain edge only, so a still edge doesn't shimmer and a moving one doesn't lag.

/// Box mean of `v` (`w × h`) over a `(2r+1)²` window, clamped at the borders.
fn box_mean(v: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    // integral image
    let mut s = vec![0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0f64;
        for x in 0..w {
            row += f64::from(v[y * w + x]);
            s[(y + 1) * (w + 1) + x + 1] = s[y * (w + 1) + x + 1] + row;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
            let sum = s[y1 * (w + 1) + x1] - s[y0 * (w + 1) + x1] - s[y1 * (w + 1) + x0] + s[y0 * (w + 1) + x0];
            out[y * w + x] = (sum / ((y1 - y0) * (x1 - x0)) as f64) as f32;
        }
    }
    out
}

/// The guided filter of `p` (mask probability, `w × h`) with guide `i` (luminance 0..1).
pub fn guided(p: &[f32], i: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let n = w * h;
    if p.len() < n || i.len() < n || w == 0 || h == 0 {
        return p.to_vec();
    }
    let mean_i = box_mean(i, w, h, r);
    let mean_p = box_mean(p, w, h, r);
    let ip: Vec<f32> = (0..n).map(|k| i[k] * p[k]).collect();
    let ii: Vec<f32> = (0..n).map(|k| i[k] * i[k]).collect();
    let corr_ip = box_mean(&ip, w, h, r);
    let corr_ii = box_mean(&ii, w, h, r);
    let mut a = vec![0f32; n];
    let mut b = vec![0f32; n];
    for k in 0..n {
        let var = corr_ii[k] - mean_i[k] * mean_i[k];
        let cov = corr_ip[k] - mean_i[k] * mean_p[k];
        a[k] = cov / (var + eps);
        b[k] = mean_p[k] - a[k] * mean_i[k];
    }
    let (ma, mb) = (box_mean(&a, w, h, r), box_mean(&b, w, h, r));
    (0..n).map(|k| (ma[k] * i[k] + mb[k]).clamp(0.0, 1.0)).collect()
}

/// An RGB8 frame (`fw × fh`) as luminance (0..1) on a `side × side` grid (stretched, as the
/// model sees it), area-averaged.
pub fn luma_grid(rgb: &[u8], fw: usize, fh: usize, side: usize) -> Vec<f32> {
    let mut out = vec![0f32; side * side];
    if fw == 0 || fh == 0 || rgb.len() < fw * fh * 3 || side == 0 {
        return out;
    }
    for gy in 0..side {
        let (y0, y1) = (gy * fh / side, ((gy + 1) * fh / side).max(gy * fh / side + 1).min(fh));
        for gx in 0..side {
            let (x0, x1) = (gx * fw / side, ((gx + 1) * fw / side).max(gx * fw / side + 1).min(fw));
            let mut acc = 0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let k = (y * fw + x) * 3;
                    acc += 0.2126 * f32::from(rgb[k]) + 0.7152 * f32::from(rgb[k + 1]) + 0.0722 * f32::from(rgb[k + 2]);
                }
            }
            out[gy * side + gx] = acc / (((y1 - y0) * (x1 - x0)) as f32 * 255.0);
        }
    }
    out
}

/// Logits → probability → refined against the guide → a field whose zero level is the edge
/// (what [`crate::contour::outlines`] traces). `prev` is the previous frame's refined
/// probability: where this frame is unsure (probability near ½) it leans a little on it.
pub fn refine(logits: &[f32], guide: &[f32], side: usize, prev: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
    let p: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l.clamp(-60.0, 60.0)).exp())).collect();
    let r = (side / 128).max(2);
    let mut q = guided(&p, guide, side, side, r, 1e-3);
    if let Some(prev) = prev.filter(|v| v.len() == q.len()) {
        for (v, o) in q.iter_mut().zip(prev) {
            // weight on the previous frame: up to 0.3 at the edge, none where the model is sure
            let unsure = 1.0 - ((*v - 0.5).abs() * 2.0).min(1.0);
            let k = 0.3 * unsure;
            *v = *v * (1.0 - k) + o * k;
        }
    }
    let field = q.iter().map(|v| v - 0.5).collect();
    (field, q)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A soft mask edge at x = 20 and a sharp picture edge at x = 24: the refined edge moves to the
    /// picture's.
    #[test]
    fn a_soft_edge_snaps_to_the_picture_edge() {
        let (w, h) = (48, 16);
        let p: Vec<f32> = (0..w * h).map(|k| 1.0 / (1.0 + (((k % w) as f32 - 20.0) / 3.0).exp())).collect();
        let g: Vec<f32> = (0..w * h).map(|k| if k % w < 24 { 0.9 } else { 0.1 }).collect();
        let q = guided(&p, &g, w, h, 4, 1e-3);
        let edge = |v: &[f32]| (0..w).find(|x| v[8 * w + x] < 0.5).unwrap_or(w);
        assert!(edge(&p) <= 21, "before: {}", edge(&p));
        assert!(edge(&q) > edge(&p), "the edge moves toward the picture edge: {} → {}", edge(&p), edge(&q));
        assert!(q.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn unsure_pixels_lean_on_the_previous_frame_and_sure_ones_dont() {
        let side = 4;
        let guide = vec![0.5; side * side];
        let sure = vec![12.0f32; side * side];
        let prev = vec![0.0f32; side * side];
        let (_, q) = refine(&sure, &guide, side, Some(&prev));
        assert!(q.iter().all(|v| *v > 0.99), "a sure pixel ignores the previous frame");
        let unsure = vec![0.0f32; side * side];
        let prev1 = vec![1.0f32; side * side];
        let (_, q) = refine(&unsure, &guide, side, Some(&prev1));
        assert!(q.iter().all(|v| *v > 0.5 && *v < 0.9), "{q:?}");
    }

    #[test]
    fn luma_of_a_white_frame_is_one() {
        let rgb = vec![255u8; 30 * 20 * 3];
        assert!(luma_grid(&rgb, 30, 20, 8).iter().all(|v| (v - 1.0).abs() < 1e-4));
        assert!(luma_grid(&[], 0, 0, 8).iter().all(|v| *v == 0.0));
    }
}
