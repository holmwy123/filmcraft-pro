//! Mask logits → outlines: marching squares on the logit field at its zero level (sub-pixel
//! edges), each loop closed and simplified. Pieces run counter-clockwise (in y-down image space:
//! positive signed area) and holes the other way, so a nonzero-winding fill draws them right.

/// An outline in the field's sample units (sample `i` sits at `i`).
pub type Outline = Vec<[f32; 2]>;

/// Signed area (positive for pieces, negative for holes).
pub fn area(o: &[[f32; 2]]) -> f32 {
    let n = o.len();
    (0..n)
        .map(|i| {
            let (a, b) = (o[i], o[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f32>()
        * 0.5
}

/// Outlines of where `field` (`w × h`, row-major) is above zero. Loops enclosing less than
/// `min_area` square samples are dropped; the rest are simplified to within `tolerance` samples.
pub fn outlines(field: &[f32], w: usize, h: usize, min_area: f32, tolerance: f32) -> Vec<Outline> {
    if w < 2 || h < 2 || field.len() < w * h {
        return Vec::new();
    }
    // pad with a ring of "outside" so every loop closes
    let (pw, ph) = (w + 2, h + 2);
    let v = |x: usize, y: usize| -> f32 {
        if x == 0 || y == 0 || x > w || y > h {
            -1.0
        } else {
            let f = field[(y - 1) * w + (x - 1)];
            if f.is_finite() { f } else { -1.0 }
        }
    };
    let inside = |x: usize, y: usize| v(x, y) > 0.0;
    // crossing point on the edge between two samples
    let cross = |(ax, ay): (usize, usize), (bx, by): (usize, usize)| -> [f32; 2] {
        let (fa, fb) = (v(ax, ay), v(bx, by));
        let t = if (fa - fb).abs() > 1e-12 { (fa / (fa - fb)).clamp(0.0, 1.0) } else { 0.5 };
        [ax as f32 + (bx as f32 - ax as f32) * t - 1.0, ay as f32 + (by as f32 - ay as f32) * t - 1.0]
    };
    // directed segments per cell, keyed by edge id so they chain into loops
    // edges of cell (x, y): 0 top, 1 right, 2 bottom, 3 left
    let edge_id = |x: usize, y: usize, e: u8| -> (usize, usize, u8) {
        match e {
            0 => (x, y, 0),     // horizontal edge at row y
            2 => (x, y + 1, 0), // = the top edge of the cell below
            3 => (x, y, 1),     // vertical edge at column x
            _ => (x + 1, y, 1), // = the left edge of the cell to the right
        }
    };
    let edge_point = |id: (usize, usize, u8)| -> [f32; 2] {
        let (x, y, k) = id;
        if k == 0 { cross((x, y), (x + 1, y)) } else { cross((x, y), (x, y + 1)) }
    };
    let mut next: std::collections::HashMap<(usize, usize, u8), (usize, usize, u8)> = std::collections::HashMap::new();
    for y in 0..ph - 1 {
        for x in 0..pw - 1 {
            let (tl, tr, br, bl) = (inside(x, y), inside(x + 1, y), inside(x + 1, y + 1), inside(x, y + 1));
            let code = u8::from(tl) | u8::from(tr) << 1 | u8::from(br) << 2 | u8::from(bl) << 3;
            // segments (from edge, to edge), every loop chained the same way round
            let centre = (v(x, y) + v(x + 1, y) + v(x + 1, y + 1) + v(x, y + 1)) > 0.0;
            let segs: &[(u8, u8)] = match code {
                0 | 15 => &[],
                1 => &[(3, 0)],
                2 => &[(0, 1)],
                3 => &[(3, 1)],
                4 => &[(1, 2)],
                5 => {
                    if centre {
                        &[(3, 2), (1, 0)]
                    } else {
                        &[(3, 0), (1, 2)]
                    }
                }
                6 => &[(0, 2)],
                7 => &[(3, 2)],
                8 => &[(2, 3)],
                9 => &[(2, 0)],
                10 => {
                    if centre {
                        &[(0, 3), (2, 1)]
                    } else {
                        &[(0, 1), (2, 3)]
                    }
                }
                11 => &[(2, 1)],
                12 => &[(1, 3)],
                13 => &[(1, 0)],
                _ => &[(0, 3)], // 14
            };
            for (a, b) in segs {
                next.insert(edge_id(x, y, *a), edge_id(x, y, *b));
            }
        }
    }
    let mut out = Vec::new();
    while let Some(&start) = next.keys().next() {
        let mut loop_pts = Vec::new();
        let mut cur = start;
        while let Some(n) = next.remove(&cur) {
            loop_pts.push(edge_point(cur));
            cur = n;
            if cur == start {
                break;
            }
        }
        // (the segments above chain the other way round: reverse to make pieces positive)
        loop_pts.reverse();
        if loop_pts.len() < 3 || area(&loop_pts).abs() < min_area {
            continue;
        }
        let simple = simplify(&loop_pts, tolerance);
        if simple.len() >= 3 {
            out.push(simple);
        }
    }
    // largest first (the main outline)
    out.sort_by(|a, b| area(b).abs().total_cmp(&area(a).abs()));
    out
}

/// Douglas–Peucker on a closed loop (split at the two farthest-apart points).
fn simplify(pts: &[[f32; 2]], tol: f32) -> Outline {
    let n = pts.len();
    if n < 8 || tol <= 0.0 {
        return pts.to_vec();
    }
    let far = (1..n).max_by(|&i, &j| d2(pts[0], pts[i]).total_cmp(&d2(pts[0], pts[j]))).unwrap_or(n / 2);
    let mut a: Vec<[f32; 2]> = pts[..=far].to_vec();
    let mut b: Vec<[f32; 2]> = pts[far..].to_vec();
    b.push(pts[0]);
    a = dp(&a, tol);
    b = dp(&b, tol);
    a.pop();
    b.pop();
    a.extend(b);
    a
}

fn d2(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

fn dp(pts: &[[f32; 2]], tol: f32) -> Vec<[f32; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let (a, b) = (pts[0], pts[pts.len() - 1]);
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = (dx * dx + dy * dy).sqrt().max(1e-9);
    let (mut idx, mut best) = (0, 0f32);
    for (i, p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / len;
        if d > best {
            (idx, best) = (i, d);
        }
    }
    if best <= tol {
        return vec![a, b];
    }
    let mut left = dp(&pts[..=idx], tol);
    let right = dp(&pts[idx..], tol);
    left.pop();
    left.extend(right);
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disc(w: usize, h: usize, cx: f32, cy: f32, r: f32, hole: f32) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 - cx, (i / w) as f32 - cy);
                let d = (x * x + y * y).sqrt();
                (r - d).min(d - hole)
            })
            .collect()
    }

    #[test]
    fn a_disc_traces_to_its_area_counter_clockwise() {
        let f = disc(64, 64, 32.0, 32.0, 20.0, -1.0);
        let o = outlines(&f, 64, 64, 1.0, 0.2);
        assert_eq!(o.len(), 1);
        let a = area(&o[0]);
        let want = std::f32::consts::PI * 400.0;
        assert!(a > 0.0, "a piece runs counter-clockwise");
        assert!((a - want).abs() / want < 0.02, "{a} vs {want}");
        assert!(o[0].len() < 200, "simplified: {}", o[0].len());
    }

    #[test]
    fn a_ring_has_a_hole_running_the_other_way() {
        let f = disc(64, 64, 32.0, 32.0, 24.0, 10.0);
        let o = outlines(&f, 64, 64, 1.0, 0.2);
        assert_eq!(o.len(), 2);
        assert!(area(&o[0]) > 0.0 && area(&o[1]) < 0.0, "{} {}", area(&o[0]), area(&o[1]));
    }

    #[test]
    fn touching_the_border_still_closes_and_specks_are_dropped() {
        let mut f = disc(32, 32, 0.0, 0.0, 12.0, -1.0);
        f[31 * 32 + 31] = 1.0; // a one-sample speck
        let o = outlines(&f, 32, 32, 2.0, 0.2);
        assert_eq!(o.len(), 1);
        assert!(area(&o[0]) > 100.0);
        assert!(outlines(&[f32::NAN; 16], 4, 4, 0.0, 0.1).is_empty(), "nothing above zero, no outline");
    }
}
