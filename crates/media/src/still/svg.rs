//! SVG and SVGZ stills, drawn to pixels with craft-svg (usvg's bounded parse, resvg's renderer).
//!
//! A drawing has no pixel size of its own, and a still is placed at its pixel size, so it is drawn
//! to fit a 1920 × 1080 frame: a small icon is drawn large and arrives filling the frame, where it
//! stays sharp as it is scaled down. A drawing already larger than that keeps its own size, up to
//! 3840 × 2160. Text uses the system's fonts; pictures embedded as data URLs are drawn; linked
//! files are not read.

use std::sync::{Arc, OnceLock};

use craft_svg::tree::{self, Limits, draw, usvg};
use image::metadata::Orientation;

use super::Raster;
use crate::{MediaError, Result};

/// The frame a drawing is fitted to, and the largest size it is drawn at.
const FIT: (f64, f64) = (1920.0, 1080.0);
const MOST: (f64, f64) = (3840.0, 2160.0);

/// Bytes of pixels a draw may hold at once (the target and resvg's layers).
const BUDGET: u64 = 1 << 30;

/// Whether `bytes` (or, for compressed SVG, the name) is an SVG drawing.
pub fn sniff(name: &str, bytes: &[u8]) -> bool {
    let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    craft_svg::sniff::is_svg(bytes) || (ext == "svgz" && craft_svg::sniff::is_svgz(bytes))
}

/// The system's fonts, loaded once for every drawing that has text.
fn fonts() -> Arc<usvg::fontdb::Database> {
    static DB: OnceLock<Arc<usvg::fontdb::Database>> = OnceLock::new();
    DB.get_or_init(|| {
        let db = usvg::fontdb::Database::new();
        // the web build has no font files to read; its drawings' text is left out
        #[cfg(not(target_arch = "wasm32"))]
        let db = {
            let mut db = db;
            db.load_system_fonts();
            db
        };
        Arc::new(db)
    })
    .clone()
}

/// The pixel size a drawing of `w` × `h` units is drawn at (see the module text).
pub(crate) fn raster_size(w: f64, h: f64) -> (u32, u32) {
    let (w, h) = (w.max(1e-3), h.max(1e-3));
    let fit = (FIT.0 / w).min(FIT.1 / h);
    let own = (MOST.0 / w).min(MOST.1 / h).min(1.0);
    // larger than the frame: its own size (capped); otherwise fitted to the frame
    let k = if w > FIT.0 || h > FIT.1 { own } else { fit };
    (((w * k).round() as u32).max(1), ((h * k).round() as u32).max(1))
}

pub fn decode(name: &str, bytes: &[u8]) -> Result<Raster> {
    let fail = |e: String| MediaError::Decode(format!("{name}: {e}"));
    // media decodes run on ordinary threads: keep usvg's recursion shallow enough for their stacks
    let limits = Limits { tree_depth: 64, depth: 128, ..Limits::default() };
    let options = usvg::Options { fontdb: fonts(), image_href_resolver: tree::image_resolver(limits), ..usvg::Options::default() };
    let t = tree::parse(bytes, &limits, &options).map_err(|e| fail(e.to_string()))?;
    let size = t.size();
    let (w, h) = raster_size(f64::from(size.width()), f64::from(size.height()));
    let ts = draw::tiny_skia::Transform::from_scale(w as f32 / size.width(), h as f32 / size.height());
    let pixmap = draw::render(&t, ts, w, h, 0, BUDGET).map_err(|e| fail(e.message))?;
    // resvg draws premultiplied; stills are straight alpha
    let mut rgba = pixmap.take();
    let mut has_alpha = false;
    for px in rgba.chunks_exact_mut(4) {
        let a = px[3];
        if a < 255 {
            has_alpha = true;
            if a > 0 {
                for c in &mut px[..3] {
                    *c = ((u16::from(*c) * 255 + u16::from(a) / 2) / u16::from(a)).min(255) as u8;
                }
            }
        }
    }
    Ok(Raster { width: w, height: h, rgba, has_alpha, orientation: Orientation::NoTransforms })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOGO: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20" viewBox="0 0 40 20"><rect x="0" y="0" width="20" height="20" fill="#ff0000"/><circle cx="30" cy="10" r="10" fill="#0000ff" fill-opacity="0.5"/></svg>"##;

    /// A small drawing is drawn large, fitted to the frame and in its own proportions; one bigger
    /// than the frame keeps its size, up to 4K.
    #[test]
    fn a_drawing_is_drawn_to_fit_the_frame() {
        let (w, h) = raster_size(40.0, 20.0);
        assert!(w <= 1920 && h <= 1080 && (w == 1920 || h == 1080), "{w}x{h}");
        assert_eq!(w, h * 2, "proportions kept");
        assert_eq!(raster_size(3000.0, 1000.0), (3000, 1000));
        let (w, h) = raster_size(10_000.0, 10_000.0);
        assert!(w <= 3840 && h <= 2160, "{w}x{h}");
    }

    /// The drawing comes out sharp-edged and in place: red on the left, see-through blue on the
    /// right (straight alpha, its colour kept), nothing where nothing is drawn.
    #[test]
    fn a_drawing_decodes_to_its_pixels() {
        assert!(sniff("logo.svg", LOGO.as_bytes()));
        let r = decode("logo.svg", LOGO.as_bytes()).unwrap();
        assert_eq!((r.width, r.height), raster_size(40.0, 20.0));
        let px = |x: u32, y: u32| {
            let i = ((y * r.width + x) * 4) as usize;
            [r.rgba[i], r.rgba[i + 1], r.rgba[i + 2], r.rgba[i + 3]]
        };
        assert_eq!(px(r.width / 4, r.height / 2), [255, 0, 0, 255]);
        let blue = px(r.width * 3 / 4, r.height / 2);
        assert!(blue[2] > 240 && blue[0] < 10 && (120..=135).contains(&blue[3]), "{blue:?}");
        assert_eq!(px(r.width - 1, 0)[3], 0, "outside the circle");
        assert!(r.has_alpha);
    }

    /// Compressed SVG reads the same; broken markup is an error, not a crash.
    #[test]
    fn svgz_reads_and_broken_files_are_refused() {
        let z = craft_svg::svgz::compress(LOGO.as_bytes());
        assert!(sniff("logo.svgz", &z));
        assert_eq!(decode("logo.svgz", &z).unwrap().width, decode("logo.svg", LOGO.as_bytes()).unwrap().width);
        assert!(decode("bad.svg", b"<svg xmlns=\"http://www.w3.org/2000/svg\"><rect").is_err());
    }
}
