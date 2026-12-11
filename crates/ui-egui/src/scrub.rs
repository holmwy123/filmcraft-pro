//! Audio during scrubbing (#211): Settings ▸ Audio ▸ "Play audio while scrubbing in Source and
//! Program Monitors" (`audio.scrubAudio`, Shift+S).
//!
//! While the playhead moves with a mouse button down (the Timeline ruler, a monitor's scrub bar,
//! a dragged timecode) and playback is stopped, a short grain of the sequence's sound plays from
//! the new position. One output stream stays open for the whole scrub: each move only re-aims it,
//! so the device is not reopened every frame. The stream closes when the button is released and
//! the grain has played, when the setting is off, or when playback starts.
//!
//! The grain plays on [`ScrubOut`], a separate output from playback's: opening an output stream
//! starts the OS audio engine, which can take most of a second (0.5-1 s measured on WASAPI,
//! #2633), and `cpal::Stream` is `!Send`. An implementation opens the stream on a thread that
//! keeps owning it and returns at once, so a press or a drag never waits for the device.

use std::sync::{Arc, Mutex, PoisonError};

use filmcraft_time::Tick;

use crate::FilmcraftApp;

/// Length of the grain played after each move.
pub const GRAIN_S: f64 = 0.08;
/// The most grains sounding at once; with a new one every half grain two overlap, so this is slack.
const MAX_GRAINS: usize = 6;
/// How long the stream stays open after the last move once the button is up.
const LINGER_S: f64 = 0.25;
/// How long a still pointer with the button held keeps the stream open: well under the device
/// thread's own idle timeout, which would otherwise close the output under a stream still marked open.
const HELD_LINGER_S: f64 = 3.0;

/// The scrub grain's output, separate from playback's.
///
/// Opening a device stream can take most of a second (WASAPI starts the audio engine; 0.5-1 s
/// measured on Realtek, #2633), and `cpal::Stream` is `!Send`, so an implementation opens it on a
/// thread that then owns it. [`play`](ScrubOut::play) must return at once: it is called from the
/// frame that moves the playhead.
pub trait ScrubOut {
    /// The rate the grain is mixed at, known without opening the stream.
    fn sample_rate(&self) -> u32;
    /// Play `fill`, opening the output if needed. Returns at once.
    fn play(&mut self, fill: Box<dyn FnMut(&mut [f32], usize) + Send>);
    /// The device may be given back; the output closes when its own linger ends.
    fn stop(&mut self);
    /// A grain was aimed at the already open stream: the output is still in use, so its idle
    /// timer starts again. Without this a scrub that goes on for longer than that timer lost its
    /// sound midway.
    fn keep_alive(&mut self) {}
    /// Give the device back now: playback is about to open its own stream, and a device that
    /// takes one stream at a time (a raw ALSA `hw:` device, an exclusive-mode output) must be
    /// free by then. May wait briefly for the stream to close.
    fn release(&mut self) {
        self.stop();
    }
    /// Apply Settings ▸ Audio Hardware: the next grain opens the new device.
    fn configure(&mut self, _hw: &filmcraft_engine::settings::AudioHardwarePrefs, _document_rate: Option<u32>) {}
}

/// One windowed piece of the sequence's sound: `left` of `total` frames from `cursor` still to play.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Grain {
    cursor: i64,
    left: i64,
    total: i64,
}

/// What the audio callback works from. Grains are overlap-added, each under a Hann window, one
/// starting every half grain while the playhead is moving: a grain cut short every frame and replaced
/// (as an earlier version did) buzzes at the frame rate, while overlapped windows sum to a steady level.
#[derive(Debug, Default)]
struct GrainState {
    /// Grains sounding now.
    active: Vec<Grain>,
    /// Where the playhead is, waiting for the next grain to start there; the latest move wins.
    pending: Option<i64>,
    /// Length of a grain, in frames.
    total: i64,
    /// Frames played since the last grain started.
    since_spawn: i64,
}

#[derive(Default)]
pub struct ScrubAudio {
    grain: Arc<Mutex<GrainState>>,
    /// The scrub stream is open.
    open: bool,
    last_tick: Option<Tick>,
    last_move: f64,
}

impl ScrubAudio {
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// The output device was stopped under the stream: the next grain reopens it.
    pub(crate) fn device_stopped(&mut self) {
        self.open = false;
    }
}

impl FilmcraftApp {
    /// Once a frame: play a grain when the playhead moved under a held mouse button.
    pub(crate) fn scrub_audio(&mut self, ctx: &egui::Context) {
        let (now, down) = (self.now(), ctx.input(|i| i.pointer.any_down()));
        if self.scrub_tick(now, down) {
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(LINGER_S));
        }
    }

    /// `FilmcraftApp::scrub_audio` with the clock and the button state given. Returns whether
    /// the scrub stream is still open.
    pub fn scrub_tick(&mut self, now: f64, down: bool) -> bool {
        let ph = self.session.playhead();
        let prev = self.scrub.last_tick.replace(ph);
        if self.playback.playing || self.source_playback.clock.playing {
            // playback (Program or Source) owns the playback output: it stopped the scrub stream
            // when it started, and the scrub must not stop it when the button is released. The
            // scrub's own output (a separate device) is closed here (#2633).
            if self.scrub.open {
                self.scrub.open = false;
                if let Some(out) = self.scrub_out.as_mut() {
                    out.stop();
                }
            }
            return false;
        }
        let on = self.session.prefs.audio.scrub_audio;
        if on && down && prev.is_some_and(|p| p != ph) {
            self.scrub_grain(ph, now);
        }
        if self.scrub.open && (!on || now - self.scrub.last_move >= if down { HELD_LINGER_S } else { LINGER_S }) {
            if let Some(out) = self.scrub_out.as_mut() {
                out.stop();
            } else if let Some(a) = self.audio.as_mut() {
                a.stop();
            }
            self.scrub.open = false;
        }
        self.scrub.open
    }

    /// Aim the scrub stream at `at` (opening it if needed) and play one grain.
    fn scrub_grain(&mut self, at: Tick, now: f64) {
        let Some(seq_id) = self.session.state.active_sequence else { return };
        let sr = match self.scrub_out.as_ref() {
            Some(out) => out.sample_rate(),
            None => self.audio.as_ref().map_or(0, |a| a.sample_rate()),
        };
        if sr == 0 {
            return;
        }
        let total = ((GRAIN_S * sr as f64) as i64).max(2);
        {
            let mut g = self.scrub.grain.lock().unwrap_or_else(PoisonError::into_inner);
            g.total = total;
            g.pending = Some(at.to_units_floor(sr as i64));
        }
        self.scrub.last_move = now;
        if self.scrub.open {
            if let Some(out) = self.scrub_out.as_mut() {
                out.keep_alive();
            }
            return;
        }
        let mix = crate::playback_mix(&self.session, seq_id, sr);
        let fill = grain_fill(mix, self.scrub.grain.clone());
        if let Some(out) = self.scrub_out.as_mut() {
            // Opens on the output's own thread: a cold device takes ~0.6 s, too long for this frame.
            self.scrub.open = true;
            out.play(fill);
        } else if let Some(a) = self.audio.as_mut() {
            a.stop();
            match a.start(fill) {
                Ok(_) => self.scrub.open = true,
                Err(e) => log::warn!("audio output unavailable for scrubbing: {e}"),
            }
        }
    }
}

/// The scrub stream's callback: the grains that are sounding, overlapped under Hann windows, then silence.
fn grain_fill(mut mix: impl FnMut(i64, &mut [f32], usize) + Send + 'static, grain: Arc<Mutex<GrainState>>) -> Box<dyn FnMut(&mut [f32], usize) + Send> {
    let mut scratch: Vec<f32> = Vec::new();
    Box::new(move |buf: &mut [f32], ch: usize| {
        let ch = ch.max(1);
        let n = (buf.len() / ch) as i64;
        buf.fill(0.0);
        // which part of each grain this buffer plays, taken under the lock; mixing happens outside it
        let parts: Vec<(Grain, i64)> = {
            let mut g = grain.lock().unwrap_or_else(PoisonError::into_inner);
            let hop = (g.total / 2).max(1);
            if let Some(cursor) = g.pending
                && (g.active.is_empty() || (g.since_spawn >= hop && g.active.len() < MAX_GRAINS))
            {
                let total = g.total.max(2);
                g.active.push(Grain { cursor, left: total, total });
                g.pending = None;
                g.since_spawn = 0;
            }
            let mut parts = Vec::with_capacity(g.active.len());
            for gr in &mut g.active {
                let take = gr.left.clamp(0, n);
                parts.push((*gr, take));
                gr.cursor = gr.cursor.saturating_add(take);
                gr.left -= take;
            }
            g.active.retain(|gr| gr.left > 0);
            g.since_spawn = g.since_spawn.saturating_add(n);
            parts
        };
        for (gr, take) in parts {
            if take <= 0 {
                continue;
            }
            scratch.clear();
            scratch.resize(take as usize * ch, 0.0);
            mix(gr.cursor, &mut scratch, ch);
            let done = gr.total - gr.left;
            for (i, (out, src)) in buf.chunks_mut(ch).zip(scratch.chunks(ch)).enumerate() {
                let phase = (done + i as i64) as f32 / gr.total as f32;
                let gain = 0.5 * (1.0 - (std::f32::consts::TAU * phase).cos());
                out.iter_mut().zip(src).for_each(|(o, s)| *o += s * gain);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(fill: &mut Box<dyn FnMut(&mut [f32], usize) + Send>, frames: usize) -> Vec<f32> {
        let mut buf = vec![9.0; frames * 2];
        fill(&mut buf, 2);
        buf
    }

    fn state(cursor: i64, total: i64) -> Arc<Mutex<GrainState>> {
        Arc::new(Mutex::new(GrainState { pending: Some(cursor), total, ..GrainState::default() }))
    }

    #[test]
    fn a_grain_plays_once_from_its_cursor_then_silence() {
        let grain = state(1000, 300);
        let starts = Arc::new(Mutex::new(Vec::new()));
        let seen = starts.clone();
        let mix = move |c: i64, b: &mut [f32], _: usize| {
            seen.lock().unwrap().push(c);
            b.fill(1.0);
        };
        let mut fill = grain_fill(mix, grain.clone());
        let a = run(&mut fill, 256);
        let b = run(&mut fill, 256);
        let c = run(&mut fill, 256);
        assert_eq!(*starts.lock().unwrap(), vec![1000, 1256], "continues where it left off");
        assert_eq!(a[0], 0.0, "fades in from nothing");
        assert!(a[150 * 2] > 0.99, "full level in the middle of the window");
        assert!(b[43 * 2] < 0.05, "back to nothing at its end");
        assert!(b[44 * 2..].iter().all(|s| *s == 0.0), "then silence");
        assert!(c.iter().all(|s| *s == 0.0));
        // a new move starts a grain there
        grain.lock().unwrap().pending = Some(5000);
        run(&mut fill, 256);
        assert_eq!(starts.lock().unwrap().last(), Some(&5000));
    }

    /// While the playhead keeps moving, new grains overlap the ones sounding: the windows sum to a
    /// steady level, so there is no dip or step at a hand-over (the buzz of cutting a grain short
    /// every frame), and the level never exceeds the source's.
    #[test]
    fn grains_that_overlap_sum_to_a_steady_level() {
        let grain = state(0, 960);
        let mut fill = grain_fill(|_, b: &mut [f32], _| b.fill(0.8), grain.clone());
        let mut out = Vec::new();
        for i in 0..40 {
            // the playhead moves every buffer
            grain.lock().unwrap().pending = Some(i * 10_000);
            out.extend(run(&mut fill, 120).chunks(2).map(|f| f[0]));
        }
        // after the first grain has faded in, up to before the last one fades out
        let steady = &out[960..out.len() - 960 * 2];
        let (lo, hi) = steady.iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
        assert!(hi <= 0.8 + 1e-3, "never louder than the source: {hi}");
        assert!(lo > 0.8 * 0.8, "no dip between grains: {lo}");
        let step = out.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
        assert!(step < 0.02, "no click: {step}");
    }

    type Fill = Box<dyn FnMut(&mut [f32], usize) + Send>;

    /// An output that keeps the callback it was started with.
    struct Out {
        fill: Arc<Mutex<Option<Fill>>>,
    }

    impl crate::AudioOut for Out {
        fn start(&mut self, fill: Fill) -> Result<u32, String> {
            *self.fill.lock().unwrap() = Some(fill);
            Ok(48_000)
        }
        fn stop(&mut self) {
            *self.fill.lock().unwrap() = None;
        }
        fn sample_rate(&self) -> u32 {
            48_000
        }
        fn played_frames(&self) -> Option<u64> {
            None
        }
    }

    fn app(scrub_audio: bool) -> (FilmcraftApp, Arc<Mutex<Option<Fill>>>) {
        let mut s = filmcraft_engine::Session::default();
        s.execute("file.openDemoProject", serde_json::json!({})).unwrap();
        s.prefs.audio.scrub_audio = scrub_audio;
        let mut app = FilmcraftApp::new(s);
        let fill = Arc::new(Mutex::new(None));
        app.audio = Some(Box::new(Out { fill: fill.clone() }));
        (app, fill)
    }

    fn loudness(fill: &Arc<Mutex<Option<Fill>>>) -> f32 {
        let mut g = fill.lock().unwrap();
        let Some(f) = g.as_mut() else { return 0.0 };
        let mut buf = vec![0.0; 4096 * 2]; // more than a grain
        f(&mut buf, 2);
        buf.iter().map(|s| s.abs()).sum()
    }

    /// #2633: a sequence that becomes active while the scrub stream is open must not keep the fill
    /// the previous one built (an open stream only moves its grain cursor, it does not mix again):
    /// the next grain opens it for the sequence that is active now, at the same rate.
    #[test]
    fn a_sequence_change_reopens_an_open_scrub_stream() {
        let mut s = filmcraft_engine::Session::default();
        s.execute("file.newProject", serde_json::json!({"name": "two"})).unwrap();
        s.execute("file.newSequence", serde_json::json!({"name": "A", "video": 1, "audio": 1})).unwrap();
        let first = s.state.active_sequence.unwrap();
        s.execute("file.newSequence", serde_json::json!({"name": "B", "video": 1, "audio": 1})).unwrap();
        s.prefs.audio.scrub_audio = true;
        let mut app = FilmcraftApp::new(s);
        app.apply_prefs(&egui::Context::default());
        let fill: Arc<Mutex<Option<Fill>>> = Arc::new(Mutex::new(None));
        app.audio = Some(Box::new(Out { fill }));
        let rate = app.session.sequence_rate();
        app.session.set_playhead(rate.tick_of(48));
        assert!(!app.scrub_tick(0.0, true), "pressing alone plays nothing");
        app.session.set_playhead(rate.tick_of(60));
        assert!(app.scrub_tick(0.02, true), "a move opens the stream");
        app.session.execute("sequence.open", serde_json::json!({"item": first.0})).unwrap();
        app.apply_prefs(&egui::Context::default());
        assert!(!app.scrub.is_open(), "the stream the other sequence opened is not reused");
    }

    /// #211: moving the playhead with the button down plays the sequence's sound at the new spot;
    /// releasing the button closes the stream.
    #[test]
    fn scrubbing_plays_a_grain_and_stops_after_release() {
        let (mut app, fill) = app(true);
        let rate = app.session.sequence_rate();
        app.session.set_playhead(rate.tick_of(48));
        assert!(!app.scrub_tick(0.0, true), "pressing alone plays nothing");
        app.session.set_playhead(rate.tick_of(60));
        assert!(app.scrub_tick(0.02, true), "a move opens the stream");
        assert!(loudness(&fill) > 0.0, "the demo's music is heard");
        assert_eq!(loudness(&fill), 0.0, "one grain, then silence");
        app.session.set_playhead(rate.tick_of(72));
        assert!(app.scrub_tick(0.04, true));
        assert!(loudness(&fill) > 0.0, "the next move plays again on the same stream");
        assert!(app.scrub_tick(0.05, false), "lingers briefly after release");
        assert!(!app.scrub_tick(0.05 + LINGER_S, false), "then closes");
        assert!(fill.lock().unwrap().is_none());
    }

    /// A scrub that pauses with the button held (the output may have timed itself out meanwhile)
    /// gives the stream up, and the next move opens it again and is heard.
    #[test]
    fn scrubbing_is_heard_again_after_a_pause_with_the_button_held() {
        let (mut app, fill) = app(true);
        let rate = app.session.sequence_rate();
        app.session.set_playhead(rate.tick_of(48));
        app.scrub_tick(0.0, true);
        app.session.set_playhead(rate.tick_of(60));
        assert!(app.scrub_tick(0.02, true));
        assert!(loudness(&fill) > 0.0);
        assert!(app.scrub_tick(0.02 + LINGER_S + 0.01, true), "a held mouse keeps it for a pause");
        assert!(!app.scrub_tick(0.02 + HELD_LINGER_S + 0.01, true), "a held, still mouse lets the stream go in the end");
        app.session.set_playhead(rate.tick_of(72));
        assert!(app.scrub_tick(1.0, true), "the next move reopens it");
        assert!(loudness(&fill) > 0.0, "and is heard");
    }

    /// Export's seek command feeds the same per-frame pointer scrub path as the monitors.
    #[test]
    fn export_preview_seek_respects_the_shared_scrub_audio_preference() {
        for enabled in [false, true] {
            let (mut app, fill) = app(enabled);
            app.ui.mode = crate::state::Mode::Export;
            app.ui.export.range = "entire".into();
            app.session.set_playhead(app.session.sequence_rate().tick_of(48));
            app.scrub_tick(0.0, true);
            crate::panels::export_mode::preview_command(&mut app, "export.preview.seek", &serde_json::json!({"frame": 60})).unwrap();
            assert_eq!(app.scrub_tick(0.02, true), enabled);
            if enabled {
                assert!(loudness(&fill) > 0.0, "the export seek auditions the demo's sequence mix");
            } else {
                assert!(fill.lock().unwrap().is_none());
            }
            assert!(!app.scrub_tick(0.03 + LINGER_S, false));
            assert!(fill.lock().unwrap().is_none());
        }
    }

    #[test]
    fn nothing_plays_with_the_setting_off_or_while_playing() {
        let (mut app, fill) = app(false);
        let rate = app.session.sequence_rate();
        app.scrub_tick(0.0, true);
        app.session.set_playhead(rate.tick_of(60));
        assert!(!app.scrub_tick(0.02, true));
        assert!(fill.lock().unwrap().is_none());

        let (mut app, _) = self::app(true);
        app.playback.playing = true;
        app.scrub_tick(0.0, true);
        app.session.set_playhead(rate.tick_of(60));
        assert!(!app.scrub_tick(0.02, true), "playback owns the device");
    }

    /// Source monitor playback (added on main next to this feature) owns the device too: a scrub
    /// that was still lingering when Source playback started must not stop its sound on release.
    #[test]
    fn source_playback_owns_the_device() {
        let (mut app, fill) = app(true);
        let rate = app.session.sequence_rate();
        app.scrub_tick(0.0, true);
        app.session.set_playhead(rate.tick_of(60));
        assert!(app.scrub_tick(0.02, true), "a grain opened the scrub stream");
        // Source playback starts (it replaces the stream with its own)
        app.source_playback.clock.playing = true;
        let source_fill: Fill = Box::new(|buf: &mut [f32], _| buf.fill(0.5));
        *fill.lock().unwrap() = Some(source_fill);
        assert!(!app.scrub_tick(0.05 + LINGER_S, false));
        assert!(fill.lock().unwrap().is_some(), "the Source playback stream is still playing");
        assert!(!app.scrub.is_open());
    }
}
