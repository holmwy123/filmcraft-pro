//! Source grading: a grade on a source clip reaches every use of it, ahead of the use's own effects.

use super::*;
use filmcraft_project::TrackKind;
use serde_json::json;

fn demo() -> Session {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s
}

fn frame_at(s: &Session, t: Tick) -> Vec<f32> {
    let provider = s.media.full_res_provider(s.project.clone(), s.services.clone());
    let opts = filmcraft_render::RenderOptions { scale: 0.25, ..Default::default() };
    filmcraft_render::render_sequence(&s.project, s.state.active_sequence.unwrap(), t, opts, &provider).px
}

fn mean(px: &[f32]) -> f32 {
    px.chunks(4).map(|p| (p[0] + p[1] + p[2]) / 3.0).sum::<f32>() / (px.len() / 4).max(1) as f32
}

/// The first V1 clip: its source item and a time inside it.
fn first_clip(s: &Session) -> (ItemId, Tick) {
    let it = &s.active_sequence().unwrap().tracks(TrackKind::Video)[0].items[0];
    (it.item, it.start + Tick((it.end().0 - it.start.0) / 2))
}

/// Grading the source brightens the clip in the sequence; the clip itself carries no new effect;
/// turning the grade off or removing it gives the ungraded picture back, each as one undo step.
#[test]
fn a_source_grade_reaches_the_clip_and_comes_off_again() {
    let mut s = demo();
    let (item, t) = first_clip(&s);
    let plain = frame_at(&s, t);
    let own_effects = s.active_sequence().unwrap().tracks(TrackKind::Video)[0].items[0].effects.len();
    let undo = s.history.undo.len();
    s.execute("source.grade.set", json!({"item": item.0, "param": "exposure", "value": 2.0})).unwrap();
    assert_eq!(s.history.undo.len(), undo + 1);
    let graded = frame_at(&s, t);
    assert!(mean(&graded) > mean(&plain) + 0.01, "brighter: {} vs {}", mean(&graded), mean(&plain));
    assert_eq!(s.active_sequence().unwrap().tracks(TrackKind::Video)[0].items[0].effects.len(), own_effects, "the clip keeps its own effects");
    s.execute("source.grade.enable", json!({"item": item.0, "on": false})).unwrap();
    assert_eq!(frame_at(&s, t), plain, "off");
    s.execute("source.grade.enable", json!({"item": item.0})).unwrap();
    assert_eq!(frame_at(&s, t), graded, "on again");
    s.execute("source.grade.reset", json!({"item": item.0})).unwrap();
    assert_eq!(frame_at(&s, t), plain, "removed");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(frame_at(&s, t), graded, "undo brings it back");
}

/// A value outside the parameter's range, an unknown parameter or an item that is not media is refused.
#[test]
fn a_source_grade_refuses_what_it_cannot_set() {
    let mut s = demo();
    let (item, _) = first_clip(&s);
    let before = s.project.clone();
    assert!(s.execute("source.grade.set", json!({"item": item.0, "param": "exposure", "value": 1.0e6})).is_err());
    assert!(s.execute("source.grade.set", json!({"item": item.0, "param": "no_such", "value": 1.0})).is_err());
    let seq = s.state.active_sequence.unwrap();
    assert!(s.execute("source.grade.set", json!({"item": seq.0, "param": "exposure", "value": 1.0})).is_err(), "a sequence is not graded at the source");
    assert_eq!(*s.project, *before);
}

/// A source grade goes out and comes back with the project through OpenTimelineIO.
#[test]
fn a_source_grade_survives_an_otio_round_trip() {
    let mut s = demo();
    let (item, _) = first_clip(&s);
    s.execute("source.grade.set", json!({"item": item.0, "param": "exposure", "value": 1.5})).unwrap();
    let name = s.project.item(item).unwrap().name.clone();
    let seq = s.state.active_sequence.unwrap();
    let (bytes, _) = filmcraft_interchange::export(&s.project, seq, filmcraft_interchange::Format::Otio, &Default::default()).unwrap();
    let (back, _) = filmcraft_interchange::import(&bytes, filmcraft_interchange::Format::Otio, None).unwrap();
    let it = back.project.items.values().find(|p| p.name == name && p.takes_source_grade()).expect("the source comes back");
    assert_eq!(it.effects, s.project.item(item).unwrap().effects);
}
