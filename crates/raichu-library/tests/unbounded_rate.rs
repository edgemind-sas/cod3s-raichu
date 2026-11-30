//! The unbounded-rate guard of an expanded model.
//!
//! A fragment may declare the magnitude it writes for "unbounded"
//! (`unbounded_rate`). A system with an instance applying such a fragment,
//! directly or through another fragment, carries that magnitude as the
//! model's `unbounded_rate`, so the engine refuses by name an integrated
//! rate reaching it. The rule reads what the fragments declare, never
//! their names; a system applying none states its own magnitude, or none.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use raichu_library::{
    check_library, expand, parse_library, parse_system, ExpandError, Library, SystemModel,
    TypeCheck,
};
use serde_json::{json, Value};

/// The magnitude the fixture fragments declare.
const HUGE: f64 = 1.0e30;

fn library(body: Value) -> Library {
    parse_library(&json!({"raichu_library": {"format": 1}, "library": body}).to_string()).unwrap()
}

fn level(name: &str) -> Value {
    json!({"attributes": [{"name": name, "kind": "float", "init": {"kind": "float", "value": 0.0}}]})
}

/// `tank` declares a magnitude and `gauge` none; `wrapped` applies `tank`
/// and `bare` declares the magnitude with an empty body, applying `gauge`.
fn plant() -> Library {
    library(json!({"name": "plant", "version": "1.0.0",
    "fragments": [
        {"name": "tank", "unbounded_rate": HUGE, "body": level("content")},
        {"name": "gauge", "body": level("reading")},
        {"name": "wrapped", "uses": [{"fragment": "tank"}]},
        {"name": "bare", "unbounded_rate": HUGE, "uses": [{"fragment": "gauge"}]}],
    "types": [
        {"name": "Tank", "uses": [{"fragment": "tank"}]},
        {"name": "Gauge", "uses": [{"fragment": "gauge"}]},
        {"name": "Wrapped", "uses": [{"fragment": "wrapped"}]},
        {"name": "Bare", "uses": [{"fragment": "bare"}]},
        {"name": "Plain", "body": level("x")}
    ]}))
}

fn system_of(library: &str, instances: Value, extra: Value) -> SystemModel {
    let mut body = json!({
        "name": "net", "library": {"name": library, "version": "1.0.0"},
        "instances": instances,
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    parse_system(&json!({"raichu_system": {"format": 1}, "system": body}).to_string()).unwrap()
}

fn one(type_name: &str, extra: Value) -> SystemModel {
    system_of("plant", json!([{"name": "A", "type": type_name}]), extra)
}

fn declared(system: &SystemModel) -> Option<f64> {
    expand(&[plant()], system, None)
        .unwrap()
        .model
        .unbounded_rate
}

#[test]
fn the_field_is_read_written_back_and_absent_by_default() {
    let plant = plant();
    assert_eq!(plant.fragments[0].unbounded_rate, Some(HUGE));
    assert_eq!(plant.fragments[1].unbounded_rate, None);
    let written = serde_json::to_value(&plant).unwrap();
    assert_eq!(written["fragments"][0]["unbounded_rate"], json!(HUGE));
    assert!(written["fragments"][1].get("unbounded_rate").is_none());
}

#[test]
fn a_system_applying_no_declaring_fragment_declares_nothing() {
    assert_eq!(declared(&one("Gauge", json!({}))), None);
    assert_eq!(declared(&one("Plain", json!({}))), None);
}

#[test]
fn a_system_applying_no_declaring_fragment_states_its_own_magnitude() {
    assert_eq!(
        declared(&one("Gauge", json!({"unbounded_rate": 1.0e20}))),
        Some(1.0e20)
    );
}

#[test]
fn an_instance_applying_a_declaring_fragment_declares_its_magnitude() {
    assert_eq!(declared(&one("Tank", json!({}))), Some(HUGE));
}

/// One declaring instance among others is enough.
#[test]
fn one_declaring_instance_among_others_declares_it() {
    let system = system_of(
        "plant",
        json!([{"name": "G", "type": "Gauge"}, {"name": "T", "type": "Tank"}, {"name": "P", "type": "Plain"}]),
        json!({}),
    );
    assert_eq!(declared(&system), Some(HUGE));
}

#[test]
fn a_fragment_applied_through_another_fragment_declares_it_too() {
    assert_eq!(declared(&one("Wrapped", json!({}))), Some(HUGE));
}

/// The declaration belongs to the application, not to what the fragment
/// builds: a declaring fragment with an empty body of its own counts.
#[test]
fn a_declaring_fragment_with_an_empty_body_declares_it_too() {
    assert_eq!(declared(&one("Bare", json!({}))), Some(HUGE));
}

#[test]
fn a_system_stating_the_declared_magnitude_keeps_it() {
    assert_eq!(
        declared(&one("Tank", json!({"unbounded_rate": HUGE}))),
        Some(HUGE)
    );
}

#[test]
fn a_system_stating_another_magnitude_is_refused_naming_the_fragment() {
    let error = expand(
        &[plant()],
        &one("Tank", json!({"unbounded_rate": 1.0e20})),
        None,
    )
    .unwrap_err();
    assert_eq!(error.pointer, "/system/unbounded_rate");
    let text = error.to_string();
    assert!(text.contains("fragment `plant.tank`"), "{text}");
    assert!(text.contains("1e20") && text.contains("1e30"), "{text}");
    assert!(text.contains("state that one or none"), "{text}");
}

/// `shop` imports `plant` and another library declaring another magnitude.
fn two_libraries(other_magnitude: f64) -> [Library; 3] {
    let other = library(json!({"name": "other", "version": "2.0.0",
        "fragments": [{"name": "pool", "unbounded_rate": other_magnitude, "body": level("depth")}]}));
    let shop = library(
        json!({"name": "shop", "version": "1.0.0", "imports": ["plant", "other"],
        "types": [
            {"name": "Tank", "uses": [{"fragment": "plant.wrapped"}]},
            {"name": "Pool", "uses": [{"fragment": "other.pool"}]}]}),
    );
    [shop, plant(), other]
}

fn shop_system() -> SystemModel {
    system_of(
        "shop",
        json!([{"name": "T", "type": "Tank"}, {"name": "P", "type": "Pool"}]),
        json!({}),
    )
}

#[test]
fn fragments_of_two_libraries_agreeing_on_the_magnitude_declare_it() {
    let model = expand(&two_libraries(HUGE), &shop_system(), None)
        .unwrap()
        .model;
    assert_eq!(model.unbounded_rate, Some(HUGE));
}

#[test]
fn fragments_declaring_different_magnitudes_are_refused_naming_both() {
    let text = expand(&two_libraries(1.0e25), &shop_system(), None)
        .unwrap_err()
        .to_string();
    for part in ["`plant.tank`", "`other.pool`", "1e30", "1e25"] {
        assert!(text.contains(part), "{part} missing from: {text}");
    }
}

/// The rule the core applies to a model's own `unbounded_rate`: finite
/// and positive.
#[test]
fn an_invalid_magnitude_is_refused_when_the_library_is_read() {
    for value in [json!(0.0), json!(-1.0e30)] {
        let document = json!({"raichu_library": {"format": 1}, "library": {
            "name": "plant", "version": "1.0.0",
            "fragments": [{"name": "ok"}, {"name": "tank", "unbounded_rate": value}]}});
        let error: ExpandError = parse_library(&document.to_string()).unwrap_err();
        assert_eq!(error.pointer, "/library/fragments/1/unbounded_rate");
        assert!(
            error.message.contains("`plant.tank`") && error.message.contains("finite and positive"),
            "{error}"
        );
    }
    let text = json!({"raichu_library": {"format": 1}, "library": {
        "name": "plant", "version": "1.0.0",
        "fragments": [{"name": "tank", "unbounded_rate": "huge"}]}})
    .to_string();
    let error = parse_library(&text).unwrap_err();
    assert!(error.pointer.ends_with("/unbounded_rate"), "{error}");
}

/// A library built in code skips the reader: the expansion, and so
/// `check_library`, applies the same rule.
#[test]
fn an_invalid_magnitude_is_refused_by_the_expansion_and_by_check_library() {
    let mut plant = plant();
    plant.fragments[0].unbounded_rate = Some(f64::INFINITY);
    let error = expand(&[plant.clone()], &one("Plain", json!({})), None).unwrap_err();
    assert_eq!(error.pointer, "/library/fragments/0/unbounded_rate");
    for (name, outcome) in check_library(&plant, &[]) {
        let TypeCheck::Invalid(errors) = outcome else {
            panic!("type `{name}` passed with an infinite magnitude");
        };
        assert!(errors[0].message.contains("`plant.tank`"), "{}", errors[0]);
    }
}
