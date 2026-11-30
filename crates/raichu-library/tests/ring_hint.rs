//! The expander's message beside the core's refusal of a nonlinear cycle:
//! the instances the cycle runs through and, when a step named as a rule
//! set's scale (`<set>_scale`) sits on it, the parameter that tears a
//! recirculation ring.
//!
//! The fixture is a ring of two stages, each clipping what it receives
//! (a `min`, which no linear solve can carry) into a scale and publishing
//! a quantity proportional to it. No library is imported: the hint reads
//! the cycle the core refused, whatever fragment wrote it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use raichu_library::{expand, parse_library, parse_system, Library, SystemModel};
use serde_json::{json, Value};

fn float(name: &str) -> Value {
    json!({"name": name, "kind": "float", "init": {"kind": "float", "value": 0.0}})
}

fn own(attribute: &str) -> Value {
    json!({"op": "attr", "attr": {"component": "$self", "attribute": attribute}})
}

fn constant(value: f64) -> Value {
    json!({"op": "const", "value": {"kind": "float", "value": value}})
}

/// A stage whose clipped intake is the attribute `clipped`, and a meter
/// reading a stage without feeding it.
fn library(clipped: &str) -> Library {
    let received =
        json!({"op": "port_agg", "agg": "sum", "port": {"component": "$self", "port": "u_in"}});
    parse_library(
        &json!({"raichu_library": {"format": 1}, "library": {
            "name": "loops", "version": "1.0.0", "types": [
                {"name": "Stage", "body": {
                    "attributes": [float(clipped), float("y")],
                    "ports": [{"name": "u_in", "dir": "in"},
                              {"name": "y_out", "dir": "out", "attr": "y"}],
                    "equations": [
                        {"target": clipped, "kind": "explicit",
                         "expr": {"op": "min", "args": [received, constant(1.0)]}},
                        {"target": "y", "kind": "explicit",
                         "expr": {"op": "add", "args": [
                            {"op": "mul", "args": [constant(0.5), own(clipped)]}, constant(1.0)]}}]}},
                {"name": "Meter", "body": {
                    "attributes": [float("seen")],
                    "ports": [{"name": "u_in", "dir": "in"}],
                    "equations": [{"target": "seen", "kind": "explicit", "expr": received}]}}]}})
        .to_string(),
    )
    .unwrap()
}

fn ring() -> SystemModel {
    parse_system(
        &json!({"raichu_system": {"format": 1}, "system": {
            "name": "ring", "library": {"name": "loops", "version": "1.0.0"},
            "instances": [{"name": "S1", "type": "Stage"}, {"name": "S2", "type": "Stage"},
                          {"name": "M", "type": "Meter"}],
            "connections": [{"from": "S1.y_out", "to": "S2.u_in"},
                            {"from": "S2.y_out", "to": "S1.u_in"},
                            {"from": "S2.y_out", "to": "M.u_in"}]}})
        .to_string(),
    )
    .unwrap()
}

fn refusal(clipped: &str) -> String {
    expand(&[library(clipped)], &ring(), None)
        .unwrap_err()
        .to_string()
}

#[test]
fn a_nonlinear_ring_is_refused_naming_its_instances() {
    let error = refusal("intake");
    assert!(error.contains("not linear"), "{error}");
    assert!(
        error.contains("The cycle runs through instances `S1`, `S2`"),
        "{error}"
    );
    // The meter only reads the ring.
    assert!(!error.contains("`M`"), "{error}");
    // No step of the cycle is a rule set's scale: no parameter is named.
    assert!(!error.contains("`torn`"), "{error}");
}

#[test]
fn a_ring_through_rule_set_scales_names_them_and_the_parameter() {
    let error = refusal("mix_scale");
    for part in [
        "`S1`",
        "`S2`",
        "through rule sets `S1.mix`, `S2.mix`",
        "in the `torn` parameter of the rule set",
    ] {
        assert!(error.contains(part), "{part} missing from: {error}");
    }
    assert!(!error.contains("`M`"), "{error}");
}

/// The hint names no library: whichever one wrote the rule set, the
/// message reads the same.
#[test]
fn the_hint_names_no_library() {
    let error = refusal("mix_scale");
    let hint = error.split("The cycle runs through").nth(1).unwrap();
    let hint = hint.split("; this comes from").next().unwrap();
    assert!(!hint.contains("loops"), "{hint}");
    assert!(!error.to_lowercase().contains("muscadet"), "{error}");
}
