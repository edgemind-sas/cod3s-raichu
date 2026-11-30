//! Purpose-written fragments shared by the tests of generic expander
//! mechanisms (modes, groups, edge effects): a boolean signal a mode may
//! cut or raise, and an input reading whether any connected signal is fed.
//!
//! They live in the test's own library (a test adds them to its
//! `fragments` and applies them by their local names), so these tests
//! depend on no fragment the engine ships.

#![allow(dead_code)]

use serde_json::{json, Value};

/// `signal_out` and `signal_in`, to place under a library's `fragments`.
///
/// `signal_out` (`name`, `available`): the attribute `<name>_fed_out` on
/// the out port `<name>_out`, true while `<name>_fed_available_out` is.
/// That gate starts at `available` and is targetable: a mode cuts a gate
/// that starts true (`any_cuts`) and raises one that starts false
/// (`any_activates`).
///
/// `signal_in` (`name`): the in port `<name>_in` and the attribute
/// `<name>_fed_in`, true while any connected signal is fed.
pub fn signal_fragments() -> Value {
    let own = |attribute: &str| json!({"component": "$self", "attribute": attribute});
    json!([
        {"name": "signal_out",
         "parameters": [
            {"name": "name", "kind": "string"},
            {"name": "available", "kind": "bool", "default": true}],
         "body": {
            "attributes": [
                {"name": "${name}_fed_out", "kind": "bool", "init": {"kind": "bool", "value": false}},
                {"name": "${name}_fed_available_out", "kind": "bool",
                 "init": {"kind": "bool", "value": {"$param": "available"}}}],
            "ports": [{"name": "${name}_out", "dir": "out", "attr": "${name}_fed_out"}],
            "propagations": [{"name": "update_${name}_fed_out", "effects": [{
                "target": own("${name}_fed_out"),
                "value": {"op": "attr", "attr": own("${name}_fed_available_out")}}]}]},
         "targetable": [{"attribute": "${name}_fed_available_out",
            "rule": {"$choose": "available", "cases": {"true": "any_cuts", "false": "any_activates"}}}]},
        {"name": "signal_in",
         "parameters": [{"name": "name", "kind": "string"}],
         "body": {
            "attributes": [{"name": "${name}_fed_in", "kind": "bool", "init": {"kind": "bool", "value": false}}],
            "ports": [{"name": "${name}_in", "dir": "in"}],
            "propagations": [{"name": "update_${name}_fed_in", "effects": [{
                "target": own("${name}_fed_in"),
                "value": {"op": "port_agg", "agg": "any",
                          "port": {"component": "$self", "port": "${name}_in"}}}]}]}}
    ])
}
