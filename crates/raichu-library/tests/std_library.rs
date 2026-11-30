//! The standard library `std`, the one library the engine ships: what it
//! holds, and its state export and negation run on the engine. Its time
//! profiles and measures are in `std_measures.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use raichu_core::{CompiledModel, Engine, EngineConfig};
use raichu_expr::Value as V;
use raichu_library::{
    check_library, expand, parse_library, parse_system, standard_library, Library, SystemModel,
    TypeCheck,
};
use raichu_model::Model;
use serde_json::{json, Value};

fn library(body: Value) -> Library {
    parse_library(&json!({"raichu_library": {"format": 1}, "library": body}).to_string()).unwrap()
}

fn system(body: Value) -> SystemModel {
    parse_system(&json!({"raichu_system": {"format": 1}, "system": body}).to_string()).unwrap()
}

/// Indicator change-points over a run to `t_max`.
fn run(model: &Model, t_max: f64) -> raichu_core::SimulationResult {
    let compiled = CompiledModel::compile(model).unwrap();
    let config = EngineConfig {
        t_max,
        ..EngineConfig::default()
    };
    Engine::new(&compiled, config).unwrap().run().unwrap()
}

fn series(result: &raichu_core::SimulationResult, name: &str) -> Vec<(f64, V)> {
    result
        .indicators
        .iter()
        .find(|s| s.name == name)
        .unwrap()
        .points
        .clone()
}

fn watch(name: &str, component: &str, attribute: &str) -> Value {
    json!({"name": name, "target": "attribute", "attr": {"component": component, "attribute": attribute}})
}

/// The fragments of `std`, in the order the library lists them.
const FRAGMENTS: [&str; 7] = [
    "state_out",
    "bool_not",
    "time_profile",
    "aggregate_measure",
    "threshold_compare",
    "threshold_band",
    "republish",
];

/// A type applying a fragment of `std`: a lamp with a boolean `lit` and
/// its negation.
fn lamp_library() -> Library {
    library(json!({
        "name": "demo", "version": "1.0.0", "imports": ["std"],
        "types": [{"name": "Lamp",
            "uses": [{"fragment": "std.bool_not", "with": {"of": "lit"}}],
            "body": {"attributes": [{"name": "lit", "kind": "bool", "init": {"kind": "bool", "value": true}}]}}]
    }))
}

#[test]
fn std_holds_its_generic_fragments_each_described() {
    let std = standard_library().unwrap();
    assert_eq!(std.version, env!("CARGO_PKG_VERSION"));
    let names: Vec<&str> = std.fragments.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, FRAGMENTS);
    assert!(std.types.is_empty());
    for fragment in &std.fragments {
        let description = fragment.description.as_deref().unwrap_or_default();
        assert!(
            description.len() > 40,
            "`{}` is not described",
            fragment.name
        );
    }
}

/// `std` stands alone: it imports no library, and none of its fragments
/// applies a fragment of another library or reserves an unbounded
/// magnitude.
#[test]
fn std_imports_nothing_and_applies_no_fragment_of_another_library() {
    let std = standard_library().unwrap();
    assert!(std.imports.is_empty(), "{:?}", std.imports);
    for fragment in &std.fragments {
        for application in &fragment.uses {
            assert!(
                !application.fragment.contains('.'),
                "`std.{}` applies `{}`",
                fragment.name,
                application.fragment
            );
        }
        assert_eq!(fragment.unbounded_rate, None, "`std.{}`", fragment.name);
    }
}

#[test]
fn a_library_applying_std_checks_without_supplying_it() {
    let report = check_library(&lamp_library(), &[]);
    assert!(
        report.iter().all(|(_, c)| *c == TypeCheck::Valid),
        "{report:?}"
    );
}

#[test]
fn an_expansion_using_std_stamps_the_engine_version() {
    let s = system(
        json!({"name": "s", "library": {"name": "demo", "version": "1.0.0"},
        "instances": [{"name": "A", "type": "Lamp"}]}),
    );
    let model = expand(&[lamp_library()], &s, None).unwrap().model;
    let embedded = model.source.unwrap().embedded;
    assert_eq!(embedded.len(), 1, "{embedded:?}");
    assert_eq!(
        embedded.get("std").map(String::as_str),
        Some(env!("CARGO_PKG_VERSION"))
    );
}

/// Three pumps that fail at `fail_at` and are repaired 5 later, read by a
/// voter that loses service while two or more are failed. `standby` puts
/// each pump through a `standby` state before it runs, and the exported
/// set of states is then `failed` and `standby`.
fn pump_body(fail_at: f64, standby: bool) -> Value {
    let (states, init, first) = if standby {
        (
            json!(["standby", "ok", "failed"]),
            "standby",
            json!({"name": "start", "source": "standby", "targets": ["ok"], "distrib": "delay", "time": 0.5}),
        )
    } else {
        (json!(["ok", "failed"]), "ok", Value::Null)
    };
    let mut transitions = vec![
        json!({"name": "fail", "source": "ok", "targets": ["failed"], "distrib": "delay", "time": fail_at}),
        json!({"name": "repair", "source": "failed", "targets": ["ok"], "distrib": "delay", "time": 5.0}),
    ];
    if !first.is_null() {
        transitions.insert(0, first);
    }
    json!({"automata": [{"name": "health", "states": states, "init": init, "transitions": transitions}]})
}

fn voter_body(lost: Value, held: Value) -> Value {
    json!({"automata": [{"name": "service", "states": ["up", "down"], "init": "up",
    "transitions": [
        {"name": "lose", "source": "up", "targets": ["down"], "distrib": "inst", "probs": [], "guard": lost},
        {"name": "recover", "source": "down", "targets": ["up"], "distrib": "inst", "probs": [], "guard": held}
    ]}]})
}

fn count_at_least(sum: Value, k: i64) -> Value {
    json!({"op": "cmp", "cmp": "ge", "lhs": sum, "rhs": {"op": "const", "value": {"kind": "int", "value": k}}})
}

fn count_below(sum: Value, k: i64) -> Value {
    json!({"op": "cmp", "cmp": "lt", "lhs": sum, "rhs": {"op": "const", "value": {"kind": "int", "value": k}}})
}

/// The flat reference: the voter counts failed pumps by reading their
/// states directly.
fn flat_voting(fail_at: [f64; 3], standby: bool) -> Model {
    let exported: &[&str] = if standby {
        &["failed", "standby"]
    } else {
        &["failed"]
    };
    let term = |pump: &str| {
        let any = json!({"op": "bool", "bool_op": "or", "args": exported.iter().map(|s|
            json!({"op": "state_active", "state": {"component": pump, "automaton": "health", "state": s}})
        ).collect::<Vec<_>>()});
        json!({"op": "if", "cond": any, "then": {"op": "const", "value": {"kind": "int", "value": 1}},
               "otherwise": {"op": "const", "value": {"kind": "int", "value": 0}}})
    };
    let sum = json!({"op": "add", "args": [term("P1"), term("P2"), term("P3")]});
    let mut components: Vec<Value> = ["P1", "P2", "P3"]
        .iter()
        .zip(fail_at)
        .map(|(name, at)| {
            let mut body = pump_body(at, standby);
            body["name"] = json!(name);
            body["attributes"] = json!([]);
            body
        })
        .collect();
    let mut voter = voter_body(count_at_least(sum.clone(), 2), count_below(sum, 2));
    voter["name"] = json!("system");
    voter["attributes"] = json!([]);
    components.push(voter);
    Model::from_json(&json!({"name": "voting", "components": components}).to_string()).unwrap()
}

/// The same plant as a library: each pump exports its set of states with
/// `std.state_out`, and the voter sums what its in port receives.
fn library_voting(fail_at: [f64; 3], standby: bool) -> Model {
    let exported: Vec<&str> = if standby {
        vec!["failed", "standby"]
    } else {
        vec!["failed"]
    };
    let sum =
        json!({"op": "port_agg", "agg": "sum", "port": {"component": "$self", "port": "down_in"}});
    let pump = |name: &str, at: f64| {
        let mut ty = json!({"name": name,
            "uses": [{"fragment": "std.state_out", "with": {"name": "down", "automaton": "health", "states": exported}}]});
        ty["body"] = pump_body(at, standby);
        ty
    };
    let mut voter = json!({"name": "Voter"});
    let mut body = voter_body(count_at_least(sum.clone(), 2), count_below(sum, 2));
    body["ports"] = json!([{"name": "down_in", "dir": "in"}]);
    voter["body"] = body;
    let lib = library(json!({
        "name": "voting", "version": "1.0.0", "imports": ["std"],
        "types": [pump("Pump1", fail_at[0]), pump("Pump2", fail_at[1]), pump("Pump3", fail_at[2]), voter]
    }));
    let sys = system(
        json!({"name": "voting", "library": {"name": "voting", "version": "1.0.0"},
        "instances": [{"name": "P1", "type": "Pump1"}, {"name": "P2", "type": "Pump2"},
                      {"name": "P3", "type": "Pump3"}, {"name": "system", "type": "Voter"}],
        "connections": [{"from": "P1.down_out", "to": "system.down_in"},
                        {"from": "P2.down_out", "to": "system.down_in"},
                        {"from": "P3.down_out", "to": "system.down_in"}]}),
    );
    expand(&[lib, standard_library().unwrap()], &sys, None)
        .unwrap()
        .model
}

fn events(model: &Model, t_max: f64) -> Vec<(f64, String)> {
    run(model, t_max)
        .events
        .iter()
        .map(|e| (e.time, e.transition.clone()))
        .collect()
}

#[test]
fn a_voter_reading_state_mirrors_fires_as_one_reading_the_states() {
    let flat = events(&flat_voting([1.0, 2.0, 3.0], false), 20.0);
    let lib = events(&library_voting([1.0, 2.0, 3.0], false), 20.0);
    assert_eq!(lib, flat);
    assert!(
        flat.contains(&(2.0, "system.service.lose".to_owned())),
        "{flat:?}"
    );
}

#[test]
fn a_set_of_two_states_exports_true_while_either_is_active() {
    // The pumps sit in standby for half an hour: two of three in the
    // exported set from the start, so the service is lost at once.
    let flat = events(&flat_voting([1.0, 2.0, 3.0], true), 20.0);
    let lib = events(&library_voting([1.0, 2.0, 3.0], true), 20.0);
    assert_eq!(lib, flat);
    assert_eq!(flat[0], (0.0, "system.service.lose".to_owned()));
}

#[test]
fn same_date_failures_and_the_vote_keep_their_order() {
    // Two pumps fail at the same date: both failures fire before the vote
    // they cause, in the same order on both routes.
    let flat = events(&flat_voting([2.0, 2.0, 9.0], false), 20.0);
    let lib = events(&library_voting([2.0, 2.0, 9.0], false), 20.0);
    assert_eq!(lib, flat);
}

/// A command that fails at 4 and is repaired at 6 exports whether it is
/// up; its negation reads true exactly while the command is down.
#[test]
fn a_negation_is_true_while_its_source_is_false() {
    let lib = library(
        json!({"name": "demo", "version": "1.0.0", "imports": ["std"], "types": [
            {"name": "Command",
             "uses": [
                {"fragment": "std.state_out", "with": {"name": "up", "automaton": "life", "states": ["ok"], "init": true}},
                {"fragment": "std.bool_not", "with": {"of": "up"}}],
             "body": {"automata": [{"name": "life", "states": ["ok", "ko"], "init": "ok", "transitions": [
                {"name": "fail", "source": "ok", "targets": ["ko"], "distrib": "delay", "time": 4.0},
                {"name": "repair", "source": "ko", "targets": ["ok"], "distrib": "delay", "time": 2.0}]}]}}
        ]}),
    );
    let s = system(
        json!({"name": "s", "library": {"name": "demo", "version": "1.0.0"},
        "instances": [{"name": "C", "type": "Command"}],
        "indicators": [watch("down", "C", "up_not")]}),
    );
    // The command fails at 4, is repaired at 6 (and would fail again at 10).
    let result = run(&expand(&[lib], &s, None).unwrap().model, 9.0);
    assert_eq!(
        series(&result, "down"),
        vec![
            (0.0, V::Bool(false)),
            (4.0, V::Bool(true)),
            (6.0, V::Bool(false))
        ]
    );
}
