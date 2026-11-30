//! Checking a library without a system (`check_library`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use raichu_library::{check_library, parse_library, Library, TypeCheck};
use serde_json::{json, Value};

fn library(body: Value) -> Library {
    parse_library(&json!({"raichu_library": {"format": 1}, "library": body}).to_string()).unwrap()
}

#[test]
fn check_library_reports_the_failing_choice_and_the_unchecked_type() {
    let lib = library(json!({"name": "demo", "version": "1.0.0", "types": [
        {"name": "Picky",
         "parameters": [{"name": "method", "kind": "enum", "values": ["mean", "median"], "default": "mean"}],
         "body": {
            "attributes": [{"name": "x", "kind": "float", "init": {"kind": "float", "value": 0.0}}],
            "equations": [{"target": "x", "kind": "explicit", "expr": {"$choose": "method", "cases": {
                "mean": {"op": "const", "value": {"kind": "float", "value": 1.0}},
                "median": {"op": "attr", "attr": {"component": "$self", "attribute": "nope"}}}}}]}},
        {"name": "Needy", "parameters": [{"name": "capacity", "kind": "number"}]}
    ]}));
    let report = check_library(&lib, &[]);
    match &report[0].1 {
        TypeCheck::Invalid(errors) => {
            assert_eq!(errors.len(), 1);
            assert!(errors[0].message.contains("nope"), "{}", errors[0].message);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        report[1].1,
        TypeCheck::Unchecked(vec!["capacity".to_owned()])
    );
}

/// A library importing one the engine does not ship is checked against
/// the libraries supplied beside it, and refused by name without it.
#[test]
fn an_imported_library_is_supplied_beside_the_one_checked() {
    let parts = library(json!({"name": "parts", "version": "2.0.0",
        "fragments": [{"name": "lamp", "body": {"attributes": [
            {"name": "lit", "kind": "bool", "init": {"kind": "bool", "value": true}}]}}]}));
    let lib = library(
        json!({"name": "demo", "version": "1.0.0", "imports": ["parts"],
        "types": [{"name": "Lamp", "uses": [{"fragment": "parts.lamp"}]}]}),
    );
    assert_eq!(check_library(&lib, &[parts])[0].1, TypeCheck::Valid);
    match &check_library(&lib, &[])[0].1 {
        TypeCheck::Invalid(errors) => assert!(
            errors[0].message.contains("imports `parts`"),
            "{}",
            errors[0]
        ),
        other => panic!("{other:?}"),
    }
}
