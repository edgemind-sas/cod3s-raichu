//! The registry of libraries shipped with the engine: `std` alone. Every
//! other library, whatever its name, is supplied by its owner.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use raichu_library::{
    embedded_library, expand, parse_library, parse_system, standard_library, Library, EMBEDDED, STD,
};
use serde_json::{json, Value};

fn library(body: Value) -> Library {
    parse_library(&json!({"raichu_library": {"format": 1}, "library": body}).to_string()).unwrap()
}

fn flag(name: &str) -> Value {
    json!({"attributes": [{"name": name, "kind": "bool", "init": {"kind": "bool", "value": true}}]})
}

/// `plant` defines its source from a std fragment; `wrap` imports only
/// `plant` and reuses its fragment, which applies std in turn.
fn plant() -> Library {
    library(
        json!({"name": "plant", "version": "1.0.0", "imports": ["std"],
        "fragments": [{"name": "power", "body": flag("power"), "uses": [
            {"fragment": "std.bool_not", "with": {"of": "power"}}]}],
        "types": [{"name": "Source", "uses": [{"fragment": "power"}]}]}),
    )
}

fn system(library: &str) -> raichu_library::SystemModel {
    parse_system(
        &json!({"raichu_system": {"format": 1}, "system": {
        "name": "s", "library": {"name": library, "version": "1.0.0"},
        "instances": [{"name": "A", "type": "Source"}]}})
        .to_string(),
    )
    .unwrap()
}

#[test]
fn the_registry_holds_std_alone_at_the_engine_version() {
    assert_eq!(EMBEDDED, [STD]);
    let std = embedded_library("std").unwrap().unwrap();
    assert_eq!(std, standard_library().unwrap());
    assert_eq!(std.version, env!("CARGO_PKG_VERSION"));
    assert!(embedded_library("muscadet").is_none());
    assert!(embedded_library("other").is_none());
}

#[test]
fn a_library_importing_std_records_its_version() {
    let model = expand(&[plant()], &system("plant"), None).unwrap().model;
    let source = model.source.unwrap();
    assert_eq!(source.embedded.len(), 1, "{:?}", source.embedded);
    assert_eq!(source.embedded["std"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn std_reached_through_another_library_is_added_and_recorded() {
    let wrap = library(
        json!({"name": "wrap", "version": "1.0.0", "imports": ["plant"],
        "types": [{"name": "Source", "uses": [{"fragment": "plant.power"}]}]}),
    );
    let model = expand(&[wrap, plant()], &system("wrap"), None)
        .unwrap()
        .model;
    assert_eq!(
        model.source.unwrap().embedded["std"],
        env!("CARGO_PKG_VERSION")
    );
}

#[test]
fn a_user_library_named_after_an_embedded_one_is_refused() {
    let fake = library(json!({"name": "std", "version": "9.9.9", "fragments": [], "types": []}));
    let error = expand(&[plant(), fake], &system("plant"), None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("`std`") && error.contains("version `9.9.9`"),
        "{error}"
    );
    assert!(error.contains("drop it"), "{error}");
}

#[test]
fn the_embedded_library_itself_may_be_supplied() {
    let model = expand(
        &[plant(), standard_library().unwrap()],
        &system("plant"),
        None,
    )
    .unwrap()
    .model;
    assert_eq!(
        model.source.unwrap().embedded["std"],
        env!("CARGO_PKG_VERSION")
    );
}

/// A library some project calls `muscadet`, at a version of its own.
fn supplied_muscadet() -> Library {
    library(json!({"name": "muscadet", "version": "7.3.0",
        "fragments": [{"name": "lamp", "body": flag("lit")}]}))
}

/// A library importing `muscadet` and applying its fragment.
fn client() -> Library {
    library(
        json!({"name": "client", "version": "1.0.0", "imports": ["muscadet"],
        "types": [{"name": "Source", "uses": [{"fragment": "muscadet.lamp"}]}]}),
    )
}

/// The name `muscadet` is reserved for nothing: a supplied library of that
/// name is taken as any other, at its own version, and it is not recorded
/// among the libraries the engine supplied.
#[test]
fn a_supplied_library_named_muscadet_is_an_ordinary_library() {
    let expansion = expand(&[client(), supplied_muscadet()], &system("client"), None).unwrap();
    let lamp = &expansion.model.components[0];
    assert_eq!(lamp.attributes[0].name, "lit");
    let origin = &expansion.provenance.elements["attribute:A.lit"];
    assert_eq!(origin.fragment.as_deref(), Some("muscadet.lamp"));
    assert_eq!(origin.library.as_deref(), Some("muscadet"));
    assert!(expansion.model.source.unwrap().embedded.is_empty());
}

#[test]
fn a_system_may_bind_a_supplied_library_named_muscadet() {
    let own = library(json!({"name": "muscadet", "version": "7.3.0",
        "types": [{"name": "Source", "body": flag("lit")}]}));
    let bound = parse_system(
        &json!({"raichu_system": {"format": 1}, "system": {
        "name": "s", "library": {"name": "muscadet", "version": "7.3.0"},
        "instances": [{"name": "A", "type": "Source"}]}})
        .to_string(),
    )
    .unwrap();
    let source = expand(&[own], &bound, None).unwrap().model.source.unwrap();
    assert_eq!(source.library, "muscadet");
    assert_eq!(source.library_version, "7.3.0");
}

/// The engine ships no library named `muscadet`: importing it without
/// supplying it is refused, naming the importer and the missing library.
#[test]
fn an_import_nobody_supplies_is_refused_naming_the_missing_library() {
    let error = expand(&[client()], &system("client"), None).unwrap_err();
    assert_eq!(error.pointer, "/library/imports");
    assert!(
        error
            .message
            .contains("library `client` imports `muscadet`")
            && error.message.contains("not available"),
        "{error}"
    );
}

/// The same refusal when the missing library is reached through a
/// supplied one: `wrap` imports `client`, which imports `muscadet`.
#[test]
fn an_import_missing_behind_another_library_is_refused_naming_it() {
    let wrap = library(
        json!({"name": "wrap", "version": "1.0.0", "imports": ["client"],
        "fragments": [], "types": [{"name": "Source", "uses": [{"fragment": "client.relay"}]}]}),
    );
    let client = library(
        json!({"name": "client", "version": "1.0.0", "imports": ["muscadet"],
        "fragments": [{"name": "relay", "uses": [{"fragment": "muscadet.lamp"}]}]}),
    );
    let error = expand(&[wrap, client], &system("wrap"), None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("library `muscadet` is not available"),
        "{error}"
    );
}

#[test]
fn an_import_cycle_is_refused_naming_its_libraries() {
    let a = library(
        json!({"name": "a", "version": "1.0.0", "imports": ["b"], "types": [
        {"name": "Source", "body": {}}]}),
    );
    let b = library(json!({"name": "b", "version": "1.0.0", "imports": ["a"], "types": []}));
    let error = expand(&[a, b], &system("a"), None).unwrap_err().to_string();
    assert!(
        error.contains("cycle") && error.contains("a -> b -> a"),
        "{error}"
    );
}
