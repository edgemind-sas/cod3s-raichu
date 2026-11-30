"""The library shipped with the engine, and the libraries it does not
ship, from Python."""

import pyraichu
import pytest


def test_the_embedded_std_is_the_standard_library():
    assert pyraichu.embedded_library("std") == pyraichu.standard_library()


def test_std_imports_nothing():
    std = pyraichu.standard_library()["library"]
    assert not std.get("imports")
    assert all("." not in use["fragment"] for fragment in std["fragments"] for use in fragment.get("uses", []))


@pytest.mark.parametrize("name", ["muscadet", "nowhere"])
def test_a_library_the_engine_does_not_ship_is_refused_naming_the_registry(name):
    with pytest.raises(pyraichu.ModelError, match=rf"no embedded library `{name}` \(embedded: std\)"):
        pyraichu.embedded_library(name)


def _flag(name: str) -> dict:
    return {"attributes": [{"name": name, "kind": "bool", "init": {"kind": "bool", "value": True}}]}


def plant(*imports: str, uses: list) -> dict:
    return {"raichu_library": {"format": 1}, "library": {
        "name": "plant", "version": "1.0.0", "imports": list(imports),
        "types": [{"name": "Source", "body": _flag("power"), "uses": uses}]}}


#: A library some project calls `muscadet`, at a version of its own.
MUSCADET = {"raichu_library": {"format": 1}, "library": {
    "name": "muscadet", "version": "7.3.0",
    "fragments": [{"name": "tank", "unbounded_rate": 1e30, "body": _flag("lit")}]}}

SYSTEM = {"raichu_system": {"format": 1}, "system": {
    "name": "s", "library": {"name": "plant", "version": "1.0.0"},
    "instances": [{"name": "A", "type": "Source"}]}}

NEGATED = {"fragment": "std.bool_not", "with": {"of": "power"}}
TANK = {"fragment": "muscadet.tank"}


def expanded(library: dict, *supplied: dict) -> dict:
    return pyraichu.model_body(pyraichu.expand_documents(SYSTEM, [library, *supplied])["model"])


def test_an_expanded_model_records_the_embedded_version_it_used():
    model = expanded(plant("std", uses=[NEGATED]))
    assert model["source"]["embedded"] == {"std": pyraichu.__version__}


def test_a_supplied_library_named_muscadet_is_an_ordinary_library():
    """It is taken at its own version, it is not recorded among the
    libraries the engine supplied, and the magnitude its fragment declares
    becomes the model's."""
    expansion = pyraichu.expand_documents(SYSTEM, [plant("muscadet", "std", uses=[TANK, NEGATED]), MUSCADET])
    model = pyraichu.model_body(expansion["model"])
    assert model["source"]["embedded"] == {"std": pyraichu.__version__}
    assert model["unbounded_rate"] == 1e30
    assert expansion["provenance"]["attribute:A.lit"]["fragment"] == "muscadet.tank"


def test_a_model_applying_no_declaring_fragment_declares_no_unbounded_rate():
    assert "unbounded_rate" not in expanded(plant("std", uses=[NEGATED]))


def test_an_import_nobody_supplies_is_refused_naming_the_missing_library():
    with pytest.raises(pyraichu.ModelError, match="library `plant` imports `muscadet`, which is not available"):
        pyraichu.expand_documents(SYSTEM, [plant("muscadet", uses=[TANK])])


def test_check_library_takes_the_supplied_library_beside_the_one_checked():
    library = plant("muscadet", uses=[TANK])
    assert [entry["status"] for entry in pyraichu.check_library(library, [MUSCADET])] == ["valid"]
    assert [entry["status"] for entry in pyraichu.check_library(library)] == ["invalid"]
