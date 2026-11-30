"""Native models of failure modes and feared events, for the engine's tests.

The tests of the engine (exploration, quantification, importance measures)
need small reliability models: components carrying a boolean, failure modes
that force it, a feared event that reads it. These helpers write them in the
engine's own model format, so the suite depends on nothing but the engine.

A model that needs more than this (a common cause, a mode held beside its
target) is a document under ``native_models/``, read with
:func:`native_model`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_MODELS = Path(__file__).resolve().parent / "native_models"

_TRUE = {"op": "const", "value": {"kind": "bool", "value": True}}


def native_model(name: str) -> dict[str, Any]:
    """The model document ``native_models/<name>.json``, as a fresh dict."""
    return json.loads((_MODELS / f"{name}.json").read_text())


def boolean_component(name: str, attribute: str = "flow") -> dict[str, Any]:
    """A component holding one boolean, true until a mode forces it."""
    return {
        "name": name,
        "attributes": [
            {"name": attribute, "kind": "bool", "init": {"kind": "bool", "value": True}}
        ],
    }


def _const(value: bool) -> dict[str, Any]:
    return {"op": "const", "value": {"kind": "bool", "value": value}}


def _law(law: dict[str, Any]) -> dict[str, Any]:
    """``{"law": "exp", "rate": r}`` or ``{"law": "delay", "time": t}`` as
    the keys a transition carries."""
    if law["law"] == "exp":
        return {"distrib": "exp", "rate": law["rate"]}
    if law["law"] == "delay":
        return {"distrib": "delay", "time": law["time"]}
    raise ValueError(f"law not written by this helper: {law!r}")


def failure_mode(
    name: str,
    target: str,
    failure: dict[str, Any],
    repair: dict[str, Any] | None = None,
    attribute: str = "flow",
) -> dict[str, Any]:
    """A two-state mode ``rep`` / ``occ`` that forces ``target.attribute``
    to false while it is occurred. ``repair=None`` is a mode that stays."""

    def edge(edge_name: str, kind: str, law: dict[str, Any], source: str, to: str):
        return {
            "name": edge_name,
            "kind": kind,
            "cycle_group": "fm",
            "monitored": True,
            "guard": _TRUE,
            "source": source,
            "targets": [to],
            **_law(law),
        }

    transitions = [edge("failure", "failure", failure, "rep", "occ")]
    if repair is not None:
        transitions.append(edge("repair", "repair", repair, "occ", "rep"))
    return {
        "name": name,
        "attributes": [],
        "automata": [
            {"name": "fm", "init": "rep", "states": ["rep", "occ"], "transitions": transitions}
        ],
        "equations": [],
        "interfaces": [],
        "ports": [],
        "propagations": [
            {
                "name": "apply_effects",
                "effects": [
                    {
                        "target": {"component": target, "attribute": attribute},
                        "value": {
                            "op": "if",
                            "cond": {
                                "op": "state_active",
                                "state": {"component": name, "automaton": "fm", "state": "occ"},
                            },
                            "then": _const(False),
                            "otherwise": _const(True),
                        },
                    }
                ],
            }
        ],
    }


def feared_event(name: str, cuts: list[list[str]], attribute: str = "flow") -> dict[str, Any]:
    """An observer that occurs while, in one of ``cuts``, every listed
    component has ``attribute`` false, and goes back when none holds."""
    condition = {
        "op": "bool",
        "bool_op": "or",
        "args": [
            {
                "op": "bool",
                "bool_op": "and",
                "args": [
                    {
                        "op": "cmp",
                        "cmp": "eq",
                        "lhs": {"op": "attr", "attr": {"component": c, "attribute": attribute}},
                        "rhs": _const(False),
                    }
                    for c in cut
                ],
            }
            for cut in cuts
        ],
    }

    def edge(edge_name: str, guard: dict[str, Any], source: str, to: str):
        return {
            "name": edge_name,
            "kind": "observation",
            "cycle_group": name,
            "monitored": True,
            "distrib": "delay",
            "time": 0.0,
            "guard": guard,
            "source": source,
            "targets": [to],
        }

    return {
        "name": name,
        "attributes": [],
        "automata": [
            {
                "name": "ev",
                "init": "not_occ",
                "states": ["not_occ", "occ"],
                "transitions": [
                    edge("occ", condition, "not_occ", "occ"),
                    edge("not_occ", {"op": "bool", "bool_op": "not", "args": [condition]}, "occ", "not_occ"),
                ],
            }
        ],
        "equations": [],
        "interfaces": [],
        "ports": [],
        "propagations": [],
    }


def reliability_model(
    name: str,
    components: list[str],
    modes: list[dict[str, Any]],
    event: str,
    cuts: list[list[str]],
    indicators: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Boolean components, their failure modes, and one feared event that
    is the model's sequence target."""
    return {
        "name": name,
        "components": [boolean_component(c) for c in components] + modes + [feared_event(event, cuts)],
        "connections": [],
        "indicators": list(indicators or []),
        "targets": [{"name": event, "component": event, "automaton": "ev", "state": "occ"}],
    }
