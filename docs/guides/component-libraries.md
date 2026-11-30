# Component type libraries

This guide builds a small cyber-physical system from a library of component
types, then runs a study that chains three compromise modes. Everything is
data: the library, the system and the study are three JSON documents, and
the engine expands them into the flat model it simulates. The full format is
in the [component type library format reference](../reference/library-format.md).

The example is the STRA cyber case of the IMdR P23-4 project: a power supply
feeds a server, the server feeds an industrial process, and an attacker
escalates privileges on the server, starts a dormant service function, and
through it inhibits the process.

## The library

A type is built from fragments, named and parameterised pieces of
behaviour, and declares the modes it can suffer. A library writes its own
fragments, imports those of another library its owner supplies, or applies
the generic ones of `std`, the one library shipped with the engine (time
profiles, measures, thresholds, state exports, negations).

This library writes three fragments of boolean flows: an input fed by the
outputs connected to it, an output produced under a condition, and a
source with no condition. The server's service output is a dormant source:
it starts unproduced, so only a mode can start it.

```python
import pyraichu

def attr(component, attribute):
    return {"op": "attr", "attr": {"component": component, "attribute": attribute}}

def is_(component, attribute, value):
    return {"op": "cmp", "cmp": "eq", "lhs": attr(component, attribute),
            "rhs": {"op": "const", "value": {"kind": "bool", "value": value}}}

def boolean(name, init):
    return {"name": name, "kind": "bool", "init": {"kind": "bool", "value": init}}

def write(attribute, value):
    return {"name": f"update_{attribute}", "effects": [
        {"target": {"component": "$self", "attribute": attribute}, "value": value}]}

def fed(logic):
    return {"op": "port_agg", "agg": logic, "port": {"component": "$self", "port": "${name}_in"}}

# Delivered while produced and available.
delivered = {"op": "bool", "bool_op": "and", "args": [
    attr("$self", "${name}_prod_available"), attr("$self", "${name}_fed_available_out")]}
out_port = {"name": "${name}_out", "dir": "out", "attr": "${name}_fed_out"}

fragments = [
    {"name": "flow_in",
     "parameters": [{"name": "name", "kind": "string"},
                    {"name": "logic", "kind": "enum", "values": ["all", "any"], "default": "all"}],
     "body": {
         "attributes": [boolean("${name}_fed_in", False)],
         "ports": [{"name": "${name}_in", "dir": "in"}],
         "propagations": [write("${name}_fed_in", fed({"$param": "logic"}))]}},
    {"name": "flow_out",
     "parameters": [{"name": "name", "kind": "string"},
                    {"name": "needs", "kind": "string"}],
     "body": {
         "attributes": [boolean("${name}_fed_out", False),
                        boolean("${name}_fed_available_out", True),
                        boolean("${name}_prod_available", True)],
         "ports": [out_port],
         "propagations": [write("${name}_prod_available", attr("$self", "${needs}")),
                          write("${name}_fed_out", delivered)]},
     "targetable": [{"attribute": "${name}_fed_available_out", "rule": "any_cuts"}]},
    {"name": "source_out",
     "parameters": [{"name": "name", "kind": "string"},
                    {"name": "prod_init", "kind": "bool", "default": True}],
     "body": {
         "attributes": [boolean("${name}_fed_out", False),
                        boolean("${name}_fed_available_out", True),
                        boolean("${name}_prod_available", {"$param": "prod_init"})],
         "ports": [out_port],
         "propagations": [write("${name}_fed_out", delivered)]},
     "targetable": [{"attribute": "${name}_prod_available", "rule": {
         "$choose": "prod_init", "cases": {"true": "any_cuts", "false": "any_activates"}}}]},
]

library = {
    "raichu_library": {"format": 1},
    "library": {
        "name": "cyber", "version": "1.0.0",
        "fragments": fragments,
        "types": [
            {"name": "PowerSupply",
             "uses": [{"fragment": "source_out", "with": {"name": "power"}}]},
            {"name": "Server",
             "uses": [
                 {"fragment": "flow_in", "with": {"name": "power"}},
                 {"fragment": "flow_out", "with": {"name": "orange", "needs": "power_fed_in"}},
                 {"fragment": "source_out", "with": {"name": "service", "prod_init": False}}],
             "modes": [
                 {"name": "escalation", "nature": "compromise"},
                 {"name": "service_exploit", "nature": "compromise",
                  "effects": [{"attribute": "service_prod_available", "value": True}]}]},
            {"name": "Process",
             "uses": [
                 {"fragment": "flow_in", "with": {"name": "orange"}},
                 {"fragment": "flow_in", "with": {"name": "service", "logic": "any"}},
                 {"fragment": "flow_out", "with": {"name": "F1", "needs": "orange_fed_in"}}],
             "modes": [
                 {"name": "inhibition", "nature": "compromise",
                  "condition": is_("$self", "service_fed_in", True),
                  "effects": [{"attribute": "F1_fed_available_out", "value": False}]}]},
        ],
    },
}
```

A fragment says which of its attributes a mode may target, and under which
rule. `flow_out` makes `<name>_fed_available_out` targetable with
`any_cuts`, so the process's `inhibition` may cut `F1`; `source_out` makes
a dormant `<name>_prod_available` targetable with `any_activates`, so
`service_exploit` may start the service. The process's catalogue says
*when* `inhibition` can happen (once the service flow arrives), never *how
fast*: the law belongs to the study.

A library can be checked on its own, before any system uses it:

```python
assert [entry["status"] for entry in pyraichu.check_library(library)] == ["valid"] * 3
```

## The system

The system instantiates the types by name and connects their ports, written
`Instance.port`:

```python
system = {
    "raichu_system": {"format": 1},
    "system": {
        "name": "plant",
        "library": {"name": "cyber", "version": "1.0.0"},
        "instances": [
            {"name": "Alim", "type": "PowerSupply"},
            {"name": "Srv", "type": "Server"},
            {"name": "Proc", "type": "Process"}],
        "connections": [
            {"from": "Alim.power_out", "to": "Srv.power_in"},
            {"from": "Srv.orange_out", "to": "Proc.orange_in"},
            {"from": "Srv.service_out", "to": "Proc.service_in"}],
        "indicators": [
            {"name": "F1", "target": "attribute", "attr": {"component": "Proc", "attribute": "F1_fed_out"}}],
    },
}
```

## The study

The study activates the catalogued modes with their laws, and chains them:
`service_exploit` is possible only once `escalation` has occurred, which the
`mode_active` leaf states by the mode's public name.

```python
study = {
    "raichu_study": {"format": 1},
    "study": {
        "name": "attack",
        "system": "plant",
        "modes": [
            {"mode": "escalation", "instances": ["Srv"],
             "occurrence": {"distrib": "delay", "time": 10}},
            {"mode": "service_exploit", "instances": ["Srv"],
             "occurrence": {"distrib": "delay", "time": 5},
             "condition": {"op": "mode_active", "mode": "Srv.escalation"}},
            {"mode": "inhibition", "type": "Process",
             "occurrence": {"distrib": "delay", "time": 8}}],
        "feared_events": [
            {"name": "F1_lost", "target": True, "tempo_occ": 0.01,
             "condition": is_("Proc", "F1_fed_out", False)}],
        "simulation": {"method": "monte_carlo", "nb_runs": 1, "horizon": 30.0,
                       "instants": [14.0, 16.0, 22.0, 24.0]},
    },
}
```

## Running it

```python
model = pyraichu.load_system(system, [library], study)
result = pyraichu.simulate(model, t_max=30.0)
assert [(e.transition, e.time) for e in result.events] == [
    ("Srv.escalation.occ", 10.0),
    ("Srv.service_exploit.occ", 15.0),
    ("Proc.inhibition.occ", 23.0),
    ("F1_lost.ev.occ", 23.01),
]
assert result.indicators["F1"] == [(0.0, True), (23.0, False)]
```

Each mode is an automaton named after it inside its instance, so the events
read `Srv.service_exploit.occ`: the name the study wrote, not a generated
one. The study's run settings travel with the model:

```python
estimates = pyraichu.run_study(model)
```

## Where an element came from

Every element of the expanded model is traced back to the document node
that produced it:

```python
origin = model.provenance["attribute:Proc.F1_fed_available_out"]
assert origin["fragment"] == "cyber.flow_out"
assert origin["type"] == "Process"
origin = model.provenance["automaton:Srv.service_exploit"]
assert (origin["document"], origin["pointer"], origin["nature"]) == ("study", "/study/modes/1", "compromise")
```

A refused document says which document, where, and why:

```python
bad = {"raichu_study": {"format": 1}, "study": {**study["study"], "modes": [
    {"mode": "service_exploit", "instances": ["Srv"],
     "occurrence": {"distrib": "delay", "time": 5},
     "condition": {"op": "mode_active", "mode": "Srv.escalation"}}]}}
try:
    pyraichu.load_system(system, [library], bad)
except pyraichu.ModelError as error:
    assert "`Srv.escalation`, which the study does not activate" in str(error)
```

## Documents on disk

`load_system` also takes paths. JSON files are read as is; `.yaml` and
`.yml` files are read through PyYAML when it is installed. YAML reads an
unquoted `on`, `off`, `yes` or `no` as a boolean, so quote a name spelled
that way.

## Fragments from another library

A library applies the fragments of another library by importing it and
naming them `library.fragment`. The engine ships one library, `std`, which
comes with the import; every other library is a document its owner
supplies, handed to `load_system` beside the library the system binds.
Here a library of parts, supplied by whoever maintains it, gives a lamp its
switch, and `std` gives it the negation of the switch:

```python
parts = {
    "raichu_library": {"format": 1},
    "library": {
        "name": "parts", "version": "2.3.0",
        "fragments": [{"name": "switch", "body": {"attributes": [boolean("on", True)]}}],
    },
}
lamps = {
    "raichu_library": {"format": 1},
    "library": {
        "name": "lamps", "version": "1.0.0", "imports": ["parts", "std"],
        "types": [{"name": "Lamp", "uses": [
            {"fragment": "parts.switch"},
            {"fragment": "std.bool_not", "with": {"of": "on"}}]}],
    },
}
room = {
    "raichu_system": {"format": 1},
    "system": {"name": "room", "library": {"name": "lamps", "version": "1.0.0"},
               "instances": [{"name": "L", "type": "Lamp"}]},
}
lamp = pyraichu.load_system(room, [lamps, parts])
assert lamp.provenance["attribute:L.on"]["fragment"] == "parts.switch"
assert lamp.provenance["attribute:L.on_not"]["fragment"] == "std.bool_not"
try:
    pyraichu.load_system(room, [lamps])
except pyraichu.ModelError as error:
    assert "imports `parts`, which is not available" in str(error)
```

This is how a project shares its fragments across type libraries: muscadet
carries the library of its boolean and continuous flows, logic gates,
volumes and rule sets, and supplies it to the engine with the libraries
that import it. No library name but `std` is reserved.

A fragment that writes a stand-in for "unbounded" (a capacity nobody
bounded) declares that magnitude as its `unbounded_rate`; a system applying
it then carries the magnitude as its model's
[unbounded rate](../reference/model-schema.md#unbounded-rate), and the
engine refuses an integrated rate reaching it. The
[format reference](../reference/library-format.md#the-embedded-library)
lists the fragments of `std` and states both rules.

## Published examples written as libraries

Six worked examples carry a library of their own, under
`examples/<name>/library/`, each shown on its page and proved to behave
exactly as the page's flat model:

| Example | Types | What the library shows |
|---|---|---|
| [Two-out-of-three pumps](../examples/two-out-of-three.md) | `Pump`, `Voter` | a failure mode on the type with its laws in the study, a k-out-of-n input written as a library-local fragment |
| [Heated room](../examples/heated-room.md) | `Heater`, `Room` | two instances of one type differing by parameters, a neighbour's temperature read through a port |
| [Heated tank](../examples/heated-tank.md) | `Pump`, `Valve`, `Tank` | two types built on one library-local fragment, a failure rate reading a port |
| [Hydrogen installation](../examples/h2-installation.md) | six equipment types | a shared `health` fragment, explicit equations ordered by the expander |
| [Gas production](../examples/gas-production.md) | `ProductionUnit`, `BufferReservoir` | four cases as four systems over one library, a state published with `std.state_out`, a repair writing a neighbour through a port |
| [APPRODYN](../examples/approdyn-feedwater.md) | eight types | phases published as wiring, latched conditions written through ports, variants kept or dropped with `$when` |

Two of them are generated from the flat model's own constants
(`examples/<name>/library.py`), because nothing computes at expansion and
their rates are products of published shares.

## Converting a muscadet declaration

A model built with muscadet reaches this engine as a native model its
translator writes, every component written out one by one. The same
translator can write it as the three documents of a library instead (types,
system, study), and compare the two routes. That conversion ships with
muscadet: see [Converting a declaration to a library](https://github.com/edgemind-sas/muscadet/blob/master/docs/manual/raichu/converting.md).
