# Block diagrams

Small reliability block diagrams written as native model documents: the
engine's own JSON format (components with attributes, automata,
transitions and propagations, plus `targets`), loaded as is by
`pyraichu.load_model`. The guides under `docs/guides/` read them, and
the documentation tests run every code block that does.

| File | System | Feared event | Read by |
|---|---|---|---|
| `supply_series_parallel.json` | `pump_A` in series with the parallel pair `pump_B`, `pump_C`; one non-repairable failure mode per pump (rates 0.02, 0.05, 0.08), each a component of its own (`fm_pump_A`, ...) that clears the pump's `flow` | `no_supply`: `pump_A` down, or `pump_B` and `pump_C` both down | `docs/guides/importance-measures.md` |
| `supply_two_modes_per_pump.json` | the same station, with the failure automata held by the pumps: `pump_A` carries `seal_leak` (0.01) and `bearing` (0.015), `pump_B` carries `wear_B` (0.05), `pump_C` carries `wear_C` (0.08); each mode keeps its law on a driver component of the same name | `no_supply`: `pump_A` not sealed or not turning, or `pump_B` and `pump_C` both down | `docs/guides/importance-measures.md` |
| `redundant_pair_common_cause.json` | two repairable components `A` and `B` under one failure mode with common-cause orders: independent failures at rate 0.1, both at once at rate 0.03, repairs at rate 0.5 | `system_down`: `A` and `B` both down | `docs/guides/sequence-analysis.md` |
| `repairable_pair.json` | two repairable components `A` and `B`, failing at rates 0.1 and 0.03 and repaired at rate 0.5, without common cause | `system_down`: `A` and `B` both down | `docs/guides/sequence-tree-exploration.md` |

In every file the feared event is an observer component whose automaton
`ev` has the states `not_occ` and `occ`, and a `targets` entry names its
`occ` state. Failure and repair transitions are monitored, share a
`cycle_group` and declare their `kind`, which is what sequence analysis
and the importance measures read.
