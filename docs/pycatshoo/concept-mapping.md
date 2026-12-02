# Concept mapping (for PyCATSHOO users)

!!! note "This appendix is for readers already familiar with PyCATSHOO"
    RAICHU is a stand-alone engine; the rest of this documentation needs
    no PyCATSHOO background. If you *are* coming from PyCATSHOO, this page
    maps its concepts to RAICHU's, and the [migration
    guide](migration-guide.md) walks two models across step by step.

RAICHU and PyCATSHOO implement the same underlying formalism: a
piecewise-deterministic Markov process realised as communicating hybrid
automata (Desgeorges et al. 2021). RAICHU is **iso-functional, not
iso-API**: the same modelling power, expressed as data, with some
deliberate departures.

## Model structure

| PyCATSHOO | RAICHU | note |
|---|---|---|
| `CComponent` subclass | a `component` object (JSON/dict) | pure data, validated at build time |
| `addVariable(name, type, init)` | `attributes: [{name, kind, init}]` | `kind` ∈ `bool`, `int`, `float` (64-bit). No `string` or `complex` kind, no single-precision `float` distinct from `double` |
| delayed, reinitialised and uncertain variables (`addDelayedVariable`, `setReinitialized`, `setUncertainty`) | *(no core equivalent)* | the muscadet layer folds cod3s' reinitialised variables into a single-writer assignment; the core has none of the three |
| `addReference` + message boxes | **in/out ports** (+ interfaces to group them) | ports are the native connection notion; an interface groups ports under a name |
| `mb.addExport` / `addImport` + `connect` | `ports: [{name, dir, attr}]` + `connections: [{from, to}]` | an out-port exports one attribute; an in-port aggregates its sources. Connections are fixed when the model is built: no `connectTo` / `disconnectFrom` at run time |
| connecting two message boxes (`connectTo`) | [`interface_connections`](../reference/model-schema.md#interface-connection) between two interfaces | ports are paired by name, in both directions, as a message box pairs its exports and imports |
| `sumValue` / `orValue` / `andValue` on a reference | a `port_agg` expression: `sum`, `any`, `all`, `count`, `mean`, `median` | aggregation is part of the expression tree. No `productValue`, no indexed `value(i)` and no default value for an unconnected reference |
| `takeResource` / `restoreResource` | [`allocations`](../reference/model-schema.md#allocation) | a declared distribution operator rather than calls made from a method |
| a method reading another component's variable | an `attr` expression naming `{component, attribute}` | an expression may read, and an effect may write, any component's attribute: ports carry the connection topology, but the model does not force every coupling through them |
| `addAutomaton` / `addState` / `setInitState` | `automata: [{name, states, init, transitions}]` | state names are scoped **per automaton** |
| sensitive methods (`addSensitiveMethod`) | **propagations**: declarative `effects` | triggers are *derived* from what each expression reads, no manual wiring, no Python callback in the hot loop. No method bound to entering or leaving one state: a transition's `effects` cover that case |
| `addStartMethod` | the initialisation step | every propagation runs to its fixpoint at `t = 0`, in declaration order; there is no imperative start method |
| steps (`IStep`), check, pre, in and post methods | *(no equivalent)* | the order of discrete evaluation is the fixpoint's, not a user-defined schedule |
| PDMP manager (`addEquationMethod`, `addODEVariable`) | `equations: [{target, kind: ode\|explicit, expr}]` | no manager object and a single continuous system per model; a model has continuous semantics wherever it declares equations |
| a variable declared the integral of another (`integrate`, user manual V1.3.7.2, section 9.3.50.4.15) | an `ode` equation whose `expr` reads the integrated attribute | the model then has continuous semantics; numerical parity on such a variable has not been measured |
| equation-method order (alphabetical unless set) | declaration order, or [`evaluation_order`](../reference/model-schema.md#evaluation-order) | a model relying on PyCATSHOO's alphabetical default must state the order explicitly |
| algebraic variables, Jacobian, stiff solvers, sign constraints (`setVariableConstraint`) | linear algebraic cycles only, solved as blocks; Dormand-Prince 4(5) (a fixed-step Euler backend exists for Rust-level debugging only) | a nonlinear algebraic cycle is refused at build time; no stiff integrator |
| `ISLEManager` (linear systems) | [linear algebraic cycles](../reference/model-schema.md#linear-algebraic-cycles), detected automatically | no manager to declare |
| `IMILPManager` | [`programs`](../reference/model-schema.md#program) (HiGHS) | |

## Transitions and distributions

| PyCATSHOO | RAICHU |
|---|---|
| `setDistLaw(defer, t)` | `"distrib": "delay", "time": t` |
| `setDistLaw(inst, p)` | `"distrib": "inst", "probs": [...]`: N−1 **constant** probabilities for N targets, where PyCATSHOO also accepts N values and variable parameters |
| `setDistLaw(expo, rate)` | `"distrib": "exp", "rate": λ`. A rate of 0 is accepted on both engines as a transition that never fires (measured on the distributed version 1.4.1.0: no firing in 2 000 runs to `t = 1e6`) |
| `expo` + modifiable rate (discrete / continuous) | `"distrib": "exp", "rate_expr": …`: re-evaluated on change; on continuous attributes the cumulative hazard is integrated exactly. See [Modifiable parameters](#modifiable-parameters) |
| `setCondition(fun)` + watched transition | `"distrib": "boundary"` + a `guard` containing at least one ordering comparison, possibly composed with and/or/not (the boundary is root-found). One target state; no real-valued boundary-checker method |
| `setCondition(fun)` on a timed transition | a `"guard"` on the transition |
| `addWatchedTransition` on a transition that carries a law of its own (the manager follows it for its condition, user manual V1.3.7.2, section 9.3.32.5.11) | the same law with its `"guard"`: a guard that varies during continuous evolution is located without being declared, the law starting at the located rise and a located fall interrupting it. See [Guards on continuous attributes](../reference/model-schema.md#guards-on-continuous-attributes). Numerical parity on such a model has not been measured |
| `setInterruptible(True)` | `"on_interruption": "reset"` (**default**) |
| default (not interruptible) | `"on_interruption": "continue"` |
| *(no equivalent)* | `"on_interruption": "resume"`: a RAICHU extension |
| `weib` (scale, shape and a time shift) | `"distrib": "weibull"` with `shape` and `scale`: no time shift |
| `cstd` (firing at a fixed date) | *(no equivalent)*: a `delay` counts from the source state's entry |
| user-defined laws | `"distrib": "empirical"`, a tabulated CDF |
| `uniform` (t min, t max, global probability) | *(no equivalent)*: a window in simulation dates, not a duration. Measured on the distributed version 1.4.1.0 with `uniform(100, 200, p)`, 2 000 runs per case: a state entered at 50 fires between 100 and 200, one entered at 150 between 150 and 200, one entered at 300 never, and `p = 0.5` fires in 980 runs whatever the entry date. RAICHU's `uniform` draws a duration in `[low, high)` from the instant the transition is armed |
| `normal` (mean, standard deviation, t min, t max, global probability) | *(no equivalent)* for the law as declared, whose bounds are instants like the uniform law's. Measured on the distributed version 1.4.1.0 with `normal(150, 20, 100, 200, p)`, 2 000 runs per case: a state entered at 50 fires at dates of the window, none before 100, one entered at 150 or at 300 never fires, and `p = 0.5` fires in 1 036 runs. The law is absent from version 1.3.8.0, as the uniform law is. RAICHU's `normal` draws a duration from the normal law truncated to `[low, high]`, counted from the instant the transition is armed |
| *(no equivalent)* | `lognormal`, `gamma`, and `uniform` and `normal` as durations, each validated against its closed form |

### Modifiable parameters

PyCATSHOO lets the modeller choose, per transition, how a parameter that
changes after the date is drawn is taken into account
(`TModificationMode`): `not_modifiable`, the **default**, keeps the date
drawn with the value the parameter had at that moment;
`discrete_modification` and `continuous_modification` redraw or integrate.
The parameter may be a variable on every law.

RAICHU makes no such choice. A `rate_expr` is always followed: the engine
integrates the cumulative hazard, piecewise-constant when λ reads only
discretely-updated state and alongside the continuous state when it reads
an integrated attribute. A model translated from a non-modifiable
PyCATSHOO transition therefore gives different numbers on the two engines
as soon as the rate changes while the transition is pending.

Only the exponential law has a state-dependent parameter. `delay.time`,
the Weibull, lognormal, gamma, uniform and normal parameters and `inst.probs` are
constants of the model.

## Simulation and results

| PyCATSHOO | RAICHU | note |
|---|---|---|
| one system per process (singleton) | any number of engines per process | deliberate departure |
| `simulate({nb_runs, seed, schedule})` | `monte_carlo(model, nb_runs, t_max, seed, samples)` | per-replica RNG substreams; estimates byte-identical for 1 or N threads |
| interactive simulation | [`interactive(model, operator_control=True)`](../guides/interactive-simulation.md#operator-controlled-continuous-advancement): `advance_operator_to` / `fireable` / `fire(name, to=)` / `step` / `set_date` / `snapshot` / `restore` | operator mode draws no stochastic date or unsolicited branch; a snapshot is an exact undo |
| indicators as `"comp.attr"` strings | typed indicator objects (`target: attribute\|state\|predicate`) | mean, std, quantiles, extremes and confidence intervals on the value, sojourn, occurrences and first reach. See [Indicator measures](#indicator-measures) |
| `addTarget` (any boolean method) | `targets` naming an automaton state | a condition becomes a target through a transition into a dedicated state; a `predicate` indicator observes it without ending the sequence |
| `monitorTransition` patterns and `setMonitoredOutStateMask` on an instantaneous transition | `monitored` on the transition, and [`monitored_states`](../reference/model-schema.md#transition) for the targets it records | declared per transition rather than matched by pattern; a Bernoulli draw records its won branch only |
| trace levels | the structured [causal journal](../guides/causal-journal.md) | queryable: `why_not_fired` / `who_changed` / `cascade_after` |
| `setMaxTransitionsDt0`, a cap on transitions fired at one date | typed errors (fixpoint-iteration cap, Zeno guard) | the error names the loop; no cap to tune |
| order-dependent simultaneous effects (modeller's job) | optional non-confluence probe (`confluence_check`) | diagnoses order-dependence instead of hiding it |
| `setDtCond` (event-location step) | explicit integrator tolerances (`rtol`, `tol_event`, …) | recorded in the run's provenance |
| importance sampling (`IImportanceSampling`, user manual V1.3.7.2, section 5.5.3) | [`quantify(method="cross_entropy")`](../guides/quantification.md#rare-feared-events-cross-entropy) | the biasing law is learnt by cross-entropy rather than supplied; numerical parity of the algorithms is not claimed |
| sequential Monte-Carlo (user manual V1.3.7.2, sections 5.5.4 and 9.3.38.4) | [`quantify(method="splitting")`](../guides/quantification.md#rare-feared-events-splitting), with a numeric attribute or minimal-cut-set importance | generalized adaptive multilevel splitting selects at strict score-level crossings; independent batches provide the interval. This departs from the reference engine's fixed time intervals; numerical parity of the algorithms is not claimed. |
| FMU co-simulation import (developer manual, section 4.1.11.2) | `fmu_units` with attribute bindings and an explicit import grant | outputs are held between scheduled communication points; crossing dates on those outputs have the declared step resolution |
| Standalone FMU construction (developer manual V1.3.7.2, sections 4.3, 4.3.1 and 4.3.2) | [`pyraichu.fmi.export`](../guides/fmi-co-simulation.md#export-a-raichu-model) | FMI 3 co-simulation packages the model and native runtime; outputs are held at communication points. The export guide states the platform and model boundaries. |

### Indicator measures

An indicator's computation mode (`TComputationType`) maps to one of
RAICHU's measures, which are all computed on every indicator. The
equivalences below were **measured** on PyCATSHOO 1.3.8.0 (2026-10-02),
on a natively built model whose float steps through zero, positive and
negative levels, its initial value set by a start method, because
the user manual V1.3.7.2 describes `res_time`, `nb_visits` and
`realized` in terms of a positive or non-zero value (sections 5.4.1 and
9.3.55) and the engine does not compute the first that way.

| PyCATSHOO | RAICHU | equivalence |
|---|---|---|
| `simple` | value (`mean`, `std`, …) | the mean is identical. The standard deviation is not the same estimator: RAICHU divides the sum of squared deviations by `n − 1`, the unbiased estimator of the variance, where the reference divides by `n` (measured on the distributed version 1.4.1.0: 0.8478 on 5 runs whose `n − 1` deviation is 0.9479). The two differ by the factor `sqrt(n / (n − 1))`, 5.4 % on 10 runs and 0.05 % on 1 000 |
| `res_time` | sojourn (`sojourn_mean`, …) | identical: both integrate the value over time, sign included. A value held at 2 for 10 time units gives 20 on both |
| `nb_visits` | zero departures (`zero_departures_mean`, …) | identical: both count the departures from exactly 0 to any non-zero value, a non-zero initial value not counted, a transition firing at `t = 0` counted. RAICHU's own occurrences (`nb_occurrences_mean`, …) count every rise from ≤ 0 to > 0, an active initial value included: a state active from `t = 0` and never re-entered counts 0 departures and 1 occurrence |
| `realized` | non-zero reached (`nonzero_reached_mean`, …) | identical: 1 once the value has been non-zero, the initial value included. RAICHU's own reached (`reached_mean`, …) holds once the value has been positive |

PyCATSHOO's quantile restitutions, the `P<N>` statistics of a cod3s
study, map to RAICHU's nearest-rank quantiles (`quantiles=[…]`, one series
per measure); numerical parity of the two definitions is not claimed.
PyCATSHOO's `distribution` (bounded histogram) restitution, an indicator
computed by an arbitrary method and its restriction by `setCondFct` have
no equivalent: an indicator observes an attribute, a state or a
comparison.

A study authored through cod3s or muscadet reads `nb-occurrences`
(`nb_visits`) on zero departures and `had_value` (`realized`) on non-zero
reached (the muscadet translator holds this map as `MEASURE_SERIES`). Since muscadet 5.14.0
the reference settles the initial state to its fixpoint before anything
counts, whatever the declaration order, so a predicate true there is no
departure, and a transition firing at `t = 0` is one (conformance point
`initial_state_occurrence`). RAICHU's series starts at the same fixpoint.
Measured 2026-10-12 on muscadet 5.14.1: a source feeding a target counts 0
in both declaration orders on both engines. Up to pyraichu 0.91.0 the
route read occurrences and reached, which matched muscadet up to 5.13.0,
where a flow's `t = 0` value usually reached its indicator after the start
methods, and the reference count at `t = 0` depended on declaration order.

### Result files

The reference engine's result files are described in its user manual
V1.3.7.2, sections 7, 7.4-7.6 and 8. RAICHU keeps its own documented
formats; the COD3S platform translates either engine's results into the
same platform artefacts ([platform import guide](https://github.com/edgemind-sas/muscadet/blob/master/docs/manual/raichu/platform-studies.md#converting-the-outputs)).

| Reference engine file | RAICHU counterpart | Reader and boundary |
|---|---|---|
| Complete result file, including monitored data (sections 7.4 and 8) | [`raichu.quantification`](../reference/quantification-format.md) for a quantified study, plus the platform's `indicators.csv` and run metadata | The platform reads its own artefacts. RAICHU does not produce a file for the reference engine's result loader. |
| Grouped or raw `sequences.xml` (section 7.5) | [`raichu.sequences`](../reference/sequence-format.md) raw corpus; the platform also writes `sequences_minimal.json` and `sequences_all.json` | The platform's run viewer and exports read the shared JSON envelope. A reload into the reference engine has no counterpart, by decision. |
| Fault-tree export (section 7.6) | [OpenPSA](../guides/fault-tree.md) | Both engines can exchange this open standard. |
| `pyc_param.xml`, the reference run's parameter record (section 7) | The sealed model document's content hash in [`raichu.quantification`](../reference/quantification-format.md) | Provenance is recorded in RAICHU's own result format; no parameter-file clone is written. |

The manual's NetCDF manager (section 9.3.31) reads model inputs. It is not
a result-file export and is outside this mapping.

## Sequence-tree exploration

PyCATSHOO's sequence-tree explorer (user manual V1.3.7.2, sections 5.5.5,
8.3.33 and 9.3.39) maps to `pyraichu.explore`; see the
[sequence-tree exploration guide](../guides/sequence-tree-exploration.md).

| PyCATSHOO | RAICHU | note |
|---|---|---|
| `setUseSeqTreeExplorer(True)`, `seqTreeExplorer()`, `exploreTree()` | `pyraichu.explore(model, target, horizon, ...)` | a driver beside Monte-Carlo, on the same model; no system-wide switch |
| Harrison algorithm (`setAlgoHarrison(True)`) | `algorithm="exact"` (the default) | same domain (instantaneous branchings, exponential laws); probabilities computed by uniformization in nonnegative arithmetic, with a per-sequence error bound, instead of alternating closed-form sums |
| `setHarrisonParameters(e1, e2, e3, precision)` | `rel_precision`, `max_terms` | one relative precision; a sequence that misses it is flagged `imprecise`, never reported silently |
| `setMinProbability` (MIN_P) | `min_probability` | prunes a prefix whose probability of being completed by the horizon falls below the threshold |
| `setMaxNbFailures` (MAX_FL), with transitions typed as faults | `max_failures`, with `"kind": "failure"` on the transition | the muscadet plugin declares the kind; a model declaring none is refused rather than counting nothing |
| `setMaxNbBranches` (MAX_BR) | `max_branches` | counts expanded nodes; split among the root's children so the result does not depend on the thread count |
| *(no equivalent)* | `max_length` | fired transitions per sequence |
| `setTMax` | `horizon` | |
| `sequences()`, every leaf, `MaxTime` ones included | `result.sequences`, the target sequences only | the rest is summarised by the bounds |
| `curProbability()` (explored mass) | `result.lower`, `result.upper`, `result.cutoff_tallies` | a lower and an upper bound on the target probability, and the mass each cut-off discarded |
| discretisation algorithm, named `sampling` (`setAlgorithme(TSeqTreeExploAlgorithmeType.sampling)`, non-exponential laws) | `algorithm="discretised"`, a different method | despite its name, the reference algorithm draws nothing at random: measured on the distributed version 1.4.1.0, each law is replaced by the number of values declared with `setNbSamples` and the result is deterministic. RAICHU's own algorithm does not reproduce it: it discretises the distribution of the next event (which armed transition fires first, and when) rather than each law, cutting it into equal-mass cells, and the result states its discretisation level and an error estimate by refinement. No numerical parity with PyCATSHOO is sought here; it is validated against closed forms, exact exploration and Monte-Carlo simulation |
| indicators after `exploreTree()` | `indicators=[...]`, `instants=[...]`; `result.indicators` | measured on the distributed version 1.4.1.0: the Harrison algorithm leaves the indicators unevaluated (it says so in a warning), the discretisation algorithm (`sampling`) evaluates their mean values, each sequence weighing its probability. RAICHU's two drivers report state indicators only: the mean value at each instant and the sojourn time, each with a lower and an upper bound, plus the mean time to the target truncated at the horizon. On the exact driver the bounds include the numerical error |

On Markov models the two explorers return the same target sequences, and
their probabilities agree within 1e-9 relative once PyCATSHOO's
Harrison parameters are tightened below their 1e-3 defaults (section
9.3.39.5.1). PyCATSHOO also returns a zero-probability sequence for a
branch of rate 0 (a dormant spare); RAICHU does not branch on it.

## Deliberate departures

RAICHU is not a re-implementation of PyCATSHOO's API. The main
intentional differences:

- **Models are data**, validated at build time with precise typed errors
  instead of runtime crashes.
- **No process singleton**: build and run as many models as you like.
- **Reproducibility by construction**: explicit seeds, substreams,
  byte-identical parallel reduction (see
  [Reproducibility](../guides/reproducibility.md)).
- **Diagnostics** for non-confluence and instantaneous loops that
  PyCATSHOO leaves to the modeller.

## Not covered

Capabilities of PyCATSHOO with no RAICHU counterpart, beyond those named
in the tables above. Each entry names where PyCATSHOO declares the
capability: a section of the user manual V1.3.7.2, or the public headers
of the distributed version 1.4.1.0 for what that manual predates.

### Modelling

- array variables, of every scalar type, with their dimensions
  (`TVarType`, `setDimensions`, headers of version 1.4.1.0): an attribute
  is a scalar;
- a cap on the number of connections a variable accepts (`setCnctMax`,
  section 9.3.49.5.4): a port takes any number of connections;
- the numerical derivative of a variable's value over a step
  (`derivative`, `dtDerivative`, sections 9.3.50.4.7 and 9.3.50.4.9): no
  expression reads a rate of change;
- a variable interpolated between its memorisation points when a sequence
  is analysed (`setInterpolated`, section 9.3.50.4.34): an indicator is
  evaluated by the engine at the requested sample instants, and nothing
  is read between them afterwards;
- inhibiting a target or a transition (`inhibateTarget`,
  `inhibateTrans`);
- several named PDMP managers in one system, and begin or end methods
  around an integration.

### Simulation and indicators

- distributing the sequences of a simulation over several processes or
  machines through MPI (section 5.5.1, `setNoMPI`, `MPIRank`,
  `MPINbTasks`): a RAICHU campaign runs on the threads of one process;
- the `all_values` restitution, every sequence's value of an indicator
  (section 9.3.60): a campaign returns statistics. The nearest
  counterpart is an [observation](../reference/sequence-format.md#observations)
  of a sequence campaign, one attribute read at one instant on every
  trajectory of the raw corpus;
- the `seq_max_values`, `seq_min_values` and `seq_last_values`
  restitutions, one value per sequence taken over its sampled values
  (`TIndicatorType`, headers of version 1.4.1.0): `extremes` are taken
  over the replicas at each instant, not over the instants of each
  replica;
- the likelihood of an individual sequence (`ISequence::likelyhood`,
  `setEvalLikelyhood`, sections 9.3.40.3.9 and 9.3.12.7.116): the
  cross-entropy estimator weights each replica by its likelihood ratio
  and reports the weighted estimate and its effective sample size, not
  the weight of each sequence;
- strategy optimisation over a Markov decision process (`IStrategy`, PEI
  and MRAS algorithms, section 6).

### Sequence-tree exploration

- the SRI algorithm and its residence-time tolerance (`setAlgoSRI`,
  `setResidenceTimeTolerance`, headers of version 1.4.1.0).

### Fault trees

The fault-tree generator (section 5.5.6) maps to
[`pyraichu.fault_tree`](../guides/fault-tree.md). It declares the
following, which RAICHU's generator and quantifier do not have:

- generating a non-coherent tree, with XOR gates, at-most gates and
  children called with a negation (`ITreeNode`, section 9.3.48, and
  `TTreeNodeType`, section 9.3.82): RAICHU's generator refuses a top
  that is not monotone in its events, naming the negation. Its
  quantifier does evaluate a non-coherent tree read from an OpenPSA
  file, probability and importance measures exactly, without minimal
  cut sets;
- several named profiles held by one generator as variants of the
  generation (`addProfile`, `IProfile`, sections 8.3.16 and 9.3.33): a
  RAICHU generation takes one `profile`, and a variant is another
  generation;
- a textual condition attached to a transition for tree generation only
  (`setConditionFT`, section 5.5.6): RAICHU's generator explains the
  transition's own `guard`;
- the GLM and periodically tested basic-event models (`TBEType`: `GLM`,
  `periodic4`, `periodic5`, `periodic11`, section 9.3.53): a basic
  event carries one of the engine's laws, read at the mission time;
- minimal path sets (`buildMPS`, headers of version 1.4.1.0): RAICHU
  computes minimal cut sets only.

The [migration guide](migration-guide.md) puts this mapping to work on
two concrete models.
