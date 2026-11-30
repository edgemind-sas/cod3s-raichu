# Numerical tuning

When a model has continuous dynamics, the ODE integrator's effort is
**explicit and adjustable**: not a hidden constant. This lets you trade
accuracy for speed deliberately, and record exactly what you ran (the
tolerances are part of the [provenance](reproducibility.md)).

## The knobs

`monte_carlo` (and the engine behind `simulate`) accept:

| keyword | meaning | default |
|---|---|---|
| `rtol` | relative step-error tolerance | `1e-9` |
| `atol` | absolute step-error tolerance | `1e-12` |
| `max_step` | cap on the proposed step size, subject to time rounding (detection) | `0.1` |
| `tol_event` | time tolerance of the boundary-crossing bisection, floored by the float resolution of the time axis (location) | `1e-10` |
| `sub_samples` | points scanned per step for guard crossings, the step's right end included (detection) | `16` |
| `event_resolution` | widest spacing accepted between two scan points: a floor on resolution (detection) | none (the engine's own, `step / sub_samples`) |

The defaults are **deliberately conservative** on accuracy: they locate
a detected crossing to `1e-10` and scan each step at 16 points, buying
far more accuracy than most studies need. Relaxing them can speed a
hybrid Monte-Carlo run by an order of magnitude at an accuracy that is
still excellent. They do not, however, see every possible episode: see
the next section.

## Detection and location

A boundary guard (or an observed threshold) is found in two stages. They
answer two different questions, and each has its own knobs.

**Detection: is the crossing seen at all?** On each accepted step of
length `h`, the engine evaluates the boundary margins at `n` evenly
spaced points of the dense output, from `h / n` after the step's start up
to and including its end; the start was the previous step's last point.
`n` is `sub_samples` (`0` counts as `1`), raised to `ceil(h /
event_resolution)` when an `event_resolution` is set and that count is
larger. Subject to time rounding, the spacing `h / n` is at most
`max_step / sub_samples`, and at most `event_resolution` when one is set. With the
defaults, a step at the cap of `0.1` is scanned every `0.1 / 16 =
0.00625`; shorter adaptive steps are scanned more finely. A crossing is
detected when a margin is negative at one scan point and non-negative at
the next.

**Location: when exactly?** Once two consecutive scan points bracket a
sign change, bisection on the dense output narrows the bracket to
`tol_event`, and the crossing is dated at the bracket's upper end. Far
from the origin `1e-10` is finer than the time axis itself: beyond about
`t = 5e5` two adjacent doubles are further apart than that, and the
bisection stops at the float resolution of the time axis, the best any
location can do there (before 0.79.1 it never stopped, and a long
history hung). The located date is the crossing of the *computed*
trajectory. How far it lies from the crossing of the exact solution
also depends on the integration error (`rtol`, `atol`), amplified when
the margin crosses zero with a small slope.

The scan and the location, on one step of the Dormand-Prince 4(5) solver
(Dormand and Prince 1980), whose dense output (Hairer, Nørsett and Wanner
1987) gives the trajectory between the step's ends:

![A crossing located inside one solver step: scan points, the bracketing pair, the bisected crossing](../assets/figures/guide-event-location-light.svg#only-light){ .figure }
![A crossing located inside one solver step: scan points, the bracketing pair, the bisected crossing](../assets/figures/guide-event-location-dark.svg#only-dark){ .figure }

*Figure produced by `docs/figures/guide_event_location.py`.*

Neither stage makes up for the other. A tighter `tol_event` refines the
date of a crossing that was bracketed; it cannot recover an episode that
no pair of scan points ever bracketed. A finer scan sees shorter
episodes; it does not make a located date more precise.

| symptom | knob to change |
|---|---|
| a guard that should flip during a short episode never fires | detection: `event_resolution` finer than the episode, or a smaller `max_step`, or more `sub_samples` |
| a crossing fires, but its date is not precise enough | location: `tol_event`, and `rtol` / `atol` when the trajectory itself is the limit |

### Scope of the guarantees

Detection samples signs at finite points, so it certifies nothing
between them:

- An episode during which a margin is non-negative only between two scan
  points leaves no sign change at the points, and is **missed
  silently**: the run goes on as if the guard had never held, with no
  error and no warning.
- A margin that touches zero without going above it (a tangential
  contact) is seen only if a scan point lands on the contact.
- When a margin changes sign several times between two scan points, only
  the signs at the two points are compared: an even number of changes is
  invisible, and with an odd number the bisection locates one of the
  crossings, not necessarily the first.
- [Observed thresholds](../reference/model-schema.md#indicator) are found
  by the same scan and share these limits.

What does hold: an episode during which a margin of the computed
trajectory stays non-negative for longer than the scan spacing contains
a scan point, so a crossing is detected no later than that point. A
resolution is thus a statement about the model, not a property of the
engine: it is safe for a model whose shortest episode is longer than the
spacing, and choosing it means knowing how short the model's episodes
can be. No setting is safe for every model, and a computed trajectory is
never the exact one.

Setting `event_resolution` finer adds scan points to every step wider
than `sub_samples` times it: each point is one evaluation of the dense
output and of every margin, so over a run the scan costs roughly
`t_max / event_resolution` evaluations instead of `sub_samples` per step,
plus the bisections, and as much again when the model declares observed
thresholds, which are scanned on the same points.
Setting it coarser than the engine's own spacing changes nothing, bit for
bit. Through the muscadet route, a study's `pdmp_dt` arrives as this
keyword.

The example below watches `x = sin(t)` against a threshold that `x`
exceeds only for `1e-4` around its apex at `t = π/2`, well below the
default spacing. The public regression
`python/tests/unit/test_event_resolution.py` pins the same window
through `monte_carlo`.

```python
import math

import pyraichu

HALF_WIDTH = 5e-5  # the guard holds on [pi/2 - HALF_WIDTH, pi/2 + HALF_WIDTH]
apex = {"op": "cmp", "cmp": "ge",
        "lhs": {"op": "attr", "attr": {"component": "S", "attribute": "x"}},
        "rhs": {"op": "const",
                "value": {"kind": "float", "value": math.cos(HALF_WIDTH)}}}
episode = pyraichu.load_model({
    "name": "short_episode",
    "components": [{
        "name": "S",
        "attributes": [{"name": "x", "kind": "float",
                        "init": {"kind": "float", "value": 0.0}}],
        "equations": [{"target": "x", "kind": "explicit",
                       "expr": {"op": "sin", "arg": {"op": "time"}}}],
        "automata": [{"name": "watch", "states": ["waiting", "seen"],
                      "init": "waiting",
                      "transitions": [{"name": "cross", "source": "waiting",
                                       "targets": ["seen"],
                                       "distrib": "boundary", "guard": apex}]}]}],
})

def fired(**knobs):
    run = pyraichu.simulate(episode, t_max=3.0, **knobs)
    return [event.time for event in run.events]

assert fired() == []                 # between two scan points: missed, silently
assert fired(tol_event=1e-14) == []  # a finer location does not bring it back
[date] = fired(event_resolution=2e-5)  # a finer scan brackets it
assert abs(date - (math.pi / 2 - HALF_WIDTH)) < 1e-6
print(f"default: missed; event_resolution=2e-5: seen at t = {date:.9f}")
```

### Competing crossings

When several margins cross in the same scan interval, both Dormand-Prince
and FixedEuler locate every bracketed crossing and select the earliest
located date. Identical located dates keep the lowest event index as the
deterministic tie rule. The state is reconstructed at that date; samples
are delivered strictly before it, and observation callbacks never beyond
it. An already satisfied initial margin still returns an immediate event.
This ordering does not detect episodes that fall entirely between scan points.

## Short intervals and work limits

Dormand-Prince integrates short intervals, including a short remainder
at the horizon, with the usual error control. A short duration cannot justify
skipping state evolution: a derivative of `1e15` over `5e-15` changes the
state by `5`. These steps retain error control, event and observation
location, and sample delivery, including a requested horizon sample.
The proposed step is capped by `max_step`, then its endpoint is rounded to
a representable time. Integration and scanning use the effective duration:
at `t = 1e12`, a proposal of 1.5 time ULPs can round to 2 ULPs. Scan spacing
is also subject to the resolution of the time axis. A step sized to the
remaining span lands on the endpoint exactly: neither the right-hand side,
nor an event margin, nor an observation is evaluated past it. If `max_step`
is below the next representable time increment, or a trial of that
shortest step, one time increment, fails the state-error check,
integration fails with `StepSizeUnderflow`; it does not report the horizon
reached with an unevolved state. Short of that, a rejected trial shrinks
the step and retries. A right-hand side that jumps inside a step (an `if`,
`min` or `max` switching branch) makes the step error shrink like the step
itself rather than its fifth power, so crossing the jump can take many
retries: a jump of `1e4` at `t = 0` is crossed with a step of a few
`1e-11`.
With a finite `max_step`, a progress window of `min(max_step, remaining
duration)` allows 10,000 trials, including accepted steps. The window stays
fixed until covered; then its budget resets. This bounds stiff flows that keep
accepting tiny steps without limiting the total steps of a long trajectory.
Exhaustion also returns `StepSizeUnderflow`. An intentionally demanding
trajectory can require a smaller `max_step` to shorten the work window;
even an otherwise resolvable trajectory is refused if it exceeds this budget.
The window is as long as `max_step`, so a large cap lets fewer trials cover
more time. A finite `max_step` at or above the integrated interval makes one
window of the whole interval: more than 10,000 trials over it are refused,
however well resolved the flow. This bound is what refuses a stiff flow on a
segment shorter than the cap, so it is kept; to integrate a long flow that
needs more steps, set `max_step` below the interval or make it infinite.
An infinite `max_step` (no cap) sets no window and no bound on
the number of steps: a stiff flow then runs until it reaches the horizon.
Zero-length intervals leave the state unchanged (an already satisfied
margin still reports an immediate event).

## A fast profile

Consider a deterministic thermostat: a heater cycles on a room whose
temperature follows an ODE, switching at boundary thresholds (the
[hybrid tutorial](../tutorial/04-going-hybrid.md) builds this model).

<!-- skip -->
```python
# ... build `model` as in the hybrid tutorial (heater + room) ...
```

```python
import pyraichu

def threshold(op, value):
    return {"op": "cmp", "cmp": op,
            "lhs": {"op": "port_agg",
                    "port": {"component": "H", "port": "temp_in"}, "agg": "sum"},
            "rhs": {"op": "const", "value": {"kind": "float", "value": value}}}

heater = {
    "name": "H",
    "attributes": [{"name": "power", "kind": "float",
                   "init": {"kind": "float", "value": 5.0}}],
    "ports": [{"name": "temp_in", "dir": "in"},
              {"name": "power_out", "dir": "out", "attr": "power"}],
    "automata": [{"name": "functional", "states": ["ON", "OFF"], "init": "ON",
        "transitions": [
            {"name": "off", "source": "ON", "targets": ["OFF"],
             "distrib": "boundary", "guard": threshold("gt", 20.0)},
            {"name": "on", "source": "OFF", "targets": ["ON"],
             "distrib": "boundary", "guard": threshold("lt", 15.0)}]}],
    "propagations": [{"name": "p", "effects": [{
        "target": {"component": "H", "attribute": "power"},
        "value": {"op": "if",
            "cond": {"op": "state_active",
                     "state": {"component": "H", "automaton": "functional",
                               "state": "ON"}},
            "then": {"op": "const", "value": {"kind": "float", "value": 5.0}},
            "otherwise": {"op": "const", "value": {"kind": "float", "value": 0.0}}}}]}],
}
room = {
    "name": "Room",
    "attributes": [{"name": "temperature", "kind": "float",
                   "init": {"kind": "float", "value": 17.0}}],
    "ports": [{"name": "power_in", "dir": "in"},
              {"name": "temp_out", "dir": "out", "attr": "temperature"}],
    "equations": [{"target": "temperature", "kind": "ode", "expr": {"op": "sub",
        "lhs": {"op": "port_agg",
                "port": {"component": "Room", "port": "power_in"}, "agg": "sum"},
        "rhs": {"op": "mul", "args": [
            {"op": "const", "value": {"kind": "float", "value": 0.1}},
            {"op": "sub",
             "lhs": {"op": "attr",
                     "attr": {"component": "Room", "attribute": "temperature"}},
             "rhs": {"op": "const", "value": {"kind": "float", "value": 13.0}}}]}}}],
}
model = pyraichu.load_model({
    "name": "thermostat", "components": [heater, room],
    "connections": [
        {"from": {"component": "H", "port": "power_out"},
         "to": {"component": "Room", "port": "power_in"}},
        {"from": {"component": "Room", "port": "temp_out"},
         "to": {"component": "H", "port": "temp_in"}}],
    "indicators": [{"name": "temp", "target": "attribute",
                    "attr": {"component": "Room", "attribute": "temperature"}}],
})

samples = [10.0 * k for k in range(11)]
default = pyraichu.monte_carlo(model, nb_runs=1, t_max=100.0, samples=samples, seed=1)
fast = pyraichu.monte_carlo(model, nb_runs=1, t_max=100.0, samples=samples, seed=1,
                            rtol=1e-6, atol=1e-9, tol_event=1e-6,
                            max_step=1.0, sub_samples=8)

gap = max(abs(a - b) for a, b in
          zip(default.indicators["temp"].mean, fast.indicators["temp"].mean))
print(f"fast vs default: max temperature gap = {gap:.1e}")
```

The `fast` profile tracks the conservative default to ~10⁻⁵ °C while
doing far less integration work. On this model the
[accuracy-cost parity benchmark](../benchmarks/accuracy-cost-parity.md)
measures that ~10⁻⁵ setting running an order of magnitude faster than
the default, and the default, in turn, delivers 3-4 orders of magnitude
more accuracy than a typical study can use.

## The flow-resolution policy

A model carrying a **distribution operator** (a supply split across
several consumers) resolves its network to a fixpoint before each
segment. That resolution has its own policy, adjustable through one
object rather than four more keywords, and accepted by `simulate`,
`monte_carlo`, `analyse_sequences` and `Interactive` under a single
`flow=`:

| knob | meaning | default |
|---|---|---|
| `sweep_budget` | sweeps the numeric level may spend once the saturation pattern has settled | `64` |
| `active_set_budget` | sweeps the combinatorial level may spend; `None` derives it from the compiled network | `None` |
| `relaxation` | under-relaxation weight latched on a detected two-cycle (`1.0` = no damping) | `0.5` |
| `tolerance` | per-edge convergence tolerance, and the dead band of every active-set margin | `1e-9` |

Take a supply of 100 units feeding one consumer that **backs off as it
is served**: it asks for `6 - 1.5x` where `x` is what it currently
receives. That is an over-correcting regulator, and it is what a network
whose demand depends on its own supply looks like at its most awkward.

```python
import pyraichu

served = {"op": "attr",
          "attr": {"component": "supply", "attribute": "out__alloc__ea"}}
network = pyraichu.load_model({
    "name": "backing_off",
    "components": [
        {"name": "supply",
         "attributes": [{"name": "capacity", "kind": "float",
                         "init": {"kind": "float", "value": 100.0}}],
         "ports": [{"name": "out", "dir": "out", "attr": "capacity",
                    "channels": [{"name": "demand"}, {"name": "alloc"}]}],
         "equations": [{"target": "out__demand__ea", "kind": "explicit",
             "expr": {"op": "sub",
                 "lhs": {"op": "const", "value": {"kind": "float", "value": 6.0}},
                 "rhs": {"op": "mul", "args": [
                     {"op": "const", "value": {"kind": "float", "value": 1.5}},
                     served]}}}],
         "allocations": [{"name": "split", "port": "out", "demand": "demand",
             "allocated": "alloc", "policy": "proportional",
             "available": {"op": "attr",
                 "attr": {"component": "supply", "attribute": "capacity"}}}]},
        {"name": "a",
         "attributes": [{"name": "got", "kind": "float",
                         "init": {"kind": "float", "value": 0.0}}],
         "ports": [{"name": "input", "dir": "in"}],
         "equations": [{"target": "got", "kind": "explicit",
             "expr": {"op": "port_agg", "agg": "sum", "channel": "alloc",
                      "port": {"component": "a", "port": "input"}}}]},
    ],
    "connections": [{"name": "ea",
                     "from": {"component": "supply", "port": "out"},
                     "to": {"component": "a", "port": "input"}}],
    "indicators": [{"name": "a_got", "target": "attribute",
                    "attr": {"component": "a", "attribute": "got"}}],
})

policy = pyraichu.FlowConfig()
print(policy)

# Every knob left unset keeps the engine default, so these two runs are
# the same run, down to the counted work.
default = pyraichu.simulate(network, t_max=1.0)
spelled_out = pyraichu.simulate(network, t_max=1.0, flow=pyraichu.FlowConfig())
assert default.work == spelled_out.work
print(f"served: {default.indicators['a_got'][-1][1]:.3f}")
```

Undamped, that regulator alternates forever between asking for 6 and
asking for nothing: its linearised multiplier is `-1.5`. The engine
detects the alternation and damps it at `relaxation = 0.5`, which
contracts onto `6/2.5 = 2.4`. Turn the damping off and the same model is
**refused**, with a diagnostic naming the flow that was oscillating:

```python
def refusal(knobs):
    try:
        pyraichu.simulate(network, t_max=1.0, flow=knobs)
    except pyraichu.SimulationError as failure:
        return str(failure)
    return ""

for knobs in (pyraichu.FlowConfig(relaxation=1.0),
              pyraichu.FlowConfig(sweep_budget=2)):
    message = refusal(knobs)
    assert message, f"{knobs} settled: the knob never reached the engine"
    print(f"{knobs}\n  refused: {message}")
```

Reach for these knobs in two situations, and rarely otherwise. A network
the engine refuses may settle under a larger `sweep_budget`, or under a
`tolerance` loosened to the accuracy the study actually needs. And a
network you suspect of settling on the wrong answer can be squeezed:
tightening the budgets turns a slow, silent creep into a diagnostic that
names the edges still moving.

Tightening `tolerance` below the event-location tolerance (`tol_event`,
`1e-10` by default) is the one setting to avoid: the resolution then
promises the flows more precisely than a boundary crossing can be
located, and a freshly resolved network can re-cross its own boundary on
the spot.

## When a run never ends

A simulation that grinds is worse than one that fails: the trajectory
reads correctly at every sample instant while it happens, so the only
symptom is the wall clock.

Two Zeno guards have always caught a loop that does **not** advance time
(`BoundaryLoop` for transitions, `FlowChattering` for the flow active
set). Neither can see a **limit cycle**, where the clock does move, by a
little, every turn. Two budgets close that:

| Knob | Caps | Default |
|---|---|---|
| `max_transition_firings` | how many times ONE transition may fire in a trajectory | 100 000 |
| `max_flow_restarts` | how many segments the flow network may restart in a trajectory | 100 000 |

Both are keywords of `simulate`, and both take `0` to lift them.

Both fail with the culprit named and the **mean simulated step** between
its turns. That number is the diagnosis: microseconds between firings of
a bound automaton is a numerical scale, and no model of a plant means it.

```
transition `T.buffer_bounds.buffer_reach_full` fired 100000 times
between t=4.000000000000002 and t=4.799998091533782
(average step 8.0e-6): the model is chattering, not evolving.
```

Set either to `0` to lift it: a genuinely fast-switching model is a
legitimate thing to want, and a cap that could not be raised would be a
limit on what may be modelled rather than a diagnostic.

Neither stands in for the other. A mode that flips is caught by the
first and leaves the flow network untouched; a network that re-routes is
caught by the second while its transitions behave. Reach for the one
that matches what the diagnosis named.

The commonest cause is not a numerical setting at all. A volume that
declares no pass-through demand asks for nothing once full, falls below
its bound by the hysteresis width, claims its fill rate again and
refills: declare `var_demand_default` on its inlet and the cycle
disappears. The second commonest is a guard comparing a **rate**, whose
value depends on the decision the guard makes.

## When one replica of a campaign fails

A Monte-Carlo campaign is refused as a whole when one of its replicas
fails: the replicas that fail are the trajectories that reached the
failing state, often the ones reaching the feared event, and an estimate
over the others would leave exactly those out. The error is the one the
replica's own run raised (an `UnboundedRateError` stays one), names the
replica in its message, and carries `replica`, `nb_runs` and `seed` as
attributes. One simulation at those coordinates, with the campaign's
own horizon, sample instants, flow policy, solver settings and
`stop_at_targets`, replays it alone: `simulate` takes the same solver
keywords as `monte_carlo` (`rtol`, `atol`, `max_step`, `tol_event`,
`sub_samples`, `event_resolution`), and under other settings the
trajectory would be another one.

```text
settings = dict(max_step=100.0, stop_at_targets=False)
try:
    pyraichu.monte_carlo(model, nb_runs, t_max, samples, seed=seed,
                         flow=flow, **settings)
except pyraichu.SimulationError as failure:
    if not hasattr(failure, "replica"):
        raise  # refused before any replica ran: nothing to replay
    pyraichu.simulate(model, t_max, samples=samples, flow=flow,
                      seed=failure.seed, rng_stream=failure.replica,
                      **settings)
```

Only a replica's own failure carries the coordinates. A campaign
refused before any replica runs (an invalid setting, an FMU model
without its import permission) raises the same exception class without
them. Cross-entropy and splitting campaigns also report a failure that does
not depend on the thread count (the first failing trajectory in their
own order), but with the replica's own error and no coordinates: their trajectories run under biased rates or restart from
a clone, so no plain simulation replays them.

The replica reported is the lowest-numbered one that failed, whatever the
thread count, so every replica numbered below it completed.

## Finding the loop before the run

Both budgets above are run-time: they name the culprit after the fact and
after the wait. `switching_loops(model)` finds the same class of fault
from the compiled tables alone, before anything is simulated.

```python
for found in pyraichu.switching_loops(model):
    print(found["message"])
```

What it looks for is a cycle of the dependency graph, automaton to
variable to automaton: an automaton whose guard reads a quantity that its
own decision moves. Each of the two states then produces the condition
that justifies the other, so the mode has no fixpoint and what sets its
period is the width of the narrowest threshold on the cycle rather than
anything physical.

It **warns and never refuses**, and that is the design rather than
caution. The loop is not the fault: a thermostat is a switching loop, and
so is every controlled tank. What makes one pathological is a switch with
no band, so a loop is reported only when some automaton on it is entered
and left at the same threshold, and a loop whose every switch has a band
is silent.

Each entry carries the automaton to act on (`bandless`), the whole cycle
(`automata`, `through`) so the finding can be checked rather than
trusted, and a ready-phrased `message`. The cure is a band on the
threshold, or reading a quantity the rule does not move.

It reads the compiled tables and not any declaration, so it covers every
switch the model holds however it was written: a rule set's mode, a
controller's band, and a volume's discharge command (`serve_cond`) alike.
A reserve floor -- serve while the level is above a threshold -- is a
switching loop by construction, the discharge being what moves the level
it reads, and the band is what gives that cycle a physical period.

`unfed_triggers(model)` is its sibling: same schedule, same rule of a
warning and never a refusal, and a different question. A loop is a mode
with no fixpoint; an unfed trigger is a mode with **no choice**, sealed
for the whole run by an in port no connection reaches. That one costs
nothing at run time and shows up only as a figure that is too good, so
it has no run-time counterpart to fall back on: see
[the authoring layer of the muscadet translator](https://github.com/edgemind-sas/muscadet/blob/master/docs/manual/raichu/authoring.md).

## Choosing a setting

- **Keep the defaults** for correctness-critical work, small models, or
  when you are unsure: they are safe.
- **Relax `rtol`/`tol_event` and raise `max_step`** for large hybrid
  Monte-Carlo campaigns where the ODE is smooth and a `1e-5`-level
  accuracy is ample.
- **Raise `max_step` on piecewise-linear dynamics over long horizons.**
  Between two events a level filled or drained at constant rates is
  integrated exactly whatever the step, and boundary crossings are still
  located by root finding; only the default cap of `0.1` multiplies the
  steps (a million for a history of `1e5` hours). On the
  [gas production example](../examples/gas-production.md), `max_step=100`
  gave the same results 274 times faster. A larger cap also widens the
  scan spacing: if the model has episodes shorter than
  `max_step / sub_samples`, set `event_resolution` to keep seeing them.
- **Set `event_resolution` from the model**, finer than the shortest
  episode a guard must catch, when that episode is shorter than the scan
  spacing (see [Detection and location](#detection-and-location)).
- Always record the setting with the study. The run's provenance carries
  `rtol` (as `ode_rtol`) and `tol_event` (as `ode_tol_event`); it does not
  yet carry `atol`, `max_step`, `sub_samples` or `event_resolution`.

## References

- Dormand, J. R. and Prince, P. J. (1980). A family of embedded Runge-Kutta
  formulae. *Journal of Computational and Applied Mathematics* 6(1), 19-26.
  DOI [10.1016/0771-050x(80)90013-3](https://doi.org/10.1016/0771-050x(80)90013-3).
- Hairer, E., Nørsett, S. P. and Wanner, G. (1987). *Solving Ordinary
  Differential Equations I*. Springer Series in Computational Mathematics,
  Springer. DOI [10.1007/978-3-662-12607-3](https://doi.org/10.1007/978-3-662-12607-3).

## Algebraic block pivots

Linear explicit cycles use dense LU with partial pivoting. A pivot at or
below `1e-12` times the largest entry magnitude of the original `I - A`
matrix is refused as numerically singular. The ratio is dimensionless:
uniformly scaling the matrix does not change the decision. This fixed
engine policy is separate from ODE error and flow convergence tolerances;
there is no Python simulation setting for it. The Rust numeric solver
also offers an explicit-tolerance factorisation API.

Partial pivoting does not guarantee accurate solutions for every matrix,
and this threshold is not a condition-number estimate. Poorly scaled or
nearly singular equations should be reformulated in physical units.
A singularity names the block variables; when coefficients depend on the
trajectory, its typed engine error also carries the date. Non-finite
coefficients, right-hand sides or numerical results fail explicitly.

The engine keeps caller-owned solve buffers and reuses the factorisation
while coefficient values are unchanged. A breaker or other changed input
causes refactorisation on the next sweep, including an integrator stage.
