"""The repair of an ``external`` failure mode cancels its failure.

In the ``external`` behaviour a failure mode keeps its own occ/rep
automaton (unmonitored) and drives, through a control attribute, a mirror
automaton grafted on each target, which carries the recorded events. The
mode's automaton reads the mirror back (the mutual lock), so the cycle-group
analysis walks from the mirror into it. It is read only by the mirrors,
which copy it at once, so its state is at every instant what their recorded
events show: it is no memory, and with nothing else remembering, every group
stays cancellable.

Before this was settled, the analysis named the mode's own automaton as the
memory of nearly every group of an ``external`` model, and the minimal
sequences kept every repaired failure (edgemind-sas/cod3s-raichu#148).
"""

from __future__ import annotations

import pyraichu

from native_modes import native_model

NB_RUNS = 4_000
T_MAX = 200.0


def _model():
    """A in series with (B ∥ C); B and C share a common cause. Every mode
    is repairable (rate 0.5) and held beside its targets: `wear_A` on A at
    rate 0.01, `wear_BC` on B and C at rates 0.05 (one alone) and 0.01
    (both at once)."""
    return pyraichu.load_model(native_model("external_modes_cycle_groups"))


def test_every_group_of_an_external_model_is_cancellable():
    decisions = pyraichu.cycle_groups(_model())
    components = {d["component"] for d in decisions}
    assert {"A", "B", "C"} <= components, components
    kept = [
        (d["component"], d["cycle_group"], t.get("memory"))
        for d in decisions
        for t in d["targets"]
        if not t["cancellable"]
    ]
    assert kept == []


def test_the_cleaned_sequences_drop_every_repaired_failure():
    # The cleaned level, not the minimal one: minimisation would absorb a
    # path carrying a repaired cycle into the same path without it, so only
    # the cleaned level shows whether the reduction cancelled the cycle.
    campaign = pyraichu.run_sequences(_model(), NB_RUNS, T_MAX, seed=7)
    hits = [s for s in campaign.cleaned if s["end_cause"] == "no_supply"]
    assert hits, "the campaign never reached the feared event"
    for sequence in hits:
        states = [event["attr"] for event in sequence["events"]]
        # The mirrors name their states after the mode (`wear_A__occ`), so a
        # check on the bare `rep` prefix would hold whatever the reduction did.
        assert any(state.endswith("__occ") for state in states), sequence
        assert not any(state.endswith("__rep") for state in states), sequence
