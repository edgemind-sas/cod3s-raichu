# Native models of the unit suite

Model documents in the engine's own format, read by `native_modes.native_model`.
Each holds a shape the engine has to analyse correctly and that is long to
write by hand: a common cause over several targets, a failure mode held in an
automaton beside its targets, an on-demand failure.

They were written once by the muscadet translator of release 0.147.1, which
has since moved to muscadet (`muscadet.engines.raichu`). They are inputs of the
engine and belong to its tests: edit them by hand when the model format moves.
