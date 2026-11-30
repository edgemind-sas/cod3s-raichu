# Running a muscadet model

[muscadet](https://github.com/edgemind-sas/muscadet) is a modelling library for
reliability and flow networks. It declares a model once and runs it on the
engine a run names. RAICHU is one of those engines:

<!-- skip -->
```python
estimates = system.simulate(params, engine="raichu")
session = system.isimu_start(engine="raichu")
```

The translator that writes a muscadet model as a native RAICHU model ships
with muscadet (`muscadet.engines.raichu`), not with this engine. `pyraichu`
knows nothing of muscadet's vocabulary: it receives a native model and runs
it. Installing both is all a study needs, muscadet for the model and the
`pyraichu` wheel for the engine.

What the translator documents lives with it:

- [Running a muscadet model on RAICHU](https://github.com/edgemind-sas/muscadet/blob/master/docs/manual/raichu/running.md): what crosses, the
  measures a study reads, the feared events a run stops at;
- [The authoring layer and its plugin](https://github.com/edgemind-sas/muscadet/blob/master/docs/manual/raichu/authoring.md): the `"muscadet"`
  section a model document may carry, and the classes that write it;
- [Converting a declaration to a library](https://github.com/edgemind-sas/muscadet/blob/master/docs/manual/raichu/converting.md);
- [COD3S-platform studies](https://github.com/edgemind-sas/muscadet/blob/master/docs/manual/raichu/platform-studies.md).

## What this engine offers a translator

A translator needs nothing private. It writes a model document and calls the
public surface:

- `pyraichu.load_model`, `monte_carlo`, `interactive` and the analyses, on a
  native model;
- the **plugin registry**, `pyraichu.plugins.PLUGINS`: a model document may
  carry a `"plugins"` section, one entry per registered name, and
  `pyraichu.expand_model` hands each entry to its plugin before validation.
  The expansion is data to data: components, connections and indicators in
  the core schema. `pyraichu` registers no plugin of its own, so a document
  with a `"plugins"` section loads only once its plugin is registered.
  muscadet registers `"muscadet"` when its translator is imported;
- the **library loader**, `pyraichu.library.load_system`, for a translator
  that writes types and a system applying them
  ([Component type libraries](component-libraries.md)). The engine ships
  one library, `std`; the library of muscadet's fragments (boolean and
  continuous flows, logic gates, volumes, rule sets) ships with muscadet,
  which hands it to the loader beside the libraries that import it.
