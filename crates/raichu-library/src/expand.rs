//! The expansion of a system (and optionally a study) into a flat core
//! model.

use crate::document::{Analyses, Library, Quantification, Simulation, StudyDocument, SystemModel};
use crate::error::{pointer_index, pointer_key, DocumentKind, ExpandError};
use crate::instantiate::{instantiate, ExpandedInstance, LibrarySet};
use crate::names::split_public;
use crate::provenance::{Origin, Provenance};
use crate::strict::typed;
use raichu_expr::{AttrRef, PortRef};
use raichu_model::{
    Connection, FmuUnit, Indicator, InterfaceConnection, InterfaceRef, Model, ModelError,
    ModelSource, PortDir, Program,
};

/// The result of an expansion.
#[derive(Debug, Clone)]
pub struct Expansion {
    /// The flat core model, ready for validation and compilation.
    pub model: Model,
    /// Where every element of `model` came from.
    pub provenance: Provenance,
    /// The study's run settings, when a study with settings was expanded.
    pub simulation: Option<Simulation>,
    /// The study's quantification, when it declares one.
    pub quantification: Option<Quantification>,
    /// The analyses the study requests, when it requests any.
    pub analyses: Option<Analyses>,
    /// Non-fatal observations (for example a type-wide activation on a
    /// type with no instance).
    pub warnings: Vec<String>,
}

/// Expands `system`, drawing its types from `libraries`, and applies
/// `study` when given.
///
/// The library the system names must be among `libraries` at exactly the
/// version the system names; the libraries it imports must be there too.
pub fn expand(
    libraries: &[Library],
    system: &SystemModel,
    study: Option<&StudyDocument>,
) -> Result<Expansion, ExpandError> {
    let libraries = &crate::std_library::with_embedded(libraries)?;
    for library in libraries {
        crate::document::check_unbounded_rates(library)?;
    }
    let set = LibrarySet { libraries };
    let library = bind_library(libraries, system)?;
    for import in &library.imports {
        if !libraries.iter().any(|l| &l.name == import) {
            return Err(ExpandError::new(
                DocumentKind::Library,
                "/library/imports",
                format!(
                    "library `{}` imports `{import}`, which is not available",
                    library.name
                ),
            ));
        }
    }
    for (i, ty) in library.types.iter().enumerate() {
        if library.types[..i].iter().any(|t| t.name == ty.name)
            || library.fragments.iter().any(|f| f.name == ty.name)
        {
            return Err(ExpandError::new(
                DocumentKind::Library,
                format!("/library/types/{i}/name"),
                format!(
                    "library `{}` declares the name `{}` twice",
                    library.name, ty.name
                ),
            ));
        }
    }

    let mut instances: Vec<ExpandedInstance> = Vec::with_capacity(system.instances.len());
    for (i, instance) in system.instances.iter().enumerate() {
        let pointer = pointer_index("/system/instances", i);
        if system.instances[..i]
            .iter()
            .any(|other| other.name == instance.name)
        {
            return Err(ExpandError::new(
                DocumentKind::System,
                pointer_key(&pointer, "name"),
                format!("instance name `{}` is used twice", instance.name),
            ));
        }
        let type_index = library
            .types
            .iter()
            .position(|t| t.name == instance.type_name)
            .ok_or_else(|| {
                ExpandError::new(
                    DocumentKind::System,
                    pointer_key(&pointer, "type"),
                    format!(
                        "instance `{}`: library `{}` has no type `{}`",
                        instance.name, library.name, instance.type_name
                    ),
                )
            })?;
        instances.push(instantiate(&set, library, type_index, instance, &pointer)?);
    }

    let unbounded: Vec<(String, f64)> = instances
        .iter()
        .flat_map(|instance| instance.unbounded.iter().cloned())
        .collect();
    let mut provenance = Provenance::default();
    let connections = connect(system, &instances, &mut provenance)?;
    let mut indicators = Vec::new();
    for (i, raw) in system.indicators.iter().enumerate() {
        let pointer = pointer_index("/system/indicators", i);
        let indicator: Indicator = typed(raw, DocumentKind::System, &pointer, "")?;
        provenance.insert(
            format!("indicator:{}", indicator.name),
            Origin::system(pointer),
        );
        indicators.push(indicator);
    }
    let interface_connections = connect_interfaces(system, &instances, &mut provenance)?;
    let mut programs = Vec::new();
    for (i, raw) in system.programs.iter().enumerate() {
        let pointer = pointer_index("/system/programs", i);
        let program: Program = typed(raw, DocumentKind::System, &pointer, "")?;
        provenance.insert(format!("program:{}", program.name), Origin::system(pointer));
        programs.push(program);
    }
    let mut fmu_units = Vec::new();
    for (i, raw) in system.fmu_units.iter().enumerate() {
        let pointer = pointer_index("/system/fmu_units", i);
        let unit: FmuUnit = typed(raw, DocumentKind::System, &pointer, "")?;
        provenance.insert(format!("fmu_unit:{}", unit.name), Origin::system(pointer));
        fmu_units.push(unit);
    }
    let mut targets = Vec::new();
    for (i, target) in system.targets.iter().enumerate() {
        provenance.insert(
            format!("target:{}", target.name),
            Origin::system(pointer_index("/system/targets", i)),
        );
        targets.push(target.clone());
    }

    let mut expansion = Expansion {
        model: Model {
            name: system.name.clone(),
            components: Vec::new(),
            connections,
            interface_connections,
            indicators,
            targets,
            programs,
            evaluation_order: None,
            unbounded_rate: None,
            fmu_units,
            source: Some(ModelSource {
                library: library.name.clone(),
                library_version: library.version.clone(),
                system: system.name.clone(),
                study: study.map(|s| s.name.clone()),
                embedded: crate::std_library::embedded_versions(library, libraries),
            }),
        },
        provenance,
        simulation: None,
        quantification: None,
        analyses: None,
        warnings: Vec::new(),
    };
    let groups = match study {
        Some(study) => crate::study::apply(study, system, &mut instances, &mut expansion)?,
        None => Vec::new(),
    };
    for instance in instances {
        for (key, origin) in instance.provenance {
            expansion.provenance.insert(key, origin);
        }
        expansion.model.components.push(instance.component);
    }
    // After the instances: a group's combinations rank after its members'
    // effect steps at a shared date, as PyCATSHOO's mode components after
    // the targets carrying their mirrors.
    expansion.model.components.extend(groups);
    expansion.model.unbounded_rate = unbounded_rate(system, &unbounded)?;
    expansion.analyses = study.and_then(|s| s.analyses.clone());
    if let Some(quantification) = study.and_then(|s| s.quantification.as_ref()) {
        check_quantification(quantification, &expansion.model)?;
        expansion.quantification = Some(quantification.clone());
    }
    // The sweep order is derived, never authored (KTD14). A model the
    // derivation cannot read is structurally invalid, and validation below
    // reports it with its origin.
    if let Ok(order) = crate::order::derive_evaluation_order(&expansion.model) {
        expansion.model.evaluation_order = order;
    }
    expansion.model.validate().map_err(|e| {
        let mut message = e.to_string();
        if let ModelError::AlgebraicNonlinear {
            component,
            attribute,
            ..
        } = &e
        {
            message.push_str(&ring_hint(&expansion.model, component, attribute));
        }
        restate(&message, &expansion.provenance)
    })?;
    Ok(expansion)
}

/// What the author of a library needs beside the core's refusal of a
/// nonlinear cycle: the instances the cycle runs through, and, when rule
/// sets sit on it, the parameter that tears a recirculation ring. The
/// expander searches no ring itself: it reads back the cycle
/// the core refused.
fn ring_hint(model: &Model, component: &str, attribute: &str) -> String {
    let written = AttrRef {
        component: component.to_owned(),
        attribute: attribute.to_owned(),
    };
    let Some(members) = crate::order::cycle_through(model, &written) else {
        return String::new();
    };
    let mut instances: Vec<&str> = members.iter().map(|(c, _)| c.as_str()).collect();
    instances.sort_unstable();
    instances.dedup();
    let mut rule_sets: Vec<String> = members
        .iter()
        .filter_map(|(c, step)| {
            // The demand of a ring reaches a rule set through the scale
            // it runs at or through the one it claims an input at
            // (`<set>_claim_scale_<flow>`).
            step.split_once("_claim_scale_")
                .map(|(set, _)| set)
                .or_else(|| {
                    step.strip_suffix("_scale")
                        .filter(|set| !set.ends_with("_capability") && !set.ends_with("_draw"))
                })
                .map(|set| format!("`{c}.{set}`"))
        })
        .collect();
    rule_sets.sort_unstable();
    rule_sets.dedup();
    let named: Vec<String> = instances.iter().map(|i| format!("`{i}`")).collect();
    let mut hint = format!(". The cycle runs through instances {}", named.join(", "));
    if !rule_sets.is_empty() {
        hint.push_str(&format!(
            ", and through rule {} {}: a recirculation ring through a volume is torn by listing, in the `torn` parameter of the rule set, the output a rule set feeds back into the volume",
            if rule_sets.len() > 1 { "sets" } else { "set" },
            rule_sets.join(", ")
        ));
    }
    hint
}

/// Restates an error the core raised on the flat model with the origin of
/// the element it names.
fn restate(message: &str, provenance: &Provenance) -> ExpandError {
    match provenance.locate(message) {
        Some((_, origin)) => {
            let instance = origin
                .instance
                .as_ref()
                .map(|i| format!(" for instance `{i}`"))
                .unwrap_or_default();
            ExpandError::new(
                origin.document,
                origin.pointer.clone(),
                format!("{message}; this comes from {}{instance}", origin.describe()),
            )
        }
        None => ExpandError::new(
            DocumentKind::System,
            "",
            format!("the expanded model is invalid: {message}"),
        ),
    }
}

/// A study's quantification must name a target the expanded model
/// declares, by a finite nonnegative horizon, with strictly ascending
/// reporting instants inside it. Its method's settings belong to the
/// quantification contract, which `pyraichu` applies when it loads the
/// study.
fn check_quantification(quantification: &Quantification, model: &Model) -> Result<(), ExpandError> {
    if !model
        .targets
        .iter()
        .any(|t| t.name == quantification.target)
    {
        let declared: Vec<String> = model
            .targets
            .iter()
            .map(|t| format!("`{}`", t.name))
            .collect();
        return Err(ExpandError::new(
            DocumentKind::Study,
            "/study/quantification/target",
            format!(
                "the quantification names target `{}`, which the system and the study do not declare (targets: {})",
                quantification.target,
                if declared.is_empty() { "none".to_owned() } else { declared.join(", ") }
            ),
        ));
    }
    if !quantification.horizon.is_finite() || quantification.horizon < 0.0 {
        return Err(ExpandError::new(
            DocumentKind::Study,
            "/study/quantification/horizon",
            format!(
                "the quantification horizon is {}, not a finite nonnegative number",
                quantification.horizon
            ),
        ));
    }
    if let Some(instants) = &quantification.instants {
        // The quantification contract's own rule (`Study::validate`),
        // applied when the study is read rather than when it runs.
        for (k, &instant) in instants.iter().enumerate() {
            let detail =
                if !(instant.is_finite() && (0.0..=quantification.horizon).contains(&instant)) {
                    format!(
                        "a reporting instant lies in [0, horizon = {}], got {instant}",
                        quantification.horizon
                    )
                } else if k > 0 && instant <= instants[k - 1] {
                    format!(
                        "reporting instants are strictly ascending, got {} then {instant}",
                        instants[k - 1]
                    )
                } else {
                    continue;
                };
            return Err(ExpandError::new(
                DocumentKind::Study,
                format!("/study/quantification/instants/{k}"),
                detail,
            ));
        }
    }
    Ok(())
}

/// The `unbounded_rate` of the expanded model.
///
/// A fragment may declare the magnitude it writes for "unbounded"
/// ([`crate::Fragment::unbounded_rate`]). A system with an instance that
/// applies such a fragment (`applied`: qualified name and magnitude, one
/// entry per application) carries that magnitude: without it the engine
/// would integrate the stand-in as a rate instead of refusing it by name.
/// Such a system may state only that magnitude, and the fragments it
/// applies must agree on it; a system applying none declares the one it
/// states, or none.
fn unbounded_rate(
    system: &SystemModel,
    applied: &[(String, f64)],
) -> Result<Option<f64>, ExpandError> {
    let Some((first, declared)) = applied.first() else {
        return Ok(system.unbounded_rate);
    };
    #[allow(clippy::float_cmp)] // declared constants, not computed values
    if let Some((other, magnitude)) = applied.iter().find(|(_, m)| m != declared) {
        return Err(ExpandError::new(
            DocumentKind::System,
            "/system/instances",
            format!(
                "system `{}` applies fragment `{first}`, whose unbounded magnitude is \
                 {declared:e}, and fragment `{other}`, whose unbounded magnitude is \
                 {magnitude:e}: a model declares one unbounded rate",
                system.name
            ),
        ));
    }
    match system.unbounded_rate {
        #[allow(clippy::float_cmp)] // the same constant, not a computed value
        Some(stated) if stated != *declared => {
            let mut names: Vec<&str> = applied.iter().map(|(name, _)| name.as_str()).collect();
            names.sort_unstable();
            names.dedup();
            let named: Vec<String> = names.iter().map(|name| format!("`{name}`")).collect();
            Err(ExpandError::new(
                DocumentKind::System,
                "/system/unbounded_rate",
                format!(
                    "system `{}` states unbounded_rate {stated:e}, but it applies {} {}, \
                     whose unbounded magnitude is {declared:e}: state that one or none",
                    system.name,
                    if named.len() > 1 {
                        "fragments"
                    } else {
                        "fragment"
                    },
                    named.join(", ")
                ),
            ))
        }
        _ => Ok(Some(*declared)),
    }
}

fn bind_library<'a>(
    libraries: &'a [Library],
    system: &SystemModel,
) -> Result<&'a Library, ExpandError> {
    let wanted = &system.library;
    let candidates: Vec<&Library> = libraries.iter().filter(|l| l.name == wanted.name).collect();
    if let Some(library) = candidates.iter().find(|l| l.version == wanted.version) {
        return Ok(library);
    }
    let message = match candidates.first() {
        Some(other) => format!(
            "system `{}` binds library `{}` at version `{}`, but the library supplied is at version `{}`",
            system.name, wanted.name, wanted.version, other.version
        ),
        None => format!(
            "system `{}` binds library `{}`, which is not among the libraries supplied",
            system.name, wanted.name
        ),
    };
    Err(ExpandError::new(
        DocumentKind::System,
        "/system/library",
        message,
    ))
}

fn connect(
    system: &SystemModel,
    instances: &[ExpandedInstance],
    provenance: &mut Provenance,
) -> Result<Vec<Connection>, ExpandError> {
    let mut out = Vec::with_capacity(system.connections.len());
    for (i, connection) in system.connections.iter().enumerate() {
        let pointer = pointer_index("/system/connections", i);
        let from = endpoint(
            instances,
            &connection.from,
            PortDir::Out,
            &pointer_key(&pointer, "from"),
        )?;
        let to = endpoint(
            instances,
            &connection.to,
            PortDir::In,
            &pointer_key(&pointer, "to"),
        )?;
        let key = connection
            .name
            .clone()
            .unwrap_or_else(|| format!("{}->{}", connection.from, connection.to));
        provenance.insert(format!("connection:{key}"), Origin::system(pointer));
        out.push(Connection {
            name: connection.name.clone(),
            from,
            to,
        });
    }
    Ok(out)
}

/// The system's interface connections, each side resolved to an interface
/// its instance declares. The core pairs the ports and checks their
/// directions when the model is validated.
fn connect_interfaces(
    system: &SystemModel,
    instances: &[ExpandedInstance],
    provenance: &mut Provenance,
) -> Result<Vec<InterfaceConnection>, ExpandError> {
    let mut out = Vec::with_capacity(system.interface_connections.len());
    for (i, connection) in system.interface_connections.iter().enumerate() {
        let pointer = pointer_index("/system/interface_connections", i);
        let from = interface_end(instances, &connection.from, &pointer_key(&pointer, "from"))?;
        let to = interface_end(instances, &connection.to, &pointer_key(&pointer, "to"))?;
        let key = connection
            .name
            .clone()
            .unwrap_or_else(|| format!("{}<->{}", connection.from, connection.to));
        provenance.insert(
            format!("interface_connection:{key}"),
            Origin::system(pointer),
        );
        out.push(InterfaceConnection {
            name: connection.name.clone(),
            from,
            to,
        });
    }
    Ok(out)
}

fn interface_end(
    instances: &[ExpandedInstance],
    written: &str,
    pointer: &str,
) -> Result<InterfaceRef, ExpandError> {
    let (instance_name, interface_name) = split_public(written).ok_or_else(|| {
        ExpandError::new(
            DocumentKind::System,
            pointer,
            format!("`{written}` is not an interface reference; write `Instance.interface`"),
        )
    })?;
    let instance = instances
        .iter()
        .find(|i| i.component.name == instance_name)
        .ok_or_else(|| {
            ExpandError::new(
                DocumentKind::System,
                pointer,
                format!("no instance `{instance_name}`"),
            )
        })?;
    if !instance
        .component
        .interfaces
        .iter()
        .any(|f| f.name == interface_name)
    {
        let known: Vec<String> = instance
            .component
            .interfaces
            .iter()
            .map(|f| format!("`{}`", f.name))
            .collect();
        return Err(ExpandError::new(
            DocumentKind::System,
            pointer,
            format!(
                "instance `{instance_name}` (type `{}`) has no interface `{interface_name}` (interfaces: {})",
                instance.type_name,
                if known.is_empty() { "none".to_owned() } else { known.join(", ") }
            ),
        ));
    }
    Ok(InterfaceRef {
        component: instance_name.to_owned(),
        interface: interface_name.to_owned(),
    })
}

fn endpoint(
    instances: &[ExpandedInstance],
    written: &str,
    dir: PortDir,
    pointer: &str,
) -> Result<PortRef, ExpandError> {
    let (instance_name, port_name) = split_public(written).ok_or_else(|| {
        ExpandError::new(
            DocumentKind::System,
            pointer,
            format!("`{written}` is not a port reference; write `Instance.port`"),
        )
    })?;
    let instance = instances
        .iter()
        .find(|i| i.component.name == instance_name)
        .ok_or_else(|| {
            ExpandError::new(
                DocumentKind::System,
                pointer,
                format!("no instance `{instance_name}`"),
            )
        })?;
    let port =
        instance
            .component
            .ports
            .iter()
            .find(|p| p.name == port_name)
            .ok_or_else(|| {
                let known: Vec<String> = instance
                    .component
                    .ports
                    .iter()
                    .map(|p| format!("`{}`", p.name))
                    .collect();
                ExpandError::new(
                    DocumentKind::System,
                    pointer,
                    format!(
                    "instance `{instance_name}` (type `{}`) has no port `{port_name}` (ports: {})",
                    instance.type_name,
                    if known.is_empty() { "none".to_owned() } else { known.join(", ") }
                ),
                )
            })?;
    if port.dir != dir {
        let (want, have) = match dir {
            PortDir::Out => ("an out port", "an in port"),
            PortDir::In => ("an in port", "an out port"),
        };
        return Err(ExpandError::new(
            DocumentKind::System,
            pointer,
            format!("a connection goes from an out port to an in port; `{written}` is {have}, {want} is expected here"),
        ));
    }
    Ok(PortRef {
        component: instance_name.to_owned(),
        port: port_name.to_owned(),
    })
}
