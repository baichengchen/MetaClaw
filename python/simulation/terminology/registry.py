from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from threading import RLock
import tomllib
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


DEFAULT_MAPPING_DIR = Path(__file__).resolve().parent / "mappings"
SUPPORTED_SCHEMA_MAJOR = 1
VALID_DIRECTIONS = {"both", "to_canonical", "from_canonical"}
VALID_EQUIVALENCE = {"exact", "narrower", "broader", "approximate", "conditional", "lossy"}

# The ontology files deliberately keep identifiers and aliases easy to review.
# These definitions provide the user-facing semantic layer when an older local
# mapping file predates the ``description`` field. They describe the concept,
# not a promise that every listed solver can execute it.
CONCEPT_DEFINITIONS: Dict[str, str] = {
    "geometry.primitive.box": "A six-faced solid defined by its origin, three extents, and orientation. Use it for a volumetric region; a zero-thickness sheet is a different model.",
    "geometry.primitive.sphere": "A solid whose boundary is defined by a center and radius. Mesh resolution must capture curvature at the operating wavelength.",
    "geometry.primitive.cylinder": "A solid defined by an axis, radius, and height. The axis direction and end-cap treatment are part of the model definition.",
    "geometry.primitive.plane": "An ideal planar sheet or surface. It has no volume unless a thickness is explicitly assigned.",
    "geometry.import": "Geometry brought in from a CAD or mesh file. Units, healing, tolerances, coordinate system, and watertightness must be checked before solving.",
    "material.electromagnetic.relative_permittivity": "Relative electric permittivity εr, generally frequency dependent and possibly complex. It controls electric energy storage and dielectric loss together with conductivity or loss tangent.",
    "material.electromagnetic.relative_permeability": "Relative magnetic permeability μr. It describes magnetic response relative to vacuum and may be tensor-valued or frequency dependent.",
    "material.electromagnetic.electric_conductivity": "Electric conductivity σ in siemens per metre. In a frequency-domain model it contributes conduction loss and is not interchangeable with εr.",
    "material.electromagnetic.loss_tangent": "Dielectric loss tangent tanδ, commonly the ratio of dissipative to stored electric response. Its convention and frequency must match the material data source.",
    "physics.electromagnetics": "The Maxwell electromagnetic physics interface, including electric and magnetic fields, sources, material response, and boundary conditions.",
    "formulation.frequency_domain": "A steady-state harmonic formulation at one or more discrete frequencies. A frequency sweep reuses or rebuilds solutions according to the solver and sweep type.",
    "formulation.time_domain": "A transient formulation that advances fields in time. A broadband spectrum may be derived from the recorded time signal; this is not the same as independently solving every frequency.",
    "formulation.eigenmode": "A source-free eigenproblem that finds resonant frequencies and field shapes subject to the model boundaries. It does not by itself provide driven S-parameters.",
    "formulation.characteristic_mode": "A weighted eigenvalue formulation that finds characteristic current modes at specified frequencies. Its modal eigenvalues and radiation properties differ from the resonant frequencies and field modes returned by an eigenfrequency solver.",
    "numerical_method.finite_element": "The finite-element method approximates fields with local basis functions on an unstructured or structured mesh and enforces the weak Maxwell equations.",
    "numerical_method.finite_difference_time_domain": "FDTD samples Maxwell curl equations on a spatial and temporal grid. Stability, dispersion, absorbing boundaries, and a sufficiently small time step control accuracy.",
    "numerical_method.method_of_moments": "MoM expands unknown currents or fields in basis functions and solves an integral equation, often reducing open-region radiation to surfaces or volumes.",
    "numerical_method.finite_integration": "FIT integrates Maxwell equations over dual spatial grids. It is commonly used for broadband time- or frequency-domain computational electromagnetics.",
    "numerical_method.transmission_line_matrix": "TLM represents the field problem as a network of transmission-line nodes and advances incident and scattered pulses.",
    "numerical_method.physical_optics": "Physical optics approximates induced currents on electrically large illuminated surfaces; it is not a full-wave substitute near strong coupling, edges, or resonances.",
    "numerical_method.multilevel_fast_multipole": "MLFMM accelerates long-range interactions in integral-equation solves through a multilevel spatial grouping and low-rank translation scheme.",
    "numerical_method.ray_tracing": "A geometric propagation approximation that follows rays through reflection, transmission, and diffraction rules instead of solving fields on a volumetric mesh.",
    "numerical_method.ray_tracing.sbr": "Shooting-and-bouncing rays launches rays from sources and traces repeated interactions with scene geometry. It is useful for electrically large propagation scenes.",
    "numerical_method.ray_tracing.path_solver": "A path solver enumerates propagation paths and evaluates their delay, phase, and attenuation under its declared interaction model.",
    "numerical_method.ray_tracing.uniform_theory_diffraction": "UTD supplies asymptotic diffraction contributions around edges and wedges where geometric optics alone has no path.",
    "workflow.project": "The persisted container that owns one or more designs, geometry, materials, setups, and result references.",
    "workflow.model": "The solver design or scene containing the physical objects and their assigned properties.",
    "workflow.study": "A declared computational question: formulation, sources, boundaries, frequency or time range, mesh controls, and requested outputs.",
    "workflow.setup": "The solver-specific analysis setup that turns a study into executable numerical settings. A mapped name alone does not create a valid setup.",
    "study.solution_type.modal_network": "A driven network formulation whose unknowns are modal fields and whose outputs can include port waves and S-parameters.",
    "study.solution_type.terminal_network": "A driven network formulation using terminal voltages and currents, useful where conductor terminals define the circuit ports.",
    "study.frequency": "The frequency axis for a frequency-domain study. Every frequency value needs units and a declared relationship to material data and mesh resolution.",
    "study.frequency.solve": "The primary frequency at which the adaptive or single-frequency solution is solved.",
    "study.frequency.start": "The lower bound of a requested frequency sweep, including its unit and whether the endpoint is included.",
    "study.frequency.stop": "The upper bound of a requested frequency sweep, including its unit and whether the endpoint is included.",
    "study.frequency.points": "The number of samples requested across a sweep. It specifies sampling density, not necessarily the number of independent field factorizations.",
    "study.frequency.step": "The frequency increment for a stepped sweep. It is mutually constrained with start, stop, and point count.",
    "study.sweep_type.discrete": "A sweep that evaluates the requested frequency points as separate full solutions or discrete interpolations according to the solver implementation.",
    "study.sweep_type.interpolating": "A sweep that solves selected anchor frequencies and interpolates a validated response across the requested band.",
    "study.sweep_type.fast": "A solver-specific accelerated sweep. Its validity depends on the declared interpolation or reduced-order assumptions and should be checked against anchor solutions.",
    "interface.port": "An excitation or observation interface where power, voltage, or current crosses a model boundary. Port type and mode definition determine what is measured.",
    "interface.port.wave": "A wave port representing a guided cross-section with one or more computed or declared propagation modes.",
    "interface.port.lumped": "A lumped port applying an explicitly oriented voltage or current across a finite integration line or surface; its placement and impedance matter.",
    "interface.port.floquet": "A periodic port that expands fields into spatial harmonics for a unit cell. It requires compatible periodic boundaries and scan or phase parameters.",
    "excitation.port_mode": "The selected mode, polarization, amplitude, phase, and reference impedance associated with a port excitation.",
    "excitation.plane_wave": "An incident plane wave defined by propagation direction, polarization, amplitude, phase, and often an oblique-incidence reference.",
    "excitation.current_source": "A prescribed electric current density or lumped current source with a defined region, direction, magnitude, and waveform.",
    "excitation.mode_source": "A source that injects a named eigenmode or guided field profile rather than a uniform voltage or current.",
    "excitation.frequency": "The frequency or time dependence assigned to a source. It must agree with the study formulation and material model.",
    "boundary.open": "An open or radiation boundary approximating an unbounded exterior. Its distance, curvature, and formulation affect reflected energy.",
    "boundary.perfect_electric_conductor": "PEC enforces zero tangential electric field and ideal reflection. It is an idealization of a perfect conductor.",
    "boundary.perfect_magnetic_conductor": "PMC enforces zero tangential magnetic field and ideal reflection. It is mainly a symmetry or theoretical boundary.",
    "boundary.periodic": "A boundary pairing that relates fields on opposite faces by a phase or periodicity condition. It is not a generic open boundary.",
    "boundary.impedance": "A surface relation between tangential electric and magnetic fields that models a specified impedance or thin lossy layer.",
    "domain.absorbing_layer": "A surrounding absorbing region, such as a PML, designed to attenuate outgoing waves with minimal reflection. Thickness and grading must resolve the incident field.",
    "device.transmitter": "A transmitting endpoint in a propagation scene, with position, orientation, antenna or array characteristics, and transmit-power normalization.",
    "device.receiver": "A receiving endpoint in a propagation scene, with position, orientation, and antenna or array characteristics used to evaluate received paths, channel responses, or power.",
    "sensor.field_monitor": "A requested field sample over a point, line, surface, or volume at declared frequencies or times.",
    "sensor.port_monitor": "A monitor that records port voltage, current, modal amplitudes, or power for network and balance calculations.",
    "sensor.frequency": "The frequency sample(s) at which a monitor stores a result; it is separate from the solve frequency unless the solver couples them.",
    "mesh.global_max_element_length": "A global upper bound on element or cell size. It is a starting control, not a proof that resonant or localized features are resolved.",
    "mesh.adaptive": "A solve-and-refine loop that uses an error or response-change criterion to refine the mesh until a declared condition is met.",
    "mesh.adaptive.minimum_passes": "The minimum number of adaptive passes before convergence can be declared.",
    "mesh.adaptive.maximum_passes": "The hard upper bound on adaptive passes. Reaching it is not evidence of convergence.",
    "mesh.adaptive.convergence_threshold": "The declared change or error threshold used to stop adaptive refinement; its precise metric is solver specific.",
    "propagation.maximum_reflections": "The maximum number of reflection interactions allowed in a ray or path calculation.",
    "propagation.maximum_diffractions": "The maximum number of diffraction interactions allowed in a ray or path calculation.",
    "propagation.maximum_transmissions": "The maximum number of transmission interactions allowed in a ray or path calculation.",
    "result.s_parameters": "Complex network scattering coefficients referenced to declared ports and impedances. They are not fields and do not replace field monitors.",
    "result.far_field": "Radiated field or power evaluated in the far zone, typically as a function of direction and frequency.",
    "result.near_field": "Electric or magnetic fields sampled near the device before a far-field transformation.",
    "result.realized_gain": "Gain including mismatch loss under the declared source and reference impedance convention.",
    "result.electric_field": "The complex or time-varying electric-field vector sampled in the requested region and coordinate system.",
    "result.channel_impulse_response": "A time-domain propagation response derived from the channel transfer function or a transient waveform under declared bandwidth assumptions.",
    "result.path_loss": "The attenuation between declared transmitter and receiver references, with the propagation and normalization convention recorded.",
    "result.received_power": "Power delivered to a receiver under its declared impedance, polarization, and link-budget convention.",
    "result.delay_spread": "A statistic of multipath arrival delays, whose definition and weighting must be recorded with the result.",
    "result.radio_map": "A spatial map of a declared propagation metric such as received power, path loss, or field strength.",
    "execution.build_model": "The model-construction step that creates geometry, materials, boundaries, ports, and study settings from a validated description.",
    "execution.solve": "The execution step that invokes the selected numerical engine. Translation and model construction do not prove that a solve ran.",
    "execution.export_results": "The result-extraction step that writes fields, network data, metadata, and evidence in a declared format.",
    "execution.cpu_cores": "The requested CPU parallelism for a solver job; memory bandwidth, licensing, and solver scaling can limit speedup.",
    "execution.gpu_acceleration": "A solver execution option that uses a supported GPU path. It is engine and device specific and must be verified by runtime evidence.",
    "circuit.filter": "A circuit or filter design object defined by topology, response targets, terminations, and frequency units.",
    "circuit.filter.filter_class": "The frequency-selectivity class of a filter, such as low-pass, high-pass, band-pass, band-stop, or diplexer.",
    "circuit.filter.response_type": "The mathematical approximation family used to synthesize a filter response, such as Butterworth, Chebyshev, elliptic, Bessel, Gaussian, or Legendre.",
    "circuit.filter.order": "The number of reactive poles or sections in the declared filter synthesis.",
    "circuit.filter.passband_ripple": "The allowed passband variation under the selected response convention.",
    "circuit.filter.center_frequency": "The center frequency of a band-centered filter, with explicit units.",
    "circuit.filter.bandwidth": "The declared passband width, with a clear absolute or fractional convention.",
    "circuit.filter.cutoff_frequency": "A passband edge or cutoff frequency under the selected filter response convention.",
    "circuit.filter.stopband_frequency": "A frequency at which stopband attenuation is required.",
    "circuit.filter.stopband_attenuation": "The required rejection at a declared stopband frequency or range.",
    "circuit.termination.source_impedance": "The source reference impedance used for excitation and network normalization.",
    "circuit.termination.load_impedance": "The load impedance used for delivered-power and network calculations.",
    "result.netlist": "A circuit connectivity description containing elements, nodes, values, and analysis metadata; it is not a 3D field solution.",
}


class MappingValidationError(ValueError):
    """Raised when a terminology mapping cannot be loaded safely."""


@dataclass(frozen=True)
class CanonicalConcept:
    id: str
    label: str
    parent: str = ""
    kind: str = "term"
    description: str = ""
    aliases: Tuple[str, ...] = ()
    replaced_by: str = ""
    source_urls: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TermMapping:
    canonical: str
    native: str
    aliases: Tuple[str, ...] = ()
    scope: str = ""
    physics: str = ""
    kind: str = "term"
    native_path: str = ""
    direction: str = "both"
    equivalence: str = "exact"
    preferred: bool = True
    since: str = ""
    until: str = ""
    notes: str = ""
    requires: Tuple[str, ...] = ()
    source_url: str = ""

    def permits_to_canonical(self) -> bool:
        return self.direction in {"both", "to_canonical"}

    def permits_from_canonical(self) -> bool:
        return self.direction in {"both", "from_canonical"}


@dataclass(frozen=True)
class SolverVocabulary:
    id: str
    name: str
    vendor: str
    product: str
    aliases: Tuple[str, ...]
    domains: Tuple[str, ...]
    methods: Tuple[str, ...]
    native_formats: Tuple[str, ...]
    product_versions: Tuple[str, ...]
    api_versions: Tuple[str, ...]
    version_policy: str
    docs_url: str
    schema_version: str
    mapping_version: str
    terms: Tuple[TermMapping, ...]
    source_path: str


@dataclass
class TerminologyResult:
    source: str
    target: str
    input: str
    status: str
    representation: str = "term"
    canonical_id: Optional[str] = None
    output: Optional[str] = None
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    alternatives: List[str] = field(default_factory=list)
    losses: List[Dict[str, Any]] = field(default_factory=list)
    round_trip_safe: bool = False
    source_mapping_version: str = ""
    target_mapping_version: str = ""
    source_product_version: str = ""
    target_product_version: str = ""
    selected_mapping: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize(value: Any) -> str:
    text = str(value or "").strip().casefold()
    text = re.sub(r"[\s_./\\:-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _search_text(value: Any) -> str:
    """Normalize discovery text without changing exact translation matching."""
    return re.sub(r"[\W_]+", " ", str(value or "").casefold()).strip()


def _search_score(query: str, primary: Sequence[str], secondary: Sequence[str]) -> int:
    """Rank native names/paths ahead of related definitions and context.

    Each query token must match; words may be reordered or spread over fields.
    Compact equality also recognizes punctuation variants such as S11/S(1,1).
    """
    direct = [_search_text(value) for value in primary if value]
    related = [_search_text(value) for value in secondary if value]
    compact_query = query.replace(" ", "")
    if query in direct:
        return 120
    if compact_query in {value.replace(" ", "") for value in direct}:
        return 115
    if any(value.startswith(query) for value in direct):
        return 100
    if any(query in value for value in direct):
        return 90
    tokens = query.split()

    def matches(values: Sequence[str]) -> bool:
        words = [word for value in values for word in value.split()]
        return all(any(word.startswith(token) for word in words) for token in tokens)

    if matches(direct):
        return 75
    if query in related:
        return 65
    if compact_query in {value.replace(" ", "") for value in related}:
        return 60
    if any(query in value for value in related):
        return 50
    if matches([*direct, *related]):
        return 35
    return 0


def _schema_major(value: Any, *, path: Path) -> int:
    text = str(value or "").strip()
    match = re.match(r"^(\d+)(?:\.\d+)*$", text)
    if not match:
        raise MappingValidationError(f"{path}: invalid schema_version {text!r}")
    major = int(match.group(1))
    if major != SUPPORTED_SCHEMA_MAJOR:
        raise MappingValidationError(
            f"{path}: unsupported terminology schema major {major}; supported major is {SUPPORTED_SCHEMA_MAJOR}"
        )
    return major


def _strings(value: Any) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(str(item) for item in value if str(item).strip())
    raise MappingValidationError(f"Expected string array, got {type(value).__name__}")


def _version_key(value: str) -> Tuple[int, ...]:
    numbers = re.findall(r"\d+", str(value or ""))
    parsed = [int(item) for item in numbers]
    while len(parsed) > 1 and parsed[-1] == 0:
        parsed.pop()
    return tuple(parsed) or (0,)


def _valid_version_text(value: str) -> bool:
    return bool(re.match(r"^[A-Za-z0-9][A-Za-z0-9 ._+\-]{0,63}$", str(value or "")))


def _version_allowed(term: TermMapping, version: Optional[str]) -> bool:
    if not version:
        return True
    current = _version_key(version)
    return (not term.since or current >= _version_key(term.since)) and (
        not term.until or current <= _version_key(term.until)
    )


def _requirements_met(term: TermMapping, context: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    if not term.requires:
        return True, []
    declared = {_normalize(item) for item in context.get("requirements", [])} if isinstance(context.get("requirements"), list) else set()
    unmet: List[str] = []
    for requirement in term.requires:
        if "=" in requirement:
            key, expected = requirement.split("=", 1)
            actual = context.get(key.strip())
            if _normalize(actual) != _normalize(expected):
                unmet.append(requirement)
        else:
            key = _normalize(requirement).replace(" ", "_")
            if not bool(context.get(key)) and _normalize(requirement) not in declared:
                unmet.append(requirement)
    return not unmet, unmet


def _context_score(term: TermMapping, context: Mapping[str, Any]) -> int:
    score = 0
    for field_name in ("scope", "physics", "kind"):
        requested = _normalize(context.get(field_name))
        actual = _normalize(getattr(term, field_name))
        if requested:
            if actual == requested:
                score += 4
            elif actual:
                score -= 8
    prefix = str(context.get("canonical_prefix") or "").strip()
    if prefix:
        score += 4 if term.canonical.startswith(prefix) else -8
    return score


def _target_context(context: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep source-native scope hints from accidentally filtering a target.

    Generic physics/kind hints may cross vocabularies. Native ownership scopes
    (for example HFSS ``analysis_setup`` versus COMSOL ``study``) may not.
    Callers can provide explicit ``target_scope``/``target_kind`` hints when a
    target has multiple representations for one canonical concept.
    """
    payload: Dict[str, Any] = {}
    for name in ("scope", "physics", "kind"):
        target_value = context.get(f"target_{name}")
        if target_value:
            payload[name] = target_value
        elif name in {"physics", "kind"} and context.get(name):
            payload[name] = context[name]
    if context.get("canonical_prefix"):
        payload["canonical_prefix"] = context["canonical_prefix"]
    return payload


class TerminologyRegistry:
    """Load canonical concepts and bidirectional per-solver TOML mappings.

    Mapping schema major versions are strict. Unknown fields and future minor
    versions remain loadable, allowing mappings to gain metadata without
    breaking older MetaClaw releases.
    """

    def __init__(self, mapping_dir: Path | str = DEFAULT_MAPPING_DIR):
        self.mapping_dir = Path(mapping_dir)
        self.ontology_version = ""
        self.concepts: Dict[str, CanonicalConcept] = {}
        self.solvers: Dict[str, SolverVocabulary] = {}
        self._solver_aliases: Dict[str, List[str]] = {}
        self.reload()

    def reload(self) -> None:
        self.concepts = self._load_ontology(self.mapping_dir / "canonical.toml")
        self.solvers = {}
        for path in sorted(self.mapping_dir.glob("*.toml")):
            if path.name == "canonical.toml":
                continue
            solver = self._load_solver(path)
            if solver.id in self.solvers:
                raise MappingValidationError(f"Duplicate solver id {solver.id!r}: {path}")
            self.solvers[solver.id] = solver
        self._solver_aliases = {}
        for solver in self.solvers.values():
            for alias in (solver.id, solver.name, solver.product, *solver.aliases):
                normalized = _normalize(alias)
                if normalized:
                    self._solver_aliases.setdefault(normalized, []).append(solver.id)

    def _load_toml(self, path: Path) -> Dict[str, Any]:
        if not path.is_file():
            raise MappingValidationError(f"Terminology mapping not found: {path}")
        try:
            with path.open("rb") as handle:
                data = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise MappingValidationError(f"Could not load {path}: {exc}") from exc
        _schema_major(data.get("schema_version"), path=path)
        return data

    def _load_ontology(self, path: Path) -> Dict[str, CanonicalConcept]:
        data = self._load_toml(path)
        ontology = data.get("ontology") if isinstance(data.get("ontology"), Mapping) else {}
        self.ontology_version = str(ontology.get("version") or "")
        concepts: Dict[str, CanonicalConcept] = {}
        for index, raw in enumerate(data.get("concepts", [])):
            if not isinstance(raw, Mapping):
                raise MappingValidationError(f"{path}: concepts[{index}] must be a table")
            concept_id = str(raw.get("id") or "").strip()
            if not concept_id or not re.match(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$", concept_id):
                raise MappingValidationError(f"{path}: invalid canonical concept id {concept_id!r}")
            if concept_id in concepts:
                raise MappingValidationError(f"{path}: duplicate canonical concept {concept_id!r}")
            label = str(raw.get("label") or concept_id)
            kind = str(raw.get("kind") or "term")
            description = str(raw.get("description") or CONCEPT_DEFINITIONS.get(concept_id) or (
                f"A canonical {kind} in the MetaClaw simulation vocabulary. Review its native mapping and scope before using it in a solver workflow."
            ))
            concepts[concept_id] = CanonicalConcept(
                id=concept_id,
                label=label,
                parent=str(raw.get("parent") or ""),
                kind=kind,
                description=description,
                aliases=_strings(raw.get("aliases")),
                replaced_by=str(raw.get("replaced_by") or ""),
                source_urls=_strings(raw.get("source_urls")),
            )
        for concept in concepts.values():
            if concept.parent and concept.parent not in concepts:
                raise MappingValidationError(f"{path}: concept {concept.id!r} has missing parent {concept.parent!r}")
            if concept.replaced_by and concept.replaced_by not in concepts:
                raise MappingValidationError(
                    f"{path}: concept {concept.id!r} has missing replacement {concept.replaced_by!r}"
                )
        return concepts

    def _load_solver(self, path: Path) -> SolverVocabulary:
        data = self._load_toml(path)
        solver = data.get("solver") if isinstance(data.get("solver"), Mapping) else {}
        solver_id = str(solver.get("id") or "").strip()
        if not solver_id:
            raise MappingValidationError(f"{path}: solver.id is required")
        mappings: List[TermMapping] = []
        for index, raw in enumerate(data.get("terms", [])):
            if not isinstance(raw, Mapping):
                raise MappingValidationError(f"{path}: terms[{index}] must be a table")
            canonical = str(raw.get("canonical") or "").strip()
            native = str(raw.get("native") or "").strip()
            if canonical not in self.concepts:
                raise MappingValidationError(f"{path}: unknown canonical concept {canonical!r}")
            if not native:
                raise MappingValidationError(f"{path}: terms[{index}].native is required")
            direction = str(raw.get("direction") or "both")
            equivalence = str(raw.get("equivalence") or "exact")
            if direction not in VALID_DIRECTIONS:
                raise MappingValidationError(f"{path}: invalid direction {direction!r}")
            if equivalence not in VALID_EQUIVALENCE:
                raise MappingValidationError(f"{path}: invalid equivalence {equivalence!r}")
            mappings.append(
                TermMapping(
                    canonical=canonical,
                    native=native,
                    aliases=_strings(raw.get("aliases")),
                    scope=str(raw.get("scope") or ""),
                    physics=str(raw.get("physics") or ""),
                    kind=str(raw.get("kind") or "term"),
                    native_path=str(raw.get("native_path") or ""),
                    direction=direction,
                    equivalence=equivalence,
                    preferred=bool(raw.get("preferred", True)),
                    since=str(raw.get("since") or ""),
                    until=str(raw.get("until") or ""),
                    notes=str(raw.get("notes") or ""),
                    requires=_strings(raw.get("requires")),
                    source_url=str(raw.get("source_url") or ""),
                )
            )
        return SolverVocabulary(
            id=solver_id,
            name=str(solver.get("name") or solver_id),
            vendor=str(solver.get("vendor") or ""),
            product=str(solver.get("product") or solver_id),
            aliases=_strings(solver.get("aliases")),
            domains=_strings(solver.get("domains")),
            methods=_strings(solver.get("methods")),
            native_formats=_strings(solver.get("native_formats")),
            product_versions=_strings(solver.get("product_versions")),
            api_versions=_strings(solver.get("api_versions")),
            version_policy=str(solver.get("version_policy") or "latest_compatible"),
            docs_url=str(solver.get("docs_url") or ""),
            schema_version=str(data.get("schema_version")),
            mapping_version=str(data.get("mapping_version") or "1.0.0"),
            terms=tuple(mappings),
            source_path=str(path),
        )

    def resolve_solver(self, reference: str, *, allow_canonical: bool = False) -> str:
        normalized = _normalize(reference)
        if allow_canonical and normalized in {"canonical", "simir", "metaclaw simir"}:
            return "canonical"
        candidates = sorted(set(self._solver_aliases.get(normalized, [])))
        if not candidates:
            raise KeyError(f"Unknown solver vocabulary {reference!r}")
        if len(candidates) > 1:
            raise KeyError(f"Ambiguous solver vocabulary {reference!r}; choose one of {candidates}")
        return candidates[0]

    def _validate_requested_version(self, solver_id: str, version: Optional[str]) -> None:
        if not version or solver_id == "canonical":
            return
        if not _valid_version_text(version):
            raise ValueError(f"Invalid product/API version {version!r}")
        solver = self.solvers[solver_id]
        if solver.version_policy != "documented_versions_only":
            return
        documented = {_normalize(item) for item in (*solver.product_versions, *solver.api_versions)}
        if documented and _normalize(version) not in documented:
            raise ValueError(
                f"Version {version!r} is not documented by the {solver_id} terminology profile; "
                f"choose one of {sorted((*solver.product_versions, *solver.api_versions))}"
            )

    def translate(
        self,
        term: str,
        *,
        source: str,
        target: str,
        context: Optional[Mapping[str, Any]] = None,
        source_version: Optional[str] = None,
        target_version: Optional[str] = None,
        strict: bool = True,
        representation: str = "term",
    ) -> TerminologyResult:
        if representation not in {"term", "config"}:
            raise ValueError("representation must be 'term' or 'config'")
        source_id = self.resolve_solver(source, allow_canonical=True)
        target_id = self.resolve_solver(target, allow_canonical=True)
        self._validate_requested_version(source_id, source_version)
        self._validate_requested_version(target_id, target_version)
        context = dict(context or {})
        canonical_candidates, source_terms = self._to_canonical(
            term, source_id, context=context, version=source_version, representation=representation
        )
        result = TerminologyResult(
            source=source_id,
            target=target_id,
            input=str(term),
            status="unmapped",
            representation=representation,
            source_mapping_version=(self.solvers[source_id].mapping_version if source_id != "canonical" else self.ontology_version),
            target_mapping_version=(self.solvers[target_id].mapping_version if target_id != "canonical" else self.ontology_version),
            source_product_version=str(source_version or ""),
            target_product_version=str(target_version or ""),
        )
        if not canonical_candidates:
            result.losses.append(
                {
                    "code": "unmapped_source_term",
                    "severity": "error" if strict else "warning",
                    "message": f"No canonical mapping exists for {term!r} in {source_id}.",
                }
            )
            if not strict:
                result.output = str(term)
            return result
        if len(canonical_candidates) > 1:
            result.status = "ambiguous"
            result.candidates = [self._concept_payload(item) for item in canonical_candidates]
            result.losses.append(
                {
                    "code": "ambiguous_source_term",
                    "severity": "error",
                    "message": "The source term has multiple meanings; add scope, physics, kind, or canonical_prefix context.",
                }
            )
            return result

        canonical_id = canonical_candidates[0]
        result.canonical_id = canonical_id
        if target_id == "canonical":
            result.output = canonical_id
            unmet = self._unmet_requirements(source_terms, context)
            result.status = "conditional" if unmet else (
                "exact" if all(item.equivalence == "exact" for item in source_terms) else "lossy"
            )
            result.round_trip_safe = not unmet and all(
                item.equivalence == "exact" and item.direction == "both" for item in source_terms
            )
            self._append_equivalence_losses(result, source_terms)
            self._append_requirement_losses(result, unmet)
            return result

        targets = self._from_canonical(
            canonical_id,
            target_id,
            context=_target_context(context),
            version=target_version,
        )
        if not targets:
            result.losses.append(
                {
                    "code": "unmapped_target_term",
                    "severity": "error" if strict else "warning",
                    "message": f"{target_id} has no representation for canonical concept {canonical_id!r}.",
                }
            )
            if not strict:
                result.output = canonical_id
            return result
        targets.sort(key=lambda item: (not item.preferred, item.equivalence != "exact", item.native.casefold()))
        selected = targets[0]
        selected_output = selected.native_path if representation == "config" and selected.native_path else selected.native
        result.output = selected_output
        result.selected_mapping = self._mapping_payload(selected)
        result.alternatives = sorted(
            {
                (item.native_path if representation == "config" and item.native_path else item.native)
                for item in targets[1:]
                if (item.native_path if representation == "config" and item.native_path else item.native) != selected_output
            }
        )
        all_terms = list(source_terms) + [selected]
        unmet = self._unmet_requirements(all_terms, context)
        result.status = "conditional" if unmet else (
            "exact" if all(item.equivalence == "exact" for item in all_terms) else "lossy"
        )
        result.round_trip_safe = (
            not unmet
            and
            selected.direction == "both"
            and all(item.direction == "both" for item in source_terms)
            and all(item.equivalence == "exact" for item in all_terms)
        )
        self._append_equivalence_losses(result, all_terms)
        self._append_requirement_losses(result, unmet)
        return result

    def _to_canonical(
        self,
        term: str,
        source_id: str,
        *,
        context: Mapping[str, Any],
        version: Optional[str],
        representation: str,
    ) -> Tuple[List[str], List[TermMapping]]:
        needle = _normalize(term)
        if source_id == "canonical":
            found = []
            for concept in self.concepts.values():
                if needle in {_normalize(concept.id), _normalize(concept.label), *(_normalize(a) for a in concept.aliases)}:
                    found.append(concept.replaced_by or concept.id)
            return sorted(set(found)), []
        matches = [
            item
            for item in self.solvers[source_id].terms
            if item.permits_to_canonical()
            and _version_allowed(item, version)
            and needle
            in {
                _normalize(item.native),
                *(_normalize(alias) for alias in item.aliases),
                *([_normalize(item.native_path)] if representation == "config" and item.native_path else []),
            }
        ]
        matches = self._best_context(matches, context)
        return sorted({item.canonical for item in matches}), matches

    def _from_canonical(
        self,
        canonical_id: str,
        target_id: str,
        *,
        context: Mapping[str, Any],
        version: Optional[str],
    ) -> List[TermMapping]:
        matches = [
            item
            for item in self.solvers[target_id].terms
            if item.canonical == canonical_id and item.permits_from_canonical() and _version_allowed(item, version)
        ]
        return self._best_context(matches, context)

    @staticmethod
    def _best_context(terms: Sequence[TermMapping], context: Mapping[str, Any]) -> List[TermMapping]:
        if not terms or not context:
            return list(terms)
        scored = [(item, _context_score(item, context)) for item in terms]
        best = max(score for _, score in scored)
        return [item for item, score in scored if score == best and score >= 0]

    def _concept_payload(self, concept_id: str) -> Dict[str, Any]:
        concept = self.concepts[concept_id]
        return {
            "id": concept.id,
            "label": concept.label,
            "parent": concept.parent,
            "kind": concept.kind,
            "description": concept.description,
            "aliases": list(concept.aliases),
            "replaced_by": concept.replaced_by,
            "source_urls": list(concept.source_urls),
        }

    @staticmethod
    def _mapping_payload(term: TermMapping) -> Dict[str, Any]:
        return {
            "canonical": term.canonical,
            "native": term.native,
            "native_path": term.native_path,
            "aliases": list(term.aliases),
            "scope": term.scope,
            "physics": term.physics,
            "kind": term.kind,
            "direction": term.direction,
            "equivalence": term.equivalence,
            "preferred": term.preferred,
            "notes": term.notes,
            "source_url": term.source_url,
            "requires": list(term.requires),
            "since": term.since,
            "until": term.until,
        }

    @staticmethod
    def _unmet_requirements(terms: Iterable[TermMapping], context: Mapping[str, Any]) -> List[str]:
        unmet: List[str] = []
        for item in terms:
            _, missing = _requirements_met(item, context)
            for requirement in missing:
                if requirement not in unmet:
                    unmet.append(requirement)
        return unmet

    @staticmethod
    def _append_requirement_losses(result: TerminologyResult, unmet: Sequence[str]) -> None:
        if unmet:
            result.losses.append(
                {
                    "code": "unmet_mapping_requirements",
                    "severity": "error",
                    "message": "The mapping is conditional on additional context.",
                    "requirements": list(unmet),
                }
            )

    @staticmethod
    def _append_equivalence_losses(result: TerminologyResult, terms: Iterable[TermMapping]) -> None:
        for item in terms:
            if item.equivalence != "exact":
                result.losses.append(
                    {
                        "code": f"{item.equivalence}_mapping",
                        "severity": "warning",
                        "message": item.notes or f"Mapping to {item.canonical} is {item.equivalence} rather than exact.",
                    }
                )

    def translate_config(
        self,
        config: Mapping[str, Any],
        *,
        source: str,
        target: str,
        context: Optional[Mapping[str, Any]] = None,
        source_version: Optional[str] = None,
        target_version: Optional[str] = None,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """Translate config paths into a flat dotted-key representation.

        Nested input objects and already-flat dotted keys are accepted. Output
        is always a flat mapping so API/member paths such as
        ``setup.props.Frequency`` remain unambiguous and reversible without
        guessing whether dots denote object nesting or a native API token.
        Values, lists, and opaque vendor payloads are preserved verbatim.
        """
        if not isinstance(config, Mapping):
            raise ValueError("config must be an object mapping paths to values")
        source_id = self.resolve_solver(source, allow_canonical=True)
        target_id = self.resolve_solver(target, allow_canonical=True)
        self._validate_requested_version(source_id, source_version)
        self._validate_requested_version(target_id, target_version)
        translated_count = 0
        reports: List[Dict[str, Any]] = []

        leaves: List[Tuple[Tuple[str, ...], Any]] = []

        def flatten(value: Any, segments: Tuple[str, ...]) -> None:
            if isinstance(value, Mapping) and value:
                for raw_key, raw_value in value.items():
                    flatten(raw_value, (*segments, str(raw_key)))
                return
            leaves.append((segments, value))

        flatten(config, ())
        translated: Dict[str, Any] = {}
        for segments, value in leaves:
            if not segments:
                continue
            chosen: Optional[TerminologyResult] = None
            chosen_index = 0
            attempted: List[TerminologyResult] = []
            for index in range(len(segments)):
                candidate = ".".join(segments[index:])
                report = self.translate(
                    candidate,
                    source=source_id,
                    target=target_id,
                    context=context,
                    source_version=source_version,
                    target_version=target_version,
                    strict=strict,
                    representation="config",
                )
                attempted.append(report)
                if report.status in {"exact", "lossy", "conditional", "ambiguous"}:
                    chosen = report
                    chosen_index = index
                    break
            report = chosen or attempted[0]
            source_path = ".".join(segments)
            if chosen is not None and chosen_index > 0:
                if report.status == "exact":
                    report.status = "lossy"
                    report.round_trip_safe = False
                report.losses.append(
                    {
                        "code": "opaque_config_prefix_preserved",
                        "severity": "warning",
                        "message": "An unmapped parent config path was preserved around a mapped suffix.",
                        "prefix": ".".join(segments[:chosen_index]),
                    }
                )
            translated_suffix = report.output if report.output is not None else ".".join(segments[chosen_index:])
            translated_key = ".".join((*segments[:chosen_index], translated_suffix))
            reports.append({"path": source_path, **report.to_dict()})
            if translated_key in translated:
                raise ValueError(
                    f"Config path collision: multiple source paths map to {translated_key!r}"
                )
            translated[translated_key] = value
            if report.status in {"exact", "lossy"}:
                translated_count += 1

        unresolved = [item for item in reports if item["status"] in {"unmapped", "ambiguous", "conditional"}]
        return {
            "success": not unresolved if strict else True,
            "source": source_id,
            "target": target_id,
            "source_product_version": str(source_version or ""),
            "target_product_version": str(target_version or ""),
            "path_contract": "flattened_dotted_keys",
            "config": translated,
            "translated_key_count": translated_count,
            "reports": reports,
            "unresolved_count": len(unresolved),
        }

    def catalog(self, *, include_terms: bool = False) -> Dict[str, Any]:
        children: Dict[str, List[str]] = {}
        for concept in self.concepts.values():
            children.setdefault(concept.parent, []).append(concept.id)

        def node(concept_id: str) -> Dict[str, Any]:
            payload = self._concept_payload(concept_id)
            payload["children"] = [node(child) for child in sorted(children.get(concept_id, []))]
            return payload

        solvers = []
        for solver in sorted(self.solvers.values(), key=lambda item: item.id):
            payload: Dict[str, Any] = {
                "id": solver.id,
                "name": solver.name,
                "vendor": solver.vendor,
                "product": solver.product,
                "aliases": list(solver.aliases),
                "domains": list(solver.domains),
                "methods": list(solver.methods),
                "native_formats": list(solver.native_formats),
                "product_versions": list(solver.product_versions),
                "api_versions": list(solver.api_versions),
                "version_policy": solver.version_policy,
                "docs_url": solver.docs_url,
                "mapping_version": solver.mapping_version,
                "term_count": len(solver.terms),
            }
            if include_terms:
                payload["terms"] = [asdict(item) for item in solver.terms]
            solvers.append(payload)
        return {
            "schema_version": f"{SUPPORTED_SCHEMA_MAJOR}.0",
            "ontology_version": self.ontology_version,
            "canonical_concept_count": len(self.concepts),
            "solver_count": len(self.solvers),
            "hierarchy": [node(item) for item in sorted(children.get("", []))],
            "solvers": solvers,
        }

    def list_profiles(self) -> List[Dict[str, Any]]:
        """Return available engineer terminology profiles (canonical plus all solver vocabularies)."""
        profiles: List[Dict[str, Any]] = [
            {
                "id": "canonical",
                "label": "Canonical (MetaHz SimIR)",
                "vendor": "MetaHz",
                "product": "MetaClaw SimIR",
                "is_canonical": True,
                "mapped_concept_count": len(self.concepts),
                "term_count": len(self.concepts),
            }
        ]
        for solver in sorted(self.solvers.values(), key=lambda item: item.id):
            mapped_concepts = {item.canonical for item in solver.terms}
            profiles.append(
                {
                    "id": solver.id,
                    "label": solver.name,
                    "vendor": solver.vendor,
                    "product": solver.product,
                    "is_canonical": False,
                    "mapped_concept_count": len(mapped_concepts),
                    "term_count": len(solver.terms),
                }
            )
        return profiles

    def profile_view(
        self,
        profile: str = "canonical",
        *,
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Project the canonical ontology into an engineer's chosen solver terminology profile."""
        profile_id = self.resolve_solver(profile, allow_canonical=True)
        self._validate_requested_version(profile_id, version)
        solver = self.solvers.get(profile_id)
        by_concept: Dict[str, List[TermMapping]] = {}
        if solver is not None:
            for item in solver.terms:
                if _version_allowed(item, version):
                    by_concept.setdefault(item.canonical, []).append(item)

        equivalence_rank = {
            "exact": 0,
            "narrower": 1,
            "approximate": 2,
            "broader": 3,
            "conditional": 4,
            "lossy": 5,
        }
        concepts_out: List[Dict[str, Any]] = []
        mapped_count = 0
        for concept_id, concept in sorted(self.concepts.items()):
            category = concept_id.split(".", 1)[0]
            if profile_id == "canonical":
                mapped_count += 1
                concepts_out.append(
                    {
                        "canonical_id": concept.id,
                        "canonical_label": concept.label,
                        "category": category,
                        "kind": concept.kind,
                        "description": concept.description,
                        "status": "canonical",
                        "display_term": concept.label,
                        "native_path": concept.id,
                        "equivalence": "exact",
                        "notes": "",
                        "mappings": [],
                    }
                )
                continue
            candidates = sorted(
                by_concept.get(concept_id, []),
                key=lambda item: (
                    not item.permits_from_canonical(),
                    not item.preferred,
                    equivalence_rank.get(item.equivalence, 99),
                    item.native,
                ),
            )
            primary = candidates[0] if candidates else None
            if primary is not None:
                mapped_count += 1
            concepts_out.append(
                {
                    "canonical_id": concept.id,
                    "canonical_label": concept.label,
                    "category": category,
                    "kind": concept.kind,
                    "description": concept.description,
                    "status": primary.equivalence if primary is not None else "unmapped",
                    "display_term": primary.native if primary is not None else concept.label,
                    "native_path": primary.native_path if primary is not None else "",
                    "equivalence": primary.equivalence if primary is not None else "unmapped",
                    "notes": primary.notes if primary is not None else "",
                    "mappings": [self._mapping_payload(item) for item in candidates],
                }
            )
        return {
            "profile_id": profile_id,
            "profile_label": "Canonical (MetaHz SimIR)" if profile_id == "canonical" else solver.name if solver else profile_id,
            "version": str(version or ""),
            "ontology_version": self.ontology_version,
            "total_concepts": len(self.concepts),
            "mapped_concept_count": mapped_count,
            "concepts": concepts_out,
        }

    def verify_pair(
        self,
        source: str,
        target: str,
        *,
        source_version: Optional[str] = None,
        target_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify semantic coverage and canonical round trips for two vocabularies.

        This verifies terminology/config representation only. It deliberately
        does not claim that an executable solver adapter exists.
        """
        source_id = self.resolve_solver(source, allow_canonical=True)
        target_id = self.resolve_solver(target, allow_canonical=True)
        self._validate_requested_version(source_id, source_version)
        self._validate_requested_version(target_id, target_version)

        source_records: List[Tuple[str, str, str, Dict[str, Any]]] = []
        if source_id == "canonical":
            for concept in sorted(self.concepts.values(), key=lambda item: item.id):
                if concept.kind == "group":
                    continue
                source_records.extend(
                    [
                        (concept.id, concept.id, "term", {}),
                        (concept.id, concept.id, "config", {}),
                    ]
                )
        else:
            seen = set()
            for item in self.solvers[source_id].terms:
                if not item.permits_to_canonical() or not _version_allowed(item, source_version):
                    continue
                context = {key: value for key, value in {
                    "scope": item.scope,
                    "physics": item.physics,
                    "kind": item.kind,
                    "requirements": [value for value in item.requires if "=" not in value],
                }.items() if value}
                for requirement in item.requires:
                    if "=" in requirement:
                        key, expected = requirement.split("=", 1)
                        context[key.strip()] = expected.strip()
                for representation, source_term in (
                    ("term", item.native),
                    ("config", item.native_path or item.native),
                ):
                    marker = (item.canonical, source_term, representation, tuple(sorted((k, str(v)) for k, v in context.items())))
                    if marker in seen:
                        continue
                    seen.add(marker)
                    source_records.append((item.canonical, source_term, representation, context))

        rows: List[Dict[str, Any]] = []
        count_keys = ("exact", "lossy", "conditional", "unmapped", "ambiguous")
        counts = {key: 0 for key in (*count_keys, "round_trip_safe")}
        representation_counts = {
            name: {key: 0 for key in (*count_keys, "round_trip_safe")}
            for name in ("term", "config")
        }
        for expected_canonical, source_term, representation, context in source_records:
            forward = self.translate(
                source_term,
                source=source_id,
                target=target_id,
                context=context,
                source_version=source_version,
                target_version=target_version,
                representation=representation,
            )
            round_trip_canonical = False
            backward: Optional[TerminologyResult] = None
            if forward.output is not None and forward.status in {"exact", "lossy"}:
                selected = forward.selected_mapping
                backward_context = {
                    key: selected.get(key)
                    for key in ("scope", "physics", "kind")
                    if selected.get(key)
                }
                if selected.get("requires"):
                    plain_requirements = []
                    for requirement in selected["requires"]:
                        if "=" in requirement:
                            key, expected = requirement.split("=", 1)
                            backward_context[key.strip()] = expected.strip()
                        else:
                            plain_requirements.append(requirement)
                    if plain_requirements:
                        backward_context["requirements"] = plain_requirements
                backward = self.translate(
                    forward.output,
                    source=target_id,
                    target="canonical",
                    context=backward_context,
                    source_version=target_version,
                    representation=representation,
                )
                round_trip_canonical = backward.canonical_id == expected_canonical
            counts[forward.status] = counts.get(forward.status, 0) + 1
            representation_counts[representation][forward.status] = (
                representation_counts[representation].get(forward.status, 0) + 1
            )
            safe = bool(forward.round_trip_safe and round_trip_canonical)
            if safe:
                counts["round_trip_safe"] += 1
                representation_counts[representation]["round_trip_safe"] += 1
            rows.append(
                {
                    "canonical_id": expected_canonical,
                    "representation": representation,
                    "source_term": source_term,
                    "target_term": forward.output,
                    "status": forward.status,
                    "round_trip_canonical": round_trip_canonical,
                    "round_trip_safe": safe,
                    "losses": forward.losses,
                    "backward_status": backward.status if backward else None,
                }
            )
        mapped = counts["exact"] + counts["lossy"]
        total = len(rows)
        return {
            "success": not any(counts[key] for key in ("ambiguous", "unmapped", "conditional")),
            "verification_scope": "terminology_and_config_representations_only",
            "solver_execution_verified": False,
            "source": source_id,
            "target": target_id,
            "source_version": source_version,
            "target_version": target_version,
            "total_source_representations": total,
            "mapped_count": mapped,
            "coverage_ratio": (mapped / total if total else 1.0),
            "counts": counts,
            "representation_counts": representation_counts,
            "rows": rows,
        }

    def search(self, query: str, *, solver: Optional[str] = None, limit: int = 25) -> List[Dict[str, Any]]:
        needle = _search_text(query)
        if not needle:
            return []
        selected_solver = self.resolve_solver(solver, allow_canonical=True) if solver else None
        solver_ids = (
            [] if selected_solver == "canonical"
            else [selected_solver] if selected_solver else sorted(self.solvers)
        )
        results: List[Tuple[int, Dict[str, Any]]] = []
        for concept in self.concepts.values():
            score = _search_score(
                needle,
                [concept.id, concept.label, *concept.aliases],
                [concept.description, concept.parent, concept.kind],
            )
            if score:
                results.append((score, {"source": "canonical", **self._concept_payload(concept.id)}))
        for solver_id in solver_ids:
            for item in self.solvers[solver_id].terms:
                concept = self.concepts[item.canonical]
                score = _search_score(
                    needle,
                    [item.native, item.native_path, *item.aliases],
                    [
                        concept.id, concept.label, *concept.aliases, concept.description,
                        item.scope, item.physics, item.kind, item.notes,
                    ],
                )
                if score:
                    results.append(
                        (
                            score,
                            {
                                "source": solver_id,
                                "canonical_id": item.canonical,
                                "canonical_label": concept.label,
                                "description": concept.description,
                                **self._mapping_payload(item),
                            },
                        )
                    )
        results.sort(key=lambda item: (
            -item[0], item[1]["source"] != "canonical", item[1]["source"],
            item[1].get("id", item[1].get("canonical_id", "")),
            item[1].get("native", ""), item[1].get("scope", ""),
        ))
        return [payload for _, payload in results[: max(1, min(int(limit), 100))]]


_DEFAULT_REGISTRY_LOCK = RLock()
_DEFAULT_REGISTRY: Optional[TerminologyRegistry] = None
_DEFAULT_REGISTRY_FINGERPRINT: Tuple[Tuple[str, int, int], ...] = ()


def _mapping_fingerprint(mapping_dir: Path) -> Tuple[Tuple[str, int, int], ...]:
    records = []
    for path in sorted(mapping_dir.glob("*.toml")):
        stat = path.stat()
        records.append((path.name, stat.st_mtime_ns, stat.st_size))
    return tuple(records)


def get_default_registry() -> TerminologyRegistry:
    """Return an immutable registry snapshot, atomically refreshing on TOML changes."""
    global _DEFAULT_REGISTRY, _DEFAULT_REGISTRY_FINGERPRINT
    fingerprint = _mapping_fingerprint(DEFAULT_MAPPING_DIR)
    with _DEFAULT_REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is None or fingerprint != _DEFAULT_REGISTRY_FINGERPRINT:
            replacement = TerminologyRegistry(DEFAULT_MAPPING_DIR)
            _DEFAULT_REGISTRY = replacement
            _DEFAULT_REGISTRY_FINGERPRINT = fingerprint
        return _DEFAULT_REGISTRY
