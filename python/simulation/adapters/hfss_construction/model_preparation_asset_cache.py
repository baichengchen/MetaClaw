"""Optional owned-Desktop cache of untransformed native imported reference CAD.

No Desktop, license, solve or analysis is created here. A controller supplies a
distinct empty support project/design in its already owned v242 session. The
active adapter performs every cold import. Warm use is the documented native
Copy/Paste operation, followed by complete inventory/component verification.
The adapter still assigns the target material and the geometry owner still
applies the exact assembly transform and performs all ordinary readbacks.

This cache is support geometry, never an additional physical condition. Its
admission is software-tested only until a separately bounded native pilot shows
correctness and a useful cold-import versus copy cost on this workstation.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence
from weakref import WeakValueDictionary

from .model_preparation_geometry import (_native_inventory, _observe_object, _components,
                                         _match_source_components, source_stl_summary, _bool)


SCHEMA = "metaclaw.hfss_native_imported_asset_cache/1"
IDENTITY = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
_OWNERS = WeakValueDictionary()
MAX_ALIAS_RESIDENTS = 16
MAX_ALIAS_BYTES = 256*1024**2
ALIAS_BUFFER_BYTES = 1024**2
SOURCE_GEOMETRY_INVARIANTS = ("format", "length_unit", "source_bounds_mm", "expected_connected_solids",
    "expected_volume_mm3", "bounds_tolerance_mm", "volume_relative_tolerance", "expected_native_object_count",
    "native_type_required")
NATIVE_REFERENCE_BOUNDS_TOLERANCE_MM=1e-4
NATIVE_REFERENCE_VOLUME_RELATIVE_TOLERANCE=1e-7
NATIVE_REFERENCE_VOLUME_ABSOLUTE_TOLERANCE_MM3=1e-8


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError("HFSS imported-asset cache: "+reason)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _same_bounds(a, b, tolerance=1e-4):
    return len(a) == len(b) == 2 and all(len(row) == 3 for row in [*a, *b]) and all(
        math.isfinite(float(x)) and math.isfinite(float(y)) and abs(x-y) <= tolerance
        for first, second in zip(a, b) for x, y in zip(first, second))


def _compare_native_components(reference,observed,*,phase):
    """Match every native CAD component with the existing copy tolerances."""
    evidence={"schema":"metaclaw.hfss-cache-native-component-comparison/1","phase":phase,"verified":False,
        "source_coordinate_only":True,"bounds_tolerance_mm":NATIVE_REFERENCE_BOUNDS_TOLERANCE_MM,
        "volume_relative_tolerance":NATIVE_REFERENCE_VOLUME_RELATIVE_TOLERANCE,
        "absolute_volume_tolerance_mm3":NATIVE_REFERENCE_VOLUME_ABSOLUTE_TOLERANCE_MM3,
        "reference_components":deepcopy(reference),"observed_components":deepcopy(observed)}
    try:
        _require(len(reference)==len(observed) and 0<len(reference) and len(reference)**2<=1_000_000,
                 "native reference connected-volume roster differs or exceeds matching policy")
        candidates=[]
        for prior in reference:
            _require(type(prior.get("volume_mm3")) in (int,float) and math.isfinite(prior["volume_mm3"]) and prior["volume_mm3"]>0,
                     "positive native reference component volume required")
            candidates.append([index for index,actual in enumerate(observed)
                if type(actual.get("volume_mm3")) in (int,float) and math.isfinite(actual["volume_mm3"])
                and actual["volume_mm3"]>0
                and _same_bounds(prior["bounds_mm"],actual["bounds_mm"],NATIVE_REFERENCE_BOUNDS_TOLERANCE_MM)
                and math.isclose(prior["volume_mm3"],actual["volume_mm3"],rel_tol=NATIVE_REFERENCE_VOLUME_RELATIVE_TOLERANCE,
                                 abs_tol=NATIVE_REFERENCE_VOLUME_ABSOLUTE_TOLERANCE_MM3)])
        targets,sources={},{}
        for start in range(len(reference)):
            queue,seen,previous,free=[start],{start},{},None
            while queue and free is None:
                current=queue.pop(0)
                for target in candidates[current]:
                    if target in previous:continue
                    previous[target]=current
                    matched=targets.get(target)
                    if matched is None:free=target;break
                    if matched not in seen:seen.add(matched);queue.append(matched)
            _require(free is not None,"native reference connected-volume multiset differs in component bounds/volumes")
            while free is not None:
                current=previous[free]
                old=sources.get(current)
                targets[free],sources[current]=current,free
                free=old
        evidence["verified"]=True
        evidence["matches"]=[{"reference_component_name":prior["object_name"],
            "observed_component_name":observed[sources[index]]["object_name"],
            "reference_volume_mm3":prior["volume_mm3"],"observed_volume_mm3":observed[sources[index]]["volume_mm3"],
            "reference_bounds_mm":deepcopy(prior["bounds_mm"]),"observed_bounds_mm":deepcopy(observed[sources[index]]["bounds_mm"])}
            for index,prior in enumerate(reference)]
        return evidence
    except Exception as error:
        evidence["error"]=str(error)
        error.hfss_cache_native_component_diagnostic=evidence
        raise


def _file_identity(path: Path) -> tuple:
    from .batch_worker import no_reparse
    no_reparse(path)
    _require(path.is_absolute() and path.is_file(), "a bound absolute regular snapshot CAD file is required")
    info = path.stat()
    _require(info.st_size > 0, "empty source geometry cannot be cached")
    return str(path.resolve()), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _compare_bytes(requested: Path, resident: Path, *, requested_identity: tuple, resident_identity: tuple) -> dict:
    """Compare every byte before admitting an alias; preserve both identities."""
    _require(0 < requested_identity[3] == resident_identity[3] <= MAX_ALIAS_BYTES,
             "bounded equal-length resident files required for exact byte comparison")
    _require(_file_identity(requested) == requested_identity and _file_identity(resident) == resident_identity,
             "source identity changed before exact byte comparison")
    compared, read_bytes, equal = 0, 0, True
    with requested.open("rb") as incoming, resident.open("rb") as cached:
        while True:
            first, second = incoming.read(ALIAS_BUFFER_BYTES), cached.read(ALIAS_BUFFER_BYTES)
            read_bytes += len(first)+len(second)
            if first != second:
                equal = False
                break
            compared += len(first)
            if not first:
                break
    _require(_file_identity(requested) == requested_identity and _file_identity(resident) == resident_identity,
             "source identity changed during exact byte comparison")
    _require(not equal or compared == requested_identity[3], "complete source byte comparison was not established")
    return {"method": "complete_streamed_byte_comparison", "verified": equal,
            "comparison_complete": equal, "compared_equal_bytes_per_file": compared,
            "stream_bytes_read": read_bytes, "buffer_bytes": ALIAS_BUFFER_BYTES,
            "requested_source_path": str(requested), "resident_source_path": str(resident),
            "requested_file_identity": list(requested_identity), "resident_file_identity": list(resident_identity)}


def reuse_plan(cases: Sequence[Mapping[str, Any]], *, asset_paths: Mapping[str, str] | None = None) -> dict:
    """Count exact repeated source paths; this is not a speedup measurement."""
    references = OrderedDict()
    for case in cases:
        for asset in case.get("geometry_assets", []):
            original = asset["path"]
            path = str(Path((asset_paths or {}).get(original, original)).absolute())
            key = os.path.normcase(path)
            row = references.setdefault(key, {"snapshot_path": path, "reference_count": 0, "model_ids": [], "material_roles": []})
            row["reference_count"] += 1
            if case["model_id"] not in row["model_ids"]:
                row["model_ids"].append(case["model_id"])
            if asset["material_role"] not in row["material_roles"]:
                row["material_roles"].append(asset["material_role"])
    total = sum(row["reference_count"] for row in references.values())
    return {"schema": SCHEMA, "source_asset_count": len(references), "target_instance_count": total,
            "maximum_avoidable_repeated_imports_without_eviction": total-len(references),
            "repeated_assets": [row for row in references.values() if row["reference_count"] > 1],
            "native_speedup_measured": False, "native_model_verified": False,
            "interpretation": "upper source-reuse opportunity only; support creation, cold import, verification and Copy/Paste costs are unmeasured"}


def _owned_process(lease):
    from .batch_worker import owned_process
    import psutil
    process = owned_process(psutil, lease)
    _require(Path(process.exe()).resolve() == Path("C:/Program Files/AnsysEM/v242/Win64/ansysedt.exe").resolve(),
             "only the exact owned v242 native executable is admitted")
    _require(os.getpid() in [parent.pid for parent in process.parents()], "native Desktop must descend from this controller")
    return process


def _commitment(lease) -> int:
    process = _owned_process(lease)
    value = getattr(process.memory_info(), "private", None)
    _require(type(value) is int and value >= 0, "Windows native private committed bytes are unavailable; RSS is not a substitute")
    return value


def _context(app):
    desktop = app.desktop_class
    return {"pid": desktop.aedt_process_id, "port": desktop.port, "version": str(desktop.aedt_version_id),
            "grpc": desktop.is_grpc_api, "project": str(app.oproject.GetName()), "design": str(app.odesign.GetName())}


class NativeImportedAssetCache:
    """One explicit support design, one controller thread and one owned Desktop.

    ``asset_contracts`` maps exact staged paths to canonical asset declarations.
    Memory admission observes the whole native process's *current private
    commitment*, including target designs. The outer controller's existing
    Windows Job remains the enforcing aggregate ceiling. This cache cannot
    measure or promise a cache-only memory reduction after native deletion.
    Different-path reuse requires explicit ``permit_byte_identical_aliases``
    and a complete bounded byte comparison; target roles and transforms never
    participate in source aliasing and remain the authoritative adapter's work.
    Explicit target-component deferral applies only to STL preparation whose
    saved-project readback must match the exact original source components.
    Cold source proofs and non-STL native-reference component checks remain full.
    """
    def __init__(self, support_hfss: Any, *, backend: Any, owned_session: Mapping[str, Any],
                 asset_contracts: Mapping[str, Mapping[str, Any]], max_assets: int = 8,
                 max_native_objects: int = 128, max_committed_bytes: int = 48*1024**3,
                 permit_byte_identical_aliases: bool = False, failed_source_checkpoint_path=None,
                 defer_target_component_verification: bool = False, component_probe_strategy="clipboard_clone",
                 point_coincidence_tolerance=None, native_model_extent=None, source_capture_path=None,
                 extent_owned_run_root=None):
        _require(type(permit_byte_identical_aliases) is bool, "exact-byte alias selection requires an explicit boolean")
        _require(type(defer_target_component_verification) is bool, "target connectivity deferral requires an explicit boolean")
        _require(type(component_probe_strategy) is str and component_probe_strategy in
                 {"clipboard_clone", "native_duplicate_translate"}, "unsupported native component probe strategy")
        _require(point_coincidence_tolerance is None or
                 (type(point_coincidence_tolerance) is float and point_coincidence_tolerance == 1e-9),
                 "only the explicit diagnostic raw point-coincidence tolerance1e-9 is supported")
        _require(native_model_extent is None or type(native_model_extent) is int and native_model_extent==100,
                 "only the explicit native model extent100 diagnostic is supported")
        _require(native_model_extent is None or point_coincidence_tolerance is None and component_probe_strategy=="clipboard_clone",
                 "extent100 cannot mix a raw tolerance override or native duplicate probes")
        _require((source_capture_path is None) == (native_model_extent is None) or
                 (native_model_extent==100 and source_capture_path is None and extent_owned_run_root is not None),
                 "extent100 requires one explicit full source-coordinate capture path")
        self.extent_owned_run_root=None
        if extent_owned_run_root is not None:
            from .batch_worker import no_reparse
            owned_root=no_reparse(Path(extent_owned_run_root))
            _require(native_model_extent==100 and source_capture_path is None and owned_root.is_absolute() and owned_root.is_dir(),
                     "current-project extent saves require an explicit existing mutable owned root")
            self.extent_owned_run_root=owned_root.resolve(strict=True)
        for value, upper, name in ((max_assets, 64, "asset count"), (max_native_objects, 4096, "native object count"),
                                   (max_committed_bytes, 128*1024**3, "private committed-memory budget")):
            _require(type(value) is int and 0 < value <= upper, "bounded positive "+name+" required")
        _require(not permit_byte_identical_aliases or max_assets <= MAX_ALIAS_RESIDENTS,
                 "exact-byte alias mode admits at most 16 resident entries")
        self.support = support_hfss
        self.failed_source_checkpoint_path=None
        if failed_source_checkpoint_path is not None:
            from .batch_worker import no_reparse
            path=Path(failed_source_checkpoint_path)
            _require(path.is_absolute() and path.suffix.casefold()==".aedt" and not path.exists(),
                     "failed-source checkpoint must be a fresh absolute .aedt path")
            self.failed_source_checkpoint_path=no_reparse(path)
        self.backend = backend
        self.lease = dict(owned_session)
        self.context = _context(support_hfss)
        self.owner_thread = threading.get_ident()
        self.owner_key = (self.context["pid"], self.context["port"], self.lease.get("creation_time"))
        _require(self.owner_key not in _OWNERS, "one controller-owned imported-asset cache per Desktop is allowed")
        self._lock = threading.RLock()
        self.entries = OrderedDict()
        self.contracts = {os.path.normcase(str(Path(path).resolve())): deepcopy(dict(value)) for path, value in asset_contracts.items()}
        self.permit_byte_identical_aliases = permit_byte_identical_aliases
        self.defer_target_component_verification = defer_target_component_verification
        self.component_probe_strategy = component_probe_strategy
        self.point_coincidence_tolerance = point_coincidence_tolerance
        self.native_model_extent = native_model_extent
        self.source_capture_path = None
        if source_capture_path is not None:
            from .batch_worker import no_reparse
            capture=Path(source_capture_path)
            _require(capture.is_absolute() and capture.suffix==".jsonl" and not capture.exists(),
                     "source coordinate capture requires a fresh absolute .jsonl path")
            self.source_capture_path=no_reparse(capture)
        self._extent_sequence=0
        self.extent_observations=[]
        self.source_native_coordinate_capture=None
        self.actual_source_extent_observation=None
        self.source_capture_error=None
        self.source_extent_error=None
        self.requested_identities = {}
        self.max_assets, self.max_objects, self.max_commitment = max_assets, max_native_objects, max_committed_bytes
        self.closed = False
        self.events = []
        self.last_cold_failure=None
        self.last_native_copy_failure=None
        self._guard(support_hfss, target=False)
        _require(not _native_inventory(support_hfss), "support design must initially contain no native geometry")
        _require(_commitment(self.lease) <= self.max_commitment, "current native private commitment exceeds cache admission budget")
        if self.native_model_extent is not None:
            from .units import observe_native_model_extent
            self.actual_source_extent_observation=observe_native_model_extent(self.support,expected=100)
        _OWNERS[self.owner_key] = self
        self._event("created", support_only=True, physical_condition_count=0)

    def _extent_checkpoint(self, app, phase, *, apply):
        from .units import apply_native_model_extent, observe_native_model_extent
        self._extent_sequence+=1
        if self.extent_owned_run_root is not None:
            from .units import apply_native_model_extent_current
            from .model_preparation_saved_attributes import native_project_path
            path=native_project_path(app)
            _require(path.resolve().is_relative_to(self.extent_owned_run_root),"current extent project escapes its owned mutable root")
            design=str(app.odesign.GetName())
            if apply:
                result=apply_native_model_extent_current(app,100,project_path=path,owned_run_root=self.extent_owned_run_root)
            else:
                _require(app.save_project() is True and native_project_path(app,path)==path and str(app.odesign.GetName())==design,
                         "current extent observation save changed project/design or failed")
                result=observe_native_model_extent(app,expected=100,project_path=path)
            self.extent_observations.append({"phase":phase,"applied":apply,"observation":deepcopy(result)})
            return result
        directory=Path(str(app.oproject.GetPath()))
        if directory.suffix.casefold()==".aedt":directory=directory.parent
        _require(directory.is_absolute(),"extent checkpoint requires the current absolute native project directory")
        path=directory/(f"extent100-{phase}-{self._extent_sequence:03d}.aedt")
        try:
            if apply:
                result=apply_native_model_extent(app,100,path)
            else:
                _require(not path.exists(),"refusing to overwrite a native extent checkpoint")
                path.parent.mkdir(parents=True,exist_ok=True)
                _require(app.save_project(str(path)) is True and path.is_file() and path.stat().st_size>0,
                         "fresh native extent observation checkpoint failed")
                result=observe_native_model_extent(app,expected=100,project_path=path)
            self.extent_observations.append({"phase":phase,"applied":apply,"observation":deepcopy(result)})
            return result
        finally:
            if app is self.support:
                current=_context(app)
                _require(all(current[key]==self.context[key] for key in ("pid","port","version","grpc","design")),
                         "extent checkpoint changed the owned support Desktop/design")
                self.context=current

    def _requested_identity(self, path, identity):
        if self.permit_byte_identical_aliases:
            key = os.path.normcase(str(path))
            previous = self.requested_identities.get(key)
            _require(previous is None or previous == identity,
                     "bound source file changed after its first exact-byte cache use")
            self.requested_identities[key] = identity

    def _find_byte_alias(self, path, identity, source_format, import_call, expected):
        _require(len(self.entries) <= MAX_ALIAS_RESIDENTS, "exact-byte resident candidate bound exceeded")
        if identity[3] > MAX_ALIAS_BYTES:
            return None, None
        for entry in reversed(list(self.entries.values())):
            if entry["source_format"] != source_format or entry["import_call"] != import_call or entry["file_identity"][3] != identity[3]:
                continue
            resident_expected = self.contracts[os.path.normcase(entry["source_path"])]
            if not all(expected.get(key) == resident_expected.get(key) for key in SOURCE_GEOMETRY_INVARIANTS):
                continue
            self._verify_entry(entry)
            proof = _compare_bytes(path, Path(entry["source_path"]), requested_identity=identity,
                                   resident_identity=tuple(entry["file_identity"]))
            proof["source_geometry_invariants_equal"] = True
            proof["source_geometry_invariants"] = {key: deepcopy(expected.get(key)) for key in SOURCE_GEOMETRY_INVARIANTS}
            self._event("exact_byte_alias_comparison", **proof)
            if proof["verified"]:
                return entry, proof
        return None, None

    def _event(self, operation, **details):
        row = {"operation": operation, "time": _utc(), **details}
        self.events.append(row)
        return row

    def _guard(self, app, *, target):
        _require(not self.closed and threading.get_ident() == self.owner_thread,
                 "cache operations require the original active controller thread")
        process = _owned_process(self.lease)
        context = _context(app)
        _require(context["pid"] == self.context["pid"] == process.pid and context["port"] == self.context["port"]
                 and context["version"] == "2024.2" and context["grpc"] is True,
                 "cache and target must belong to the exact same owned v242 gRPC Desktop")
        _require(app.modeler.oeditor.GetModelUnits() == "mm", "native source-coordinate cache and target units must be mm")
        if target:
            _require(context["project"] != self.context["project"], "the support cache must be a distinct project from every physical target")
        else:
            _require(context == self.context, "support project/design identity changed")
            _require(not list(app.oboundary.GetBoundaries()) and not list(app.oboundary.GetExcitations())
                     and not list(app.oanalysis.GetSetups()),
                     "support source-reference design must contain no RF boundary, excitation or setup definitions")

    def _expected_inventory(self):
        return {body["object_name"]: "solid" for entry in self.entries.values() for body in entry["objects"]}

    def _observe(self, names):
        inventory = _native_inventory(self.support)
        _require(inventory == self._expected_inventory() or not self.entries,
                 "support design contains unexpected, missing or altered cached objects")
        return [_observe_object(self.support, name, inventory) for name in names]

    def _probe_components(self, app, name):
        options = ({"component_probe_strategy": self.component_probe_strategy}
                   if self.component_probe_strategy != "clipboard_clone" else {})
        return _components(app, name, **options)

    def _evict(self, key, reason, *, verify_source=True):
        entry = self.entries[key]
        self._verify_entry(entry, verify_source=verify_source)
        before = _native_inventory(self.support)
        names = [body["object_name"] for body in entry["objects"]]
        _require(self.support.modeler.delete(names) is True, "native support LRU eviction failed")
        _require(_native_inventory(self.support) == {name: kind for name, kind in before.items() if name not in names},
                 "native support eviction changed another cache entry")
        del self.entries[key]
        self._event("evicted", source_path=entry["source_path"], objects=names, reason=reason)

    def _verify_entry(self, entry, *, verify_source=True):
        if verify_source:
            _require(_file_identity(Path(entry["source_path"])) == tuple(entry["file_identity"]), "bound source file changed since native cache import")
        observed = self._observe([body["object_name"] for body in entry["objects"]])
        _require(observed == entry["objects"], "native cached source-coordinate geometry/material/identity changed")

    def _verify_entry_components(self, entry):
        self._verify_entry(entry)
        names = [body["object_name"] for body in entry["objects"]]
        probes = [self._probe_components(self.support, name) for name in names]
        components = [{**component, "native_original_object_name": name}
                      for name, probe in zip(names, probes) for component in probe["components"]]
        _require(len(components) == len(entry["native_components"]) and
                 all(probe["cleanup_verified"] is True for probe in probes),
                 "reopened native source connected-volume inventory differs")
        expected = self.contracts[os.path.normcase(str(Path(entry["source_path"]).resolve()))]
        if entry["source_format"] == "stl":
            _match_source_components({**expected, "transform_matrix4x4": IDENTITY},
                                     source_stl_summary(entry["source_path"]), components)
        else:
            _compare_native_components(entry["native_components"],components,phase="source_reference_checkpoint_reopen")
        self._verify_entry(entry)

    def _make_room(self):
        while len(self.entries) >= self.max_assets:
            self._evict(next(iter(self.entries)), "asset_lru_limit")
        while self.entries and _commitment(self.lease) > self.max_commitment:
            self._evict(next(iter(self.entries)), "native_private_commitment_limit")
        _require(_commitment(self.lease) <= self.max_commitment,
                 "native private commitment remains above the optional cache budget after bounded eviction")

    def _cold(self, path, node, import_call, identity, key):
        from .mesh_preflight import prepare_mesh
        checked_mesh = prepare_mesh(path) if node["geometry"]["asset"]["format"] == "stl" else None
        self._make_room()
        expected = self.contracts.get(os.path.normcase(str(path.resolve())))
        _require(expected is not None, "exact snapshot source-coordinate canonical asset contract required")
        before = _native_inventory(self.support)
        self._event("cold_import_started", source_path=str(path), import_call=dict(import_call))
        began = time.monotonic()
        registration,objects,probes,components,source=None,[],[],[],None
        if self.native_model_extent is not None:
            self.source_native_coordinate_capture=None
            self.source_capture_error=None
            self.source_extent_error=None
        try:
            source=source_stl_summary(path) if node["geometry"]["asset"]["format"]=="stl" else None
            # A geometry-only reference material is intentional in this support
            # project. The target adapter always reassigns its canonical role.
            material = {"id": "cache_reference_vacuum", "backend_names": {"hfss": "vacuum"}, "domains": {"em": {}}}
            cache_node = {"id": "SupportAsset"+str(len(self.events)),
                "geometry": deepcopy(node["geometry"]),
                "material_slots": [{"slot": "bulk", "material_id": material["id"]}]}
            cache_node["geometry"]["asset"]["path"] = str(path)
            cache_node["geometry"]["asset"].pop("import_transform", None)
            cache_node["geometry"]["asset"]["import_options"] = {"length_unit": "mm", "heal": False}
            import_options = {}
            if self.point_coincidence_tolerance is not None or self.native_model_extent is not None:
                def raw_import(target, selected_node, selected_path, ordinary_call):
                    expected_call = dict(import_call)
                    expected_call.pop("point_coincidence_tolerance",None)
                    _require(target is self.support and selected_node is cache_node
                             and Path(selected_path).resolve() == path.resolve()
                             and ordinary_call == expected_call,
                             "diagnostic raw STL import source or ordinary policy differs")
                    prior = _native_inventory(target)
                    if self.native_model_extent is not None:
                        self.actual_source_extent_observation=self._extent_checkpoint(target,"source-before-import",apply=True)
                    checked_mesh.check_source()
                    result = target.modeler.import_3d_cad(str(path), **import_call)
                    _require(result is not None and result is not False, "diagnostic raw STL native import failed")
                    current = _native_inventory(target)
                    imported = [name for name in current if name not in prior]
                    _require(imported and all(current.get(name) == kind for name, kind in prior.items()),
                             "diagnostic raw STL import changed existing inventory or created no objects")
                    if self.native_model_extent is not None:
                        from .model_preparation_import_diagnostic import _capture_native_coordinates
                        if self.source_capture_path is not None:
                            try:
                                self.source_native_coordinate_capture=_capture_native_coordinates(target,imported,self.source_capture_path,
                                    phase="source-import",frame="original_source_identity")
                            except BaseException as capture_error:
                                self.source_native_coordinate_capture={"path":str(self.source_capture_path),"complete":False,
                                    **deepcopy(getattr(capture_error,"hfss_direct_coordinate_capture",{}))}
                                self.source_capture_error=str(capture_error)
                        try:
                            self.actual_source_extent_observation=self._extent_checkpoint(target,"source-after-import",apply=False)
                        except BaseException as extent_error:
                            self.source_extent_error=str(extent_error)
                        # A non-solid's actual type remains the primary error,
                        # even if its independent capture or extent read failed.
                        if all(current[name]=="solid" for name in imported):
                            _require(self.source_extent_error is None,"source extent100 was not preserved after raw STL import")
                            if self.source_capture_path is not None:
                                _require(self.source_capture_error is None and self.source_native_coordinate_capture.get("complete") is True,
                                         "complete raw STL source-coordinate capture failed")
                                _require(self.source_native_coordinate_capture.get("closed_two_face_shell") is True,
                                         "raw STL solid capture is not a closed two-face shell")
                                _require(self.source_native_coordinate_capture.get("face_count")==source["triangle_count"],
                                         "raw STL source import changed the complete original facet count")
                    return {"verified": True, "assignment": imported,
                            "verification_scope": "native_raw_import_inventory_delta_only",
                            "actual_native_format": "stl", "actual_import_call": dict(import_call),
                            "source_geometry_equivalence_verified": False,
                            "source_coordinate_readback_required": True}
                import_options["native_importer"] = raw_import
            if checked_mesh is not None:
                checked_mesh.check_source()
            registration = self.backend.create_imported_cad(self.support, cache_node, {}, {material["id"]: material}, "mm",
                {"units": {"length": "mm"}, "materials": [material], "frames": []}, path.parent, **import_options)
            after = _native_inventory(self.support)
            names = registration["imported_names"]
            _require(set(names) == set(after)-set(before) and all(after[name] == "solid" for name in names),
                     "cold native import does not retain the complete positive-solid inventory delta")
            for name in names:
                obj = self.support.modeler[name]
                # Native v242 hides Material and Solve Inside for non-model
                # solids. This distinct, RF-empty support project keeps its
                # vacuum references modeled; canonical target flags are set
                # only by the authoritative geometry owner after copying.
                obj.is_model = True
                assigned=self.support.assign_material(name,"vacuum")
                # HFSS requires Solve Inside for zero-conductivity vacuum.
                # This RF-empty reference design never has a setup to solve;
                # physical target flags remain the target owner's authority.
                obj.solve_inside = True
                obj.is_model = True
                _require(_bool(self.support.modeler.oeditor.GetPropertyValue("Geometry3DAttributeTab",name,"Model")) is True,
                         "support reference must remain explicitly Model=True")
                observed=_observe_object(self.support,name,after)
                objects.append(observed)
                _require(assigned is True and observed["material"].casefold()=="vacuum"
                    and observed["model"] is True and observed["solve_inside"] is True,
                    "support reference vacuum/Model/SolveInside independent readback differs")
            for name in names:
                probe=self._probe_components(self.support,name)
                probes.append(probe)
                components.extend({**component,"native_original_object_name":name} for component in probe["components"])
            _require(len(components) == expected["expected_connected_solids"] and
                     all(probe["cleanup_verified"] is True for probe in probes), "cached source native connected-volume proof differs")
            bounds = [[min(body["bounds_mm"][0][i] for body in objects) for i in range(3)],
                      [max(body["bounds_mm"][1][i] for body in objects) for i in range(3)]]
            _require(_same_bounds(bounds, expected["source_bounds_mm"], expected.get("bounds_tolerance_mm", 1e-4)),
                     "native cache must retain original source coordinates, without installed transforms")
            if source is not None:
                if self.native_model_extent==100:
                    _require(sum(body["face_count"] for body in objects)==source["triangle_count"],
                             "extent100 raw STL source import changed the complete original facet count")
                comparison = _match_source_components({**expected, "transform_matrix4x4": IDENTITY}, source, components)
            else:
                volume = expected.get("expected_volume_mm3")
                _require(type(volume) in (int, float) and volume > 0 and
                         math.isclose(sum(body["volume_mm3"] for body in objects), volume, rel_tol=expected.get("volume_relative_tolerance", 1e-4)),
                         "native cached CAD volume differs from exact source contract")
                comparison = {"source_connected_solid_count": expected["expected_connected_solids"], "native_connected_solid_count": len(components)}
            _require(_file_identity(path) == identity, "source changed during cold native import")
            entry = {"key": key, "source_path": str(path), "file_identity": list(identity), "import_call": dict(import_call),
                "source_format": node["geometry"]["asset"]["format"],
                "objects": objects, "native_components": components, "component_comparison": comparison,
                "registration": registration, "cold_import_seconds": time.monotonic()-began}
            self.entries[key] = entry
            while sum(len(row["objects"]) for row in self.entries.values()) > self.max_objects and len(self.entries) > 1:
                self._evict(next(iter(self.entries)), "native_object_limit")
            _require(sum(len(row["objects"]) for row in self.entries.values()) <= self.max_objects,
                     "one imported asset exceeds the bounded native object budget")
            _require(_commitment(self.lease) <= self.max_commitment, "native cold import exceeds optional cache private-commitment budget")
            self._verify_entry(entry)
            self._event("cold_import_verified", source_path=str(path), elapsed_seconds=entry["cold_import_seconds"],
                        source_object_count=len(objects), source_connected_solid_count=len(components))
            return entry
        except BaseException as error:
            diagnostic={"schema":"metaclaw.hfss-cache-cold-import-failure/1","source_evidence_only":True,
                "source_path":str(path),"source_file_identity":list(identity),"source_format":node["geometry"]["asset"]["format"],
                "source_coordinate_only":True,"transform_matrix4x4":deepcopy(IDENTITY),
                "source_geometry":deepcopy(source),"requested_material_role":expected.get("material_role"),
                "requested_reference_material":"vacuum",
                "error":str(error),"elapsed_seconds":time.monotonic()-began,"import_call":dict(import_call),
                "import_registration":deepcopy(registration),"original_source_coordinate_objects":deepcopy(objects),
                "component_probes":deepcopy(probes),"native_components":deepcopy(components),
                "component_comparison_failure":deepcopy(getattr(error,"hfss_source_component_diagnostic",None)),
                "component_probe_failure":deepcopy(getattr(error,"hfss_component_probe_diagnostic",None)),
                "native_equivalence_verified":False,"qualified":False,"analyze_calls":0,
                **({"source_native_coordinate_capture":deepcopy(self.source_native_coordinate_capture),
                    "source_capture_error":self.source_capture_error,"source_extent_error":self.source_extent_error,
                    "actual_source_extent_observation":deepcopy(self.actual_source_extent_observation)}
                    if self.native_model_extent is not None else {}),
                "failed_source_checkpoint":{"requested":self.failed_source_checkpoint_path is not None,"native_saved":False,
                    "native_reopened":False,"geometry_readback_verified":False},"cleanup_verified":False}
            error.hfss_cache_cold_import_diagnostic=diagnostic
            if self.failed_source_checkpoint_path is not None:
                try:
                    from .model_preparation_saved_attributes import native_project_path
                    checkpoint=self.failed_source_checkpoint_path
                    self._guard(self.support,target=False)
                    _require(not checkpoint.exists(),"refusing to overwrite failed-source native checkpoint")
                    checkpoint.parent.mkdir(parents=True,exist_ok=True)
                    prior=_native_inventory(self.support)
                    previous_context=dict(self.context)
                    save_result=self.support.save_project(str(checkpoint))
                    current_context=_context(self.support)
                    _require(all(current_context[key]==previous_context[key] for key in ("pid","port","version","grpc","design")),
                             "failed-source SaveAs changed the owned Desktop/design identity")
                    self.context=current_context
                    _require(save_result is True and checkpoint.is_file() and checkpoint.stat().st_size>0,
                             "failed-source native checkpoint SaveAs did not create a nonempty project")
                    actual=native_project_path(self.support,checkpoint)
                    _require(_native_inventory(self.support)==prior,"failed-source SaveAs changed native inventory")
                    diagnostic["failed_source_checkpoint"].update(project_path=str(actual),project_bytes=actual.stat().st_size,
                        native_saved=True,previous_support_context=previous_context,support_context=dict(current_context))
                except BaseException as checkpoint_error:
                    diagnostic["failed_source_checkpoint"]["error"]=str(checkpoint_error)
            if key in self.entries:
                del self.entries[key]
            try:
                current = _native_inventory(self.support)
                diagnostic["native_inventory_before_cleanup"]=dict(current)
                expected_survivors = self._expected_inventory()
                extra = sorted(set(current)-set(expected_survivors))
                if extra:
                    _require(self.support.modeler.delete(extra) is True, "failed optional cache cold-import cleanup failed")
                _require(_native_inventory(self.support) == expected_survivors, "failed optional cache cold import changed surviving older entries")
                diagnostic["cleanup_verified"]=True
            except BaseException as cleanup_error:
                diagnostic["cleanup_error"]=str(cleanup_error)
            self.last_cold_failure=deepcopy(diagnostic)
            self._event("cold_import_failed",source_path=str(path),diagnostic=deepcopy(diagnostic))
            raise

    def native_importer(self, target_hfss, node, asset_path, import_call):
        """Callback for the authoritative backend.create_imported_cad only."""
        with self._lock:
            self._guard(self.support, target=False)
            self._guard(target_hfss, target=True)
            asset = node.get("geometry", {}).get("asset", {})
            _require(node.get("geometry", {}).get("kind") == "imported_asset"
                     and asset.get("format") in {"step", "iges", "sat", "stl"}
                     and asset.get("import_options") == {"length_unit": "mm", "heal": False},
                     "cache route requires exact explicitly millimetre-bound CAD")
            required = {"healing": False}
            if asset["format"] == "stl":
                required.update(input_file_unit="mm", reduce_stl=False, merge_planar_faces=False)
            _require(import_call == required, "cache must preserve exact no-heal/no-reduction/no-merge import semantics")
            _require(import_call.get("healing") is False and (asset["format"] != "stl" or
                     (import_call.get("reduce_stl") is False and import_call.get("merge_planar_faces") is False)),
                     "literal disabled import-alteration flags are required")
            import_call = dict(import_call)
            if self.point_coincidence_tolerance is not None:
                _require(asset["format"] == "stl", "diagnostic raw point tolerance requires the original STL")
                import_call["point_coincidence_tolerance"] = self.point_coincidence_tolerance
            if self.native_model_extent is not None:
                _require(asset["format"]=="stl","extent100 requires the unchanged original STL")
            _require(not node.get("frame") and not asset.get("import_transform"), "cache callback must receive source-coordinate geometry only")
            identity = _file_identity(Path(asset_path))
            _require(_file_identity(Path(asset.get("path", ""))) == identity,
                     "native importer source argument differs from the original bound geometry asset path")
            path = Path(identity[0])
            expected = self.contracts.get(os.path.normcase(str(path)))
            _require(expected is not None, "exact snapshot source-coordinate canonical asset contract required")
            self._requested_identity(path, identity)
            _require(not any(row["source_path"] == str(path) and tuple(row["file_identity"]) != identity
                             for row in self.entries.values()), "bound source file changed while resident in the native cache")
            key_options={**import_call,**({"__native_model_extent":100} if self.native_model_extent is not None else {})}
            key = (identity, asset["format"], tuple(sorted(key_options.items())))
            entry = self.entries.get(key)
            alias_proof = None
            if entry is None and self.permit_byte_identical_aliases:
                entry, alias_proof = self._find_byte_alias(path, identity, asset["format"], import_call, expected)
            hit = entry is not None
            if entry is None:
                entry = self._cold(path, node, import_call, identity, key)
            else:
                _require(_commitment(self.lease) <= self.max_commitment, "native private commitment exceeds warm cache admission budget")
                self._verify_entry(entry)
                self.entries.move_to_end(entry["key"])
            before = _native_inventory(target_hfss)
            source_before = _native_inventory(self.support)
            names = [body["object_name"] for body in entry["objects"]]
            # Saved/reopened geometry independently compares STL components
            # against the exact source. Other CAD formats still require this
            # immediate comparison to the frozen native reference components.
            defer_components = self.defer_target_component_verification and asset["format"] == "stl"
            began = time.monotonic()
            observations,probes,components=[],[],[]
            try:
                target_extent=None
                if self.native_model_extent is not None:
                    self.actual_source_extent_observation=self._extent_checkpoint(self.support,"source-before-copy",apply=False)
                    target_extent=self._extent_checkpoint(target_hfss,"target-before-copy",apply=True)
                from .model_preparation_clipboard import native_clipboard_transaction
                with native_clipboard_transaction(timeout_seconds=3600):
                    self.support.modeler.oeditor.Copy(["NAME:Selections", "Selections:=", ",".join(names)])
                    target_hfss.modeler.oeditor.Paste()
                    target_hfss.modeler.refresh_all_ids()
                if self.native_model_extent is not None:
                    target_extent=self._extent_checkpoint(target_hfss,"target-after-copy",apply=False)
                after = _native_inventory(target_hfss)
                copied = [name for name in after if name not in before]
                _require({name: after.get(name) for name in before} == before and len(copied) == len(names)
                         and all(after[name] == "solid" for name in copied), "native Copy/Paste inventory delta is incomplete or has extra/non-solid objects")
                observations = [_observe_object(target_hfss, name, after) for name in copied]
                def signature(body):
                    return tuple(value for corner in body["bounds_mm"] for value in corner)+(body["volume_mm3"], body["face_count"])
                original = sorted(entry["objects"], key=signature)
                actual = sorted(observations, key=signature)
                for source, destination in zip(original, actual):
                    _require(_same_bounds(source["bounds_mm"], destination["bounds_mm"])
                             and math.isclose(source["volume_mm3"], destination["volume_mm3"], rel_tol=1e-7, abs_tol=1e-8)
                             and source["face_count"] == destination["face_count"]
                             and destination["material"] == source["material"]
                             and destination["model"] is True and destination["solve_inside"] is True,
                             "native copied object/source-coordinate volume, faces, bounds or reference attributes differ")
                native_reference_comparison=None
                if not defer_components:
                    probes = [self._probe_components(target_hfss, name) for name in copied]
                    components = [{**component, "native_original_object_name": name}
                                  for name, probe in zip(copied, probes) for component in probe["components"]]
                    _require(len(components) == len(entry["native_components"]), "native copied connected-solid count differs")
                    source_summary = source_stl_summary(path) if asset["format"] == "stl" else None
                    if source_summary is not None:
                        _match_source_components({**expected, "transform_matrix4x4": IDENTITY}, source_summary, components)
                    else:
                        native_reference_comparison=_compare_native_components(entry["native_components"],components,phase="target_native_copy")
                _require(_native_inventory(self.support) == source_before, "Copy/Paste changed support source inventory")
                self._verify_entry(entry)
                _require(_file_identity(path) == identity, "requested source changed during native cache copy verification")
                _require(_commitment(self.lease) <= self.max_commitment, "native copied geometry exceeds optional cache private-commitment budget")
                event = self._event("native_copy_verified", source_path=str(path), cache_hit=hit,
                    resident_source_path=entry["source_path"], exact_byte_alias_used=alias_proof is not None,
                    target_project=str(target_hfss.oproject.GetName()), target_design=str(target_hfss.odesign.GetName()),
                    source_object_names=names, target_object_names=copied,
                    copied_connected_solid_count=(len(components) if not defer_components else None),
                    target_connected_components_verified=not defer_components,
                    target_connected_component_verification_pending=defer_components,
                    copy_seconds=time.monotonic()-began,
                    **({"actual_import_call": dict(import_call)} if self.point_coincidence_tolerance is not None else {}))
                return {"verified": True, "assignment": copied, "schema": SCHEMA,
                        **({"actual_native_format":"stl","actual_import_call":dict(import_call),"native_import_interpretation":{"native_model_extent":100,
                            "units":"mm","internal_scaling_documentation":"extent100_disables_default_divide100"},
                            "actual_source_extent_observation":deepcopy(self.actual_source_extent_observation),
                            "target_extent_observation":deepcopy(target_extent),
                            "source_native_coordinate_capture":deepcopy(self.source_native_coordinate_capture)}
                           if self.native_model_extent is not None else {}),
                        **({"actual_import_call": dict(import_call), "native_import_interpretation": {
                            "point_coincidence_tolerance": self.point_coincidence_tolerance,
                            "units_documented": False}} if self.point_coincidence_tolerance is not None else {}),
                        "operation": "native_source_coordinate_support_copy", "support_only": True,
                        "component_probe_strategy": self.component_probe_strategy,
                        "support_reference_model": True, "support_reference_solve_inside": True,
                        "support_reference_material": "vacuum", "support_rf_definitions_allowed": False,
                        "physical_condition_added": False, "native_import_equivalence_claimed": False,
                        "cold_native_import_registration": deepcopy(entry["registration"]),
                        "cache_hit": hit, "source_asset_file_identity": list(identity),
                        "requested_source_path": str(path), "resident_source_path": entry["source_path"],
                        "exact_byte_alias_used": alias_proof is not None, "exact_byte_alias_evidence": deepcopy(alias_proof),
                        "source_coordinate_objects": deepcopy(entry["objects"]), "copied_native_objects": observations,
                        "copied_connected_components": (components if not defer_components else None),
                        "copy_event": event,
                        "source_connected_components_verified": True,
                        "target_connected_components_verified": not defer_components,
                        "target_connected_component_verification_pending": defer_components,
                        "target_connected_component_verification_required_at_saved_reopen": defer_components,
                        "native_reference_component_comparison":native_reference_comparison,
                        "target_material_assignment_pending": True, "target_one_time_transform_pending": True,
                        "ordinary_target_reopen_validation_still_required": True, "analyze_calls": 0}
            except BaseException as error:
                diagnostic={"schema":"metaclaw.hfss-cache-native-copy-failure/1","source_evidence_only":True,
                    "requested_source_path":str(path),"resident_source_path":entry["source_path"],"cache_hit":hit,
                    "source_reference_components":deepcopy(entry["native_components"]),"copied_native_objects":deepcopy(observations),
                    "copied_connected_components":deepcopy(components),"component_probes":deepcopy(probes),
                    "component_comparison_failure":deepcopy(getattr(error,"hfss_cache_native_component_diagnostic",None)),
                    "source_component_comparison_failure":deepcopy(getattr(error,"hfss_source_component_diagnostic",None)),
                    **({"actual_source_extent_observation":deepcopy(self.actual_source_extent_observation),
                        "target_extent_observation":deepcopy(target_extent),
                        "extent_observations":deepcopy(self.extent_observations),
                        "source_native_coordinate_capture":deepcopy(self.source_native_coordinate_capture)}
                       if self.native_model_extent is not None else {}),
                    "error":str(error),"cleanup_verified":False,"native_equivalence_verified":False,"analyze_calls":0}
                error.hfss_cache_native_copy_diagnostic=diagnostic
                try:
                    extra = sorted(set(_native_inventory(target_hfss))-set(before))
                    if extra:
                        _require(target_hfss.modeler.delete(extra) is True, "failed native cache Copy/Paste cleanup failed")
                    _require(_native_inventory(target_hfss) == before, "failed native cache copy changed preexisting target geometry")
                    diagnostic["cleanup_verified"]=True
                except BaseException as cleanup_error:diagnostic["cleanup_error"]=str(cleanup_error)
                self.last_native_copy_failure=deepcopy(diagnostic)
                self._event("native_copy_failed", source_path=str(path), cache_hit=hit,diagnostic=deepcopy(diagnostic))
                raise

    def checkpoint(self, project_path: str | Path, *, reopen_factory):
        """Save/close/reopen only this support project, then reverify all entries."""
        with self._lock:
            self._guard(self.support, target=False)
            path = Path(project_path)
            from .batch_worker import no_reparse
            no_reparse(path)
            _require(path.is_absolute() and path.suffix.casefold() == ".aedt" and not path.exists() and callable(reopen_factory),
                     "fresh absolute support project checkpoint and explicit owned reopen factory required")
            for entry in self.entries.values():
                self._verify_entry(entry)
            path.parent.mkdir(parents=True, exist_ok=True)
            _require(self.support.save_project(str(path)) is True and path.is_file() and path.stat().st_size > 0,
                     "native cache support project did not save")
            desktop = self.support.desktop_class
            project, design = str(self.support.oproject.GetName()), self.context["design"]
            desktop.odesktop.CloseProject(project)
            _require(project not in list(desktop.odesktop.GetProjectList()), "native support checkpoint did not close")
            opened = desktop.odesktop.OpenProject(str(path))
            _require(opened is not None, "native support checkpoint did not reopen")
            new_support = reopen_factory(opened.GetName(), design)
            new_context = _context(new_support)
            _require(all(new_context[key] == self.context[key] for key in ("pid", "port", "version", "grpc"))
                     and new_context["project"] == opened.GetName() and new_context["design"] == design,
                     "support checkpoint factory returned another native project, design or Desktop")
            self.support, self.context = new_support, new_context
            self._guard(self.support, target=False)
            for entry in self.entries.values():
                self._verify_entry_components(entry)
            return self._event("support_checkpoint_reopened_verified", project_path=str(path), support_only=True,
                               physical_condition_count=0, native_project_bytes=path.stat().st_size)

    def evidence(self):
        return {"schema": SCHEMA, "support_context": dict(self.context), "support_only": True,
                "component_probe_strategy": self.component_probe_strategy,
                "defer_target_component_verification": self.defer_target_component_verification,
                "support_reference_model": True, "support_reference_solve_inside": True,
                "support_reference_material": "vacuum", "support_rf_definitions_allowed": False,
                "physical_condition_count": 0, "source_coordinate_only": True,
                "limits": {"max_assets": self.max_assets, "max_native_objects": self.max_objects,
                           "max_native_private_committed_bytes": self.max_commitment,
                           "commitment_scope": "whole owned Desktop including cache and physical target designs"},
                "resident_asset_count": len(self.entries), "resident_native_object_count": sum(len(row["objects"]) for row in self.entries.values()),
                "permit_byte_identical_aliases": self.permit_byte_identical_aliases,
                "last_cold_import_failure":deepcopy(self.last_cold_failure),
                "last_native_copy_failure":deepcopy(self.last_native_copy_failure),
                **({"native_model_extent":self.native_model_extent,
                    "extent_observations":deepcopy(self.extent_observations),
                    "actual_source_extent_observation":deepcopy(self.actual_source_extent_observation),
                    "source_native_coordinate_capture":deepcopy(self.source_native_coordinate_capture),
                    "source_capture_error":self.source_capture_error,"source_extent_error":self.source_extent_error}
                   if self.native_model_extent is not None else {}),
                "exact_byte_alias_policy": {"max_resident_candidates": MAX_ALIAS_RESIDENTS,
                    "max_file_bytes": MAX_ALIAS_BYTES, "stream_buffer_bytes": ALIAS_BUFFER_BYTES,
                    "requested_source_identities_retained": len(self.requested_identities)},
                "events": deepcopy(self.events), "analyze_calls": 0, "native_speedup_measured": False,
                "solved": False, "scientifically_validated": False}

    def close(self):
        """Explicit owner-only disposal; Desktop release remains the controller's."""
        with self._lock:
            self._guard(self.support, target=False)
            for key in list(self.entries):
                # Disposal still proves native ownership and exact object
                # identities. It need not admit a changed source for reuse.
                self._evict(key, "explicit_cache_close", verify_source=False)
            self.closed = True
            _OWNERS.pop(self.owner_key, None)
            self._event("closed", support_only=True, native_desktop_release_performed=False)


__all__ = ["SCHEMA", "NativeImportedAssetCache", "reuse_plan"]
