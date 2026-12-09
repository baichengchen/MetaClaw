"""Private PA input-matching source admission for a future parent.

This is an operation-local importer, not a canonical process-geometry producer,
parent assembler or portable evidence schema. It deliberately accepts only the
already implemented input-matching, RF_IN-access and stage1-C13 lineages through distinct
entry points. A version is never guessed or admitted with an ancestor receipt.
"""
from contextlib import contextmanager
from copy import deepcopy

from metaclaw_core.rfdesign.records import same
from . import amplifier_input_access as access
from . import amplifier_input_feedback as feedback
from . import amplifier_bias_access as bias_access

first = access.first
input_route = access.input_route
LIMIT = 64 * 1024**2


class _Source:
    _schema = input_route.SCHEMA
    _version = input_route.VERSION
    _status = 'screened_input_matching_access'
    _cases = ('positive', 'missing_via1')
    _gds = input_route.GDS

    def __init__(self, owner, source, readback, *, source_binding, profile):
        self._owner = owner
        self._source = source
        self._readback = readback
        self._closed = False
        record = owner._parent
        if (record.get('schema') != self._schema
                or record.get('version') != self._version
                or record.get('case') != 'positive'
                or record.get('expected_device_count') != 11
                or type(record.get('expected_device_count')) is not int
                or record.get('dbu_um') != .005
                or record.get('top_cell') != access.base.source.TOP
                or record['plan']['status'] != self._status):
            raise ValueError('Exact eleven-device private PA source version required')
        if not same(record['source_binding'], source_binding):
            raise ValueError('Private PA and requested parent source binding differ')
        if not same(owner._profile, profile):
            raise ValueError('Private PA and requested parent native profile differ')
        self.check()

    def _matching(self, record):
        return access._matching(record)

    def _terminals(self, matching, record):
        return first._terminals(matching)

    def _input_face(self, record):
        return None

    def check(self):
        if self._closed:
            raise ValueError('Private PA source operation closed')
        try:
            self._owner.check()
        except BaseException:
            self._closed = True
            raise

    def snapshot(self):
        """Complete retained bytes and exact source records, never a trust token.

        The caller must remain inside this operation through parent publication.
        Returned dictionaries are independent; no API accepts them as admission.
        A later assembler must preserve the full GDS tree/polygons/holes/text and
        compare an independent integer-transformed oracle as channel_layout does.
        """
        self.check()
        try:
            owner = self._owner
            record = owner._parent
            witness = owner._witness
            cases = {}
            for case in self._cases:
                row = first._captured_yaml(witness, self._readback/(case+'.yaml'), max_bytes=LIMIT)
                bound = row['observation']['request_binding']
                if (row['source']['case'] != case
                        or bound['geometry_artifact_id'] != row['source']['artifact_id']
                        or not same(row['source'], owner._cases[len(cases)])):
                    raise ValueError('Admitted PA case/source identity changed')
                cases[case] = row
            if not same(cases['positive'], owner._positive):
                raise ValueError('Current positive PA readback changed')
            # These files were already captured and consumed by the fresh owner.
            # Do not read live paths or recapture after verification.
            gds = first._captured_bytes(witness, self._source/self._gds, max_bytes=LIMIT)
            circuit = first._captured_bytes(witness, self._source/'intended.sp', max_bytes=LIMIT)
            matching = self._matching(record)
            terminals = self._terminals(matching, record)
            value = dict(
                source=deepcopy(record), source_root=str(self._source),
                source_readback_root=str(self._readback), gds_bytes=gds,
                intended_circuit_bytes=circuit, profile=deepcopy(owner._profile),
                terminals=terminals, native_readbacks=deepcopy(cases),
                selected_process=deepcopy(first._captured_yaml(
                    witness, self._readback/'summary.yaml', max_bytes=32*1024**2)['selected_process']),
                interfaces=dict(
                    rf_input_primitive_terminal=deepcopy(next(p for p in terminals if p['id'] == access.SOURCE)),
                    rf_input_finite_face=self._input_face(record),
                    rf_output_finite_face=deepcopy(matching['plan']['external_face']),
                    emitter_finite_faces=[deepcopy(p['landing']) for p in
                        first.emitter.access_plans(matching['prior_routes'], positive_only=True)],
                    external_bias_supply_faces=[], qualified_return_faces=[], wave_ports=[]),
                unimplemented_fixture_leaves=deepcopy(matching['unimplemented_fixture_leaves']),
                parent_transform=None, canonical_parent_fit=False,
                physical_qualified=False, rf_qualified=False, adopted=False,
                external_source_connected=False, external_supply_connected=False,
                external_return_connected=False, body_domain_qualified=False,
                extracted_impedance=None)
            self.check()
            return value
        except BaseException:
            self._closed = True
            raise


class _AccessSource(_Source):
    _schema = access.SCHEMA
    _version = access.VERSION
    _status = 'screened_input_access'
    _cases = ('positive', 'wire_gap')
    _gds = access.GDS

    def _matching(self, record):
        return feedback._matching(record)

    def _terminals(self, matching, record):
        pins = first._terminals(matching) + [deepcopy(record['plan']['landing'])]
        if len({p['id'] for p in pins}) != len(pins):
            raise ValueError('Unique complete input-access terminal inventory required')
        return pins

    def _input_face(self, record):
        return deepcopy(record['plan']['landing'])


class _FeedbackSource(_AccessSource):
    """Current447 source, distinct from the435 RF_IN-only contract."""
    _schema = feedback.SCHEMA
    _version = feedback.VERSION
    _status = 'screened_c13_branches'
    _cases = feedback.CASES
    _gds = feedback.GDS

    def _matching(self, record):
        return feedback._matching(record['parent'])

    def _terminals(self, matching, record):
        return super()._terminals(matching, record['parent'])

    def _input_face(self, record):
        return deepcopy(record['parent']['plan']['landing'])


class _FeedbackAdmission:
    """Existing three-case admission held by the existing feedback owner."""
    def __init__(self, owner, source, readback):
        self._owner=owner
        self._positive,self._cases=bias_access._admit_feedback(owner,source,readback)
        self._parent=self._positive['source']
        self._witness=owner._witness
        self._original=owner._original
        self._profile=owner._profile

    def check(self):
        self._owner.check()


@contextmanager
def _input_matching_source(source_root, readback_root, *, source_binding, profile, cancelled=None):
    """One fresh existing native/control/main_core admission, held until exit.

    Expected source_binding/profile come from the independently admitted target
    parent operation. Equality is a prerequisite, not a placement or join proof.
    No public source paths, evidence dictionary or cached success can skip it.
    """
    source = access._path(source_root)
    readback = access._path(readback_root)
    with access._operation(source, readback, cancelled=cancelled) as owner:
        imported = _Source(owner, source, readback, source_binding=source_binding, profile=profile)
        try:
            yield imported
            imported.check()
        finally:
            imported._closed = True


@contextmanager
def _input_access_source(source_root, readback_root, *, source_binding, profile, cancelled=None):
    """Exact RF_IN-access v1, freshly admitted by its existing next-stage owner.

    Requires both actual positive/interior-wire-gap readbacks and main_core;
    prepared inputs or successful process exits alone cannot enter this branch.
    Does not plan or build stage1 C13, and does not qualify an external RF source.
    """
    source = access._path(source_root)
    readback = access._path(readback_root)
    with feedback._operation(source, readback, cancelled=cancelled) as owner:
        imported = _AccessSource(owner, source, readback, source_binding=source_binding, profile=profile)
        try:
            yield imported
            imported.check()
        finally:
            imported._closed = True


@contextmanager
def _input_feedback_source(source_root, readback_root, *, source_binding, profile, cancelled=None):
    """Exact447 stage1-C13 positive/two independent Via1 controls/main_core.

    The existing feedback operation reopens the complete current source. Its
    existing downstream admission replays all three native cases and selected
    rules. No bias-access artifact, plan, failed control or native result enters.
    """
    source=access._path(source_root);readback=access._path(readback_root)
    with feedback._record_operation(source,cancelled=cancelled) as owner:
        admitted=_FeedbackAdmission(owner,source,readback)
        imported=_FeedbackSource(admitted,source,readback,source_binding=source_binding,profile=profile)
        try:
            yield imported
            imported.check()
        finally:
            imported._closed=True
