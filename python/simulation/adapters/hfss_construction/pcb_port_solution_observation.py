"""Closed read-only discovery of retained HFSS port-solution evidence.

No returned quantity or OO property is guessed to be a port stopping reason.
Unsupported discovery is retained and never grants native convergence.
"""
from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path
import time
from . import quantities as q

SCHEMA = 'metaclaw.pcb-port-solution-observation/3'
ZO = tuple(f'Zo({port}:{mode})' for port in ('P1', 'P2') for mode in (1, 2, 3))
SI_STORAGE = dict(schema='metaclaw.hfss-v242-port-Zo-SI-storage/1',
    siValue=True, dimension='impedance', unit='ohm', category='Port Zo',
    expressions=list(ZO), source_characteristic_impedance='Zpi',
    getter_authority='HFSSv242 GetRealDataValues/GetImagDataValues: siValue=True returns SI values',
    dimension_authority='HFSSv242 characteristic Zpi from port power/current; SI power/current-squared has impedance dimension',
    real_api='https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/Subsystems/HFSS/Subsystems/HFSS%20Scripting/Content/GetRealDataValues.htm',
    imag_api='https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/Subsystems/HFSS/Subsystems/HFSS%20Scripting/Content/GetImagDataValues.htm',
    dimension_api='https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/Subsystems/HFSS/Content/HFSS/CalculatingthePIImpedance.htm')
LIMITS = dict(calls=1024, elapsed_seconds=60., raw_bytes=8 << 20,
    names=128, quantities=2048, rows=64, oo_nodes=64, oo_depth=8)


class Unavailable(ValueError):
    pass


class BudgetFailure(ValueError):
    pass


def raw(value, depth=0):
    if depth > 16:
        raise BudgetFailure('Native observation raw nesting limit')
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {'native_float': repr(value)}
    if type(value) in (list, tuple):
        if len(value) > 4096:
            raise BudgetFailure('Native observation raw array limit')
        return [raw(v, depth + 1) for v in value]
    if type(value) is dict:
        if len(value) > 4096 or any(type(k) is not str for k in value):
            raise BudgetFailure('Native observation raw mapping limit')
        return {k: raw(v, depth + 1) for k, v in value.items()}
    return {'native_type': type(value).__name__, 'native_repr': repr(value)[:512]}


def strings(value, maximum=128):
    if type(value) not in (list, tuple) or len(value) > maximum or any(type(v) is not str or not v or len(v) > 512 for v in value):
        raise Unavailable('Native string roster shape/limit differs')
    if len(set(value)) != len(value):
        raise Unavailable('Native string roster duplicates')
    return list(value)


def numeric_vector(value):
    if type(value) not in (list, tuple) or not 1 <= len(value) <= LIMITS['rows']:
        raise Unavailable('Native vector shape/limit differs')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        raise Unavailable('Native vector is boolean, nonfinite or nonnumeric')
    return list(value)


class Recorder:
    def __init__(self, path):
        self.path = Path(path)
        self.stream = self.path.open('x', encoding='utf-8')
        self.start = time.monotonic()
        self.calls = 0
        self.bytes = 0

    def emit(self, value):
        line = json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n'
        size = len(line.encode('utf-8'))
        if self.bytes + size > LIMITS['raw_bytes']:
            raise BudgetFailure('Native observation raw byte limit')
        self.stream.write(line)
        self.stream.flush()
        self.bytes += size

    def check(self):
        if time.monotonic() - self.start > LIMITS['elapsed_seconds']:
            raise BudgetFailure('Native observation elapsed budget exceeded')

    def call(self, method, function, *args):
        self.check()
        if self.calls >= LIMITS['calls']:
            raise BudgetFailure('Native observation call limit')
        self.calls += 1
        started = time.monotonic()
        try:
            result = function(*args)
        except BaseException as error:
            self.emit(dict(kind='native_call', method=method, args=raw(args),
                elapsed_s=time.monotonic()-started, error=dict(type=type(error).__name__, message=str(error)[:1024])))
            if not isinstance(error, Exception) or isinstance(error, OSError):
                raise
            raise Unavailable('Native API unavailable: ' + method) from error
        self.emit(dict(kind='native_call', method=method, args=raw(args),
            args_types=[type(v).__name__ for v in args], value_type=type(result).__name__,
            elapsed_s=time.monotonic()-started, value=raw(result)))
        self.check()  # A late successful getter cannot admit the observation.
        return result


def _quantity_values(values, unit, dimension):
    if type(unit) is not str or not unit:
        raise Unavailable('Explicit native physical data unit required')
    result = []
    for number in numeric_vector(values):
        parsed = q.parse_quantity(f'{number!r}{unit}', dimension=dimension)
        if parsed is None:
            raise Unavailable('Native quantity unit/value refused')
        result.append(parsed[0] * parsed[3])
    return result


def _si_context_bound(value):
    return (type(value) is dict and set(value)==set(SI_STORAGE)
        and all(type(value[key]) is type(expected) and value[key]==expected for key,expected in SI_STORAGE.items()))


def _si_impedance_values(values, native_unit, *, expression, si_value, storage_context):
    """Admit only the closed six-Zo SI getter contract, never a blank-unit guess."""
    if expression not in ZO or type(si_value) is not bool or si_value is not True or not _si_context_bound(storage_context):
        raise Unavailable('Exact six-Zo native SI storage authority required')
    if type(native_unit) is not str:
        raise Unavailable('Native unit metadata must retain its actual string shape')
    # Native unit metadata remains raw. Validate any nonblank dimension only;
    # values already returned in SI must NEVER be scaled by a native prefix.
    if native_unit and q.parse_quantity('1'+native_unit, dimension='impedance', unit_aliases={'mOhm':'ohm'}) is None:
        raise Unavailable('Native unit metadata contradicts the impedance dimension')
    return _quantity_values(values, 'ohm', 'impedance')


def dataset(rec, result, nominal):
    if result is None or type(result) in (bool, str, int, float, dict, list, tuple):
        raise Unavailable('Native solution-data object required')
    call = rec.call
    expressions = strings(call('Data.GetDataExpressions', result.GetDataExpressions))
    if set(expressions) != set(ZO) or len(expressions) != 6:
        raise Unavailable('Exact six native Zo expressions required')
    axes = strings(call('Data.GetSweepNames', result.GetSweepNames))
    if axes != ['Freq']:
        raise Unavailable('Exact native single-frequency axis required; no common-sweep default')
    observed = {}
    for axis in axes:
        unit = call('Data.GetSweepUnits', result.GetSweepUnits, axis)
        values = call('Data.GetSweepValues', result.GetSweepValues, axis, False)
        if axis == 'Freq':
            converted = _quantity_values(values, unit, 'frequency')
            if len(converted) != 1 or not q.numeric_equal(14.01e9, converted[0]):
                raise Unavailable('Native frequency axis differs from14.01GHz')
        else:
            converted = numeric_vector(values)
            if unit not in ('', '1') or converted != list(range(1, len(converted)+1)):
                raise Unavailable('Native Pass axis must be complete1..N and dimensionless')
        observed[axis] = dict(unit=unit, values=converted)
    rows = 1
    modes = []
    for expression in ZO:
        complex_data = call('Data.IsDataComplex', result.IsDataComplex, expression)
        unit = call('Data.GetDataUnits', result.GetDataUnits, expression)
        real = _si_impedance_values(call('Data.GetRealDataValues', result.GetRealDataValues, expression, True), unit,
            expression=expression, si_value=True, storage_context=SI_STORAGE)
        if type(complex_data) is not bool:
            raise Unavailable('Explicit native complex-data classification required')
        # This conditional is the actual pinned SolutionData._init_solutions_imag
        # contract. A native GetImagDataValues refusal is never converted to zero.
        imag = (_si_impedance_values(call('Data.GetImagDataValues', result.GetImagDataValues, expression, True), unit,
                expression=expression, si_value=True, storage_context=SI_STORAGE)
                if complex_data else [0. for _ in real])
        if len(real) != rows or len(imag) != rows:
            raise Unavailable('Native complex data/axis row count differs')
        if any(complex(a, b) == 0 for a, b in zip(real, imag)):
            raise Unavailable('Zero native modal impedance cannot admit a relative comparison')
        modes.append(dict(expression=expression, native_unit=unit, real_ohm=real, imag_ohm=imag,
            storage_unit='ohm', getter_siValue=True, SI_storage_authority=deepcopy(SI_STORAGE),
            native_IsDataComplex=complex_data,imaginary_values_native=complex_data,
            imaginary_zero_authority=None if complex_data else 'Native IsDataComplex=False; pinned PyAEDT1.0.1 real-only contract'))
    # Real HFSSv242 returned an empty native sequence here, rather than the
    # string documented by the common reporter API. Admit only this source's
    # independently empty nominal context, never an unknown variation.
    key = call('Data.GetDesignVariationKey', result.GetDesignVariationKey)
    names = strings(call('Data.GetDesignVariableNames', result.GetDesignVariableNames))
    empty_key = key == '' if type(key) is str else type(key) in (list, tuple) and len(key) == 0
    if type(nominal) is not str or nominal != '' or names != [] or not empty_key:
        raise Unavailable('Exact source-owned empty native nominal variation required')
    return dict(axes=observed, modes=modes, native_variation_key=raw(key), nominal_variation_key=raw(nominal),
        native_variation_key_type=type(key).__name__,variation_keys_match=True,native_variables={},
        axis_contract='explicit14.01GHz request, native[Freq]andone value, all6complexvectorsone row',
        per_pass_available=False, reported_Zo_adjacent_change_percent=None,
        interpretation='Reported complex Zo differences only; native port-adapt impedance definition and stopping authority are not inferred')


def port_context(source):
    """Retain the source's reference/polarity; fresh native readback is separate."""
    return dict(native_modes=source['metadata']['pcb_line']['modes'],coordinate_units=source['units']['length'],
        use_abc_on_port=source['metadata']['pcb_line']['use_abc_on_port'],
        source_excitations=deepcopy(source['excitations']),
        definition_scope='Bound source plus mandatory fresh physical readback; report expression alone does not identify native adaptation impedance')


def profile_tree(rec, design):
    # Same native surface as pinned PyAEDT1.0.1 design.get_profile/BinaryTreeNode.
    results = rec.call('Design.GetChildObject', design.GetChildObject, 'results')
    root = rec.call('Results.GetChildObject', results.GetChildObject, 'profile')
    queue = deque([(root, ('results', 'profile'))]); rows = []
    while queue:
        node, path = queue.popleft()
        if len(rows) >= LIMITS['oo_nodes'] or len(path) > LIMITS['oo_depth']:
            raise BudgetFailure('Native profile OO tree bound exceeded')
        if node is None or type(node) in (bool, str, int, float, dict, list, tuple):
            raise Unavailable('Native profile OO object required')
        label = '/'.join(path)
        props = strings(rec.call(label+'.GetPropNames', node.GetPropNames), 64)
        values = {name: raw(rec.call(label+'.GetPropValue', node.GetPropValue, name)) for name in props}
        children = strings(rec.call(label+'.GetChildNames', node.GetChildNames))
        rows.append(dict(path=list(path), properties=values, children=children))
        for name in children:
            child = rec.call(label+'.GetChildObject', node.GetChildObject, name)
            queue.append((child, path + (name,)))
    return rows


def collect(hfss, *, source_request, output, source_context):
    """Capture raw APIs and strict six-mode data; never infer native stopping."""
    target = Path(output) / 'native-port-solution-observation.jsonl'
    rec = Recorder(target)
    summary = dict(schema=SCHEMA, source_request_sha256=source_request,
        setup='pcb_line', frequency_hz=14.01e9, expected_modes=list(ZO), limits=dict(LIMITS),
        SI_storage_authority=deepcopy(SI_STORAGE),
        source_port_context=deepcopy(source_context),
        raw_path=str(target), raw_queries_complete=False, unsupported=[], datasets=[], profile_tree_available=False,
        native_2d_convergence_verified=False, native_stopping_reason_verified=False, physical_qualified=False,
        time_bound='60s before/after each synchronous call; original900s Job is the hard blocking-call bound')
    try:
        rec.emit(dict(kind='binding', source_request_sha256=source_request, setup='pcb_line', modes=list(ZO), limits=LIMITS,
            SI_storage_authority=SI_STORAGE))
        report = rec.call('Design.GetModule', hfss.odesign.GetModule, 'ReportSetup')
        try:
            solutions = strings(rec.call('Report.GetAvailableSolutions', report.GetAvailableSolutions, 'Modal Solution Data'))
            if solutions != ['pcb_line : PortOnly']:
                raise Unavailable('Actual retained solution roster changed')
            summary['solutions'] = solutions
            nominal = rec.call('Design.GetNominalVariation', hfss.odesign.GetNominalVariation)
            categories = strings(rec.call('Report.GetAllCategories', report.GetAllCategories,
                'Modal Solution Data', 'Rectangular Plot', solutions[0], ''))
            summary['available_categories'] = categories
            if 'Port Zo' not in categories:
                raise Unavailable('Source-bound actual native Port Zo category unavailable')
            quantities = {'Port Zo': strings(rec.call('Report.GetAllQuantities', report.GetAllQuantities,
                'Modal Solution Data', 'Rectangular Plot', solutions[0], '', 'Port Zo'), LIMITS['quantities'])}
            summary['quantity_rosters'] = quantities
            summary['quantity_scope']='Port Zo only; prior full category quantities/profile tree retained separately, with no native stopping inference'
            if not any(set(ZO).issubset(set(names)) for names in quantities.values()):
                raise Unavailable('Exact six native Zo quantities unavailable')
            results = rec.call('Report.GetSolutionDataPerVariation', report.GetSolutionDataPerVariation,
                'Modal Solution Data', solutions[0], ['Domain:=', 'Sweep'], ['Freq:=', ['14.01GHz']], list(ZO))
            if type(results) not in (list, tuple) or len(results) != 1:
                raise Unavailable('Exactly one native nominal variation required')
            result = results[0]
            try:
                summary['datasets'].append(dataset(rec, result, nominal))
            finally:
                rec.call('Data.ReleaseData', result.ReleaseData)
        except (Unavailable, AttributeError) as error:
            summary['unsupported'].append(str(error))
        summary['profile_tree_scope']='Not repeated in /3: prior source-bound Native09 tree was captured in full and contains no port DeltaZo/stopping fields; fresh native text profile remains mandatory'
        rec.check()
        summary.update(raw_queries_complete=True, calls=rec.calls, elapsed_s=time.monotonic()-rec.start)
        rec.emit(dict(kind='terminal', summary=summary))
        summary['raw_bytes'] = rec.bytes
        return summary
    finally:
        rec.stream.close()


def validate_summary(value, source_request, *, source_context=None):
    if source_context is None:
        from .pcb_line_canonical import bind_v2
        source_context = port_context(bind_v2('a2_e8_ports_coarse'))
    return (type(value) is dict and value.get('schema') == SCHEMA and value.get('source_request_sha256') == source_request
        and value.get('setup') == 'pcb_line' and value.get('frequency_hz') == 14.01e9 and value.get('expected_modes') == list(ZO)
        and value.get('limits') == LIMITS and value.get('raw_queries_complete') is True
        and _si_context_bound(value.get('SI_storage_authority'))
        and _dataset_SI_storage_bound(value.get('datasets'))
        and type(value.get('source_port_context'))is dict
        and value['source_port_context'].get('native_modes')==3
        and value['source_port_context']==source_context
        and type(value.get('calls')) is int and 1 <= value['calls'] <= LIMITS['calls']
        and type(value.get('raw_bytes')) is int and 0 < value['raw_bytes'] <= LIMITS['raw_bytes']
        and type(value.get('elapsed_s')) in (int, float) and math.isfinite(value['elapsed_s']) and 0 <= value['elapsed_s'] <= LIMITS['elapsed_seconds']
        and all(value.get(k) is False for k in ('native_2d_convergence_verified', 'native_stopping_reason_verified', 'physical_qualified')))


def _dataset_SI_storage_bound(datasets):
    # Discovery may remain unsupported, but a present dataset must carry the
    # exact versioned SI proof for every mode. Empty data grants no six-Zo gate.
    if type(datasets) is not list or len(datasets)>1:
        return False
    if not datasets:
        return True
    try:
        modes=datasets[0]['modes']
        if type(modes) is not list or [mode['expression'] for mode in modes]!=list(ZO):
            return False
        for mode in modes:
            if mode.get('storage_unit')!='ohm' or mode.get('getter_siValue') is not True or not _si_context_bound(mode.get('SI_storage_authority')):
                return False
            for field in ('real_ohm','imag_ohm'):
                if len(_si_impedance_values(mode[field],mode['native_unit'],expression=mode['expression'],
                        si_value=mode['getter_siValue'],storage_context=mode['SI_storage_authority']))!=1:
                    return False
    except (KeyError,TypeError,Unavailable):
        return False
    return True
