"""Opt-in strict native validation of constructed projects, without solving.

This helper is copied with the existing construction snapshot and uses only the
standard library. Native success is a structural result, not convergence or RF
qualification. Existing material/geometry/source readbacks remain authoritative.
"""
from pathlib import Path
import json
import os
import re


class NativeValidationFailure(RuntimeError):
    """Retain the actual native return and log location on a rejected case."""
    def __init__(self, message, evidence):
        super().__init__(message)
        self.native_validation = evidence


def validation_policy():
    return {'schema': 'metaclaw.hfss-construction-native-validation/1',
            'required': True, 'entity_check_level': 'Strict',
            'ignore_unclassified': False, 'skip_intersections': False,
            'perform_minimal_validation': False, 'solve_requested': False}


def require_policy(value):
    expected = validation_policy()
    if (not isinstance(value, dict) or value.keys() != expected.keys()
            or any(type(value[k]) is not type(v) or value[k] != v for k, v in expected.items())):
        raise ValueError('Construction native validation policy differs from the strict no-solve contract')
    return dict(value)


def selected_policy(manifest, paths, read):
    enabled = manifest.get('require_native_validation', False)
    if type(enabled) is not bool:
        raise ValueError('require_native_validation must be a boolean')
    path = paths.get('native-validation-policy.yaml')
    if enabled and path is None:
        raise ValueError('Required native validation policy must be manifest-bound')
    if not enabled and path is not None:
        raise ValueError('Native validation policy cannot be silently ignored')
    return require_policy(read(path)) if enabled else None


def _design_name(design):
    # AEDT may prefix the design name with an internal integer and semicolon;
    # the installed PyAEDT design_name API removes that prefix as well.
    name = str(design.GetName())
    match = re.fullmatch(r'\d+;(.+)', name)
    return match[1] if match else name


def _diagnostic_text(value, *, limit=2048):
    text = str(value)
    if re.search(r'licen[cs]|flexlm|lmgrd|ansyslmd|checkout|check-out', text, re.I):
        return '[licensing diagnostic omitted]'
    for key in ('ANSYSLMD_LICENSE_FILE', 'ANSYSLI_SERVERS', 'LM_LICENSE_FILE'):
        configured = os.environ.get(key, '')
        if configured:
            for token in [configured, *re.split(r'[;@,\s]+', configured)]:
                if token and not token.isdigit():
                    text = text.replace(token, '[configured endpoint]')
    text = re.sub(r'\b\d+@[^\s;,]+', '[configured endpoint]', text)
    return text if limit is None else text[:limit]


def native_validate(hfss, log):
    log = Path(log)
    if log.exists():
        raise FileExistsError('Validation transcript already exists')
    log.parent.mkdir(parents=True, exist_ok=True)
    desktop = hfss.desktop_class.odesktop
    project, design = str(hfss.oproject.GetName()), _design_name(hfss.odesign)
    def messages(project_name, design_name, severity):
        raw = desktop.GetMessages(project_name, design_name, severity)
        if raw is None or isinstance(raw, (str, bytes)):
            raise RuntimeError('Native message array is unavailable')
        values = list(raw)
        if any(not isinstance(value, str) for value in values):
            raise RuntimeError('Native message array contains non-text values')
        return values
    result, failure, called = None, None, False
    before = after = before_errors = after_errors = scoped_errors = []
    try:
        before, before_errors = messages('', '', 0), messages('', '', 2)
        called = True
        # v252 scripting documents no parameters. Supplying a log path is an
        # unsupported native overload even though PyAEDT exposes that option.
        result = hfss.validate_simple()
    except Exception as error:
        failure = error
    try:
        after, after_errors = messages('', '', 0), messages('', '', 2)
        scoped_errors = messages(project, design, 2)
    except Exception as error:
        failure = failure or error
    new_errors = (after_errors[len(before_errors):]
        if after_errors[:len(before_errors)] == before_errors else after_errors)
    actual_version = getattr(hfss.desktop_class, 'aedt_version_id', None)
    native_version = actual_version if type(actual_version) is str else None
    # Native positive/negative control v-20261030T043117.291Z established that
    # the installed 2025.2 gRPC transport returns bool True/False. This exception
    # is confined to that explicit version; generic scripting retains int 1.
    success_kind = ('documented_integer_one' if type(result) is int and result == 1 else
        'observed_v252_boolean_true' if type(result) is bool and result is True and native_version == '2025.2' else None)
    success = failure is None and success_kind is not None and not scoped_errors and not new_errors
    sanitize = lambda values: [_diagnostic_text(value, limit=None) for value in values]
    observed = {'native_return': result if type(result) in (int, bool, float, str, type(None)) else repr(result),
        'native_return_repr': _diagnostic_text(repr(result), limit=None),
        'native_return_type': type(result).__module__ + '.' + type(result).__qualname__,
        'native_success_contract': 'metaclaw.hfss-native-validation-success/1',
        'native_version': native_version, 'native_success_kind': success_kind,
        'normalized_success': success, 'native_validation_passed': success,
        'native_api': 'ValidateDesign()', 'native_call_performed': called, 'native_log_requested': False,
        'log': str(log), 'log_kind': 'generated_native_api_transcript',
        'transcript_generated_by': 'MetaClaw', 'native_written_log': False,
        'project': project, 'design': design, 'messages_before': sanitize(before),
        'messages_after': sanitize(after), 'errors_before': sanitize(before_errors),
        'errors_after': sanitize(after_errors), 'new_global_errors': sanitize(new_errors),
        'current_design_errors': sanitize(scoped_errors), 'messages_truncated': False,
        'sensitive_diagnostics_redacted': True}
    if failure is not None:
        observed['api_error'] = {'type': type(failure).__name__, 'message': _diagnostic_text(failure, limit=None)}
    with log.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('MetaClaw-generated native API transcript; this is not a native-written validation log.\n')
        json.dump(observed, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    observed.update(log_exists=True, log_bytes=log.stat().st_size)
    reason = None
    if failure is not None:
        reason = 'HFSS validation or native message retrieval failed'
    elif success_kind is None:
        reason = 'HFSS ValidateDesign did not return integer 1 or observed 2025.2 Boolean True: ' + observed['native_return_type'] + ' ' + observed['native_return_repr']
    elif scoped_errors or new_errors:
        reason = 'HFSS native validation has current-design or newly emitted errors'
    if reason is not None:
        error = NativeValidationFailure(reason, observed)
        raise error from failure
    return observed


def apply_and_validate(hfss, log):
    if hfss.change_validation_settings(entity_check_level='Strict', ignore_unclassified=False,
                                       skip_intersections=False) is not True:
        raise RuntimeError('Strict geometry validation settings were not applied')
    if hfss.change_design_settings({'Perform Minimal validation': False}) is not True:
        raise RuntimeError('Full native design validation settings were not applied')
    return native_validate(hfss, log)


def saved_policy(project, design_name):
    """Read selected design settings with scoped, duplicate-rejecting parsing.

    Binary trailers and cdata are never interpreted as property assignments.
    The scan is intentionally limited to validation settings, not geometry.
    """
    with Path(project).open('rb') as stream:
        raw = stream.read(64 * 1024 * 1024 + 1)
    if not raw or len(raw) > 64 * 1024 * 1024:
        raise ValueError('Saved validation settings require a nonempty project within 64 MiB')
    begin = re.compile(rb"^[ \t]*\$begin '((?:''|[^'])*)'[ \t]*$")
    end = re.compile(rb"^[ \t]*\$end '((?:''|[^'])*)'[ \t]*$")
    assignment = re.compile(rb"^[ \t]*(?:'((?:''|[^'])*)'|([A-Za-z_][A-Za-z0-9_ ]*))=(.*?)[ \t]*$")
    expected = {'EntityCheckLevel': 'Strict', 'IgnoreUnclassifiedObjects': 'false',
                'SkipIntersectionChecks': 'false'}
    stack, designs, active = [], [], None
    cdata = closed = False
    for line in raw.splitlines():
        line = line.removeprefix(b'\xef\xbb\xbf')
        if cdata:
            cdata = b'$end_cdata$' not in line
            continue
        if b'$begin_cdata$' in line:
            cdata = b'$end_cdata$' not in line
            continue
        match, finish = begin.fullmatch(line), end.fullmatch(line)
        if match:
            name = match[1].decode('utf-8').replace("''", "'")
            stack.append(name)
            if stack == ['AnsoftProject', 'HFSSModel']:
                active = {'name': [], 'minimal': [], 'policies': []}
            elif active is not None and name == 'ValidationOptions':
                active['policies'].append({k: [] for k in expected})
            continue
        if finish:
            name = finish[1].decode('utf-8').replace("''", "'")
            if not stack or stack[-1] != name:
                raise ValueError('Saved validation project has mismatched block boundaries')
            if stack == ['AnsoftProject', 'HFSSModel']:
                designs.append(active)
                active = None
            stack.pop()
            if name == 'AnsoftProject' and not stack:
                closed = True
                break
            continue
        prop = assignment.fullmatch(line)
        if prop and active is not None:
            key = (prop[1] or prop[2]).decode('utf-8').replace("''", "'")
            value = prop[3].decode('utf-8')
            if len(value) >= 2 and value[0] == value[-1] == "'":
                value = value[1:-1].replace("''", "'")
            if stack == ['AnsoftProject', 'HFSSModel']:
                if key == 'Name': active['name'].append(value)
                if key == 'Perform Minimal validation': active['minimal'].append(value)
            elif stack[-1:] == ['ValidationOptions'] and key in expected:
                active['policies'][-1][key].append(value)
    selected = [d for d in designs if d['name'] == [design_name]]
    if not closed or stack or cdata or len(selected) != 1:
        raise ValueError('Saved validation design is absent, ambiguous or incomplete')
    model = selected[0]
    if model['minimal'] != ['false'] or len(model['policies']) != 1:
        raise ValueError('Saved design did not retain full strict validation')
    if any(model['policies'][0][k] != [v] for k, v in expected.items()):
        raise ValueError('Saved strict geometry validation settings differ')
    return {**expected, 'Perform Minimal validation': 'false'}


def validate_reopened(project, design_name, output, log, *, hfss):
    design = project.SetActiveDesign(design_name)
    if (design is None or _design_name(design) != design_name
            or _design_name(hfss.odesign) != design_name
            or str(design.GetDesignType()) != 'HFSS'):
        raise RuntimeError('Freshly reopened validation design identity differs')
    evidence = native_validate(hfss, log)
    try:
        policy = saved_policy(output, design_name)
    except Exception as error:
        raise NativeValidationFailure(str(error), {**evidence, 'saved_policy_error': str(error)}) from error
    return {'native_validation': evidence, 'saved_validation_policy': policy}
