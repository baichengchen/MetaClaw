"""Opt-in owned antenna solve with unchanged global HPC configuration.

The default canonical P0 transaction is deliberately untouched. This policy
never attaches to protected sessions, changes a registry/configuration value,
or calls the PyAEDT resource-setting wrapper. Native profile allocations are
reported as observed, with no four-core claim inferred from a request.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import socket
import time

POLICY = 'isolated_readonly_dso_v1'


def environment_receipt(native_root):
    """Read host hardware before launch; native resource allocation stays separate."""
    import ctypes
    from datetime import datetime
    import platform
    import winreg
    require(os.name == 'nt', 'Windows hardware receipt required')
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        cpu_name = str(winreg.QueryValueEx(key, 'ProcessorNameString')[0]).strip()
    kilobytes = ctypes.c_ulonglong()
    require(ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kilobytes)) != 0,
            'Installed physical memory cannot be read')
    return {'schema': 'metaclaw.hfss-prelaunch-environment/1',
        'observed_at': datetime.now().astimezone().isoformat(timespec='milliseconds'),
        'native_output_root': str(Path(native_root).resolve()), 'hostname': platform.node(),
        'cpu_model': cpu_name, 'logical_cpu_count': os.cpu_count(),
        'installed_physical_memory_bytes': int(kilobytes.value)*1024,
        'operating_system': platform.platform(), 'python_version': platform.python_version(),
        'native_cpu_allocation': None, 'native_gpu_allocation': None,
        'allocation_evidence': 'actual native solve profile required; host inventory is not allocation'}


def require(ok, message):
    if not ok:
        raise ValueError('HFSS isolated antenna: ' + message)


T21_WORKLOAD = 'T21'


def explicit_t21_request(request):
    """True only for the explicitly declared frozen T21 patch case.

    Identity comes from the declared common field contract naming T21. The
    request must then carry exactly that frozen field roster, the explicit
    57/60/63 GHz power anchors, one declared patch design without selectable
    conductors, and the frozen 21-point scene of that design. Any other roster,
    geometry or contract is refused; nothing is admitted by array length or
    band range alone, so no T1 record can be relabelled T21 or the reverse.
    Returns False when no T21 contract identity is declared at all.
    """
    from metaclaw_core.patch_eng_v2_contract import build_scene, field_contract
    numerics = request.get('hfss_numerics', {}) if isinstance(request, dict) else {}
    samples = numerics.get('field_samples') if isinstance(numerics, dict) else None
    expected = field_contract(T21_WORKLOAD)
    if not (isinstance(samples, dict) and samples.get('output_contract_id') == expected['output_contract_id']):
        return False
    require(samples == expected['hfss_request'] and numerics.get('power_frequencies_hz') == expected['power_frequencies_hz'],
            'Declared T21 request must carry the exact frozen field roster and the explicit 57/60/63 GHz power anchors')
    candidate = request.get('candidate', {})
    design = candidate.get('id') if isinstance(candidate, dict) else None
    require(isinstance(design, str) and candidate.get('conductor_ids') == [],
            'Declared T21 request must name one frozen patch design without selectable conductors')
    try:
        frozen = build_scene(design, workload=T21_WORKLOAD)
    except ValueError:
        frozen = None
    require(frozen is not None and request.get('scene') == frozen and frozen['frequencies_hz'] == expected['frequencies_hz']
            and len(frozen['frequencies_hz']) == 21,
            'Declared T21 request is not the frozen 21-point patch design scene')
    return True


def selected(simir):
    meta = simir.get('metadata', {})
    design = meta.get('canonical_design', {})
    request = design.get('request', {})
    choice = request.get('hfss_numerics', {}).get('execution_policy')
    if choice is None:
        return False
    require(choice == POLICY and design.get('kind') == 'antenna_scene'
            and 'antenna_finite_conductivity' in meta,
            'Read-only DSO policy only admits exact 60GHz finite-conductor antennas')
    # The ordinary admitted scope is the exact single 60 GHz finite-conductor
    # antenna, unchanged. The only other admitted scope is the explicitly named
    # frozen T21 patch sweep; the short-circuit keeps the 60 GHz path untouched.
    require(request.get('scene', {}).get('frequencies_hz') == [60e9] or explicit_t21_request(request),
            'Read-only DSO policy only admits exact 60GHz finite-conductor antennas or the explicitly declared frozen T21 patch sweep')
    return True


def identity(row):
    require(isinstance(row, dict) and row.get('identity_readable') is True,
            'Protected process identity is unreadable')
    required = ('process_id', 'creation_time', 'executable', 'parent_process_id', 'windows_session_id')
    require(all(key in row for key in required), 'Protected process identity is incomplete')
    require(type(row['process_id']) is int and row['process_id'] > 0
            and type(row['creation_time']) in (int, float) and math.isfinite(row['creation_time'])
            and isinstance(row['executable'], str) and row['executable'], 'Invalid protected process identity')
    return tuple(row[key] for key in required)


def capture(backend):
    rows = backend.inventory_aedt_family_processes()
    keys = [identity(row) for row in rows]
    require(len({key[0] for key in keys}) == len(keys), 'Duplicate protected process identity')
    # Concurrent external meshing/solving is not an admitted benchmark condition.
    require(all(str(row.get('name', '')).casefold() in ('ansysedt.exe', 'ansysedtsv.exe') for row in rows),
            'Another native solve process is active')
    return rows


def protected_unchanged(backend, baseline, *, owned=()):
    previous = {identity(row)[0]: identity(row) for row in baseline}
    rows = backend.inventory_aedt_family_processes()
    current = {identity(row)[0]: identity(row) for row in rows}
    require(len(current) == len(rows), 'Duplicate current process identity')
    require(all(current.get(pid) == value for pid, value in previous.items()),
            'Protected AEDT process identity changed or disappeared')
    owned_rows = {identity(row)[0]: identity(row) for row in owned}
    allowed = set(owned_rows)
    require(not allowed.intersection(previous), 'Owned process overlaps a protected session')
    require(all(current.get(pid) == value for pid, value in owned_rows.items() if pid in current),
            'Owned process identity changed')
    require(set(current) <= set(previous) | allowed, 'Unrelated new AEDT process appeared')
    return {'verified': True, 'protected_process_ids': sorted(previous), 'owned_process_ids': sorted(allowed)}


def inspect_existing_journal(journal, root):
    """Use the existing validator without creating or reconciling host records."""
    root = Path(root)
    if not root.exists():
        require(not root.is_symlink(), 'Linked absent HPC journal')
        return {'existing': False, 'unresolved': 0}
    journal._require_no_linked_components(root, role='read-only host journal')
    journal._require_regular_directory(root, role='read-only host journal')
    require({p.name for p in root.iterdir()} == {'transactions', 'blocks'},
            'Incomplete or unknown host HPC journal layout')
    for name in ('transactions', 'blocks'):
        journal._require_regular_directory(root/name, role='read-only host journal subdirectory')
    for folder in (root/'transactions').iterdir():
        journal._require_regular_directory(folder, role='read-only transaction')
        state = journal._load_transaction(root, folder)
        require(state.terminal is not None, 'Unresolved global HPC transaction blocks read-only isolation')
    return {'existing': True, 'unresolved': 0}


def user_config_path():
    return Path.home()/'Documents'/'Ansoft'/'ElectronicsDesktop2024.2'/'config'/(
        (os.environ.get('COMPUTERNAME') or socket.gethostname()) + '_user.XML')


def configuration_snapshot(path=None):
    """Read bytes privately for equality; do not export user configuration data."""
    target = user_config_path() if path is None else Path(path)
    require(not target.is_symlink(), 'Linked user configuration is unsupported')
    exists = target.exists()
    if exists:
        require(target.is_file() and target.stat().st_size <= 16*1024*1024,
                'User configuration is not a bounded ordinary file')
    return target, exists, target.read_bytes() if exists else None


def configuration_unchanged(snapshot):
    path, exists, raw = snapshot
    current=path.read_bytes() if path.exists() else None
    if path.exists() is not exists or current != raw:
        detail=configuration_changed_keys(raw,current)
        raise ValueError('HFSS isolated antenna: Shared user configuration changed; this job cannot certify a read-only lifecycle; '+detail)
    return {'verified': True, 'global_configuration_setter_called': False,
            'user_config_path': str(path), 'user_config_existed': exists,
            'comparison': 'exact in-memory bytes; contents are not exported'}


def configuration_changed_keys(before,after):
    """Describe changed setting names only; never retain preference values."""
    from xml.etree import ElementTree
    if before is None or after is None:return 'configuration file presence changed'
    def keyed(raw):
        result={}
        def walk(node,parent):
            name=node.get('ObjectName',node.tag)
            path=parent+'/'+name
            # Values stay private in memory solely for the comparison.
            result.setdefault(path,[]).append((tuple(sorted(node.attrib.items())),(node.text or '').strip()))
            for child in node:walk(child,path)
        walk(ElementTree.fromstring(raw),'')
        return result
    try:
        left,right=keyed(before),keyed(after)
        changed=sorted(key for key in set(left)|set(right) if left.get(key)!=right.get(key))
        if not changed:return 'XML settings compare equal but serialized bytes differ'
        return 'changed setting paths (values withheld): '+', '.join(key[:300] for key in changed[:40])+(
            f'; {len(changed)-40} additional paths withheld' if len(changed)>40 else '')
    except Exception:return 'changed keys unavailable because XML parsing failed; values withheld'


def profile_observations(raw):
    """Parse reported quantities only; absent allocation fields remain unknown."""
    lines = raw.splitlines()
    terminals = [line.strip() for line in lines if re.fullmatch(
        r'\s*Stop Time:.*Status:\s*Normal Completion\s*', line)]
    require(len(terminals) == 1, 'Native profile lacks one normal completion row')
    resource_lines = [line.strip() for line in lines
                      if re.search(r'core|thread|processor|GPU|memory|machine', line, re.I)]
    require(resource_lines, 'Native resource profile has no observed resource records')
    cores = [int(v) for v in re.findall(r'(?:Number of (?:cores|processors)|NumCores|Cores)\s*[:=]\s*(\d+)', raw, re.I)]
    matrices = [int(v) for v in re.findall(r'\bMatrix size:\s*(\d+)', raw, re.I)]
    tetrahedra = [int(v) for v in re.findall(r'\bTetrahedra:\s*(\d+)', raw)]
    phase_times = []
    for line in lines:
        match = re.fullmatch(r'\s*(Initial Meshing|Adaptive Meshing|Frequency Sweep|Solution Process)\s{2,}Elapsed Time:\s*(\d+):(\d+):(\d+).*', line)
        if match:
            phase_times.append({'phase': match[1], 'seconds': 3600*int(match[2])+60*int(match[3])+int(match[4]),
                                'reported_resolution_seconds': 1, 'raw': line.strip()})
    return {'native_resource_lines': resource_lines, 'observed_core_counts': sorted(set(cores)),
            'native_matrix_sizes': matrices, 'native_tetrahedra_counts': tetrahedra,
            'native_phase_times': phase_times, 'native_terminal': terminals[0],
            'actual_allocation_fully_parsed': False,
            'allocation_limitations': 'core observations retained; GPU/device allocation requires an explicit profile row'}


def mesh_statistics(hfss, setup_name, destination):
    """Retain native per-object mesh statistics without inferring skin resolution."""
    path = Path(destination)
    require(not path.exists(), 'Native mesh-statistics target already exists')
    returned = hfss.export_mesh_stats(setup_name, variations='', output_file=str(path))
    require(Path(str(returned)).resolve() == path.resolve() and path.is_file()
            and 0 < path.stat().st_size <= 32*1024*1024, 'Native mesh statistics missing')
    from .units import read_native_length_unit, canonical_length_unit
    native_units = read_native_length_unit(hfss.modeler)
    return {'path':str(path), 'native_api':'ExportMeshStats',
        'model_length_unit_readback': native_units,
        'canonical_model_length_unit': canonical_length_unit(native_units),
        'unit_readback_api': 'oeditor.GetModelUnits',
        'mesh_file_units_independently_labeled': False,
        'critical_length_qualification':False,
        'limitation':'Raw length values retain their native model-unit carrier; the export does not independently label units. Per-object extrema do not establish skin-layer resolution or convergence'}


def fresh_profile_evidence(raw, began_local, ended_local, *, prior_raw=None):
    """Require a new native matrix solve within this Analyze wall-clock window.

    Native timestamps have one-second resolution. Clock values are interpreted
    in the same local timezone as the caller's wall-clock observations.
    """
    from datetime import datetime, timedelta
    start_rows = re.findall(r'Solution Process\s+Start Time:\s*(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}),', raw)
    stop_rows = re.findall(r'Stop Time:\s*(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}),\s*Status:\s*Normal Completion', raw)
    require(len(start_rows) == len(stop_rows) == 1, 'Fresh profile requires one native start and stop timestamp')
    start, stop = (datetime.strptime(row, '%m/%d/%Y %H:%M:%S') for row in (start_rows[0], stop_rows[0]))
    require(began_local-timedelta(seconds=1) <= start <= stop <= ended_local+timedelta(seconds=1),
            'Native profile timestamps do not belong to the current Analyze call')
    require(re.search(r'^\s*Matrix Solve\s+\d{2}:\d{2}:\d{2}\s+.*Matrix size:\s*[1-9][0-9]*', raw, re.M)
            and re.search(r'^\s*Field Recovery\s+\d{2}:\d{2}:\d{2}\s+', raw, re.M),
            'Current native profile does not prove matrix solve and field recovery')
    require(prior_raw is None or prior_raw != raw, 'Native profile is unchanged from the saved answer')
    return {'verified': True, 'native_start_local': start.isoformat(), 'native_stop_local': stop.isoformat(),
            'analyze_start_local': began_local.isoformat(), 'analyze_stop_local': ended_local.isoformat(),
            'native_timestamp_resolution_seconds': 1,
            'new_matrix_solve_and_field_recovery': True, 'saved_answer_retrieval': False}


def solve(hfss, setup, evidence_dir, *, backend, fresh_project=True,
          require_fresh_profile=False, prior_profile_text=None):
    """Fresh project solve using existing allocation, without a global setter."""
    root = Path(evidence_dir)
    before = hfss.odesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS')
    snapshot = configuration_snapshot()
    from datetime import datetime
    start = time.monotonic_ns(); began_local = datetime.now()
    # Hfss.analyze_setup(cores=...) changes global DSO. Native Analyze does not
    # request any resource reconfiguration. A new canonical project has no mesh.
    returned = hfss.odesign.Analyze(setup.name, True)
    stop = time.monotonic_ns(); ended_local = datetime.now()
    after = hfss.odesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS')
    require(before == after, 'Active global DSO selection changed during solve')
    unchanged = configuration_unchanged(snapshot)
    path = root/'isolated-native.prof'
    require(not path.exists(), 'Native solve profile target already exists')
    exported = hfss.export_profile(setup.name, variation='', output_file=str(path))
    require(Path(str(exported)).resolve() == path.resolve() and path.is_file()
            and 0 < path.stat().st_size <= 32*1024*1024, 'Fresh native solve profile missing')
    raw = path.read_text(encoding='latin-1')
    observations = profile_observations(raw)
    freshness = fresh_profile_evidence(raw, began_local, ended_local, prior_raw=prior_profile_text) if require_fresh_profile else None
    return {'schema': 'metaclaw.hfss-isolated-readonly-solve/1', 'policy': POLICY,
        'accepted': True, 'fresh_project_solve': fresh_project, 'native_analyze_completed': True,
        'native_analyze_return': returned, 'analyze_setup_returned_true': False,
        'requested_cores': None, 'requested_gpus': None, 'allocation_policy': 'unchanged native configuration',
        'active_configuration': str(before), 'configuration_unchanged': unchanged,
        'profile_path': str(path), **observations, 'solve_wall_seconds': (stop-start)/1e9,
        'convergence_verified': False,
        **({'fresh_profile': freshness} if freshness is not None else {})}
