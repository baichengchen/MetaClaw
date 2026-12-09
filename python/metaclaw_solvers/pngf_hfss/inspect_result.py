"""Open a disposable native result copy and expose only existing HFSS data.

This user-requested viewer never analyzes, edits a setup, or closes the visible
Desktop. It detaches after handing the newly owned session to the user.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import socket
import time

from .contract import require, validate_input
from .native import AEDT, SETUP, check_license, expression_data, preflight, stamp
from .runner import project_path_gate, write_record
from . import records
from .supervisor import read_latest_snapshot
from metaclaw_core import yaml_io


def inventory(path: Path) -> dict:
    return {item.relative_to(path).as_posix(): (item.stat().st_size, item.stat().st_mtime_ns)
            for item in path.rglob('*') if item.is_file()}


def inspect_result(source: Path, output: Path, *, open_visible: bool = False, original_records: bool = False) -> dict:
    require(open_visible is True, 'Visible Desktop handoff requires explicit request')
    source = source.resolve(); output = output.resolve()
    (model,candidate,job),original_records=records.input_bundle(source,original=original_records)
    prior=read_latest_snapshot(source/('run.json' if original_records else 'run.yaml'),original=original_records)
    validate_input(model, candidate, job)
    require(prior.get('schema')=='metaclaw.pngf-hfss-native-run/'+('1' if original_records else '2'), 'Source run generation mismatch')
    require(prior['source'] == model['source'], 'Source run differs from comparison input')
    require(records.read(source/('native-input-verification.json' if original_records else 'native-input-verification.yaml'),
                         'native-input-verification',original=original_records)['passed'] is True,
            'Native source input verification is required')
    project = source / 'native-saved.aedt'
    results = source / 'native-saved.aedtresults'
    require(project.is_file() and results.is_dir(), 'Native checkpoint and result tree required')
    require(not output.exists() and output != source and source not in output.parents,
            'Viewer output must be a fresh separate directory')
    target = output / project.name
    project_path_gate(target)
    installation = preflight()
    original = project.read_bytes(); original_results = inventory(results)
    require(original_results, 'No retained native results')
    output.mkdir(parents=True, exist_ok=False)
    target.write_bytes(original)
    shutil.copytree(results, output / results.name)
    require((output / results.name).is_dir() and inventory(output / results.name) == original_results,
            'Copied native result inventory differs')
    report = {'schema': 'metaclaw.pngf-hfss-existing-result-view/2', 'startedAt': stamp(),
              'source': model['source'], 'sourceRun': str(source), 'project': str(target),
              'sourceRunAccepted': prior.get('passed') is True, 'analysisRequested': False, 'sourceRecordsOriginal': original_records, 'newExecutionAuthorized': False,
              'convergenceAccepted': False, 'fullSweepAccepted': False, 'errors': [],
              'existingResultBytes': sum(value[0] for value in original_results.values()),
              'userVisibleHandoffRequested': True, 'stage': 'copied'}
    write_record(output / 'installation-preflight.yaml', installation)

    def checkpoint(stage):
        report.update(stage=stage, updatedAt=stamp())
        write_record(output / 'inspection.yaml', report)

    h = None; owned = None
    try:
        report['licenseCheckouts'] = check_license()
        import psutil
        from ansys.aedt.core import Hfss
        before = {p.pid: p.create_time() for p in psutil.process_iter(['name'])
                  if p.info['name'] and p.info['name'].casefold() == 'ansysedt.exe'}
        report['preExistingDesktopIdentities'] = [{'pid':pid,'creationTime':created} for pid,created in before.items()]
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0)); port = reserved.getsockname()[1]
        launch = time.time()
        report.update(requestedGrpcPort=port, desktopLaunchStartedAtEpochSeconds=launch)
        checkpoint('launching_visible_desktop')
        h = Hfss(project=str(target), design='PNGF_Candidate', version='2024.2',
                 non_graphical=False, new_desktop=True, close_on_exit=False,
                 remove_lock=False, port=port)
        process = psutil.Process(int(h.desktop_class.aedt_process_id))
        require(process.pid not in before and process.create_time() >= launch-2 and
                Path(process.exe()).resolve() == AEDT.resolve() and h.desktop_class.port == port,
                'Viewer Desktop ownership not established')
        owned = {'pid': process.pid, 'creationTime': process.create_time(), 'executable': process.exe(),
                 'grpcPort': port, 'version': str(h.odesktop.GetVersion())}
        require(owned['version'].startswith('2024.2') and h.design_name == 'PNGF_Candidate',
                'Wrong viewer version or design')
        report['ownedDesktop'] = owned
        checkpoint('reading_existing_solutions')
        report['availableSweeps'] = list(h.existing_analysis_sweeps)
        expressions = ['S(Feed,Feed)', 'Z(Feed,Feed)']
        traces = []
        for solution in report['availableSweeps']:
            if solution not in (SETUP+' : LastAdaptive', SETUP+' : PNGF_Samples'):
                continue
            try:
                data = h.post.get_solution_data(expressions=expressions, setup_sweep_name=solution,
                                                domain='Sweep', variations={'Freq': ['All']},
                                                primary_sweep_variable='Freq')
                require(data and all(name in data.expressions for name in expressions), 'No existing S/Z data')
                grid, s11 = expression_data(data, expressions[0])
                zgrid, impedance = expression_data(data, expressions[1])
                require(grid == zgrid and grid and data.units_data[expressions[0]] == '',
                        'Existing S/Z samples or dimensionless S units differ')
                traces.append({'solution': solution, 'frequencyHz': grid, 's11Complex': s11,
                               'nativeImpedanceValues': impedance,
                               'reportedImpedanceUnit': data.units_data[expressions[1]],
                               'impedanceUnitVerified': data.units_data[expressions[1]] in ('ohm', 'Ohm'),
                               'referenceOhm': 50, 'referencePlane': 'feed',
                               'convergenceAccepted': False, 'sourceRunAccepted': False})
            except Exception as error:
                report['errors'].append(solution+': '+str(error))
        report['existingTraces'] = traces
        write_record(output / 'existing-hfss-traces.yaml', {'source': model['source'], 'traces': traces,
                    'scope': 'Diagnostic retained native data after timeout. No new solve and no full-sweep acceptance.'})
        checkpoint('existing_data_extracted')
        if traces:
            try:
                chart = h.post.create_report(expressions='dB(S(Feed,Feed))',
                    setup_sweep_name=traces[0]['solution'], domain='Sweep', variations={'Freq':['All']},
                    primary_sweep_variable='Freq', plot_name='DIAGNOSTIC - incomplete S11')
                report['nativeReportCreated'] = bool(chart)
                if chart:
                    report['viewerCopySaved'] = h.save_project() is True
            except Exception as error:
                report['errors'].append('Native chart: '+str(error))
        try:
            h.odesktop.RestoreWindow()
            h.modeler.fit_all()
        except Exception as error:
            report['displayNote'] = str(error)
        checkpoint('handing_visible_desktop_to_user')
    except Exception as error:
        report['errors'].append(type(error).__name__+': '+str(error))
        checkpoint('inspection_failed')
    finally:
        if h is not None and owned is not None:
            # This is the user's requested visible result viewer. Detach only;
            # do not close its project/Desktop or pass it to timeout cleanup.
            try:
                report['detachedWithoutClosing'] = h.release_desktop(close_projects=False, close_desktop=False) is True
                report['desktopLeftOpenForUser'] = process.is_running() and process.create_time() == owned['creationTime']
            except Exception as error:
                report['errors'].append('Viewer detach: '+str(error))
        report['originalProjectUnchanged'] = project.read_bytes() == original
        report['originalResultInventoryUnchanged'] = inventory(results) == original_results
        report['completedAt'] = stamp()
        checkpoint('viewer_open' if report.get('desktopLeftOpenForUser') else 'inspection_finished')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--open-visible', action='store_true')
    parser.add_argument('--original-records',action='store_true',help='Explicit inspection of an original run; no analysis')
    args = parser.parse_args()
    report = inspect_result(args.source_root, args.output, open_visible=args.open_visible, original_records=args.original_records)
    print(yaml_io.dumps({'report': str(args.output/'inspection.yaml'), 'viewerOpen': report.get('desktopLeftOpenForUser'),
                      'existingTraceCount': len(report.get('existingTraces', [])), 'errors': report['errors']}))
    return 0 if report.get('desktopLeftOpenForUser') else 1


if __name__ == '__main__':
    raise SystemExit(main())
