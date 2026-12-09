"""Bounded official Ruby KLayout DRC/LVS runner for retained inverse evidence."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

import psutil
from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_solvers.rfic_amplifier.circuit import _kill_owned

def connectivity_intent(geometry,*,reference_label='VSS'):
    """Strict LVS-only source intent, never a replacement native/RF model.

    Official LVS connects continuous pwell and its contacts ideally. Therefore
    its connectivity reference has substrate in net 0, including both ptap1
    terminals; this is not a finite-conductivity bulk circuit. The PDK extractor
    reports emitter width/height in the global layout axes. Derive that known
    orientation convention before extraction, checking both source dimensions
    and Nx; do not ignore or fit a mismatched extracted dimension.
    """
    from .partition import compact_devices
    if reference_label not in ('0','VSS'):raise ValueError('Only bijective reference label alias admitted')
    if geometry['partition']['devices'] != compact_devices():
        raise ValueError('LVS intent requires the unchanged five source devices')
    layout=geometry['layout']
    transistor=[i for i in layout['instances'] if i.get('circuit_instance_id')=='npn13G3']
    if len(transistor)!=1:raise ValueError('One source transistor instance required')
    cell=transistor[0]['cell_id']
    refs=[r for c in layout['cells'] for r in c.get('references',[]) if r['cell_id']==cell]
    if len(refs)!=1 or refs[0]['magnification']!=1 or refs[0]['x_reflection']:
        raise ValueError('Unqualified transistor transform')
    rotation=refs[0]['rotation_deg']%360
    if rotation not in (0,90,180,270):raise ValueError('Only orthogonal source transform admitted')
    labels=[r['text'] for r in layout['labels'] if r['cell_path']==transistor[0]['cell_path']]
    if 'Ae=10*1*0.07*0.90' not in labels:
        raise ValueError('Actual source Nx and emitter dimensions are absent')
    we,le=(900,70) if rotation in (90,270) else (70,900)
    text=f'''* Connectivity-only intent: continuous pwell is one LVS net.
* This is not the native DC/RF substrate model and must never be simulated.
* Official global-bbox convention; source emitter 70nm x 900nm, rotation {rotation:g} deg.
.subckt rfic_inverse_resolved RF_IN MATCH_BIAS COLLECTOR_EXT 0
Qnpn13G3 COLLECTOR_EXT B 0 0 npn13G2 Nx=10 we={we}n le={le}n m=1
CCQ1 MATCH_BIAS RF_IN 0 rfcmim w=7u l=7u wfeed=3u m=1
CC13 B MATCH_BIAS 0 rfcmim w=8.2u l=8.2u wfeed=3u m=1
RR1 B MATCH_BIAS 0 rhigh w=.5u l=1.72u b=0 ps=0 m=1
RSUB_TAP 0 0 ptap1 w=2u l=2u A=4p P=8u
.ends rfic_inverse_resolved
'''
    # The unchanged official C-line parser reads numeric third node 0 as a
    # capacitor value. An alphabetic alias triggers its documented 3T path.
    text='\n'.join(' '.join(reference_label if token=='0' else token for token in line.split())
                   if line and not line.startswith('*') else line for line in text.split('\n'))
    return text,dict(schema='metahz.rfic-scoped-LVS-intent/1',native_simulation_admitted=False,
        transistor_source_emitter_um=[.07,.90],transistor_Nx=10,rotation_deg=rotation,
        official_extracted_global_emitter_nm=[we,le],compact_equations_unchanged=True,
        substrate='Official continuous-pwell connectivity only; finite bulk physics remains unqualified',
        rule_sources=['rule_decks/custom_bjt_extractor.lvs:188',
                      'rule_decks/general_connections.lvs:27','rule_decks/cap_connections.lvs:34'],
        parameter_values_fitted_to_extraction=False,topology_ignores_disabled=False,
        reference_label_mapping={'0':reference_label},
        numeric_reference_parser_source='rule_decks/custom_reader.lvs:43-67,252-265')


def run(mode, layout, topcell, out, *, ledger, pdk_root, executable, schematic=None, timeout=300):
    PDK=Path(pdk_root).resolve();EXE=Path(executable).resolve()
    if mode not in ('drc','lvs'):raise ValueError('Unknown official check')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = PDK/'libs.tech/klayout/tech'/mode
    rule = 'sg13g2.lvs' if mode == 'lvs' else 'ihp-sg13g2.drc'
    shutil.copyfile(layout, out/'input.gds')
    shutil.copytree(source/'rule_decks', out/'rule_decks')
    shutil.copyfile(source/rule, out/rule)
    shutil.copyfile(PDK.parent/'LICENSE', out/'IHP-LICENSE')
    version = subprocess.run([str(EXE), '-b', '-v'], capture_output=True, text=True, timeout=20).stdout.strip()
    if version != 'KLayout 0.30.5':
        raise RuntimeError('Unexpected KLayout identity '+version)
    report = out/('result.lvsdb' if mode == 'lvs' else 'result.lyrdb')
    options = {'input': str(out/'input.gds'), 'topcell': topcell, 'report': str(report),
               'log': str(out/'native.log'), 'run_mode': 'flat'}
    if mode == 'lvs':
        options.update(target_netlist=str(out/'extracted.cir'), no_simplify='true',
                       top_lvl_pins='true', ignore_top_ports_mismatch='false',
                       disable_tap_extraction='false', net_only='false' if schematic else 'true')
        if schematic:
            shutil.copyfile(schematic, out/'schematic.cir')
            options['schematic'] = str(out/'schematic.cir')
    else:
        shutil.copyfile(PDK/'libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech_mod.json', out/'technology.json')
        options.update(threads='2', tables='main', density='false', no_feol='false', no_beol='false',
                       no_offgrid='false', no_angle='false', disable_extra_rules='false',
                       drc_json=str(out/'technology.json'),
                       drc_json_default=str(out/'rule_decks/sg13g2_tech_default.json'))
    command = [str(EXE), '-b', '-r', str(out/rule)]
    for name, value in options.items():
        command += ['-rd', name+'='+value]
    with ledger.run(family='qualification', case='official_PDK_'+mode, engine=version,
                    timeout_seconds=timeout, resources={'native_launches': 1, 'threads': 2, 'layout_top': topcell}, heavy=False) as receipt:
        receipt['peak_rss_bytes'] = 0
        start = time.monotonic()
        with (out/'stdout.log').open('wb') as stdout, (out/'stderr.log').open('wb') as stderr:
            process = subprocess.Popen(command, cwd=out, stdout=stdout, stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            receipt['native_pid'] = process.pid
            try:
                while process.poll() is None:
                    if time.monotonic()-start > timeout:
                        raise TimeoutError('Official PDK check reached allocated timeout')
                    try:
                        native = psutil.Process(process.pid)
                        rss = sum(p.memory_info().rss for p in [native, *native.children(recursive=True)] if p.is_running())
                    except psutil.NoSuchProcess:
                        rss = 0
                    receipt['peak_rss_bytes'] = max(receipt['peak_rss_bytes'], rss)
                    if rss > min(ledger.allocation['ram_bytes'], 16*1024**3):
                        raise MemoryError('Official PDK check exceeded memory reservation')
                    time.sleep(.05)
                receipt['exit_code'] = process.returncode
            except BaseException:
                _kill_owned(process)
                receipt['exit_code'] = process.poll()
                raise
        receipt['artifact_bytes'] = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if process.returncode or not report.exists():
            raise RuntimeError('Official PDK native execution failed; see '+str(out/'stderr.log'))
    if mode == 'drc':
        xml = ET.parse(report)
        violations = {}
        for item in xml.findall('.//items/item'):
            category = item.findtext('category', '')
            violations[category] = violations.get(category, 0)+1
        passed = not violations
        check = {'violation_count': sum(violations.values()), 'violating_categories': violations,
                 'excluded_checks': ['Full-die density/finishing and antenna-specific finishing are outside this design-window run']}
    else:
        log = (out/'native.log').read_text(encoding='utf-8', errors='replace')
        passed = bool(schematic and 'Congratulations! Netlists match.' in log)
        check = {'comparison_requested': bool(schematic), 'extracted_netlist': str(out/'extracted.cir'),
                 'netlist_match': passed, 'top_port_mismatch_ignored': False, 'tap_extraction_enabled': True}
    result = {'schema': 'metahz.rfic-official-PDK-check/1', 'engine': version, 'mode': mode,
              'command': command, 'source_layout': str(Path(layout).resolve()), 'source_top': topcell,
              'native_executed': True, 'passed': passed, 'receipt': receipt, **check}
    yaml_io.write_yaml(out/'result.yaml', result, overwrite=False)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['drc', 'lvs'], required=True)
    parser.add_argument('--pdk-root', required=True)
    parser.add_argument('--executable', required=True)
    parser.add_argument('--layout', required=True)
    parser.add_argument('--topcell', required=True)
    parser.add_argument('--schematic')
    parser.add_argument('--out', required=True)
    parser.add_argument('--campaign-root', required=True)
    args = parser.parse_args()
    result = run(args.mode, args.layout, args.topcell, args.out, ledger=CampaignLedger(args.campaign_root),
                 pdk_root=args.pdk_root,executable=args.executable,schematic=args.schematic)
    print(args.mode+': '+('passed' if result['passed'] else 'completed_with_unpassed_checks'))
