"""PDK pipeline admission controls; synthetic reports are parser fixtures only."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from metaclaw_solvers.circuit_engine import pdk_layout as pdk


@pytest.fixture(autouse=True)
def remove_owned_test_tree(tmp_path):
    yield
    target = tmp_path.resolve()
    if target.is_relative_to(tmp_path.parent.resolve()) and target != tmp_path.parent.resolve():
        shutil.rmtree(target)


@pytest.fixture
def frozen():
    target = {'schema': 'metaclaw.r6-target/1', 'backend_id': 'harp_v1',
              'temperature_c': 27., 'device': {'model': 'npn13G2', 'Nx': 4, 'Ny': 1,
              'sw_nqs': 0, 'terminals': ['c', 'b', 'e', 'bn']}}
    layout = {'target': deepcopy(target), 'physical_layout_sealed': False,
              'parts': [{'id': 'XQ', 'model': 'npn13G2', 'kind': 'X',
                         'parameters': [['Nx', 4], ['sw_nqs', 0]],
                         'pins': [{'name': name, 'net_id': net} for name, net in
                                  [('c', 'c'), ('b', 'b'), ('e', '0'), ('bn', '0')]]}],
              'omissions': ['RFIC_COPPER_TRANSITION_UNADMITTED',
                            'NPN13G2_NX4_LAYOUT_LVS_UNAVAILABLE',
                            'MATCHING_FOOTPRINTS_NOT_EXTRACTED',
                            'SEPARATE_ANTENNA_BLOCK_UNADMITTED']}
    return {'target': target, 'layout': layout,
            'schematic': 'Synthetic ordered input fixture\nXQ c b 0 0 npn13G2 Nx=4 sw_nqs=0\n.end\n'}


def input_files(tmp_path, frozen):
    manifest = tmp_path/'TARGET_MANIFEST.json'
    layout = tmp_path/'PHYSICAL_LAYOUT.json'
    schematic = tmp_path/'DERIVED_SCHEMATIC.cir'
    manifest.write_text(json.dumps(frozen['target']), encoding='utf-8')
    layout.write_text(json.dumps(frozen['layout']), encoding='utf-8')
    schematic.write_text(frozen['schematic'], encoding='utf-8')
    return manifest, layout, schematic


def test_load_inputs_preserves_exact_frozen_target(tmp_path, frozen):
    inputs = pdk.load_inputs(*input_files(tmp_path, frozen))
    assert inputs == frozen
    assert inputs['target']['device']['Nx'] == 4
    assert inputs['layout']['target'] == inputs['target']


@pytest.mark.parametrize('mutation', ['target_mismatch', 'model', 'nx', 'sw_nqs',
                                      'pin_order', 'pin_net', 'schematic_nx',
                                      'schematic_pin', 'missing_device'])
def test_load_inputs_rejects_changed_device_binding(tmp_path, frozen, mutation):
    transistor = next(p for p in frozen['layout']['parts'] if p['id'] == 'XQ')
    if mutation == 'target_mismatch':
        frozen['layout']['target']['temperature_c'] += 1.
    elif mutation in ('model', 'nx', 'sw_nqs'):
        key, value = {'model': ('model', 'npn13G2L'), 'nx': ('Nx', 3),
                      'sw_nqs': ('sw_nqs', 1)}[mutation]
        frozen['target']['device'][key] = value
        frozen['layout']['target'] = deepcopy(frozen['target'])
        if key == 'model':
            transistor['model'] = value
            frozen['schematic'] = frozen['schematic'].replace('npn13G2', value)
        else:
            transistor['parameters'] = [[k, value if k == key else v]
                                        for k, v in transistor['parameters']]
            frozen['schematic'] = frozen['schematic'].replace(
                'Nx=4' if key == 'Nx' else 'sw_nqs=0', f'{key}={value}')
    elif mutation == 'pin_order':
        transistor['pins'][0], transistor['pins'][1] = transistor['pins'][1], transistor['pins'][0]
    elif mutation == 'pin_net':
        transistor['pins'][0]['net_id'] = 'different_collector'
    elif mutation == 'schematic_nx':
        frozen['schematic'] = frozen['schematic'].replace('Nx=4', 'Nx=3')
    elif mutation == 'schematic_pin':
        frozen['schematic'] = frozen['schematic'].replace('XQ c b 0 0', 'XQ b c 0 0')
    else:
        frozen['layout']['parts'].remove(transistor)
    with pytest.raises(ValueError):
        pdk.load_inputs(*input_files(tmp_path, frozen))


@pytest.mark.parametrize('mutation', ['missing_device', 'missing_parts', 'duplicate_parameter',
                                      'boolean_nx', 'boolean_ny', 'boolean_sw_nqs'])
def test_load_inputs_rejects_malformed_or_ambiguous_structure(tmp_path, frozen, mutation):
    if mutation == 'missing_device':
        del frozen['target']['device']
        frozen['layout']['target'] = deepcopy(frozen['target'])
    elif mutation == 'missing_parts':
        del frozen['layout']['parts']
    elif mutation == 'duplicate_parameter':
        frozen['layout']['parts'][0]['parameters'].append(['Nx', 4])
    else:
        key = {'boolean_nx': 'Nx', 'boolean_ny': 'Ny', 'boolean_sw_nqs': 'sw_nqs'}[mutation]
        frozen['target']['device'][key] = False if key == 'sw_nqs' else True
        frozen['layout']['target'] = deepcopy(frozen['target'])
    with pytest.raises(ValueError):
        pdk.load_inputs(*input_files(tmp_path, frozen))


def test_klayout_command_keeps_paths_and_values_as_single_arguments():
    executable = Path('C:/Program Files/KLayout/klayout_app.exe')
    deck = Path('D:/source PDK/sg13g2.lvs')
    command = pdk.klayout_command(executable, deck, {
        'input': 'D:/candidate layout/device.gds', 'net_only': False,
        'top_lvl_pins': True, 'threads': 8,
    })
    assert isinstance(command, list)
    assert command[0] == str(executable)
    assert command[command.index('-r')+1] == str(deck)
    assert 'input=D:/candidate layout/device.gds' in command
    assert 'net_only=false' in command
    assert 'top_lvl_pins=true' in command
    assert 'threads=8' in command
    assert all(not value.startswith(('\"', "'")) for value in command)


@pytest.mark.parametrize('name', ['input -rd net_only', 'input;echo', '', '1input'])
def test_klayout_command_rejects_malformed_variable_names(name):
    with pytest.raises(ValueError):
        pdk.klayout_command('klayout_app.exe', 'original.lvs', {name: 'value'})


def drc_file(tmp_path, items='', categories=None, cells=None):
    if categories is None:
        categories = '''<category><name>TopMetal2</name><description>metal</description>
          <categories><category><name>width</name><description>width</description>
          <categories/></category></categories></category>
          <category><name>Via</name><description>via</description><categories/></category>'''
    if cells is None:
        cells = '<cell><name>TOP</name></cell>'
    path = tmp_path/'result.lyrdb'
    path.write_text(f'''<?xml version="1.0" encoding="utf-8"?>
      <report-database><description>Fixture</description><original-file>fixture.gds</original-file>
      <generator>KLayout</generator><top-cell>TOP</top-cell>
      <categories>{categories}</categories><cells>{cells}</cells><items>{items}</items>
      </report-database>''', encoding='utf-8')
    return path


def drc_item(category):
    return f'''<item><tags/><category>{category}</category><cell>TOP</cell>
      <visited>false</visited><multiplicity>1</multiplicity><image/><values/>
      </item>'''


def test_parse_drc_accepts_empty_complete_database(tmp_path):
    result = pdk.parse_drc(drc_file(tmp_path))
    assert result['status'] == 'pass'
    assert result['violation_count'] == 0
    assert result['violations'] == {}


def test_parse_drc_counts_every_quoted_hierarchical_class(tmp_path):
    items = drc_item("'TopMetal2'.'width'")*2 + drc_item("'Via'")
    result = pdk.parse_drc(drc_file(tmp_path, items))
    assert result['status'] == 'fail'
    assert result['violation_count'] == 3
    assert sorted(result['violations'].values()) == [1, 2]
    assert any('TopMetal2' in key and 'width' in key for key in result['violations'])


@pytest.mark.parametrize('mutation', ['missing', 'invalid_xml', 'wrong_root',
                                      'missing_categories', 'missing_items',
                                      'missing_cells', 'unknown_class', 'missing_class'])
def test_parse_drc_rejects_incomplete_or_ambiguous_reports(tmp_path, mutation):
    path = drc_file(tmp_path)
    if mutation == 'missing':
        path.unlink()
    elif mutation == 'invalid_xml':
        path.write_text('<report-database>', encoding='utf-8')
    elif mutation == 'wrong_root':
        path.write_text('<not-a-report><items/></not-a-report>', encoding='utf-8')
    elif mutation in ('missing_categories', 'missing_items', 'missing_cells'):
        import xml.etree.ElementTree as ET
        tree = ET.parse(path)
        root = tree.getroot()
        root.remove(root.find(mutation.removeprefix('missing_')))
        tree.write(path, encoding='utf-8')
    elif mutation == 'unknown_class':
        path = drc_file(tmp_path, drc_item("'unregistered'"))
    else:
        path = drc_file(tmp_path, drc_item(''))
    with pytest.raises(ValueError):
        pdk.parse_drc(path)


LVS_SUCCESS = '''Starting SG13G2 LVS runset
Starting SG13G2 LVS DEVICES EXTRACTION
Starting BJT EXTRACTION
Starting SG13G2 LVS Comparison in strict port mode.
flag_missing_ports enabled: missing/mislabeled top-level ports are treated as errors.
INFO : Congratulations! Netlists match.
LVS Total Run time 0.100000 seconds
'''


def lvs_files(tmp_path, text=LVS_SUCCESS):
    log = tmp_path/'lvs.log'
    database = tmp_path/'result.lvsdb'
    extracted = tmp_path/'extracted.cir'
    log.write_text(text, encoding='utf-8')
    database.write_text('native database placeholder for parser-only fixture', encoding='utf-8')
    extracted.write_text('.SUBCKT TOP c b e sub\nQ1 c b e sub npn13G2 Nx=4\n.ENDS\n', encoding='utf-8')
    return log, database, extracted


def test_parse_lvs_requires_completed_strict_extracted_comparison(tmp_path):
    result = pdk.parse_lvs(*lvs_files(tmp_path), 0)
    assert result['status'] == 'pass'
    assert result['matched'] is True


def test_parse_lvs_records_native_mismatch(tmp_path):
    log = LVS_SUCCESS.replace('INFO : Congratulations! Netlists match.', "ERROR : Netlists don't match")
    result = pdk.parse_lvs(*lvs_files(tmp_path, log), 0)
    assert result['status'] == 'fail'
    assert result['matched'] is False


@pytest.mark.parametrize('mutation', ['no_banner', 'no_completion', 'nonzero_exit',
                                      'net_only', 'layout_netlist', 'no_strict_ports',
                                      'missing_log', 'missing_db', 'missing_extracted',
                                      'empty_db', 'empty_extracted'])
def test_parse_lvs_never_promotes_incomplete_or_skipped_execution(tmp_path, mutation):
    text = LVS_SUCCESS
    if mutation == 'no_banner':
        text = text.replace('INFO : Congratulations! Netlists match.', '')
    elif mutation == 'no_completion':
        text = text.replace('LVS Total Run time 0.100000 seconds', '')
    elif mutation == 'net_only':
        text += '\nNET_ONLY enabled: apply extraction netlist options and skip comparison.\n'
    elif mutation == 'layout_netlist':
        text += '\nLAYOUT_NETLIST enabled: skipping derivations/connectivity/extraction and loading layout netlist from file.\n'
    elif mutation == 'no_strict_ports':
        text = text.replace('Comparison in strict port mode.', 'Comparison')
        text = text.replace('flag_missing_ports enabled: missing/mislabeled top-level ports are treated as errors.', '')
    files = lvs_files(tmp_path, text)
    index = {'missing_log': 0, 'missing_db': 1, 'missing_extracted': 2,
             'empty_db': 1, 'empty_extracted': 2}.get(mutation)
    if index is not None:
        if mutation.startswith('empty_'):
            files[index].write_text('', encoding='utf-8')
        else:
            files[index].unlink()
    result = pdk.parse_lvs(*files, 1 if mutation == 'nonzero_exit' else 0)
    assert result['status'] != 'pass'
    assert result['matched'] is False


def successful_reports():
    drc = {variant: {deck: {'status': 'pass', 'completed': True,
                          'violation_count': 0, 'violations': {}}
                     for deck in ('main', 'density', 'maximal', 'antenna')}
           for variant in ('device', 'proposal')}
    lvs = {variant: {'status': 'pass', 'matched': True, 'native_database': {
                     'status': 'pass', 'all_circuits_match': True, 'expected_device': True}}
           for variant in ('device', 'proposal')}
    return {'status': 'pass'}, drc, lvs


def test_device_closure_never_seals_remaining_physical_omissions(frozen):
    generation, drc, lvs = successful_reports()
    result = pdk.assess_receipt(frozen, generation, drc, lvs)
    assert result['schema'] == 'metaclaw.pdk-layout/1'
    assert result['target_manifest'] == frozen['target']
    assert result['layout'] == frozen['layout']
    assert result['device_layout_drc_lvs_closed'] is True
    assert result['physical_layout_sealed'] is False
    assert result['net_to_em_mapping']['status'] == 'blocked'
    assert result['net_to_em_mapping']['value'] is None
    assert 'NPN13G2_NX4_LAYOUT_LVS_UNAVAILABLE' not in result['blockers']
    assert {'RFIC_COPPER_TRANSITION_UNADMITTED', 'MATCHING_FOOTPRINTS_NOT_EXTRACTED',
            'SEPARATE_ANTENNA_BLOCK_UNADMITTED'} <= set(result['blockers'])


@pytest.mark.parametrize('mutation', ['generation', 'main', 'density', 'maximal',
                                      'antenna', 'missing_deck', 'lvs_mismatch'])
def test_device_closure_rejects_each_missing_native_family(frozen, mutation):
    generation, drc, lvs = successful_reports()
    if mutation == 'generation':
        generation['status'] = 'unavailable'
    elif mutation == 'missing_deck':
        del drc['device']['main']
    elif mutation == 'lvs_mismatch':
        lvs['device'] = {'status': 'fail', 'matched': False}
    else:
        drc['device'][mutation]['status'] = 'fail'
    result = pdk.assess_receipt(frozen, generation, drc, lvs)
    assert result['device_layout_drc_lvs_closed'] is False
    assert result['physical_layout_sealed'] is False
    assert result['net_to_em_mapping']['status'] == 'blocked'
    assert 'NPN13G2_NX4_LAYOUT_LVS_UNAVAILABLE' in result['blockers']
    assert 'NPN13G2_NX4_DRC_LVS_NOT_CLOSED' in result['blockers']


@pytest.mark.parametrize('deck', ['main', 'density', 'maximal', 'antenna'])
@pytest.mark.parametrize('completion', [None, False, 'true'])
def test_device_closure_requires_actual_completion_for_every_deck(frozen, deck, completion):
    generation, drc, lvs = successful_reports()
    if completion is None:
        del drc['device'][deck]['completed']
    else:
        drc['device'][deck]['completed'] = completion
    result = pdk.assess_receipt(frozen, generation, drc, lvs)
    assert result['device_layout_drc_lvs_closed'] is False
    assert result['physical_layout_sealed'] is False
    assert result['net_to_em_mapping']['status'] == 'blocked'


@pytest.mark.parametrize('mutation', ['missing_database', 'missing_comparison',
                                      'failed_comparison', 'missing_device',
                                      'wrong_device', 'truthy_string'])
def test_log_match_alone_does_not_close_device_without_native_database(frozen, mutation):
    generation, drc, lvs = successful_reports()
    database = lvs['device']['native_database']
    if mutation == 'missing_database':
        del lvs['device']['native_database']
    elif mutation == 'missing_comparison':
        del database['all_circuits_match']
    elif mutation == 'failed_comparison':
        database['all_circuits_match'] = False
    elif mutation == 'missing_device':
        del database['expected_device']
    elif mutation == 'wrong_device':
        database['expected_device'] = False
    else:
        database['all_circuits_match'] = 'true'
        database['expected_device'] = 'true'
    result = pdk.assess_receipt(frozen, generation, drc, lvs)
    assert result['device_layout_drc_lvs_closed'] is False
    assert result['physical_layout_sealed'] is False
    assert result['net_to_em_mapping']['status'] == 'blocked'
    assert 'NPN13G2_NX4_LAYOUT_LVS_UNAVAILABLE' in result['blockers']


@pytest.fixture
def matching_inputs(frozen):
    definitions = [('CIN', 'rf_in', 'mi', 40e-15), ('LIN', 'mi', 'b', 100e-12),
                   ('LOUT', 'c', 'mo', 100e-12), ('COUT', 'mo', 'die_out', 40e-15)]
    lines = []
    for name, positive, negative, value in definitions:
        frozen['layout']['parts'].append({'id': name, 'kind': name[0], 'value': value,
            'pins': [{'name': 'p', 'net_id': positive}, {'name': 'n', 'net_id': negative}]})
        lines.append(f'{name} {positive} {negative} {value:.17g}')
    frozen['schematic'] = frozen['schematic'].replace('.end', '\n'.join(lines)+
        '\nVB vbias 0 DC 0.85\nVC vcc 0 DC 1.2\nLB vbias b 1e-6\nLC vcc c 1e-6\n'
        'RS source rf_in 50\nRL ant_port 0 50\n.end')
    return frozen


def geometry_parameters():
    return {'variants': {'device': {'pcell_parameters': {'le': '0.9u', 'we': '0.07u'}}}}


def circuit_records(path):
    return [line.split() for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip() and not line.lstrip().startswith('*')]


def test_schematic_outputs_keep_full_matching_and_mark_boundary_projection(tmp_path, matching_inputs):
    pdk.write_schematics(matching_inputs, tmp_path, geometry_parameters())
    device = circuit_records(tmp_path/'device.cir')
    full = circuit_records(tmp_path/'proposal.cir')
    boundary = circuit_records(tmp_path/'proposal-boundary.cir')
    q = ['Q1', 'c', 'b', '0', '0', 'npn13G2', 'le=0.9u', 'we=0.07u', 'Nx=4', 'm=1']
    assert q in device and q in full and q in boundary
    assert device[0] == ['.subckt', 'NPN13G2_NX4', 'c', 'b', '0']
    expected_ports = ['.subckt', 'R6_PROPOSAL', 'rf_in', 'die_out', 'c', 'b', '0']
    assert full[0] == expected_ports
    assert boundary[0] == ['.subckt', 'R6_PROPOSAL', 'rf_in', 'mi', 'b', 'c', 'mo', 'die_out', '0']
    matching = {line[0]: line for line in full if line[0] in ('CIN', 'LIN', 'LOUT', 'COUT')}
    assert set(matching) == {'CIN', 'LIN', 'LOUT', 'COUT'}
    for row in matching_inputs['layout']['parts'][1:]:
        assert matching[row['id']][1:3] == [pin['net_id'] for pin in row['pins']]
        assert float(matching[row['id']][3]) == row['value']
    assert len(boundary) == 3
    assert not any(row[0] in ('VB', 'VC', 'LB', 'LC', 'RS', 'RL') for row in full)
    text = (tmp_path/'proposal-boundary.cir').read_text(encoding='utf-8')
    assert 'excluded here' in text
    assert 'cannot establish matching-device or full-amplifier LVS' in text


@pytest.mark.parametrize('mutation', ['source_node', 'source_value', 'physical_node',
                                      'physical_value', 'missing_source_part',
                                      'duplicate_source_part', 'duplicate_physical_part'])
def test_matching_reference_rejects_layout_or_source_mutations(tmp_path, matching_inputs, mutation):
    parts = matching_inputs['layout']['parts']
    cin = next(part for part in parts if part['id'] == 'CIN')
    if mutation == 'source_node':
        matching_inputs['schematic'] = matching_inputs['schematic'].replace('CIN rf_in mi', 'CIN rf_in b')
    elif mutation == 'source_value':
        line = next(s for s in matching_inputs['schematic'].splitlines() if s.startswith('CIN '))
        matching_inputs['schematic'] = matching_inputs['schematic'].replace(line, 'CIN rf_in mi 41e-15')
    elif mutation == 'physical_node':
        cin['pins'][0]['net_id'] = 'different_rf_in'
    elif mutation == 'physical_value':
        cin['value'] = 41e-15
    elif mutation in ('missing_source_part', 'duplicate_source_part'):
        line = next(s for s in matching_inputs['schematic'].splitlines() if s.startswith('LIN '))
        replacement = '' if mutation == 'missing_source_part' else next(
            s for s in matching_inputs['schematic'].splitlines() if s.startswith('CIN '))
        matching_inputs['schematic'] = matching_inputs['schematic'].replace(line, replacement)
    else:
        parts.append(deepcopy(cin))
    with pytest.raises(ValueError):
        pdk.write_schematics(matching_inputs, tmp_path, geometry_parameters())


def test_boundary_projection_match_cannot_replace_device_or_full_matching_admission(frozen):
    generation, drc, lvs = successful_reports()
    boundary = deepcopy(lvs['proposal'])
    boundary['reference_scope'] = 'active-device-and-circuit-em-boundary-only'
    boundary['full_matching_comparison'] = False
    lvs = {'proposal_boundary': boundary}
    result = pdk.assess_receipt(frozen, generation, drc, lvs)
    assert result['device_layout_drc_lvs_closed'] is False
    assert result['physical_layout_sealed'] is False
    assert result['net_to_em_mapping']['status'] == 'blocked'
    assert 'MATCHING_FOOTPRINTS_NOT_EXTRACTED' in result['blockers']


@pytest.mark.parametrize('section', ['lvs', 'native_database'])
@pytest.mark.parametrize('status', ['fail', 'unavailable'])
def test_conflicting_native_status_cannot_be_overridden_by_match_flags(frozen, section, status):
    generation, drc, lvs = successful_reports()
    if section == 'lvs':
        lvs['device']['status'] = status
    else:
        lvs['device']['native_database']['status'] = status
    assert lvs['device']['matched'] is True
    assert lvs['device']['native_database']['all_circuits_match'] is True
    assert lvs['device']['native_database']['expected_device'] is True
    result = pdk.assess_receipt(frozen, generation, drc, lvs)
    assert result['device_layout_drc_lvs_closed'] is False
    assert result['physical_layout_sealed'] is False
    assert 'NPN13G2_NX4_LAYOUT_LVS_UNAVAILABLE' in result['blockers']


def declared_scope_reports():
    """Complete synthetic native receipts; no actual PDK qualification implied."""
    _, drc, _ = successful_reports()
    for decks in drc.values():
        for row in decks.values():
            row['process'] = {'returncode': 0}
    native = {'status': 'pass', 'all_circuits_match': True, 'expected_device': True,
              'expected_connectivity': True, 'process': {'returncode': 0}}
    row = {'status': 'pass', 'matched': True, 'strict_ports': True, 'completed': True,
           'native_extraction': True, 'returncode': 0, 'native_database': native}
    lvs = {variant: deepcopy(row) for variant in ('device', 'proposal_boundary')}
    lvs['proposal'] = {'status': 'unavailable', 'matched': False}
    return drc, lvs


def test_declared_scope_separates_die_density_and_full_proposal(frozen):
    drc, lvs = declared_scope_reports()
    for decks in drc.values():
        decks['density'].update(status='fail', violation_count=1, violations={'M2.j': 1})
        decks['maximal'].update(status='fail', violation_count=1, violations={'M2.d': 1})
    result = pdk.declared_rule_results(drc, lvs)
    assert result['scope'] == 'min width/spacing/enclosure, allowed layers'
    assert result['includes_density'] is False
    assert result['includes_maximal'] is False
    for variant in ('device', 'proposal_boundary'):
        assert result[variant] == {'status': 'pass', 'drc_status': 'pass', 'lvs_status': 'pass'}
    assert result['full_proposal_lvs_status'] == 'unavailable'
    receipt = pdk.assess_receipt(frozen, {'status': 'pass'}, drc, lvs)
    assert receipt['device_layout_drc_lvs_closed'] is False
    assert 'NPN13G2_NX4_LAYOUT_LVS_UNAVAILABLE' not in receipt['blockers']
    assert 'NPN13G2_NX4_DRC_LVS_NOT_CLOSED' in receipt['blockers']
    assert receipt['physical_layout_sealed'] is False
    assert receipt['net_to_em_mapping']['status'] == 'blocked'


@pytest.mark.parametrize('mutation', ['missing_main', 'missing_process', 'missing_returncode',
                                      'nonzero_returncode', 'boolean_returncode',
                                      'string_returncode', 'incomplete', 'string_completed',
                                      'missing_count', 'boolean_count', 'string_count',
                                      'missing_violations', 'contradictory_violations'])
def test_declared_scope_rejects_unproven_main_drc(mutation):
    drc, lvs = declared_scope_reports()
    row = drc['device']['main']
    if mutation == 'missing_main':
        del drc['device']['main']
    elif mutation == 'missing_process':
        del row['process']
    elif mutation == 'missing_returncode':
        del row['process']['returncode']
    elif mutation in ('nonzero_returncode', 'boolean_returncode', 'string_returncode'):
        row['process']['returncode'] = {'nonzero_returncode': 1,
            'boolean_returncode': False, 'string_returncode': '0'}[mutation]
    elif mutation in ('incomplete', 'string_completed'):
        row['completed'] = False if mutation == 'incomplete' else 'true'
    elif mutation == 'missing_count':
        del row['violation_count']
    elif mutation in ('boolean_count', 'string_count'):
        row['violation_count'] = False if mutation == 'boolean_count' else '0'
    elif mutation == 'missing_violations':
        del row['violations']
    else:
        row['violations'] = {'M2.a': 1}
    result = pdk.declared_rule_results(drc, lvs)
    assert result['device']['status'] != 'pass'
    assert result['device']['drc_status'] != 'pass'
    assert result['proposal_boundary']['status'] == 'pass'


@pytest.mark.parametrize('evidence', ['positive_markers', 'explicit_fail'])
def test_declared_scope_preserves_completed_main_drc_failure(evidence):
    drc, lvs = declared_scope_reports()
    row = drc['device']['main']
    if evidence == 'positive_markers':
        row.update(violation_count=1, violations={'M2.a': 1})
    else:
        row['status'] = 'fail'
    result = pdk.declared_rule_results(drc, lvs)
    assert result['device'] == {'status': 'fail', 'drc_status': 'fail', 'lvs_status': 'pass'}


@pytest.mark.parametrize('section,key', [
    ('lvs', 'matched'), ('lvs', 'strict_ports'), ('lvs', 'completed'),
    ('lvs', 'native_extraction'), ('native_database', 'all_circuits_match'),
    ('native_database', 'expected_device'), ('native_database', 'expected_connectivity')])
@pytest.mark.parametrize('replacement', [None, False, 'true'])
def test_declared_scope_rejects_missing_false_or_truthy_lvs_evidence(section, key, replacement):
    drc, lvs = declared_scope_reports()
    row = lvs['device'] if section == 'lvs' else lvs['device']['native_database']
    if replacement is None:
        del row[key]
    else:
        row[key] = replacement
    result = pdk.declared_rule_results(drc, lvs)
    assert result['device']['status'] != 'pass'
    assert result['device']['lvs_status'] != 'pass'
    assert result['proposal_boundary']['status'] == 'pass'


@pytest.mark.parametrize('mutation', ['missing_database', 'missing_inspection_process',
                                      'nonzero_deck_exit', 'boolean_deck_exit',
                                      'string_deck_exit', 'missing_deck_exit',
                                      'nonzero_inspection_exit', 'boolean_inspection_exit',
                                      'string_inspection_exit', 'missing_inspection_exit'])
def test_declared_scope_rejects_missing_or_failed_native_inspection(mutation):
    drc, lvs = declared_scope_reports()
    row = lvs['device']
    if mutation == 'missing_database':
        del row['native_database']
    elif mutation == 'missing_inspection_process':
        del row['native_database']['process']
    else:
        target = row if 'deck' in mutation else row['native_database']['process']
        if mutation.startswith('missing'):
            del target['returncode']
        else:
            target['returncode'] = 1 if mutation.startswith('nonzero') else (
                False if mutation.startswith('boolean') else '0')
    result = pdk.declared_rule_results(drc, lvs)
    assert result['device']['status'] == 'unavailable'
    assert result['device']['lvs_status'] == 'unavailable'


def test_declared_scope_preserves_real_mismatch_and_incomplete_does_not_pass():
    drc, lvs = declared_scope_reports()
    row = lvs['device']
    row.update(status='fail', matched=False)
    row['native_database'].update(status='fail', all_circuits_match=False)
    result = pdk.declared_rule_results(drc, lvs)
    assert result['device'] == {'status': 'fail', 'drc_status': 'pass', 'lvs_status': 'fail'}
    row['completed'] = False
    result = pdk.declared_rule_results(drc, lvs)
    assert result['device']['lvs_status'] == 'unavailable'
    assert result['device']['status'] == 'unavailable'


def test_declared_scope_boundary_match_never_substitutes_for_missing_device_or_full_lvs():
    drc, lvs = declared_scope_reports()
    del lvs['device']
    del lvs['proposal']
    result = pdk.declared_rule_results(drc, lvs)
    assert result['device']['status'] == 'unavailable'
    assert result['proposal_boundary']['status'] == 'pass'
    assert result['full_proposal_lvs_status'] == 'unavailable'


def test_native_match_with_dropped_passive_ports_retains_explicit_blocker(frozen):
    drc, lvs = declared_scope_reports()
    database = lvs['proposal_boundary']['native_database']
    database.update(expected_connectivity=False, missing_top_ports=['die_out', 'mi', 'mo', 'rf_in'])
    lvs['proposal_boundary'].update(status='unavailable', matched=False)
    receipt = pdk.assess_receipt(frozen, {'status': 'pass'}, drc, lvs)
    assert receipt['declared_rule_drc_lvs']['proposal_boundary']['status'] == 'unavailable'
    assert 'PASSIVE_PARTITION_PORTS_NOT_COMPARED' in receipt['blockers']
    assert receipt['physical_layout_sealed'] is False
