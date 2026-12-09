from dataclasses import replace

import pytest

from metaclaw_solvers.circuit_engine.netlist import Device, Model, Netlist, Subcircuit, graph_identity, parse, serialize


def fixture():
    inner = Subcircuit('core', ('c', 'b', 'e', 's'), (
        Device('Q1', ('c', 'b', 'e', 's'), model='npn_local', parameters=(('area', 2.0),)),
        Device('R1', ('b', 'mid'), 1200.0),
        Device('C1', ('mid', 'e'), 1e-12)), ('mid',),
        (Model('npn_local', 'NPN', (('IS', 1e-16), ('BF', 120.0))),))
    return Netlist('Ordered hierarchy round trip', ('0', 'c', 'b', 'e', 's', 'aux'), (
        Device('V1', ('c', '0'), dc=1.5, ac=(1.0, 27.0)),
        Device('V2', ('b', '0'), value=.85),
        Device('V3', ('aux', '0'), pulse=(0., 1., 1e-9, 2e-11, 2e-11, 1e-8, 2e-8)),
        Device('X1', ('c', 'b', 'e', 's'), model='core'),
        Device('I1', ('e', '0'), dc=.001),
        Device('D1', ('aux', '0'), model='dtest')),
        models=(Model('dtest', 'D', (('IS', 1e-14), ('N', 1.2))),), subcircuits=(inner,),
        includes=('D:/models/model.lib',), libraries=(('D:/models/corners.lib', 'typ'),))


def test_roundtrip_preserves_order_values_model_pins_and_hierarchy():
    original = fixture()
    text = serialize(original)
    restored = parse(text)
    assert original == restored
    assert graph_identity(original) == graph_identity(restored)
    assert serialize(restored) == text
    changed = replace(restored, devices=tuple(replace(d, pins=('b', 'c', 'e', 's'))
                                             if d.name == 'X1' else d for d in restored.devices))
    assert graph_identity(changed) != graph_identity(original)
    changed = replace(restored, nodes=tuple(reversed(restored.nodes)))
    assert graph_identity(changed) != graph_identity(original)
    changed = replace(restored, devices=tuple(replace(d, model='other') if d.name == 'X1' else d
                                             for d in restored.devices))
    assert graph_identity(changed) != graph_identity(original)


@pytest.mark.parametrize('replacement', ['.control\nquit\n.endc\n.end', '.options reltol=1\n.end',
                                         '.include "relative.lib"\n.end', '.end\nVbad 1 0 1'])
def test_parser_rejects_commands_and_unsupported_dialects(replacement):
    with pytest.raises(ValueError):
        parse(serialize(fixture()).replace('.end\n', replacement + '\n'))


@pytest.mark.parametrize('change', [lambda s: s.replace('1200', '{resistance}'),
                                    lambda s: s.replace('1200', '1.2k'),
                                    lambda s: s.replace('X1 c b e s core', 'X1 c b e core'),
                                    lambda s: s.replace('.ends core', '.ends another'),
                                    lambda s: s.replace('C1 mid e', 'C1 missing e')])
def test_parser_negative_controls(change):
    with pytest.raises(ValueError):
        parse(change(serialize(fixture())))


@pytest.mark.parametrize('device', [lambda: Device('R1', ('a', '0'), -1),
                                    lambda: Device('V1', ('a', '0'), value=float('nan')),
                                    lambda: Device('D1', ('a', '0')),
                                    lambda: Device('M1', ('a', 'b'), model='mos'),
                                    lambda: Device('V1\nquit', ('a', '0'), value=1),
                                    lambda: Device('R1', ('a', '0'), 1, dc=1),
                                    lambda: Device('V1', ('a', '0'), value=1, dc=1)])
def test_invalid_typed_devices_reject(device):
    with pytest.raises(ValueError):
        device()


def test_duplicate_ids_and_recursive_hierarchy_reject():
    with pytest.raises(ValueError, match='Duplicate'):
        Netlist('Duplicate', ('a',), (Device('R1', ('a', '0'), 1), Device('r1', ('a', '0'), 2)))
    recursive = Subcircuit('loop', ('a', 'b'), (Device('X1', ('a', 'b'), model='loop'),))
    with pytest.raises(ValueError, match='Recursive'):
        Netlist('Loop', ('a',), (), subcircuits=(recursive,))


def test_windows_paths_and_source_fields_roundtrip():
    circuit = Netlist('Sources', ('a',), (
        Device('V1', ('a', '0'), value=.25, ac=(2., -45.),
               pulse=(.25, 1., 0., 1e-12, 1e-12, 1e-8, 2e-8)),),
        includes=('C:\\Program Files\\Models\\model.lib',))
    assert parse(serialize(circuit)) == circuit


def test_osdi_and_remaining_primitive_cards_preserve_model_identity():
    circuit = Netlist('OSDI card identity, no model qualification', ('d', 'g'), (
        Device('N1', ('d', 'g', '0', '0'), model='BSIMBULK_osdi_N',
               parameters=(('w', 1e-6), ('l', 1e-6))),
        Device('M1', ('d', 'g', '0', '0'), model='builtin_mos', parameters=(('w', 1e-6), ('l', 1e-6))),
        Device('L1', ('d', '0'), 1e-6)))
    restored = parse(serialize(circuit))
    assert graph_identity(restored) == graph_identity(circuit)
    assert restored.devices[0].model == 'BSIMBULK_osdi_N'
    assert restored.devices[0].pins == ('d', 'g', '0', '0')
    broken = replace(restored, devices=(replace(restored.devices[0], model='other'), *restored.devices[1:]))
    assert graph_identity(broken) != graph_identity(circuit)
    with pytest.raises(ValueError, match='pin count'):
        Device('N1', ('d', 'g', '0'), model='BSIMBULK_osdi_N')


def test_internal_hierarchy_changes_are_part_of_graph_identity():
    original = fixture()
    inner = original.subcircuits[0]
    changed = replace(inner, devices=(replace(inner.devices[0], model='other_npn'), *inner.devices[1:]))
    assert graph_identity(replace(original, subcircuits=(changed,))) != graph_identity(original)
    changed = replace(inner, devices=(replace(inner.devices[0], pins=('b', 'c', 'e', 's')), *inner.devices[1:]))
    assert graph_identity(replace(original, subcircuits=(changed,))) != graph_identity(original)
