"""Generate actual PDK compact-device geometry and expose physical cut pins.

The geometry lane adds every inter-device conductor. These are device cells,
not prequalified routing or a claim that separated contacts are ideal wires.
Run with the admitted KLayout/gdstk and original PDK CNI dependencies.
"""
from pathlib import Path
import importlib
import sys
import types
import gdstk
import pya
from cni.tech import Tech
from cni.dlo import PCellWrapper
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier.layout import ASSETS as OLD_ASSETS, import_gds
from metaclaw_solvers.rfic_inverse.partition import compact_devices

DEST = Path(__file__).parent/'assets'
REVISION = 'ihp-sg13g2-access-child-20260921-v1'


def generate(pdk_source):
    source = Path(pdk_source).resolve()
    package = types.ModuleType('_rfic_inverse_pdk')
    package.__path__ = [str(source)]
    sys.modules[package.__name__] = package
    importlib.import_module(package.__name__+'.sg13_tech')
    kl = pya.Layout(); kl.dbu = .001
    records = []
    for device in compact_devices()[1:]:
        kind = {'cap_rfcmim':'rfcmim', 'rhigh':'rhigh', 'ptap1':'ptap1'}[device['model']]
        module = importlib.import_module(package.__name__+'.ihp.'+kind+'_code')
        wrapper = PCellWrapper(getattr(module,kind)(), Tech.get('SG13_dev'), origPath=str(source/'ihp'/f'{kind}_code.py'))
        declarations = wrapper.get_parameters()
        params = {p.name:p.default for p in declarations}
        for key,value in device['parameters'].items():
            if key.endswith('_m'):
                params[key[:-2]] = f'{value*1e6:.9g}u'
            elif key == 'b': params['b'] = value
        cell = kl.create_cell(device['id']+'_'+kind)
        wrapper.produce(kl,[],[params[p.name] for p in declarations],cell)
        if cell.bbox().empty(): raise ValueError('Empty PDK device '+device['id'])
        records.append(dict(device,cell_name=cell.name,generator=(Path('ihp')/f'{kind}_code.py').as_posix(),generator_parameters=params))
    module = importlib.import_module(package.__name__+'.ihp.via_stack_code')
    wrapper = PCellWrapper(module.via_stack(),Tech.get('SG13_dev'),origPath=str(source/'ihp/via_stack_code.py'))
    declarations=wrapper.get_parameters();params={p.name:p.default for p in declarations}
    params.update(b_layer='Metal1',t_layer='Metal2')
    via=kl.create_cell('TAP_Via1');wrapper.produce(kl,[],[params[p.name] for p in declarations],via)
    for bottom in ('Metal1', 'Metal5', 'TopMetal1'):
        params = {p.name: p.default for p in declarations}
        params.update(b_layer=bottom, t_layer='TopMetal2')
        cell = kl.create_cell('escape_'+bottom+'_TopMetal2')
        wrapper.produce(kl, [], [params[p.name] for p in declarations], cell)
        if cell.bbox().empty():
            raise ValueError('Empty source-generated escape stack')
    kl.write(str(DEST/'child-pcells.gds'))
    library = gdstk.Library(unit=1e-6,precision=1e-9)
    old = gdstk.read_gds(OLD_ASSETS/'gds/50_ghz_mpa_core.gds')
    core = next(c for c in old.cells if c.name=='50_ghz_mpa_core')
    reference = next(r for r in core.references if r.cell.name.startswith('npn13G2'))
    library.add(reference.cell,*reference.cell.dependencies(True))
    generated = gdstk.read_gds(DEST/'child-pcells.gds')
    library.add(*generated.cells)
    cells={c.name:c for c in library.cells}
    top=library.new_cell('rfic_access_child')
    top.add(gdstk.Reference(reference.cell,origin=reference.origin,rotation=reference.rotation,
                            magnification=reference.magnification,x_reflection=reference.x_reflection))
    placements={'CQ1':[-92,-47],'C13':[-72,-47],'R1':[-62,-55],'SUB_TAP':[-49,-58]}
    for row in records: top.add(gdstk.Reference(cells[row['cell_name']],origin=placements[row['id']]))
    top.add(gdstk.Reference(cells['TAP_Via1'],origin=[-48,-59]))
    library.write_gds(DEST/'access-child.gds')
    layout=import_gds(DEST/'access-child.gds',OLD_ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=REVISION)
    for instance in layout['instances']:
        dev=next((r for r in records if r['cell_name']==instance['cell_id']),None)
        key=dev['id'] if dev else ('npn13G3' if instance['cell_id'].startswith('npn13G2') else 'TAP_VIA')
        instance['circuit_instance_id']=key
        instance['coverage'].update(electrical_basis='pdk_compact' if key!='TAP_VIA' else 'passive_em',
            physical_representation='new_pdk_layout',
            passive_em='compact_model_boundary' if key!='TAP_VIA' else 'not_extracted')
        instance['evidence']=['Actual PDK generator with partition.compact_devices parameters' if dev else 'Actual source hierarchy and fixed contact geometry',
                              'No independent LVS or RF qualification is inferred']
        for shape in layout['flattened_shapes']:
            if shape['cell_path']==instance['cell_path'] or shape['cell_path'].startswith(instance['cell_path']+'/'):
                shape.update(instance_id=instance['id'],physical_representation=instance['coverage']['physical_representation'],
                             ownership='em' if key=='TAP_VIA' else 'compact_device')
    layout['candidate_components']=records
    layout['device_placements_um']=placements
    layout['physical_pins']=physical_pins(library, placements, reference)
    yaml_io.write_yaml(DEST/'seed-layout.yaml',layout,overwrite=True)
    return layout


def physical_pins(library, placements, transistor_reference):
    """Exact generated Metal*.pin polygons; duplicate source pin shapes deduplicated."""
    import numpy as np
    cells = {c.name: c for c in library.cells}
    result = []
    def add(device, terminal, node, layer, points, evidence):
        p = np.asarray(points, dtype=float)
        result.append({'id': device+'.'+terminal, 'device_id': device, 'terminal': terminal,
            'node': node, 'layer': layer, 'datatype': 2, 'polygon_um': p.tolist(),
            'bounds_um': [*p.min(axis=0).tolist(), *p.max(axis=0).tolist()],
            'center_um': ((p.min(axis=0)+p.max(axis=0))/2).tolist(), 'evidence': evidence})
    for device in compact_devices()[1:]:
        kind = {'cap_rfcmim': 'rfcmim', 'rhigh': 'rhigh', 'ptap1': 'ptap1'}[device['model']]
        cell, origin = cells[device['id']+'_'+kind], np.asarray(placements[device['id']])
        polygons = {}
        for p in cell.polygons:
            if p.datatype == 2:
                polygons[(p.layer, tuple(map(tuple, p.points)))] = p
        pins = list(polygons.values())
        if kind == 'rfcmim':
            for terminal, node, layer in zip(('PLUS', 'MINUS', 'TIE'), device['terminals'], (126, 67, 8)):
                matches = [p for p in pins if p.layer == layer]
                if len(matches) != 1:
                    raise ValueError('Ambiguous generated rfcmim pin '+terminal)
                add(device['id'], terminal, node, layer, matches[0].points+origin,
                    'Unchanged rfcmim_code.py MkPin; TIE is physical Metal1 guardring contact')
        elif kind == 'rhigh':
            matches = sorted([p for p in pins if p.layer == 8], key=lambda p: p.bounding_box()[0][1])
            if len(matches) != 2:
                raise ValueError('Expected both actual rhigh Metal1 pins')
            for terminal, node, p in zip(('PLUS0', 'MINUS0'), device['terminals'], matches):
                add(device['id'], terminal, node, 8, p.points+origin, 'Unchanged rhigh ResistorBase pin rectangles')
        else:
            matches = [p for p in pins if p.layer == 8]
            if len(matches) != 1:
                raise ValueError('Expected actual ptap1 TIE Metal1 pin')
            add(device['id'], 'TIE', 'TAP', 8, matches[0].points+origin, 'Unchanged ptap1_code.py TIE; SUB remains bulk terminal')
    # C and B are two distinct Metal1 pins. Their original source labels
    # independently identify the pin, then the actual hierarchy affine acts.
    transformed = transistor_reference.get_polygons()
    labels = transistor_reference.get_labels()
    for terminal, layer in (('C', 8), ('B', 8), ('E', 10)):
        label = [label for label in labels if label.text == terminal]
        if len(label) != 1:
            raise ValueError('Source transistor pin label is ambiguous')
        point = np.asarray(label[0].origin)
        candidates = [p for p in transformed if p.layer == layer and p.datatype == 2 and
                      np.all(point >= p.points.min(axis=0)-1e-9) and np.all(point <= p.points.max(axis=0)+1e-9)]
        unique = {tuple(map(tuple, p.points)): p for p in candidates}
        if len(unique) != 1:
            raise ValueError('Source label does not select exactly one transistor pin')
        add('npn13G3', terminal, terminal, layer, next(iter(unique.values())).points,
            'Imported npn13G2 Nx10 source Metal1 C/B or Metal2 E pin with original affine transform')
    return result


if __name__=='__main__':
    result=generate(sys.argv[1]);print(len(result['flattened_shapes']),result['bounds_um'])
