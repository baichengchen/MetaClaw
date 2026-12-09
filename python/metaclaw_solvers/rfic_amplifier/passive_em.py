"""Bounded source-derived openEMS extraction of the Academy passive core.

The source PEC enclosure is an explicit approximation. This is not a complete
amplifier die, and the compact transistor is outside the passive EM domain.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import math
import os
import subprocess
import sys
import time
import numpy as np
from metaclaw_core import yaml_io
from .layout import ASSETS, SOURCE_REVISION, export_variant_gds, import_gds, validate_parameters
from .ports import vi_to_waves, PHASOR_CONVENTION

FREQUENCY_HZ = 50e9
PORT_ORDER = ['core_p1', 'core_p2', 'core_p3', 'core_p4']


def _ring_dbu(points):
    """Validate a simple integer contour before invoking any native emitter."""
    if not isinstance(points, (list, tuple)) or not 3 <= len(points) <= 4096:
        raise ValueError('A bounded explicit polygon contour is required')
    ring = []
    for point in points:
        if (not isinstance(point, (list, tuple)) or len(point) != 2
                or any(type(v) is not int or abs(v) > 2**52 for v in point)):
            raise ValueError('Exact bounded integer DBU coordinates are required')
        ring.append(tuple(point))
    if ring[0] == ring[-1]:
        ring.pop()
    if len(ring) < 3 or len(set(ring)) != len(ring):
        raise ValueError('Polygon contour repeats a vertex or is degenerate')

    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

    def on(a, b, c):
        return (cross(a, b, c) == 0 and min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
                and min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))

    edges = list(zip(ring, ring[1:]+ring[:1]))
    for i, (a, b) in enumerate(edges):
        c = ring[(i+2) % len(ring)]
        if cross(a, b, c) == 0 and (b[0]-a[0])*(c[0]-b[0])+(b[1]-a[1])*(c[1]-b[1]) <= 0:
            raise ValueError('Polygon contour doubles back on an edge')
        for j in range(i+2, len(edges)):
            if i == 0 and j == len(edges)-1:
                continue
            c, d = edges[j]
            ab_c, ab_d, cd_a, cd_b = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
            if (ab_c*ab_d < 0 and cd_a*cd_b < 0 or on(a, b, c) or on(a, b, d)
                    or on(c, d, a) or on(c, d, b)):
                raise ValueError('Polygon contour self-intersects or touches itself')
    area2 = abs(sum(a[0]*b[1]-b[0]*a[1] for a, b in edges))
    if area2 == 0:
        raise ValueError('Polygon contour has zero area')
    return ring, area2


def _decompose_polygon(polygon):
    return polygon.decompose_trapezoids()


def polygon_prisms(outer_dbu, holes_dbu, *, dbu_um, z_min_um, thickness_um):
    """Exact source polygon -> disjoint finite prisms; geometry only, no model.

    All lateral coordinates are explicit integer DBU. Source process elevations
    are supplied by the caller, never inferred from a layer name or Academy XML.
    KLayout decomposes holes; independent integer area and region equality checks
    reject any decomposition that snaps a slanted edge or fills a source hole.
    """
    for name, value in [('DBU', dbu_um), ('elevation', z_min_um), ('thickness', thickness_um)]:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Explicit finite '+name+' in micrometers is required')
    if dbu_um <= 0 or thickness_um <= 0 or not math.isfinite(z_min_um+thickness_um) or z_min_um+thickness_um <= z_min_um:
        raise ValueError('Positive DBU and finite nonzero extrusion are required')
    if not isinstance(holes_dbu, (list, tuple)) or len(holes_dbu) > 64:
        raise ValueError('Explicit bounded polygon holes are required')
    outer, outer_area = _ring_dbu(outer_dbu)
    holes = [_ring_dbu(hole) for hole in holes_dbu]
    if not holes:
        # The existing Academy path must not acquire KLayout as a dependency.
        # A checked simple contour already is one exact finite prism.
        coordinates = [[x*dbu_um, y*dbu_um] for x, y in outer]
        if not all(math.isfinite(v) for p in coordinates for v in p):
            raise ValueError('Nonfinite native polygon coordinates')
        return [dict(outer_dbu=[list(p) for p in outer], points_um=coordinates,
                     area2_dbu2=outer_area, z_min_um=z_min_um, thickness_um=thickness_um)]
    import pya
    polygon = pya.Polygon([pya.Point(*p) for p in outer])
    hull = pya.Region(polygon)
    excluded = pya.Region()
    for ring, _ in holes:
        hole = pya.Region(pya.Polygon([pya.Point(*p) for p in ring]))
        if (not (hole-hull).is_empty() or not hole.edges().intersections(hull.edges()).is_empty()
                or not hole.interacting(excluded).is_empty()):
            raise ValueError('Holes must be strictly inside the hull and mutually disjoint')
        excluded += hole
        polygon.insert_hole([pya.Point(*p) for p in ring])
    expected_area = outer_area-sum(area for _, area in holes)
    source = hull-excluded
    if expected_area <= 0 or polygon.area2() != expected_area or not (source ^ pya.Region(polygon)).is_empty():
        raise ValueError('Source polygon and explicit hole subtraction disagree')
    pieces = _decompose_polygon(polygon)
    if not pieces or len(pieces) > 16384:
        raise ValueError('Polygon decomposition is empty or exceeds its bound')
    union = pya.Region(); area2 = 0; result = []
    for piece in pieces:
        points = list(piece.each_point())
        ring, area = _ring_dbu([[p.x, p.y] for p in points])
        region = pya.Region(pya.Polygon([pya.Point(*p) for p in ring]))
        if not (region & union).is_empty():
            raise ValueError('Polygon decomposition overlaps itself')
        union += region; area2 += area
        coordinates = [[x*dbu_um, y*dbu_um] for x, y in ring]
        if not all(math.isfinite(v) for p in coordinates for v in p):
            raise ValueError('Nonfinite native polygon coordinates')
        result.append(dict(outer_dbu=[list(p) for p in ring], points_um=coordinates,
                           area2_dbu2=area, z_min_um=z_min_um, thickness_um=thickness_um))
    if area2 != expected_area or not (union ^ source).is_empty():
        raise ValueError('Polygon decomposition changed exact source area or region')
    return result


def add_polygon_prism(material, outer_um, holes_um, *, dbu_um, z_min_um, thickness_um, priority=200):
    """Emit explicit geometry into the caller's existing material, without solve.

    The caller owns material/domain admission, source identity, hierarchy and
    ports. This function provides no electrical properties or RF qualification.
    Only one-ULP binary representation noise is allowed when recovering the
    declared source DBU; an actual off-grid point is rejected before emission.
    """
    if type(dbu_um) not in (int, float) or not math.isfinite(dbu_um) or dbu_um <= 0:
        raise ValueError('Explicit positive source DBU in micrometers is required')
    if type(priority) is not int or not callable(getattr(material, 'AddLinPoly', None)):
        raise ValueError('Caller-provided native material and integer priority are required')

    def units(ring):
        if not isinstance(ring, (list, tuple)):
            raise ValueError('Explicit source polygon contour is required')
        result = []
        for point in ring:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError('Explicit two-dimensional source vertices are required')
            converted = []
            for value in point:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError('Finite source polygon coordinate required')
                quotient = value/dbu_um
                if not math.isfinite(quotient) or abs(quotient) > 2**52:
                    raise ValueError('Source coordinate exceeds exact DBU range')
                coordinate = round(quotient); represented = coordinate*dbu_um
                if abs(value-represented) > max(math.ulp(value), math.ulp(represented)):
                    raise ValueError('Source polygon coordinate is off its declared DBU')
                converted.append(coordinate)
            result.append(converted)
        return result

    if not isinstance(holes_um, (list, tuple)):
        raise ValueError('Explicit source polygon holes are required')
    pieces = polygon_prisms(units(outer_um), [units(h) for h in holes_um], dbu_um=dbu_um,
                            z_min_um=z_min_um, thickness_um=thickness_um)
    for piece in pieces:
        # Existing hole-free source calls retain their exact point order and
        # floating representation. Hole-bearing polygons use verified pieces.
        points = piece['points_um'] if holes_um else outer_um
        emitted = material.AddLinPoly(priority=priority, points=np.asarray(points).T,
            norm_dir='z', elevation=z_min_um, length=thickness_um)
        if emitted is False:
            raise RuntimeError('Native polygon extrusion refused source geometry')
    return pieces


def source_ports(layout):
    rows = []
    for number in range(1, 5):
        shapes = [p for p in layout['flattened_shapes'] if p['layer_id'] == f'gds:{200+number}:0']
        if len(shapes) != 1 or shapes[0]['holes_um']:
            raise ValueError('Exactly one unambiguous source marker is required per port')
        points = np.asarray(shapes[0]['outer_um'])
        lo, hi = points.min(axis=0), points.max(axis=0)
        if len(points)!=4:
            raise ValueError('Source lumped port markers must be rectangular')
        if number < 3:
            start, stop, axis = [*lo,3.52], [*hi,11.2303], 'z'
            positive, negative = 'TopMetal2', 'Metal3'
        else:
            start, stop, axis = [*lo,2.0], [*hi,2.49], 'x'
            if number == 3:
                start, stop = [*hi,2.0], [*lo,2.49]
            positive, negative = 'Metal2 stop face', 'Metal2 start face'
        rows.append(dict(id=PORT_ORDER[number-1],number=number,marker_layer=200+number,
            start_um=[float(x) for x in start],stop_um=[float(x) for x in stop],direction=axis,reference_ohm=50.0,
            positive_terminal=positive,negative_terminal=negative,
            voltage_definition='V(stop face)-V(start face); native U probe weight -1',
            current_definition='Total complex current entering the passive network; native signed current probe',
            circuit_terminal_correspondence='not_qualified'))
    return rows


def _subdivide(anchors, maximum_step):
    anchors = sorted(set(float(x) for x in anchors))
    result = []
    for lo, hi in zip(anchors,anchors[1:]):
        result.extend(np.linspace(lo,hi,max(1,math.ceil((hi-lo)/maximum_step))+1)[:-1])
    return np.array(result+[anchors[-1]])


def prepare_case(directory, physical_parameters=None, *, cell_size_um=.75, excitation=(1,0,0,0)):
    """Create source input, material/port metadata and native geometry; no solve."""
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from importlib.metadata import version
    target = Path(directory)
    target.mkdir(parents=True,exist_ok=True)
    if (target/'case.yaml').exists():
        raise FileExistsError('A native case input is immutable once prepared')
    if not .5 <= cell_size_um <= .75:
        raise ValueError('Admitted core mesh spacing is 0.5..0.75 um')
    weights=np.asarray(excitation,dtype=float)
    if weights.shape!=(4,) or not np.isfinite(weights).all() or np.any(abs(weights)>1):
        raise ValueError('Four bounded real native pulse excitation amplitudes required')
    parameters=validate_parameters(physical_parameters)
    export_variant_gds(target/'passive-input.gds',parameters,passive_only=True)
    layout=import_gds(target/'passive-input.gds',ASSETS/'SG13G2.xml')
    ports=source_ports(layout)
    f= openEMS(NrTS=200000,EndCriteria=1e-5)
    # Retain the source broadband pulse. Its sampled spectrum, not the nominal
    # voltage setting, provides the field/port normalization.
    f.SetGaussExcite(175e9,175e9)
    f.SetBoundaryCond(['PEC','PEC','PEC','PEC','PEC','MUR'])
    csx=ContinuousStructure();f.SetCSX(csx)
    layers={row['id']:row for row in layout['layers']}
    material_objects={}
    covered=[];excluded=[];used_z=set()
    for shape in layout['flattened_shapes']:
        layer=layers[shape['layer_id']]
        if not layer.get('passive_em_eligible'):
            excluded.append(shape['id']);continue
        name=layer['material']
        if name not in material_objects:
            material_objects[name]=csx.AddMaterial(name,kappa=layer['conductivity_S_m'],epsilon=layer.get('relative_permittivity',1.0))
        z=layer['z_min_um']
        add_polygon_prism(material_objects[name],shape['outer_um'],shape['holes_um'],
            dbu_um=layout['source']['precision_m']*1e6,z_min_um=z,thickness_um=layer['thickness_um'])
        used_z.update((z,z+layer['thickness_um']))
        covered.append(shape['id'])
    bounds=layout['bounds_um'];margin=20
    xmin,ymin,xmax,ymax=bounds[0]-margin,bounds[1]-margin,bounds[2]+margin,bounds[3]+margin
    for row in layout['technology']['dielectrics']:
        material=csx.AddMaterial('bulk_'+row['name'],epsilon=row['relative_permittivity'],kappa=row['conductivity_S_m'])
        z=row['z_min_um'];thickness=row['thickness_um']
        material.AddBox(priority=10,start=[xmin,ymin,z],stop=[xmax,ymax,z+thickness])
    native_ports=[]
    for p,w in zip(ports,weights):
        native_ports.append(f.AddLumpedPort(p['number'],50,p['start_um'],p['stop_um'],p['direction'],float(w),priority=150))
    mesh=csx.GetGrid();mesh.SetDeltaUnit(1e-6)
    # Uniform lateral spacing makes the discretization explicit and avoids
    # silently merging the source's dense via polygons. Refinement is separate.
    xanchors=[xmin,xmax]+[p[key][0] for p in ports for key in ('start_um','stop_um')]
    x=_subdivide(xanchors,cell_size_um);y=_subdivide([ymin,ymax],cell_size_um)
    zcore=_subdivide(sorted(used_z|{0,15.7303,16.1303,20.0}),cell_size_um)
    zlo=np.array([-153.75,-150,-140,-120,-100,-80,-60,-40,-20,-10,-5,-3.75,-2,-1])
    zhi=np.array([22,25,30,40,60,80,100,130,166.1303])
    z=np.unique(np.r_[zlo,zcore,zhi])
    mesh.AddLine('x',x);mesh.AddLine('y',y);mesh.AddLine('z',z)
    mesh.SmoothMeshLines('z',12.0,1.3)
    z=np.asarray(mesh.GetLines('z',do_sort=True))
    cells=len(x)*len(y)*len(z)  # openEMS reports the node-sized operator allocation
    if cells>4000000:
        raise ValueError(f'Native grid {cells} cells exceeds the shared 4M budget')
    # Air-only plane 20um above EPI top; no MIM or compact-model field claim.
    for name,kind in [('E_air',10),('H_air',11)]:
        dump=csx.AddDump(name,dump_type=kind,file_type=1,frequency=[FREQUENCY_HZ],dump_mode=1)
        dump.AddBox(start=[xmin,ymin,20],stop=[xmax,ymax,20])
    csx.Write2XML(str(target/'geometry.xml'))
    case=dict(schema='metahz.rfic-amplifier-passive-case/v1',recorded_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        geometry_revision=SOURCE_REVISION,physical_parameters=parameters,frequency_Hz=FREQUENCY_HZ,port_order=PORT_ORDER,
        native_versions={'openEMS':version('openEMS'),'CSXCAD':version('CSXCAD')},ports=ports,
        mesh=dict(cell_size_um=cell_size_um,shape=[len(x),len(y),len(z)],cells=cells,maximum_iterations=200000),
        excitation=weights.tolist(),pulse_center_Hz=175e9,pulse_bandwidth_Hz=175e9,
        boundaries=['PEC','PEC','PEC','PEC','PEC','MUR'],field_plane_z_um=20.0,
        bounds_um=[xmin,ymin,xmax,ymax],included_shape_ids=covered,excluded_shape_ids=excluded,
        geometry_source='Academy separate no_BJT GDS; unmerged polygons and exact finite-conductivity XML layer solids',
        coverage_scope='Passive core access interconnect only',
        approximations=['PEC side and bottom enclosure, source-derived20um lateral margin','MUR top boundary',
            'Core only; transistor internals, full matching network, bias routing and package excluded',
            'Finite lateral Yee grid requires independent refinement; native port probes snap to mesh',
            'Source ports lack admitted terminal mapping to the amplifier circuit',
            'No MIM material or local MIM field in the admitted passive core'],
        status='prepared_not_solved')
    yaml_io.write_yaml(target/'case.yaml',case)
    return f,native_ports,case


def run_child(directory):
    """Called only by the policy-owning parent after the exact input is reserved."""
    path=Path(directory)
    request=yaml_io.read_yaml(path/'request.yaml')
    f,ports,case=prepare_case(path/'native',request['physical_parameters'],cell_size_um=request['cell_size_um'],excitation=request['excitation'])
    f.Run(str(path/'native'),cleanup=False,verbose=1,numThreads=8)
    # Native Python Port uses peak single-sided pulse spectra (2*DFT*dt).
    # Preserve raw values; normalized basis conversion is an explicit later gate.
    voltage=[];current=[]
    for port in ports:
        port.CalcPort(str(path/'native'),[FREQUENCY_HZ])
        voltage.append(complex(port.uf_tot[0]));current.append(complex(port.if_tot[0]))
    v=np.array(voltage);i=np.array(current)
    if not np.isfinite(v).all() or not np.isfinite(i).all():
        raise ValueError('Native port export contains nonfinite values')
    a,b=vi_to_waves(v/np.sqrt(2),i/np.sqrt(2))
    np.savez_compressed(path/'native'/'port-spectra.npz',voltage_peak_spectrum=v,current_peak_spectrum=i,
                        incident_rms_spectrum=a,reflected_rms_spectrum=b,frequency_Hz=FREQUENCY_HZ)
    yaml_io.write_yaml(path/'native'/'execution.yaml',dict(status='native_process_completed_not_admitted',
        phasor_convention=PHASOR_CONVENTION,port_spectrum='Single-sided native pulse DFT; seconds factor retained equally in fields and V/I',
        normalized_field_basis='not_yet_qualified',scientific_validation='pending'))


def run_case(directory, physical_parameters=None, *, cell_size_um=.75, excitation=(1,0,0,0),case_name='baseline-p1'):
    import psutil
    from .run_policy import native_run
    path=Path(directory).resolve();path.mkdir(parents=True,exist_ok=True)
    yaml_io.write_yaml(path/'request.yaml',dict(physical_parameters=validate_parameters(physical_parameters),
        cell_size_um=cell_size_um,excitation=list(excitation)))
    with native_run(family='em',case=case_name,engine='openEMS0.0.36',run_directory=path,timeout_seconds=600):
        with (path/'stdout.log').open('w') as out,(path/'stderr.log').open('w') as err:
            process=subprocess.Popen([sys.executable,'-m',__name__,'--child',str(path)],stdout=out,stderr=err)
            owned=psutil.Process(process.pid);started=time.monotonic()
            try:
                while process.poll() is None:
                    if time.monotonic()-started>600:
                        raise TimeoutError('Native EM case exceeded600s')
                    if owned.memory_info().rss>16*1024**3:
                        raise RuntimeError('Native EM process exceeded16GiB')
                    if sum(p.stat().st_size for p in path.rglob('*') if p.is_file())>512*1024**2:
                        raise RuntimeError('Native EM artifacts exceeded512MiB')
                    time.sleep(.5)
                if process.returncode:
                    raise RuntimeError(f'Native EM child exited {process.returncode}')
            finally:
                if process.poll() is None:
                    # Only this directly spawned, still-live child belongs here.
                    process.terminate();process.wait(timeout=10)
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--child',required=True)
    run_child(parser.parse_args().child)
