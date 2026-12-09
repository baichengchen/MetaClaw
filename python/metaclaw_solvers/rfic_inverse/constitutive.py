"""Closed rectangle-to-native-Yee constitutive and multi-port lowering.

No conductor is converted to PEC, and all fixed source-generated vias remain
in the background. Native source columns are physical impressed current
density; voltage paths use their power-conjugate line integration weights.
"""
from collections import defaultdict
from copy import deepcopy
import itertools
import math
import numpy as np
from .mesh import axes_for_geometry


def _boxes(geometry):
    result=[]
    for obj in geometry['numerical_geometry']['conductors']:
        points=np.asarray(obj['outer_um']);lo=points.min(axis=0);hi=points.max(axis=0)
        if obj['holes_um'] or len(points)!=4 or set(map(tuple,points))!={(lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1])}:
            raise ValueError('RFIC initial compiler admits exact Manhattan rectangular solids only')
        result.append(dict(obj,bounds=np.array([lo[0],hi[0],lo[1],hi[1],obj['z_min_um'],obj['z_min_um']+obj['thickness_um']])*1e-6))
    return result


def _union_boxes(boxes):
    """Disjoint same-material rectangles prevent doubled junction conductivity."""
    groups=defaultdict(list)
    for b in boxes:groups[(b['layer_id'],b['conductivity_S_m'],b['relative_permittivity'],b['bounds'][4],b['bounds'][5])].append(b)
    output=[]
    for (_,sigma,er,z0,z1),group in groups.items():
        xs=sorted({v for b in group for v in b['bounds'][:2]})
        for x0,x1 in zip(xs,xs[1:]):
            active=[b for b in group if b['bounds'][0]<=x0+1e-15 and b['bounds'][1]>=x1-1e-15]
            ys=sorted((b['bounds'][2],b['bounds'][3]) for b in active)
            merged=[]
            for a,b in ys:
                if merged and a<=merged[-1][1]+1e-15:merged[-1][1]=max(merged[-1][1],b)
                else:merged.append([a,b])
            output.extend(([x0,x1,a,b,z0,z1],sigma,er) for a,b in merged)
    return output


def _edge_axes(axes,component):
    center=[(a[:-1]+a[1:])/2 for a in axes]
    # Native transverse dual volumes center on nodes1..N-1.
    return [(axes[q][:-1],axes[q][1:],np.arange(len(axes[q])-1)) if q==component
            else (center[q][:-1],center[q][1:],np.arange(1,len(axes[q])-1)) for q in range(3)]


def _material(geometry,axes):
    value={};covered=defaultdict(int)
    for c in range(3):
        coordinates=_edge_axes(axes,c)
        for bounds,sigma,er in _union_boxes(_boxes(geometry)):
            supports=[]
            for q,(low,high,index) in enumerate(coordinates):
                weight=np.maximum(0,np.minimum(high,bounds[2*q+1])-np.maximum(low,bounds[2*q]))/(high-low)
                keep=np.flatnonzero(weight>1e-12)
                supports.append([(int(index[k]),float(weight[k])) for k in keep])
            for (i,wx),(j,wy),(k,wz) in itertools.product(*supports):
                key=(c,i,j,k);fraction=wx*wy*wz
                # All EM metal is inside source SiO2. Constitutive replacement
                # subtracts oxide epsilon over the actual metal volume.
                old=value.setdefault(key,[0.,0.,0.]);old[0]+=fraction*(er-4.1);old[1]+=fraction*sigma;old[2]+=fraction
    if any(v[2]>1+1e-8 for v in value.values()):
        raise ValueError('Distinct layer volumes overlap in a native dual cell')
    # Exact unity occupancy can exceed1 by a few floating-point ulps after
    # disjoint-cell accumulation; clamp only the already-validated passive bound.
    return {k:(max(1.,4.1+v[0]),v[1]) for k,v in value.items()}


def _source_path(axes,start,stop):
    """Explicit fixture path via the common air plane, with total1A source."""
    def index(q,x):
        k=int(np.argmin(np.abs(axes[q]-x)))
        if abs(axes[q][k]-x)>1e-12:raise ValueError('Port/reference coordinate not on shared Yee node')
        return k
    a=[index(q,x) for q,x in enumerate(start)];b=[index(q,x) for q,x in enumerate(stop)]
    height=index(2,22e-6)
    waypoints=[a,[a[0],a[1],height],[b[0],a[1],height],[b[0],b[1],height],b]
    weights={}
    for begin,end in zip(waypoints,waypoints[1:]):
        changes=[q for q in range(3) if begin[q]!=end[q]]
        if not changes:continue
        if len(changes)!=1:raise ValueError('Source path must be Manhattan')
        c=changes[0];sign=1 if end[c]>begin[c] else -1
        for k in range(min(begin[c],end[c]),max(begin[c],end[c])):
            edge=begin.copy();edge[c]=k;key=(c,*edge)
            length=axes[c][k+1]-axes[c][k]
            area=math.prod((axes[q][edge[q]+1]-axes[q][edge[q]-1])/2 for q in range(3) if q!=c)
            j,v=weights.get(key,(0.,0.));weights[key]=(j+sign/area,v-sign*length)
    return {k:v for k,v in weights.items() if abs(v[0])>0}


def lower_geometry(geometry,*,axes_m=None,field_samples=5,pml_cells=4):
    axes=[np.asarray(a,float) for a in (axes_m or axes_for_geometry(geometry,pml_cells=pml_cells))]
    boxes=_boxes(geometry)
    maximum=deepcopy(geometry)
    # Fixed catalogue covers both entire mutable strips at their admitted max.
    for obj in maximum['numerical_geometry']['conductors']:
        if obj['object_id'] in ('BASE_ACCESS','COLLECTOR_ACCESS'):
            for p in obj['outer_um']:p[1]=-42.625+(-.5 if p[1]<-42.625 else .5)
    fixed=deepcopy(geometry)
    fixed['numerical_geometry']['conductors']=[b for b in fixed['numerical_geometry']['conductors'] if b['object_id'] not in ('BASE_ACCESS','COLLECTOR_ACCESS')]
    full_values=_material(geometry,axes);fixed_values=_material(fixed,axes);envelope_values=_material(maximum,axes)
    selected={k for k,v in envelope_values.items() if not np.allclose(v,fixed_values.get(k,(4.1,0)),rtol=1e-12,atol=1e-12)}
    paths=[]
    for port in geometry['ports']:
        path=_source_path(axes,np.array(geometry['reference']['position_um'])*1e-6,np.array(port['position_um'])*1e-6)
        paths.append(path);selected.update(path)
    selected=sorted(selected);lookup={row:i for i,row in enumerate(selected)}
    sources=np.zeros((len(selected),len(paths)));voltages=np.zeros((len(paths),len(selected)))
    for q,path in enumerate(paths):
        for key,(j,v) in path.items():sources[lookup[key],q]=j;voltages[q,lookup[key]]=v
    if np.linalg.matrix_rank(sources)!=len(paths):raise ValueError('Physical port sources are not independent')
    # Collocate every E/H component at actual grid nodes on an air plane.
    points=[];observation_rows=set();interpolation=[]
    xnodes=np.unique([int(np.argmin(abs(axes[0]-x*1e-6))) for x in np.linspace(-103,-28,field_samples)])
    ynodes=np.unique([int(np.argmin(abs(axes[1]-y*1e-6))) for y in np.linspace(-67,-28,field_samples)])
    iz=int(np.argmin(abs(axes[2]-22e-6)))
    for iy in ynodes:
        for ix in xnodes:
            point=[ix,iy,iz];points.append([float(axes[q][point[q]]) for q in range(3)])
            for c in range(6):
                centered=[q==c if c<3 else q!=c-3 for q in range(3)]
                options=[]
                for q,i in enumerate(point):
                    if centered[q]:
                        a=(axes[q][i-1]+axes[q][i])/2;b=(axes[q][i]+axes[q][i+1])/2
                        options.append([(i-1,float((b-axes[q][i])/(b-a))),(i,float((axes[q][i]-a)/(b-a)))])
                    else:options.append([(i,1.)])
                entry=[]
                for (i,wx),(j,wy),(k,wz) in itertools.product(*options):
                    key=(c,int(i),int(j),int(k));observation_rows.add(key);entry.append((key,float(wx*wy*wz)))
                interpolation.append(entry)
    observation_rows=sorted(observation_rows);oi={row:i for i,row in enumerate(observation_rows)}
    background=[]
    for z0,z1,er,sigma in [(-153.75,-3.75,11.9,2.),(-3.75,0.,11.9,5.),(0.,15.7303,4.1,0.),(15.7303,16.1303,6.6,0.)]:
        background.append([float(axes[0][0]),float(axes[0][-1]),float(axes[1][0]),float(axes[1][-1]),z0*1e-6,z1*1e-6,er,sigma])
    scene=dict(schema='metahz.rfic-pngf-scene/1',revision=geometry['revision'],axes_m=[a.tolist() for a in axes],pml_cells=pml_cells,
        background_boxes=background,fixed_material_edges=[[*key,*value] for key,value in sorted(fixed_values.items())],
        selected_edges=[list(row) for row in selected],field_observations=[list(row) for row in observation_rows],
        ports=deepcopy(geometry['ports']),coverage=deepcopy(geometry['numerical_geometry']['coverage']))
    contrast=np.array([np.subtract(full_values.get(k,(4.1,0)),fixed_values.get(k,(4.1,0))) for k in selected])
    return dict(scene=scene,source_current_density_A_m2=sources,voltage_weights_m=voltages,
        contrast_epsilon_r=contrast[:,0],contrast_sigma_S_m=contrast[:,1],field_points_m=points,
        field_shape=[len(ynodes),len(xnodes)],field_interpolation=[[[oi[key],weight] for key,weight in row] for row in interpolation],
        coverage=dict(retained_conductor_objects=len(boxes),omitted_conductor_objects=0,normal_interfaces_on_grid=True,
            source_path='Explicit1A impressed fixture paths via22um air plane; voltage uses negative line integral',
            port_qualification=False,substrate_partition_qualification=False,source_power_qualification=False,reference_plane_qualification=False))
