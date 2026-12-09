"""Explicit nonuniform Yee grid from every retained child conductor boundary."""
from copy import deepcopy
import math
import numpy as np


def axes_for_geometry(geometry,*,refinement=1,pml_cells=4,width_catalog=None):
    """Preserve every rectangle edge and every vertical metal/via boundary.

    Fixed grids cover the entire admitted width envelope. Fine spaces are not
    collapsed because doing so could erase a via or join distinct conductors.
    """
    conductors=geometry['numerical_geometry']['conductors']
    axes=[set(),set(),set()]
    for obj in conductors:
        for dim in (0,1):
            values=[p[dim] for p in obj['outer_um']]
            axes[dim].update((min(values),max(values),(min(values)+max(values))/2))
        z=obj['z_min_um'];t=obj['thickness_um']
        axes[2].update((z,z+t,z+t/2))
    # All design extrema are part of a single common bank, not a per-candidate grid.
    for width in (width_catalog or [.24,.44,.62,.72,1.]):
        axes[1].update((-42.625-width/2,-42.625+width/2))
    for port in geometry['ports']+[geometry['reference']]:
        for dim,x in enumerate(port['position_um']):axes[dim].add(x)
    axes[2].update((-153.75,-3.75,0.,15.7303,16.1303,22.))
    result=[]
    for dim,values in enumerate(axes):
        # Round source nanometer precision; this is not a merge tolerance.
        inner=sorted(set(round(x,9) for x in values))
        filled=[]
        for a,b in zip(inner,inner[1:]):
            maximum_interval=(2. if dim<2 else (25. if b<=-3.75 else 5.))/refinement
            divisions=max(1,math.ceil((b-a)/maximum_interval))
            filled.extend(a+(b-a)*i/divisions for i in range(divisions))
        filled.append(inner[-1])
        # Geometrically graded exterior then separate absorbing cells.
        for side in (-1,1):
            x=filled[0] if side<0 else filled[-1]
            for step in (2,4,8,16,32,64):
                x+=side*step
                if side<0:filled.insert(0,x)
                else:filled.append(x)
            for _ in range(pml_cells):
                x+=side*64
                if side<0:filled.insert(0,x)
                else:filled.append(x)
        result.append([float(x*1e-6) for x in filled])
    return result


def estimate_geometry(geometry,*,refinement=1,pml_cells=4,width_catalog=None):
    axes=axes_for_geometry(geometry,refinement=refinement,pml_cells=pml_cells,width_catalog=width_catalog)
    n=[len(a)-1 for a in axes]
    return dict(axes_m=axes,cells=n,total_cells=math.prod(n),
        maxwell_unknowns=sum(n[q]*(n[(q+1)%3]-1)*(n[(q+2)%3]-1) for q in range(3)),
        minimum_intervals_m=[float(np.diff(a).min()) for a in axes],
        all_conductor_boundaries_retained=True,material_method='exact rectangle/dual-volume overlap',
        field_plane_z_m=22e-6,qualified=False)
