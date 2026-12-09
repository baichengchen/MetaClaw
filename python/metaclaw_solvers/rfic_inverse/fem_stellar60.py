"""Conforming tetrahedral stellar subdivision; geometry evidence, never a solve.

Every old triangle remains whole. Selecting a cell inserts one interior point
and four children; materials and prescribed face identities belong to callers.
"""
from itertools import combinations
import math
import numpy as np

FACES=np.asarray(list(combinations(range(4),3)),dtype=np.int64)
EDGES=np.asarray(list(combinations(range(4),2)),dtype=np.int64)


def _header(a,dtype,width,name):
    if not isinstance(a,np.ndarray) or a.dtype!=np.dtype(dtype) or a.ndim!=2 or a.shape[1]!=width:
        raise ValueError(name+' must have the exact bounded ndarray representation')


def _keys(a):
    a=np.ascontiguousarray(a)
    return a.view(np.dtype([(str(i),a.dtype) for i in range(a.shape[1])])).reshape(-1)


def _face_ids(faces,requested):
    target=np.sort(requested,axis=1);where=np.searchsorted(_keys(faces),_keys(target))
    if np.any(where>=len(faces)) or not np.array_equal(faces[np.minimum(where,len(faces)-1)],target):
        raise ValueError('Requested finite face is absent from the original mesh')
    if len(np.unique(where))!=len(where):raise ValueError('Duplicate requested finite faces')
    return where


def _interval_add(a,b):
    return np.nextafter(a[0]+b[0],-np.inf),np.nextafter(a[1]+b[1],np.inf)


def _interval_mul(a,b):
    terms=np.stack((a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]))
    return np.nextafter(terms.min(axis=0),-np.inf),np.nextafter(terms.max(axis=0),np.inf)


def determinants(vertices):
    """Signed determinant with outward-rounded arithmetic enclosure."""
    d=vertices[:,1:]-vertices[:,0,None]
    lo=np.nextafter(d,-np.inf);hi=np.nextafter(d,np.inf)
    result=(np.zeros(len(d)),np.zeros(len(d)))
    for perm,sign in [((0,1,2),1),((1,2,0),1),((2,0,1),1),((2,1,0),-1),((1,0,2),-1),((0,2,1),-1)]:
        term=(lo[:,0,perm[0]],hi[:,0,perm[0]])
        for row in (1,2):term=_interval_mul(term,(lo[:,row,perm[row]],hi[:,row,perm[row]]))
        if sign<0:term=(-term[1],-term[0])
        result=_interval_add(result,term)
    a,b,c=d[:,0],d[:,1],d[:,2]
    value=a[:,0]*(b[:,1]*c[:,2]-b[:,2]*c[:,1])-a[:,1]*(b[:,0]*c[:,2]-b[:,2]*c[:,0])+a[:,2]*(b[:,0]*c[:,1]-b[:,1]*c[:,0])
    if not np.isfinite(value).all() or not np.isfinite(result).all():raise ValueError('Nonfinite geometric arithmetic')
    return value,result[0],result[1]


def _quality(v):
    det,lo,hi=determinants(v)
    if np.any((lo<=0)&(hi>=0)):raise ValueError('Degenerate or arithmetically unresolved tetrahedron')
    edge=v[:,EDGES[:,1]]-v[:,EDGES[:,0]];sq=np.einsum('cei,cei->ce',edge,edge)
    fv=v[:,FACES];areas=np.linalg.norm(np.cross(fv[:,:,1]-fv[:,:,0],fv[:,:,2]-fv[:,:,0]),axis=2)
    height=abs(det)[:,None]/areas
    return dict(signed_determinant=det,determinant_lower=lo,determinant_upper=hi,
        mean_ratio=12*(abs(det)/2)**(2/3)/sq.sum(axis=1),minimum_altitude=height.min(axis=1),
        longest_edge_over_minimum_altitude=np.sqrt(sq.max(axis=1))/height.min(axis=1))


def _face_topology(nodes,tets):
    flat=np.sort(tets[:,FACES].reshape(-1,3),axis=1)
    faces,inverse,counts=np.unique(flat,axis=0,return_inverse=True,return_counts=True)
    if np.any(counts>2):raise ValueError('Nonmanifold face')
    opposite=tets[:,[3,2,1,0]].reshape(-1,1)
    det,lo,hi=determinants(nodes[np.concatenate((flat,opposite),axis=1)])
    if np.any((lo<=0)&(hi>=0)):raise ValueError('Unresolved face-side orientation')
    signs=np.sign(det)
    summed=np.bincount(inverse,weights=signs,minlength=len(faces))
    if np.any(summed[counts==2]!=0):raise ValueError('Shared-face owners must lie on opposite physical sides')
    return faces,inverse,counts


def _require_strict_interior(vertices,centers):
    """Prove stored centers lie inside all four original face halfspaces.

    This runs before any child orientation repair. For each identically ordered
    face, the center and original opposite vertex must have determinant
    enclosures strictly on the same side of zero. Rounded coordinates are the
    geometry being proved; an unresolved sign is refused, without a tolerance.
    """
    face=vertices[:,FACES]
    opposite=vertices[:,[3,2,1,0],None,:]
    central=np.broadcast_to(centers[:,None,None,:],opposite.shape)
    _,ol,oh=determinants(np.concatenate((face,opposite),axis=2).reshape(-1,4,3))
    _,cl,ch=determinants(np.concatenate((face,central),axis=2).reshape(-1,4,3))
    same=((ol>0)&(cl>0))|((oh<0)&(ch<0))
    if not np.all(same):
        raise ValueError('Stored center must be strictly inside every original face halfspace')


def subdivide(nodes_m,tetrahedra,material_ids,face_rosters,*,memory_budget_bytes,checkpoint=lambda:None,
              selected_cells=None):
    """Return owned child geometry and proofs; no source/cap/body is moved.

    Roster keys must separately name every prescribed/source face bank. Only
    those keys beginning ``select:`` select their complete original owners;
    ``preserve:`` keys are identity checks without additional refinement.
    Alternatively, an explicit unique int64 ``selected_cells`` vector selects
    only those cells, with every face roster marked ``preserve:``. This allows
    one side of a material interface to refine without changing its triangles
    or subdividing the opposite owner. The two selection mechanisms cannot mix.
    """
    _header(nodes_m,np.float64,3,'nodes');_header(tetrahedra,np.int64,4,'tetrahedra')
    if not isinstance(material_ids,np.ndarray) or material_ids.dtype!=np.int64 or material_ids.shape!=(len(tetrahedra),):raise ValueError('Exact material roster required')
    if not isinstance(face_rosters,dict) or not face_rosters:raise ValueError('Explicit finite face roster required')
    for name,a in face_rosters.items():
        if not isinstance(name,str) or not name.startswith(('select:','preserve:')):raise ValueError('Explicit selection role required')
        _header(a,np.int64,3,'face roster')
    if type(memory_budget_bytes)!=int or memory_budget_bytes<=0:raise ValueError('Explicit positive memory admission required')
    n=len(tetrahedra);nn=len(nodes_m)
    if selected_cells is not None:
        if (not isinstance(selected_cells,np.ndarray) or selected_cells.dtype!=np.int64
            or selected_cells.ndim!=1 or not 0<len(selected_cells)<=n):
            raise ValueError('Nonempty bounded unique int64 selected-cell vector required')
        if any(name.startswith('select:') for name in face_rosters):
            raise ValueError('Explicit cells cannot mix with selecting face rosters')
    # Worst case all cells selected; includes unique-sort workspace and output.
    estimate=256*2**20+2048*(4*n)+128*(nn+n)+sum(a.nbytes for a in face_rosters.values())*16
    if selected_cells is not None:estimate+=selected_cells.nbytes*2
    if estimate>memory_budget_bytes:raise MemoryError('Stellar geometry workspace admission before scans')
    if not n or nn<4 or nn+n>np.iinfo(np.int64).max:raise ValueError('Nonempty representable mesh required')
    if selected_cells is not None and (np.any(selected_cells<0) or np.any(selected_cells>=n)
        or len(np.unique(selected_cells))!=len(selected_cells)):
        raise ValueError('Selected cells must be distinct original tetrahedron indices')
    if not np.isfinite(nodes_m).all() or np.any(tetrahedra<0) or np.any(tetrahedra>=nn):raise ValueError('Finite indexed geometry required')
    if np.any(np.diff(np.sort(tetrahedra,axis=1),axis=1)==0):raise ValueError('Repeated tetrahedron vertex')
    if len(np.unique(np.sort(tetrahedra,axis=1),axis=0))!=n:raise ValueError('Duplicate tetrahedron')
    checkpoint()
    original_faces,inverse,counts=_face_topology(nodes_m,tetrahedra)
    selected=np.zeros(n,bool);roster_ids={}
    if selected_cells is not None:selected[selected_cells]=True
    for name,a in face_rosters.items():
        ids=_face_ids(original_faces,a);roster_ids[name]=ids
        if name.startswith('select:'):selected|=np.isin(inverse,ids).reshape(n,4).any(axis=1)
    parents=np.flatnonzero(selected);N=len(parents)
    if not N:raise ValueError('No selected cells')
    oldq=_quality(nodes_m[tetrahedra]);checkpoint()
    v=nodes_m[tetrahedra[parents]]
    center=(v[:,0]/4+v[:,1]/4)+(v[:,2]/4+v[:,3]/4)
    _require_strict_interior(v,center)
    new_nodes=np.concatenate((nodes_m,center));centroid_ids=np.arange(nn,nn+N,dtype=np.int64)
    children=np.empty((N,4,4),np.int64)
    children[:,:,:3]=tetrahedra[parents][:,FACES];children[:,:,3]=centroid_ids[:,None]
    q=_quality(new_nodes[children.reshape(-1,4)])
    # Match each original parent's orientation without altering any face set.
    flip=np.sign(q['signed_determinant']).reshape(N,4)!=np.sign(oldq['signed_determinant'][parents,None])
    a=children[flip].copy();a[:,[0,1]]=a[:,[1,0]];children[flip]=a
    counts_per_parent=np.where(selected,4,1);offsets=np.r_[0,np.cumsum(counts_per_parent)]
    parent_map=np.repeat(np.arange(n,dtype=np.int64),counts_per_parent)
    new_tets=np.empty((n+3*N,4),np.int64);new_tets[offsets[:-1][~selected]]=tetrahedra[~selected]
    slots=(offsets[parents,None]+np.arange(4)).reshape(-1);new_tets[slots]=children.reshape(-1,4)
    newq=_quality(new_nodes[new_tets]);checkpoint()
    # The exact stored centroid may be rounded, but any strictly interior point
    # partitions the same original volume. Interval determinant arithmetic
    # encloses both independently evaluated volumes, without a fitted tolerance.
    cl=newq['determinant_lower'][slots].reshape(N,4);ch=newq['determinant_upper'][slots].reshape(N,4)
    total=(np.zeros(N),np.zeros(N))
    for i in range(4):total=_interval_add(total,(cl[:,i],ch[:,i]))
    if np.any(total[0]>oldq['determinant_upper'][parents]) or np.any(total[1]<oldq['determinant_lower'][parents]):raise ValueError('Original/child volume enclosures do not agree')
    new_faces,_,new_counts=_face_topology(new_nodes,new_tets)
    old_ids=_face_ids(new_faces,original_faces)
    if not np.array_equal(new_counts[old_ids],counts) or np.any(new_counts>2):raise ValueError('Original face ownership changed')
    boundary=new_faces[new_counts==1]
    if not np.array_equal(boundary,original_faces[counts==1]):raise ValueError('Original exterior triangulation changed')
    old_edges=np.unique(np.sort(tetrahedra[:,EDGES].reshape(-1,2),axis=1),axis=0)
    new_edges=np.unique(np.sort(new_tets[:,EDGES].reshape(-1,2),axis=1),axis=0)
    if (len(new_faces),len(new_edges))!=(len(original_faces)+6*N,len(old_edges)+4*N):raise ValueError('Stellar combinatorial identity failed')
    proof=dict(selected_parents=N,original_nodes=nn,new_nodes=len(new_nodes),original_tetrahedra=n,new_tetrahedra=len(new_tets),
        original_edges=len(old_edges),new_edges=len(new_edges),original_faces=len(original_faces),new_faces=len(new_faces),
        uniform_P2_added_electric=20*N,uniform_P2_added_auxiliary=36*N,
        unchanged_original_faces=True,unchanged_outer_faces=True,material_inheritance_exact=True,
        original_and_child_opposite_face_sides_checked=True,
        strict_center_interiority_before_orientation_checked=True,
        strict_parent_face_halfspaces_checked=4*N,
        independent_interval_volume_check=True,estimated_workspace_bytes=estimate,source_qualification=False,
        selection_mode='face_owners' if selected_cells is None else 'explicit_cells',
        rosters={name:dict(triangles=len(ids),original_owner_counts=np.bincount(counts[ids],minlength=3).tolist()) for name,ids in roster_ids.items()})
    def summary(q):
        return {k:np.quantile(v,[0,.01,.5,.99,1]).tolist() for k,v in q.items() if k in ('mean_ratio','minimum_altitude','longest_edge_over_minimum_altitude')}
    proof['quality_original_selected']=summary({k:v[parents] for k,v in oldq.items()});proof['quality_children']=summary({k:v[slots] for k,v in newq.items()})
    arrays=dict(nodes_m=new_nodes,tetrahedra=new_tets,material_ids=material_ids[parent_map].copy(),parent_map=parent_map,
        parent_child_offsets=offsets,selected_parents=parents,original_material_ids=material_ids.copy(),
        child_mean_ratio=newq['mean_ratio'],child_minimum_altitude=newq['minimum_altitude'],
        child_longest_edge_over_minimum_altitude=newq['longest_edge_over_minimum_altitude'])
    for a in arrays.values():a.flags.writeable=False
    return arrays,proof
