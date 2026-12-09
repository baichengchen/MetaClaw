"""Bounded original mesh capture and retained MSH4.1 readback.

No generator or solver is called. Native writes require caller-owned external
containment. Stored meshes remain unqualified until original geometry checks.
"""
from pathlib import Path
import math
import time
import numpy as np


class InventoryCheckpoint:
    """Check time every call; cache storage only between forced prewrites.

    This does not replace the caller's external memory/output/deadline watchdog.
    """
    def __init__(self,inventory,*,deadline,max_bytes,reserve_bytes,interval_seconds=.25,clock=time.monotonic):
        if not callable(inventory) or not callable(clock):raise ValueError('Owned inventory and clock required')
        if not math.isfinite(deadline) or type(max_bytes) is not int or type(reserve_bytes) is not int or not 0<=reserve_bytes<max_bytes:
            raise ValueError('Finite deadline and explicit byte admission required')
        if type(interval_seconds) not in (int,float) or not 0<interval_seconds<=.25:raise ValueError('At most250ms inventory cache')
        self.inventory=inventory;self.deadline=deadline;self.max_bytes=max_bytes;self.reserve=reserve_bytes
        self.interval=interval_seconds;self.clock=clock;self.last=-math.inf;self.stored=0;self.calls=0;self.inventory_seconds=0.

    def __call__(self,*,force=False):
        now=self.clock()
        if now>=self.deadline:raise TimeoutError('Owned capture deadline')
        if force or now-self.last>=self.interval:
            start=self.clock();value=self.inventory();end=self.clock()
            if type(value) is not int or value<0:raise ValueError('Exact nonnegative inventory byte count required')
            self.stored=value;self.last=end;self.calls+=1;self.inventory_seconds+=end-start
        if self.clock()>=self.deadline:raise TimeoutError('Inventory consumed remaining deadline')
        if self.stored>self.max_bytes-self.reserve:raise MemoryError('Output cap with receipt reserve')

    def admit(self,size):
        if type(size) is not int or size<0:raise ValueError('Explicit nonnegative prewrite reservation')
        self(force=True)
        if self.stored+size>self.max_bytes-self.reserve:raise MemoryError('Fresh output prewrite admission')


def capture_native_msh(gmsh,path,dimension,*,max_nodes,max_elements,max_bytes,admit,checkpoint,event=None,max_entities=20000):
    """Write one immutable SaveAll1 ASCII4.1 checkpoint before entity queries."""
    if type(dimension) is not int or dimension not in (1,2,3):raise ValueError('Explicit completed native phase')
    for value in (max_nodes,max_elements,max_bytes):
        if type(value) is not int or value<=0:raise ValueError('Positive bounded capture policy required')
    if type(max_entities) is not int or not 0<max_entities<=80000:raise ValueError('Explicit bounded cumulative entity ceiling')
    if not callable(admit) or not callable(checkpoint):raise ValueError('Caller containment callbacks required')
    path=Path(path)
    sidecar=path.with_name(path.name+'.nodes.npz')
    if not path.is_absolute() or path.suffix!='.msh' or not path.parent.is_dir() or path.exists() or sidecar.exists():raise ValueError('New absolute owned MSH paths required')
    checkpoint();start=time.monotonic();tags,xyz,_=gmsh.model.mesh.getNodes()
    if not 1<=len(tags)<=max_nodes or len(xyz)!=3*len(tags):raise MemoryError('Native node admission before MSH write')
    if not isinstance(tags,np.ndarray) or tags.ndim!=1 or tags.dtype.kind not in 'iu' or not isinstance(xyz,np.ndarray) or xyz.dtype!=np.float64 or xyz.ndim!=1:
        raise ValueError('Original integer tags and binary64 coordinates required')
    if np.any(tags<=0) or np.any(tags>np.iinfo(np.int64).max) or len(np.unique(tags))!=len(tags) or not np.isfinite(xyz).all():raise ValueError('Unique finite original node bank required')
    counts={};total=0
    for dim in range(4):
        checkpoint();types,ids,conn=gmsh.model.mesh.getElements(dim)
        if len(types)!=len(ids) or len(types)!=len(conn):raise ValueError('Complete native count roster required')
        count=0
        for typ,e,c in zip(types,ids,conn):
            if int(typ)!=(15 if dim==0 else (1,2,4)[dim-1]) or len(c)!=(dim+1)*len(e):raise ValueError('Original affine native element types required')
            count+=len(e)
        if dim>dimension and count:raise ValueError('Future native phase unexpectedly present')
        counts[str(dim)]=count;total+=count
    if total<1 or total>max_elements:raise MemoryError('Native element admission before MSH write')
    entities=gmsh.model.getEntities()
    if len(entities)>max_entities:raise MemoryError('Native entity capture ceiling')
    # Explicit conservative ASCII reservation: node coordinates/tags, element
    # connectivity/tags and bounded entity/boundary metadata. Actual bytes are
    # still measured by both the helper and external watchdog.
    estimate=128*len(tags)+128*total+1024*len(entities)+2**20
    if estimate>max_bytes:raise MemoryError('Native MSH reservation exceeds file ceiling')
    node_reserve=tags.nbytes+xyz.nbytes+8192
    admit(estimate+node_reserve)
    with sidecar.open('xb') as f:np.savez_compressed(f,node_tags=tags,nodes_um=xyz.reshape(-1,3))
    if sidecar.stat().st_size>node_reserve:raise MemoryError('Exact native node sidecar reservation')
    for key,value in {'Mesh.MshFileVersion':4.1,'Mesh.Binary':0,'Mesh.SaveAll':1,'Mesh.SaveParametric':0,'Mesh.ScalingFactor':1}.items():
        gmsh.option.setNumber(key,value)
        if gmsh.option.getNumber(key)!=value:raise ValueError('Native MSH format option readback changed')
    counts_seconds=time.monotonic()-start
    # Reserve the exact fresh path exclusively. Gmsh overwrites only this
    # newly-owned empty reservation; failures retain any partial original file.
    with path.open('xb'):pass
    if event:event('native_checkpoint_write_enter',dict(dimension=dimension,node_count=len(tags),element_counts=counts,reserved_bytes=estimate))
    write_started=time.monotonic();gmsh.write(str(path));write_seconds=time.monotonic()-write_started
    checkpoint();actual=path.stat().st_size
    if not 0<actual<=max_bytes or actual>estimate:raise MemoryError('Original native MSH file exceeds reservation')
    result=dict(dimension=dimension,node_count=len(tags),element_counts=counts,total_elements=total,entity_count=len(entities),
        file_name=path.name,file_bytes=actual,reserved_bytes=estimate,count_seconds=counts_seconds,write_seconds=write_seconds,
        maximum_entities=max_entities,
        node_sidecar=sidecar.name,node_sidecar_bytes=sidecar.stat().st_size,
        ascii_coordinate_precision='Pinned Gmsh4.15.2 writes16significant digits; exact original binary64 coordinates retained separately',
        format='MSH4.1 ASCII SaveAll1 nonparametric',native_write_calls=1,mesh_calls=0,physical_qualification=False)
    if event:event('native_checkpoint_written',result)
    return result


def read_msh41(path,*,max_bytes,max_nodes,max_elements,checkpoint=lambda:None,max_entity_line_bytes=4096,max_entities=20000):
    """Independently parse this explicit affine ASCII4.1 capture profile.

    A complex CAD entity can list thousands of signed boundary tags on one
    row. Its separately bounded text allowance does not change node/element
    counts or the small fixed header, coordinate and connectivity row limits.
    """
    path=Path(path)
    for value in (max_bytes,max_nodes,max_elements):
        if type(value) is not int or value<=0:raise ValueError('Finite retained-reader ceilings')
    if type(max_entities) is not int or not 0<max_entities<=80000:raise ValueError('Explicit bounded cumulative entity ceiling')
    if type(max_entity_line_bytes) is not int or not 4096<=max_entity_line_bytes<=512*1024:
        raise ValueError('Explicit bounded entity-row byte allowance required')
    if not 0<path.stat().st_size<=max_bytes:raise MemoryError('Original MSH input byte ceiling')
    entities={};nodes=None;elements=None;node_blocks=0;element_blocks=0
    with path.open('r',encoding='ascii') as f:
        def line(limit=4096):
            value=f.readline(limit+1)
            if not value or len(value)>limit:raise ValueError('Truncated or oversized original MSH line')
            return value.strip()
        if line()!='$MeshFormat' or line()!='4.1 0 8' or line()!='$EndMeshFormat':raise ValueError('Explicit MSH4.1 ASCII float64 required')
        while True:
            head=f.readline(4097)
            if not head:break
            head=head.strip();checkpoint()
            if head=='$Entities':
                if entities:raise ValueError('Duplicate entity section')
                sizes=[int(x) for x in line().split()]
                if len(sizes)!=4 or min(sizes)<0 or sum(sizes)>max_entities:raise ValueError('Bounded entity roster')
                for dim,count in enumerate(sizes):
                    for _ in range(count):
                        parts=line(max_entity_line_bytes).split();tag=int(parts[0]);p=4 if dim==0 else 7
                        coords=[float(x) for x in parts[1:p]];nphys=int(parts[p]);cursor=p+1+nphys
                        if tag<=0 or not all(math.isfinite(x) for x in coords) or nphys<0 or cursor>len(parts):raise ValueError('Original finite entity data')
                        if dim:
                            if cursor>=len(parts):raise ValueError('Original entity boundary roster')
                            nb=int(parts[cursor]);cursor+=1+nb
                            if nb<0:raise ValueError('Original boundary count')
                        if cursor!=len(parts) or (dim,tag) in entities:raise ValueError('Exact unique entity row')
                        entities[(dim,tag)]=coords
                if line()!='$EndEntities':raise ValueError('Entity section close')
            elif head=='$Nodes':
                if nodes is not None:raise ValueError('Duplicate node section')
                blocks,count,mn,mx=[int(x) for x in line().split()]
                if not 0<blocks<=max_entities or not 0<count<=max_nodes:raise MemoryError('Original node header ceiling')
                node_blocks=blocks
                tags=np.empty(count,dtype=np.int64);xyz=np.empty((count,3),dtype=np.float64);owners=np.empty((count,2),dtype=np.int64);cursor=0
                for _ in range(blocks):
                    checkpoint();dim,tag,parametric,n=[int(x) for x in line().split()]
                    if (dim,tag) not in entities or parametric!=0 or n<0 or cursor+n>count:raise ValueError('Original nonparametric node block')
                    for k in range(n):tags[cursor+k]=int(line())
                    for k in range(n):
                        values=line().split()
                        if len(values)!=3:raise ValueError('Original XYZ coordinate row')
                        xyz[cursor+k]=[float(x) for x in values]
                    owners[cursor:cursor+n]=[dim,tag];cursor+=n
                if cursor!=count or line()!='$EndNodes' or not np.isfinite(xyz).all() or tags.min()!=mn or tags.max()!=mx or mn<=0 or len(np.unique(tags))!=count:
                    raise ValueError('Complete finite unique original nodes')
                nodes=dict(node_tags=tags,nodes_um=xyz,node_entity=owners)
            elif head=='$Elements':
                if elements is not None:raise ValueError('Duplicate element section')
                blocks,count,mn,mx=[int(x) for x in line().split()]
                if not 0<blocks<=max_entities or not 0<count<=max_elements:raise MemoryError('Original element header ceiling')
                element_blocks=blocks
                bank=np.zeros((count,8),dtype=np.int64);cursor=0
                for _ in range(blocks):
                    checkpoint();dim,tag,typ,n=[int(x) for x in line().split()]
                    if (dim,tag) not in entities or typ!={0:15,1:1,2:2,3:4}[dim] or n<=0 or cursor+n>count:raise ValueError('Original affine element block')
                    for k in range(n):
                        values=[int(x) for x in line().split()]
                        if len(values)!=dim+2 or min(values)<=0:raise ValueError('Original affine connectivity row')
                        bank[cursor+k,:4]=[values[0],dim,tag,typ];bank[cursor+k,4:5+dim]=values[1:]
                    cursor+=n
                if cursor!=count or line()!='$EndElements' or bank[:,0].min()!=mn or bank[:,0].max()!=mx or len(np.unique(bank[:,0]))!=count:
                    raise ValueError('Complete unique original elements')
                elements=bank
            else:raise ValueError('Unsupported extra original MSH section: '+head)
    if nodes is None or elements is None or not entities:raise ValueError('Complete original MSH sections required')
    sorted_tags=np.sort(nodes['node_tags'])
    for dim in range(4):
        references=elements[elements[:,1]==dim,4:5+dim].ravel();indices=np.searchsorted(sorted_tags,references)
        if np.any(indices>=len(sorted_tags)) or not np.array_equal(sorted_tags[indices],references):raise ValueError('Original element references absent node')
    return dict(**nodes,elements=elements,entities=entities,entity_count=len(entities),node_blocks=node_blocks,
        element_blocks=element_blocks,maximum_entities=max_entities,structural_mesh_admitted=False,physical_qualification=False)


def bind_exact_nodes(parsed,sidecar,*,max_bytes,checkpoint=lambda:None):
    """Bind native ASCII16g coordinates to original binary64 sidecar.

    Gmsh4.15.2 src/geo/GModelIO_MSH4.cpp writeMSH4Nodes uses %.16g.
    The ASCII coordinates are kept separately; only the sidecar is lossless.
    """
    path=Path(sidecar)
    if type(max_bytes) is not int or not 0<path.stat().st_size<=max_bytes:raise MemoryError('Exact node sidecar byte ceiling')
    import zipfile
    with zipfile.ZipFile(path) as z:
        members=z.infolist()
        if {m.filename for m in members}!={'node_tags.npy','nodes_um.npy'} or len(members)!=2 or sum(m.file_size for m in members)>32*len(parsed['node_tags'])+8192:
            raise ValueError('Exact bounded sidecar member roster')
    with np.load(path,allow_pickle=False) as f:tags=f['node_tags'];xyz=f['nodes_um']
    count=len(parsed['node_tags'])
    if tags.shape!=(count,) or tags.dtype.kind not in 'iu' or xyz.shape!=(count,3) or xyz.dtype!=np.float64 or not np.isfinite(xyz).all():raise ValueError('Exact original sidecar representation')
    order=np.argsort(tags);sorted_tags=tags[order];positions=np.searchsorted(sorted_tags,parsed['node_tags'])
    if len(np.unique(tags))!=count or np.any(positions>=count) or not np.array_equal(sorted_tags[positions],parsed['node_tags']):raise ValueError('Exact node sidecar original tag binding')
    original=xyz[order[positions]]
    for start in range(0,count,8192):
        checkpoint();rounded=np.array([[float(format(x,'.16g')) for x in row] for row in original[start:start+8192]])
        if not np.array_equal(rounded,parsed['nodes_um'][start:start+8192]):raise ValueError('ASCII does not match pinned native16g original-coordinate serialization')
    return dict(**{k:v for k,v in parsed.items() if k!='nodes_um'},nodes_um=original,
        ascii_nodes_um=parsed['nodes_um'],exact_native_nodes_bound=True,ascii_is_lossless=False)
