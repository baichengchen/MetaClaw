"""Bounded exact binary-STL facet repair; no snapping, new vertices or native calls."""
from collections import defaultdict
from fractions import Fraction
import math
import json
import struct

SCHEMA = 'metaclaw.exact-stl-facet-repair/1'


def require(ok, message):
    if not ok: raise ValueError('Exact STL facets: '+message)


def repair(raw):
    require(isinstance(raw, bytes) and 84 <= len(raw) <= 100084, 'bounded binary STL required')
    count = struct.unpack_from('<I', raw, 80)[0]
    require(1 <= count <= 2000 and len(raw) == 84+50*count, 'binary facet count differs')
    rows = [struct.unpack_from('<12fH', raw, 84+50*i) for i in range(count)]
    require(all(r[-1] == 0 and all(math.isfinite(x) for x in r[:-1]) for r in rows),
            'finite coordinates/normals and absent non-geometric attributes required')
    original = {i: [tuple(r[3+3*j:6+3*j]) for j in range(3)] for i, r in enumerate(rows)}
    points = sorted({p for t in original.values() for p in t})
    exact = {p: tuple(Fraction(x) for x in p) for p in points}
    def cross(a, b, c):
        a,b,c = exact[a],exact[b],exact[c]
        u=[b[i]-a[i] for i in range(3)];v=[c[i]-a[i] for i in range(3)]
        return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    zero=(0,0,0)
    removed=[i for i,t in original.items() if cross(*t)==zero]
    triangles=[(i,t) for i,t in original.items() if i not in removed]
    require(triangles, 'no nonzero source surface')
    splits=[]
    for iteration in range(100):
        edges=defaultdict(list)
        for index,(_,t) in enumerate(triangles):
            for a,b in zip(t,t[1:]+t[:1]): edges[tuple(sorted((a,b)))].append(index)
        changed=False
        for (a,b),refs in edges.items():
            if len(refs)!=1: continue
            inside=[p for p in points if p not in (a,b)
                and all(min(a[k],b[k])<=p[k]<=max(a[k],b[k]) for k in range(3)) and cross(a,b,p)==zero]
            if not inside: continue
            index=refs[0];source,t=triangles[index]
            k=next(k for k in range(3) if {t[k],t[(k+1)%3]}=={a,b})
            a,b,c=t[k],t[(k+1)%3],t[(k+2)%3]
            axis=next(i for i in range(3) if a[i]!=b[i])
            inside.sort(key=lambda p:(exact[p][axis]-exact[a][axis])/(exact[b][axis]-exact[a][axis]))
            chain=[a,*inside,b];parts=[[x,y,c] for x,y in zip(chain,chain[1:])]
            require(all(cross(*part)!=zero for part in parts), 'subdivision created a zero-area facet')
            require(tuple(sum(cross(*p)[a] for p in parts) for a in range(3))==cross(*t), 'subdivision changed oriented area')
            triangles[index:index+1]=[(source,p) for p in parts]
            require(len(triangles)<=4000, 'facet growth budget exceeded')
            splits.append({'source_triangle':source,'original_subtriangle':t,'source_vertices_on_edge':inside,'new_subtriangles':parts})
            changed=True;break
        if not changed: break
    else: raise ValueError('Exact STL subdivision budget exceeded')
    edges=defaultdict(list)
    for _,t in triangles:
        for a,b in zip(t,t[1:]+t[:1]): edges[tuple(sorted((a,b)))].append((a,b))
    require(all(len(v)==2 and v[0]==v[1][::-1] for v in edges.values()), 'surface is not a closed consistently oriented manifold')
    for i,t in original.items():
        actual=tuple(sum(cross(*part)[a] for source,part in triangles if source==i) for a in range(3))
        require(actual==cross(*t), 'source facet oriented area changed')
    body=b''.join(struct.pack('<12fH',*rows[source][:3],*[x for p in t for x in p],0) for source,t in triangles)
    candidate=b'Exact source vertices and facet areas; topology-only repair'.ljust(80,b' ')+struct.pack('<I',len(triangles))+body
    plan={'schema':SCHEMA,'source_triangle_count':count,'source_vertex_count':len(points),
        'removed_exact_zero_area_facets':removed,'subdivision_steps':splits,'candidate_triangle_count':len(triangles),
        'candidate_triangles':[{'source_triangle':source,'vertices':t} for source,t in triangles],
        'all_source_triangle_oriented_areas_conserved_exactly':True,'all_candidate_vertices_from_source':True,
        'all_edges_two_opposite_incident_faces':True,'coordinates_or_normals_changed':False,
        'self_intersections_checked':False,'source_modified':False,'native_qualified':False}
    # The same review travels through JSON and YAML before the native worker.
    return candidate,json.loads(json.dumps(plan,allow_nan=False))
