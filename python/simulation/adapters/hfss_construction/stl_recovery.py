"""Explicit c7 source-mesh recovery, retaining the sealed original asset and RF."""
from collections import Counter
from pathlib import Path
import math

from .stl_facets import repair, require

IDENTITY='c7a53212b4ea'
NODE='node_imported_mesh'
SCHEMA='metaclaw.native-exact-stl-facet-recovery/1'
TOLERANCE=9.999999237060547e-05
REMOVED=[45,51,52,53,54,55,56,57,58,59,60,61,62,63,64,68,81,93,119,123,124,142,
    427,435,436,437,438,439,440,441,442,443,444,445,446,450,463,475,505,506,524]


def prepare_nodes(simir,input_dir,selection,*,backend):
    if selection is None: return {}
    require(selection=={'source_id':IDENTITY,'node_id':NODE},'only the reviewed c7 mesh is selected')
    require(len(simir.get('nodes',[]))==1 and not simir.get('relations') and simir['units']['length']=='mm',
        'single unchanged millimetre source without later Booleans required')
    node=simir['nodes'][0];g=node['geometry'];asset=g['asset']
    require(node['id']==NODE and g['kind']=='imported_asset' and asset['format']=='stl'
        and asset.get('import_options')=={'heal':False,'length_unit':'mm'} and not asset.get('import_transform')
        and g['audited_world_bounds_tolerance']==TOLERANCE
        and not backend.frame_transform_operations({f['id']:f for f in simir['frames']},node['frame'],simir),
        'original STL units, no-heal options, frame or readback budget changed')
    base=Path(input_dir).resolve(strict=True);relative=Path(asset['path'])
    require(not relative.is_absolute(),'relative original source asset required')
    path=(base/relative).resolve(strict=True)
    require(path.is_relative_to(base) and path.suffix.lower()=='.stl','source STL escapes its sealed input')
    raw=path.read_bytes();_,plan=repair(raw)
    require(len(raw)==38884 and plan['source_triangle_count']==776 and plan['source_vertex_count']==396
        and plan['removed_exact_zero_area_facets']==REMOVED and len(plan['subdivision_steps'])==6
        and plan['candidate_triangle_count']==764,'reviewed exact source facet profile differs')
    return {NODE:{'node_id':NODE,'source_id':IDENTITY,'asset_path':str(path),'plan':plan,
        'model_unit':'mm','position_budget':TOLERANCE,'source_description_modified':False}}


def _vector(value):
    require(not isinstance(value,(bool,str)),'native coordinate vector required')
    result=tuple(float(x) for x in value)
    require(len(result)==3 and all(math.isfinite(x) for x in result),'finite native XYZ required')
    return result


def _verify_native(editor,binding,names,diagnostic):
    """Match all planar triangular native faces, with source-bounded curve length."""
    require(binding['model_unit']=='mm' and str(editor.GetModelUnits())=='mm','native model unit changed')
    require(isinstance(names,list) and names and len(names)==len(set(names)),'unique native imported bodies required')
    triangles=[tuple(tuple(p) for p in t['vertices']) for t in binding['plan']['candidate_triangles']]
    expected=Counter(tuple(sorted(t)) for t in triangles);points=sorted({p for t in triangles for p in t})
    tol=binding['position_budget'];require(tol==TOLERANCE,'source positional budget changed')
    # Tighten the declared audit budget where distinct original vertices are close.
    vertex_budget=min(tol,min(math.dist(a,b) for i,a in enumerate(points) for b in points[i+1:])/4)
    observed=Counter();records=[];vertices={};edge_records={}
    diagnostic.update(faces=records,vertices=vertices,edges=edge_records,assignments=names)
    def vertex(vid):
        key=str(vid)
        if key not in vertices:
            xyz=_vector(editor.GetVertexPosition(vid))
            diagnostic['last_vertex']={'id':key,'position':xyz}
            matches=[p for p in points if math.dist(p,xyz)<=vertex_budget]
            require(len(matches)==1,'native vertex is missing or ambiguous against original source vertices')
            vertices[key]={'position':xyz,'source_vertex':matches[0]}
        return vertices[key]
    for name in names:
        faces=list(editor.GetFaceIDs(name))
        diagnostic['last_body']={'name':name,'face_ids':faces}
        require(faces and len(faces)<=764,'bounded nonempty native mesh faces required')
        for face in faces:
            # AEDT GetFaceCenter succeeds only for planar faces (PyAEDT is_planar contract).
            center=_vector(editor.GetFaceCenter(face));edges=list(editor.GetEdgeIDsFromFace(face))
            diagnostic['last_face']={'id':str(face),'center':center,'edge_ids':edges}
            require(len(edges)==len(set(edges))==3,'native import merged or changed a triangular source facet')
            ids=set();pairs=[]
            for edge in edges:
                endpoints=list(editor.GetVertexIDsFromEdge(edge))
                require(len(endpoints)==len(set(endpoints))==2,'native edge lacks two distinct endpoints')
                a,b=[vertex(v)['position'] for v in endpoints];ids.update(map(str,endpoints));pairs.append(frozenset(map(str,endpoints)))
                chord=math.dist(a,b);length=float(editor.GetEdgeLength(edge))
                diagnostic['last_edge']={'id':str(edge),'endpoints':[a,b],'length':length,'chord':chord}
                roundoff=64*math.ulp(max(chord,1.0))
                require(math.isfinite(length) and chord>0 and chord-roundoff<=length
                    and length<=math.sqrt(chord*chord+4*tol*tol)+roundoff,
                    'native edge arc length cannot bound its curve within the source position budget')
                edge_records[str(edge)]={'vertex_ids':list(map(str,endpoints)),'length':length,'chord':chord,
                    'maximum_chord_deviation_bound':math.sqrt(max(0,(length+roundoff)**2-chord**2))/2}
            require(len(ids)==3 and len(set(pairs))==3,'native triangle edge cycle changed')
            xyz=[vertices[v]['position'] for v in sorted(ids)];a,b,c=xyz
            u=[b[i]-a[i] for i in range(3)];v=[c[i]-a[i] for i in range(3)]
            cross=(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
            norm=math.sqrt(sum(x*x for x in cross));require(norm>0,'native zero-area facet')
            require(abs(sum((center[i]-a[i])*cross[i] for i in range(3)))/norm<=tol,'native face plane differs')
            area=float(editor.GetFaceArea(face));perimeter=sum(math.dist(xyz[i],xyz[(i+1)%3]) for i in range(3))
            require(math.isfinite(area) and area>0 and abs(area-norm/2)<=tol*perimeter,
                'native planar face area differs from its source triangle')
            key=tuple(sorted(vertices[v]['source_vertex'] for v in ids));observed[key]+=1
            records.append({'object':name,'face':str(face),'vertex_ids':sorted(ids),'center':center,'area':area,'planar':True})
            require(len(records)<=764,'native import added facets')
    require(observed==expected,'complete native facet multiset differs from the exact source repair')
    return {'schema':SCHEMA,'verified':True,'assignment':names[0] if len(names)==1 else names,
        'assignments':names,'face_count':len(records),'source_position_budget':tol,
        'vertex_matching_budget':vertex_budget,
        'source_facet_multiset_preserved':True,'native_faces_planar':True,'native_face_orientation_verified':False,
        'edge_curve_type_verified':False,'edge_arc_length_deviation_bounded':True,
        'faces':records,'vertices':vertices,'edges':edge_records,'solve_performed':False}


def verify_native(editor,binding,names):
    diagnostic={'schema':SCHEMA,'verified':False,'solve_performed':False}
    try: return _verify_native(editor,binding,names,diagnostic)
    except Exception as error:
        diagnostic['error']=str(error)
        error.native_geometry_diagnostic=diagnostic
        raise


def make_importer(binding,output_dir,*,backend):
    def create(hfss,node,asset_path,import_call):
        require(node['id']==NODE and Path(asset_path).resolve(strict=True)==Path(binding['asset_path']), 'bound source asset changed')
        original=Path(asset_path).read_bytes();candidate,plan=repair(original)
        require(plan==binding['plan'],'exact source plan changed')
        require(import_call.get('healing') is False and import_call.get('reduce_stl') is False
            and import_call.get('merge_planar_faces') is False,'native import must preserve all source facets')
        target=Path(output_dir)/'source-facet-repaired.stl'
        with target.open('xb') as stream: stream.write(candidate)
        before=backend.strict_modeler_object_inventory(hfss.modeler,'stl_recovery_before')
        result=hfss.modeler.import_3d_cad(str(target),**import_call)
        require(result is not None and result is not False,'native repaired-STL import failed')
        after=backend.strict_modeler_object_inventory(hfss.modeler,'stl_recovery_after')
        require(all(n in after for n in before),'import removed preexisting bodies')
        names=[n for n in after if n not in before]
        proof=verify_native(hfss.modeler.oeditor,binding,names)
        require(Path(asset_path).read_bytes()==original,'original source asset changed during import')
        return {**proof,'stl_facet_binding':binding,'native_cad_import_called':True,'source_import_options':import_call,
            'repaired_asset':str(target),'source_asset_modified':False}
    return create


def verify_reopened(project,geometry_records):
    selected=[]
    for row in geometry_records:
        alt=row.get('import_registration',{}).get('alternate_construction')
        if isinstance(alt,dict) and 'stl_facet_binding' in alt:
            require(alt.get('schema')==SCHEMA and alt.get('verified') is True,'unexpected STL construction receipt')
            selected.append(alt)
    if not selected: return {'verified':True,'selected_count':0,'meshes':[],'solve_performed':False}
    designs=list(project.GetDesigns())
    require(len(designs)==1 and str(designs[0].GetDesignType())=='HFSS','exactly one reopened HFSS design required')
    editor=designs[0].SetActiveEditor('3D Modeler')
    meshes=[verify_native(editor,row['stl_facet_binding'],row['assignments']) for row in selected]
    return {'verified':True,'selected_count':len(meshes),'meshes':meshes,'solve_performed':False}
