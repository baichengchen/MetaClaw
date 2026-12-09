"""Explicit native global curved-surface mesh settings for one closed family.

These settings control numerical representation, not conductor physics. Actual
native save and fresh reopen must preserve every bound physical quantity.
"""
from pathlib import Path
import re
from . import quantities

KIND='global_curvilinear_surface_controls_v1'


def require(ok,message):
    if not ok:raise ValueError('Coax curved mesh: '+message)


def selected(simir):
    return 'numerical_surface' in simir.get('metadata',{}).get('coax_coupling',{})


def source_controls(coupon):
    from .coax_coupling import curved_surface_hints
    return curved_surface_hints(coupon.get('mesh_index'))


def policy(simir):
    require(selected(simir),'Distinct explicit curved source required')
    c=simir['metadata']['coax_coupling'];p=source_controls(c)
    require(c['numerical_surface']==p,'Frozen units, controls or curved-family level changed')
    return p


def arguments(simir):
    p=policy(simir)
    # Native InitialMeshSettings uses unit-bearing physical distance and angle
    # literals. A bare numeric angle has no admitted storage-unit context.
    return dict(method=p['method'],surface_deviation=format(p['surface_deviation']['value'],'.17g')+'um',
        normal_deviation=format(p['normal_deviation']['value'],'.17g')+'deg',aspect_ratio=p['aspect_ratio'],
        curvilinear=True,flex_mesh=False,fallback=True,phi=True,auto_model_resolution=True)


def apply(hfss,simir):
    kwargs=arguments(simir)
    require(hfss.mesh.assign_initial_mesh(**kwargs)is True,'Pinned native global-mesh setter did not return True')
    return dict(schema='metaclaw.coax-global-curvature-setting/1',source=policy(simir),native_arguments=kwargs,
        setter_returned_true=True,properties_verified=False,scope='Global InitialMeshSettings only; no mesh generation or Analyze')


def _scalars(document,path):
    text=document.block_bytes(path).decode('utf-8-sig',errors='strict')
    values={};depth=0
    for line in text.splitlines():
        if re.fullmatch(r"\s*\$begin '.*'\s*",line):depth+=1;continue
        if re.fullmatch(r"\s*\$end '.*'\s*",line):depth-=1;continue
        if depth!=1:continue
        m=re.fullmatch(r'\s*([A-Za-z][A-Za-z0-9_]*)=(.*?)\s*',line)
        if m:
            require(m[1]not in values,'Ambiguous actual global mesh property')
            v=m[2];values[m[1]]=v[1:-1].replace("''", "'")if v.startswith("'")and v.endswith("'")else v
    return values


def verify_saved(simir,project_path,*,phase):
    p=policy(simir)
    require(phase in {'saved_before_reopen','fresh_reopen_before_analyze','fresh_reopen_after_analyze'},'Explicit actual native save/reopen phase required')
    from metaclaw_core.aedt_edit.document import AedtDocument
    path=Path(project_path);document=AedtDocument(path.read_bytes())
    root=('AnsoftProject','HFSSModel','MeshSetup','MeshSettings');document.select(('AnsoftProject','HFSSModel'))
    global_values=_scalars(document,root);surface=_scalars(document,root+('GlobalSurfApproximation',))
    curved=_scalars(document,root+('GlobalCurvilinear',));resolution=_scalars(document,root+('GlobalModelRes',))
    require(global_values.get('MeshMethod')=='Auto'and curved.get('Apply')=='true'
        and global_values.get('DynamicSurfaceResolution')=='false'
        and global_values.get('UseLegacyFaceterForTauVolumeMesh')=='false'
        and global_values.get('UseFlexMeshingForTAUvolumeMesh')=='false'
        and global_values.get('UseAlternativeMeshMethodsAsFallBack')=='true'
        and global_values.get('AllowPhiForLayeredGeometry')=='true'
        and resolution.get('UseAutoLength')=='true','Actual saved global geometry/mesher flags differ')
    require(surface.get('CurvedSurfaceApproxChoice')=='ManualSettings'
        and all(quantities.integer_equal(2,surface.get(k))for k in ['SurfDevChoice','NormalDevChoice','AspectRatioChoice']), 'Explicit active manual surface controls required')
    require(quantities.quantities_equal(str(p['surface_deviation']['value'])+'um',surface.get('SurfDev'),
            dimension='length',allow_unit_conversion=True)
        and quantities.quantities_equal(str(p['normal_deviation']['value'])+'deg',surface.get('NormalDev'),
            dimension='angle',allow_unit_conversion=True)
        and quantities.quantities_equal(p['aspect_ratio'],surface.get('AspectRatio'),dimension='dimensionless'),
        'Actual native surface distance, true-normal angle or aspect ratio differs from source')
    return dict(schema='metaclaw.coax-saved-global-curvature/1',verified=True,phase=phase,
        source=p,actual_global=global_values,actual_surface=surface,actual_curvilinear=curved,
        actual_resolution=resolution,uncached_serialized_native_project=True,
        native_project_path=str(path.resolve()),cached_PyAEDT_properties_used=False,
        actual_edge_lengths_measured=False,scientific_validation_verified=False)
