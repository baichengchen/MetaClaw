"""Source-derived SG13G2 BEOL geometry identity, separate from RF qualification.

The official pinned cross-section defines physical elevations. Academy XML
electrical materials remain separately attributed reference data. No substrate
thickness, dielectric loss, active-device volume or MIM material is invented.
"""
from __future__ import annotations
import ast
from copy import deepcopy
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from metaclaw_solvers.rfic_amplifier import layout

STACK_ID='ihp_sg13g2_pdk_beol_geometry_20261002_v1'


def _arithmetic(node,values):
    if isinstance(node,ast.Constant) and type(node.value) in (int,float):return float(node.value)
    if isinstance(node,ast.Name) and node.id in values:return values[node.id]
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub)):
        a,b=_arithmetic(node.left,values),_arithmetic(node.right,values)
        return a+b if isinstance(node.op,ast.Add) else a-b
    raise ValueError('Unsupported cross-section thickness expression')


def manifest(pdk_source):
    source=Path(pdk_source).resolve();tech=source.parent.parent/'tech'
    xs=tech/'xsect/sg13g2_for_EM.xs';lyp=tech/'sg13g2.lyp'
    text=xs.read_text(encoding='utf-8');values={}
    for line in text.splitlines():
        match=re.match(r'^\s*(t_\w+)\s*=\s*([^#]+)',line)
        if match:values[match[1]]=_arithmetic(ast.parse(match[2].strip(),mode='eval').body,values)
    masks={name:(int(layer),int(datatype)) for name,layer,datatype in re.findall(r'mask_(\w+)\s*=\s*layer\("(\d+)/(\d+)"\)',text)}
    purposes={}
    for prop in ET.parse(lyp).getroot().iter('properties'):
        name=prop.findtext('name');stream=prop.findtext('source')
        if name and stream and re.fullmatch(r'\d+/\d+',stream):purposes[name]=list(map(int,stream.split('/')))
    academy=layout.read_technology(layout.ASSETS/'SG13G2.xml')
    electrical={row['name']:row for row in academy['layers']}
    layers=[];z=0.
    pairs=[('Activ','ACTIV','t_activ'),('Cont','CONT','t_cont'),('Metal1','METAL1','t_metal1'),
        ('Via1','VIA1','t_via1'),('Metal2','METAL2','t_metal2'),('Via2','VIA2','t_via2'),
        ('Metal3','METAL3','t_metal3'),('Via3','VIA3','t_via3'),('Metal4','METAL4','t_metal4'),
        ('Via4','VIA4','t_via4'),('Metal5','METAL5','t_metal5'),('TopVia1','TOPVIA1','t_topvia1'),
        ('TopMetal1','TM1','t_tm1'),('TopVia2','TOPVIA2','t_topvia2'),('TopMetal2','TM2','t_tm2')]
    def add(name,mask,low,thickness,role):
        layer,datatype=masks[mask]
        if datatype!=0:raise ValueError('Physical cross-section requires drawing mask')
        if name not in ('MIM_dielectric','MIM','Vmim') and purposes.get(name+'.drawing')!=[layer,0]:
            raise ValueError('Official cross-section and official layer-purpose map disagree for '+name)
        prior=electrical.get(name,{})
        layers.append({'id':'process:'+name,'name':name,'gds_layer':layer,'datatype':0,'role':role,
            'z_min_m':round(low,9)*1e-6,'thickness_m':round(thickness,9)*1e-6,
            'geometry_source':str(xs),'mask_source':str(lyp),'material':prior.get('material'),
            'electrical_reference':{'source':academy['source'],'conductivity_s_per_m':prior.get('conductivity_S_m'),
                'relative_permittivity':prior.get('relative_permittivity'),'frequency_qualified':False},
            'color':prior.get('color','#8eabc1'),'solver_qualified':False})
    for name,mask,key in pairs:
        thickness=values[key]
        if thickness<=0:raise ValueError('Nonpositive physical layer thickness')
        add(name,mask,z,thickness,'device_region' if name=='Activ' else 'via' if 'Via' in name or name=='Cont' else 'conductor')
        z=round(z+thickness,9)
    metal5=next(row for row in layers if row['name']=='Metal5');bottom=(metal5['z_min_m']+metal5['thickness_m'])*1e6
    add('MIM_dielectric','MIM',bottom,values['t_mimdiel'],'dielectric')
    add('MIM','MIM',bottom+values['t_mimdiel'],values['t_mim'],'conductor')
    add('Vmim','VMIM',bottom+values['t_mimdiel']+values['t_mim'],values['t_vmim'],'via')
    # XML's MIM entries are explicitly incompatible equivalent models. Do not
    # transfer their material parameters onto the actual thin-film geometry.
    for row in layers:
        if row['name'] in ('MIM','MIM_dielectric','Vmim'):
            row['material']=None;row['electrical_reference']={'source':None,'frequency_qualified':False,
                'reason':'Physical thin-film material parameters not established by cross-section geometry'}
    differences=[]
    for row in layers:
        prior=electrical.get(row['name'])
        if prior and (abs(row['z_min_m']-prior['z_min_um']*1e-6)>1e-12 or abs(row['thickness_m']-prior['thickness_um']*1e-6)>1e-12):
            differences.append({'layer':row['name'],'pdk_z_min_m':row['z_min_m'],'pdk_thickness_m':row['thickness_m'],
                'academy_z_min_m':prior['z_min_um']*1e-6,'academy_thickness_m':prior['thickness_um']*1e-6})
    return {'schema':'metahz.sg13g2-process-stack/1','stack_id':STACK_ID,'technology_ref':'ihp_sg13g2_open_preview',
        'source_repository':'https://github.com/IHP-GmbH/IHP-Open-PDK','cross_section_source':str(xs),
        'layer_purpose_source':str(lyp),'fabrication_grid_m':json.loads((source/'sg13g2_tech.json').read_text())['techParams']['grid']*1e-6,
        'coordinate_reference':'Official cross-section grow origin at substrate surface; active devices below Activ unsupported',
        'layers':layers,'layer_purposes':purposes,'academy_comparison':differences,
        'academy_stack_ref':academy['revision_id'],'source_relative_z':True,'global_z_alignment':'explicit_display_only',
        'substrate':{'thickness_m':None,'epi_thickness_m':None,'backside_metal':None,
            'reason':'Official EM cross-section declares bulk and EPI TODO; Academy 150um/3.75um remain separate example data'},
        'dielectric_host':{'material':'unassigned','loss_model':None,'reason':'Cross-section IMD grow thickness is not RF material characterization'},
        'physical_qualified':False,'fabrication_ready':False,
        'limitations':['BEOL z and masks only; not a full process simulation or foundry signoff',
            'MIM drawing mask generates distinct dielectric and electrode solids; Vmim is separate129/0',
            'Non-drawing pin/label masks are annotations, not additional conductor volumes',
            'Substrate/EPI/backside, dielectric loss and thin-film electrical models remain unresolved']}


def layer_for_pin(stack,name):
    matches=[row for row in stack['layers'] if row['name']==name and row['role'] in ('conductor','device_region')]
    if len(matches)!=1:raise ValueError('Pin has no unique physical conductor layer: '+name)
    return deepcopy(matches[0])


def drawing_layers(stack,gds_layer,datatype):
    if datatype!=0:return []
    return [deepcopy(row) for row in stack['layers'] if row['gds_layer']==gds_layer]
