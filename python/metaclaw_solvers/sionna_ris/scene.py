"""Explicit conference scene and physically directed bounded wall-mount search."""
from __future__ import annotations
import math
from pathlib import Path

TX = (3.0, 4.0, 2.8)
FREQUENCY_HZ = 60e9
VERSIONS = {"sionna":"0.19.2", "tensorflow":"2.15.1", "mitsuba":"3.5.2", "drjit":"0.4.6"}


COVERAGE_FIELDS = ("frequencyHz", "risPlacement", "phaseDesign", "angleLimitDeg", "baselineModel", "maxReflectionDepth")
BASELINE_MODELS = ("native_specular_v1", "wall_penetration_v1")
DEFAULT_BASELINE_MODEL = "native_specular_v1"
REFLECTION_DEPTHS = (1, 2, 3)
DEFAULT_REFLECTION_DEPTH = 2


def request_contract(data):
    if not isinstance(data, dict) or set(data)-{"gridStepM","maxCandidates","scenePreset",*COVERAGE_FIELDS}:
        raise ValueError("Expected only gridStepM, maxCandidates, scenePreset and bounded house frequencyHz/risPlacement/phaseDesign/angleLimitDeg/baselineModel/maxReflectionDepth")
    preset=data.get('scenePreset','partition_shadow')
    if preset not in {'open_room','partition_shadow','house_reference','city_reference'}:
        raise ValueError('scenePreset must be open_room, partition_shadow, house_reference or city_reference')
    city=preset=='city_reference'
    step=data.get("gridStepM",20.0 if city else 1.0)
    count=data.get("maxCandidates",1 if city else 12)
    if isinstance(step,bool) or step not in ((10.,20.) if city else (.5,1.0)):
        raise ValueError("City gridStepM must be 10 or 20 metres" if city else "gridStepM must be 0.5 or 1 metre")
    if type(count) is not int or not 1 <= count <= 12:
        raise ValueError("maxCandidates must be an integer from 1 to 12")
    result={"gridStepM":float(step),"maxCandidates":count,'scenePreset':preset}
    if any(key in data for key in COVERAGE_FIELDS) and preset not in {'house_reference','city_reference'}:
        raise ValueError('frequencyHz, risPlacement, phaseDesign, angleLimitDeg, baselineModel and maxReflectionDepth are supported only for house_reference or city_reference')
    if 'baselineModel' in data:
        # Absent means the implicit native specular baseline; the key is retained only when a caller selects it.
        if data['baselineModel'] not in BASELINE_MODELS:
            raise ValueError('baselineModel must be native_specular_v1 or wall_penetration_v1')
        if data['baselineModel']=='wall_penetration_v1' and preset!='house_reference':
            raise ValueError('baselineModel wall_penetration_v1 is supported only for house_reference')
        result['baselineModel']=data['baselineModel']
    if 'maxReflectionDepth' in data:
        if type(data['maxReflectionDepth']) is not int or data['maxReflectionDepth'] not in REFLECTION_DEPTHS:
            raise ValueError('maxReflectionDepth must be 1, 2 or 3')
        result['maxReflectionDepth']=data['maxReflectionDepth']
    if 'phaseDesign' in data:
        if data['phaseDesign'] != 'closed_form_focus_v1':
            raise ValueError('House phaseDesign must be closed_form_focus_v1')
        result['phaseDesign']='closed_form_focus_v1'
    if 'angleLimitDeg' in data:
        if type(data['angleLimitDeg']) not in (int,float) or data['angleLimitDeg'] not in (45,60):
            raise ValueError('House angleLimitDeg must be 45 or 60 degrees')
        result['angleLimitDeg']=int(data['angleLimitDeg'])
    if 'frequencyHz' in data:
        frequency=data['frequencyHz']
        if type(frequency) not in (int,float) or frequency not in ((900e6,) if city else (5.8e9,60e9)):
            raise ValueError('City frequencyHz must be 900000000' if city else 'House frequencyHz must be 5800000000 or 60000000000')
        result['frequencyHz']=float(frequency)
    if 'risPlacement' in data:
        placement=data['risPlacement']
        if not isinstance(placement,dict) or set(placement)!={'positionM','yawDeg'}:
            raise ValueError('risPlacement requires only positionM and yawDeg')
        position=placement['positionM'];yaw=placement['yawDeg']
        if not isinstance(position,list) or len(position)!=3 or any(type(value) not in (int,float) or not math.isfinite(value) for value in position):
            raise ValueError('RIS positionM must contain three finite metre coordinates')
        if type(yaw) not in (int,float) or not math.isfinite(yaw) or not -360<=yaw<=360:
            raise ValueError('RIS yawDeg must be a finite angle from -360 through 360 degrees')
        result['risPlacement']={'positionM':[float(value) for value in position],'yawDeg':float(yaw)}
    if city:
        if result.get('angleLimitDeg',60)!=60:
            raise ValueError('City angleLimitDeg must be 60 degrees')
        result.update(frequencyHz=900e6,phaseDesign='closed_form_focus_v1',angleLimitDeg=60)
    return result


def receiver_grid(step):
    # Fixed half-metre boundary clearance; all receivers at seated-device height.
    return [[.5+i*step,.5+j*step,1.0]
            for j in range(round(7/step)+1) for i in range(round(5/step)+1)]


def angle_deg(position,normal,target):
    vector=[b-a for a,b in zip(position,target)]
    length=math.sqrt(sum(x*x for x in vector))
    if length == 0:
        raise ValueError("Direction requires distinct positions")
    return math.degrees(math.acos(max(-1,min(1,sum(a*b for a,b in zip(vector,normal))/length))))


def mount_sites():
    sites=[]
    for x,normal,orientation in [(.03,[1,0,0],[0,0,0]),(5.97,[-1,0,0],[math.pi,0,0])]:
        for y in [2.,4.,6.]: sites.append({"positionM":[x,y,1.6],"normal":normal,"orientationRad":orientation})
    for y,normal,orientation in [(.03,[0,1,0],[math.pi/2,0,0]),(7.97,[0,-1,0],[-math.pi/2,0,0])]:
        for x in [1.5,3.,4.5]: sites.append({"positionM":[x,y,1.6],"normal":normal,"orientationRad":orientation})
    return sites


def select_focus(site,receivers,baseline_power,objective_indices=None):
    incidence=angle_deg(site['positionM'],site['normal'],TX)
    allowed=set(objective_indices) if objective_indices is not None else set(range(len(receivers)))
    eligible=[i for i,p in enumerate(receivers) if i in allowed and angle_deg(site['positionM'],site['normal'],p)<=45]
    if incidence>45 or not eligible:
        return None
    index=min(eligible,key=lambda i:(baseline_power[i],i))
    return {**site,"focusReceiverIndex":index,"focusM":receivers[index],
            "incidenceAngleDeg":incidence,"outgoingFocusAngleDeg":angle_deg(site['positionM'],site['normal'],receivers[index])}


def description(request):
    receivers=receiver_grid(request['gridStepM'])
    partition=request.get('scenePreset','open_room')=='partition_shadow'
    bounds=[[4.15,4.25],[1.,7.],[0.,2.2]] if partition else None
    def blocked(target):
        lo,hi=0.,1.
        for a,b,(lower,upper) in zip(TX,target,bounds):
            d=b-a
            if d==0:
                if a<lower or a>upper:return False
            else:
                t0,t1=sorted(((lower-a)/d,(upper-a)/d));lo=max(lo,t0);hi=min(hi,t1)
        return lo<hi and hi>0 and lo<1
    shadow=[i for i,p in enumerate(receivers) if blocked(p)] if partition else []
    return {"schema":"metaclaw.sionna-ris-scene/1","roomSizeM":[6,8,3],"frequencyHz":FREQUENCY_HZ,
            'scenePreset':request.get('scenePreset','open_room'),'privacyPartitionBoundsM':bounds,
            'shadowReceiverIndices':shadow,'objectiveReceiverIndices':shadow if partition else list(range(len(receivers))),
            "transmitter":{"positionM":list(TX),"powerDbm":20,"pattern":"isotropic","polarization":"V"},
            "receiversM":receivers,"receiverHeightM":1,
            "table":{"topBoundsM":[[1,5],[3,5],[.7,.75]],"legWidthM":.08,"material":"itu_wood"},
            "boundaries":{"walls":"itu_plasterboard","ceiling":"itu_plasterboard","floor":"itu_concrete"},
            "ris":{"rows":8,"columns":8,"spacing":"lambda/2","apertureM":8*299792458/FREQUENCY_HZ/2,
                   "model":"Sionna macroscopic continuous phase, unit amplitude, single reradiation mode",
                   "angleLimitDeg":45,"angleScope":"TX incidence and programmed outgoing focus relative to inward surface normal; off-axis fields evaluated natively"},
            "objective":"maximize the mean received power in dBm of the weakest ceil(10% × objective receiver count) receivers; partition preset scores only actual geometric LoS shadow samples",
            'phaseOffsetsRad':[0.,math.pi/2,math.pi,3*math.pi/2],
            "mountSites":mount_sites()[:request['maxCandidates']],"solver":{"method":"exhaustive","maxReflectionDepth":2,
                   "los":True,"reflection":True,"ris":True,"diffraction":False,"scattering":False,"transmission":False}}


def _obj(path,vertices,faces):
    path.write_text(''.join('v '+' '.join(map(str,p))+'\n' for p in vertices)+''.join('f '+' '.join(str(i+1) for i in f)+'\n' for f in faces),encoding='utf-8')


def write_scene(directory: Path,request=None):
    """Generate triangle meshes; never assign a visual BSDF as RF evidence."""
    directory.mkdir(parents=True,exist_ok=True)
    shapes=[]
    def mesh(name,material,vertices,faces):
        _obj(directory/(name+'.obj'),vertices,faces)
        shapes.append(f'<shape type="obj" id="mesh-{name}"><string name="filename" value="{name}.obj"/><ref id="mat-{material}"/></shape>')
    def quad(name,material,v): mesh(name,material,v,[(0,1,2),(0,2,3)])
    quad('floor','itu_concrete',[(0,0,0),(6,0,0),(6,8,0),(0,8,0)])
    quad('ceiling','itu_plasterboard',[(0,0,3),(0,8,3),(6,8,3),(6,0,3)])
    quad('wall_x0','itu_plasterboard',[(0,0,0),(0,8,0),(0,8,3),(0,0,3)])
    quad('wall_x6','itu_plasterboard',[(6,8,0),(6,0,0),(6,0,3),(6,8,3)])
    quad('wall_y0','itu_plasterboard',[(6,0,0),(0,0,0),(0,0,3),(6,0,3)])
    quad('wall_y8','itu_plasterboard',[(0,8,0),(6,8,0),(6,8,3),(0,8,3)])
    def box(name,x0,x1,y0,y1,z0,z1):
        v=[(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
        mesh(name,'itu_wood',v,[(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)])
    box('tabletop',1,5,3,5,.7,.75)
    for index,(x,y) in enumerate([(1.1,3.1),(4.82,3.1),(1.1,4.82),(4.82,4.82)]): box('table_leg_'+str(index),x,x+.08,y,y+.08,0,.7)
    if request and request.get('scenePreset')=='partition_shadow':
        box('privacy_partition',4.15,4.25,1,7,0,2.2)
    materials=''.join(f'<bsdf type="diffuse" id="mat-{name}"><rgb name="reflectance" value="0.5"/></bsdf>' for name in ['itu_concrete','itu_plasterboard','itu_wood'])
    path=directory/'scene.xml';path.write_text('<scene version="3.0.0">'+materials+''.join(shapes)+'</scene>',encoding='utf-8')
    return path
