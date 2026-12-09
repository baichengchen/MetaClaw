"""Bounded frequency and upright RIS configuration over the immutable house base."""
from __future__ import annotations

import copy
import math

from .house_scene import (
    EPSILON_M, analyze_paths, aperture_corners, geometry_boxes, load_source, validate_source,
)
from .scene import COVERAGE_FIELDS, request_contract

FREQUENCIES_HZ = (900e6, 5.8e9, 60e9)


def _panel_intersects_box(source, bounds):
    """Exact upright rectangle/AABB intersection; touching a face is allowed."""
    ris=source['ris'];center=ris['positionM'];width,height=ris['sizeM']
    if min(center[2]+height/2,bounds[2][1])-max(center[2]-height/2,bounds[2][0])<=EPSILON_M:
        return False
    tangent=[-ris['normal'][1],ris['normal'][0]]
    start=[center[i]-width/2*tangent[i] for i in range(2)]
    end=[center[i]+width/2*tangent[i] for i in range(2)]
    low,high=0.,1.
    for axis in range(2):
        minimum,maximum=bounds[axis][0]+EPSILON_M,bounds[axis][1]-EPSILON_M
        delta=end[axis]-start[axis]
        if abs(delta)<1e-14:
            if start[axis]<minimum or start[axis]>maximum:return False
        else:
            enter,leave=sorted(((minimum-start[axis])/delta,(maximum-start[axis])/delta))
            low,high=max(low,enter),min(high,leave)
            if high<low:return False
    return high>=low


def validate_panel_geometry(source):
    """Reject physical overlap/bounds errors; LOS and angle gates are solve outcomes."""
    corners=aperture_corners(source)
    size=source['roomSizeM']
    if any(value < 0 or value > size[axis] for corner in corners for axis,value in enumerate(corner)):
        raise ValueError('The RIS aperture extends outside the house bounds or below the floor/above the ceiling')
    for box in geometry_boxes(source):
        if _panel_intersects_box(source,box['boundsM']):
            raise ValueError('The RIS aperture intersects solid geometry: '+box['id'])
    ris=source['ris'];center=ris['positionM'];tangent=[-ris['normal'][1],ris['normal'][0],0.]
    for key,label in [('transmitter','router'),('receiver','bathroom UE')]:
        delta=[a-b for a,b in zip(source[key]['positionM'],center)]
        if (abs(sum(a*b for a,b in zip(delta,ris['normal'])))<=EPSILON_M
                and abs(sum(a*b for a,b in zip(delta,tangent)))<=ris['sizeM'][0]/2+EPSILON_M
                and abs(delta[2])<=ris['sizeM'][1]/2+EPSILON_M):
            raise ValueError('The RIS aperture cannot overlap or coincide with the '+label)
    return source


def effective_definition(request, base=None):
    """Return a validated independent definition, preserving old implicit requests."""
    request=request_contract(request)
    if request['scenePreset'] not in ('house_reference', 'city_reference'):raise ValueError('Unsupported coverage scene preset')
    base=load_source(request['scenePreset']) if base is None else validate_source(base)
    source=copy.deepcopy(base)
    if not any(key in request for key in COVERAGE_FIELDS):
        return validate_panel_geometry(source)
    frequency=request.get('frequencyHz',base['frequencyHz'])
    source['frequencyHz']=frequency
    ris=source['ris']
    ris['sizeM']=[ris['columns']*299792458/frequency/2,ris['rows']*299792458/frequency/2]
    ris['angleLimitDeg']=request.get('angleLimitDeg',base['ris']['angleLimitDeg'])
    if 'phaseDesign' in request:
        ris['phaseDesign']=request['phaseDesign']
    # Solver mechanism selections are part of the effective definition so that
    # display, native input and result identity change together.
    if 'maxReflectionDepth' in request:
        source['solver']=dict(source['solver'],maxReflectionDepth=request['maxReflectionDepth'])
    if request.get('baselineModel','native_specular_v1')!='native_specular_v1':
        # An explicit default is the same physics as the implicit native specular baseline.
        source['solver']=dict(source['solver'],baselineModel=request['baselineModel'])
    if 'risPlacement' in request:
        placement=request['risPlacement'];yaw=math.radians(placement['yawDeg'])
        ris.update(positionM=list(placement['positionM']),normal=[math.cos(yaw),math.sin(yaw),0.],orientationRad=[yaw,0.,0.])
        source['candidateSites']=[{'id':'custom-ris','positionM':list(ris['positionM']),
                                   'normal':list(ris['normal']),'orientationRad':list(ris['orientationRad'])}]
    validate_source(source)
    validate_panel_geometry(source)
    source['assumptions']=[sentence.replace(f"at {base['frequencyHz']/1e9:g} GHz",f"at {frequency/1e9:g} GHz") for sentence in source['assumptions']]
    source['geometricPaths']=analyze_paths(source)
    route=source['geometricPaths']['metasurface']
    route['clear']=route['clear'] and route['aperture']['clear'] and route['aperture']['withinAngleLimit']
    return source
