"""Synthetic four-by-four city blocks using the shared metre geometry contract."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from . import house_scene as shared

SOURCE_PATH = shared.source_path('city_reference')
SOURCE_FORMAT = shared.SOURCE_FORMAT


def source_sha256():
    return hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()


def validate_source(source):
    source = shared.validate_source(source)
    if source.get('schema') != 'metaclaw.coverage-scene/1' or source.get('environment') != 'outdoor':
        raise ValueError('Expected the outdoor coverage scene contract')
    if len(source.get('volumes', [])) != 16 or source.get('walls') != []:
        raise ValueError('The city example requires exactly sixteen explicit building blocks')
    if source.get('frequencyHz') != 900e6:
        raise ValueError('The city example uses 900 MHz')
    return source


def load_source():
    return validate_source(shared.loads(SOURCE_PATH.read_bytes()))


def geometry_boxes(source=None, *, include_boundaries=True):
    return shared.geometry_boxes(load_source() if source is None else source, include_boundaries=include_boundaries)


def analyze_paths(source=None):
    source = load_source() if source is None else source
    tx, ue, ris = source['transmitter']['positionM'], source['receiver']['positionM'], source['ris']
    blocked = shared.segment_blockers(source, tx, ue)
    # Enumerate ordinary single reflections; retain only geometry, never power.
    one = shared.one_bounce_specular_paths(source)
    baseline = min(one, key=lambda item:item['lengthM']) if one else None
    aperture = shared.aperture_checks(source)
    clear = shared.clear_segment(source, tx, ris['positionM']) and shared.clear_segment(source, ris['positionM'], ue)
    return {
        'evidenceLevel':'geometry-only; no received-power or native-solver claim',
        'direct':{'pointsM':[tx,ue],'bounceCount':0,'clear':not blocked,'blockerIds':blocked},
        'ordinaryOneBounceCount':len(one),
        'ordinaryOneBounceSearch':'All finite building and ground faces; exact specular geometry; opaque buildings',
        'baseline':baseline,
        'metasurface':{'pointsM':[tx,ris['positionM'],ue],'bounceCount':1,'clear':clear and aperture['clear'] and aperture['withinAngleLimit'],
            'incidenceAngleDeg':shared.angle_deg(ris['positionM'],ris['normal'],tx),
            'outgoingAngleDeg':shared.angle_deg(ris['positionM'],ris['normal'],ue),
            'withinAngleLimit':aperture['withinAngleLimit'],'aperture':aperture,
            'lengthM':math.dist(tx,ris['positionM'])+math.dist(ris['positionM'],ue)},
    }


def receiver_grid(source, step):
    if type(step) not in (int,float) or step not in (10,20):
        raise ValueError('City receiver spacing must be 10 or 20 metres')
    width, depth, _ = source['roomSizeM']
    height = source['receiver']['positionM'][2]
    boxes = geometry_boxes(source)
    receivers=[]
    for j in range(math.floor(depth/step)):
        for i in range(math.floor(width/step)):
            point=[step/2+i*step,step/2+j*step,height]
            if not any(all(lo-1e-6<=p<=hi+1e-6 for p,(lo,hi) in zip(point,box['boundsM'])) for box in boxes):
                receivers.append(point)
    target=source['receiver']['positionM']
    if target not in receivers:receivers.append(list(target))
    if not receivers or len(receivers)>1200:raise ValueError('City receiver count exceeds its bounded grid')
    return receivers


def description(request, source=None):
    if source is None:
        from .house_configuration import effective_definition
        source=effective_definition(request,load_source())
    source=validate_source(source)
    receivers=receiver_grid(source,request.get('gridStepM',20))
    target=receivers.index(source['receiver']['positionM'])
    zone=source['targetZone']['boundsM']
    zone_indices=[i for i,p in enumerate(receivers) if all(lo<p[k]<hi for k,(lo,hi) in enumerate(zone))]
    if target not in zone_indices:raise ValueError('City target must belong to its declared street zone')
    return {'schema':'metaclaw.sionna-ris-house-scene/1','scenePreset':'city_reference','sourceSchema':source['schema'],'source_format':SOURCE_FORMAT,
        'sourceSha256':source_sha256(),'roomSizeM':source['roomSizeM'],'frequencyHz':source['frequencyHz'],
        'transmitter':source['transmitter'],'receiver':source['receiver'],'receiverHeightM':source['receiver']['positionM'][2],
        'receiversM':receivers,'targetReceiverIndex':target,'objectiveReceiverIndices':[target],
        'targetZoneReceiverIndices':zone_indices,'bathroomReceiverIndices':zone_indices,
        'shadowReceiverIndices':[i for i,p in enumerate(receivers) if not shared.clear_segment(source,source['transmitter']['positionM'],p)],
        'ris':{**source['ris'],'apertureM':source['ris']['sizeM'][0]},'mountSites':source['candidateSites'][:request.get('maxCandidates',1)],
        'phaseOffsetsRad':[], 'phaseDesign':'closed_form_focus_v1',
        'objective':'maximize the declared street UE received power; retain the no-RIS baseline and separate target-zone/full-grid effects',
        'solver':source['solver'],'geometry':{'walls':source['walls'],'volumes':source['volumes'],'rooms':source['rooms']},
        'geometricPaths':source['geometricPaths'],'assumptions':source['assumptions']}


def write_scene(directory, request=None, source=None):
    if source is None:
        from .house_configuration import effective_definition
        source=effective_definition(request or {'scenePreset':'city_reference'},load_source())
    path=shared.write_scene(directory,request,validate_source(source))
    (Path(directory)/'house-source.yaml').write_bytes(SOURCE_PATH.read_bytes())
    return path
