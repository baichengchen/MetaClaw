"""Native CPU RIS room search. Run only in its explicit isolated environment."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import time
from metaclaw_core import yaml_io
from . import records
from .records import save, read
from .scene import VERSIONS, TX, FREQUENCY_HZ, description, request_contract, select_focus, write_scene


def native_identity():
    found={name:importlib.metadata.version(name) for name in VERSIONS}
    if found != VERSIONS: raise RuntimeError(f"Required native versions {VERSIONS}; found {found}")
    import sionna.rt
    import mitsuba as mi
    import tensorflow as tf
    if mi.variant() != 'llvm_ad_rgb' or tf.config.list_physical_devices('GPU'):
        raise RuntimeError('This reviewed runner requires the isolated CPU llvm_ad_rgb backend')
    from sionna.rt import RIS
    return {"versions":found,"variant":mi.variant(),"device":"CPU","nativeModuleSha256":{
        Path(sionna.rt.__file__).name:hashlib.sha256(Path(sionna.rt.__file__).read_bytes()).hexdigest(),
        'ris.py':hashlib.sha256(Path(sionna.rt.__file__).with_name('ris.py').read_bytes()).hexdigest()}}


def run(output: Path,request):
    if isinstance(request,dict) and request.get('scenePreset')=='house_reference':
        from .house_worker import run as run_house
        return run_house(output,request)
    import numpy as np
    started=time.perf_counter(); request=request_contract(request)
    output.mkdir(parents=True,exist_ok=True)
    save(output/'input.yaml',{'request':request,'scene':description(request),'sourceSha256':{
        p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('scene.py'),Path(records.__file__),Path(yaml_io.__file__)]}})
    def progress(stage,**rest): save(output/'progress.yaml',{"stage":stage,"elapsedSeconds":time.perf_counter()-started,**rest})
    progress('loading_native_runtime')
    identity=native_identity()
    import sionna
    from sionna.rt import load_scene,PlanarArray,Transmitter,Receiver,RIS
    sionna.config.seed=7
    model=description(request);scene_path=write_scene(output/'scene',request)
    scene=load_scene(str(scene_path));scene.frequency=FREQUENCY_HZ
    scene.tx_array=PlanarArray(num_rows=1,num_cols=1,vertical_spacing=.5,horizontal_spacing=.5,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,vertical_spacing=.5,horizontal_spacing=.5,pattern='iso',polarization='V')
    scene.synthetic_array=True
    scene.add(Transmitter(name='ceiling_tx',position=TX,power_dbm=20))
    for i,position in enumerate(model['receiversM']): scene.add(Receiver(name=f'rx_{i:03}',position=position))
    material_values={name:{'relativePermittivity':float(scene.get(name).relative_permittivity.numpy()),'conductivitySPerM':float(scene.get(name).conductivity.numpy())} for name in ['itu_wood','itu_plasterboard','itu_concrete']}
    scene_setup=time.perf_counter()-started
    def evaluate(label):
        t=time.perf_counter()
        paths=scene.compute_paths(max_depth=2,method='exhaustive',los=True,reflection=True,ris=True,diffraction=False,scattering=False)
        paths.normalize_delays=False
        a,tau=paths.cir(cluster_ris_paths=False)
        native=a.numpy();coeff=native[0,:,0,0,0,:,0]
        if coeff.shape[0] != len(model['receiversM']) or not np.isfinite(coeff).all(): raise RuntimeError('Invalid native channel coefficients')
        channel=coeff.sum(axis=-1,dtype=np.complex128)
        gain=np.abs(channel)**2
        if not np.isfinite(gain).all() or np.any(gain<=0): raise RuntimeError('Native received power is zero or nonfinite; no synthetic floor is applied')
        dbm=20+10*np.log10(gain)
        objective_indices=model['objectiveReceiverIndices']
        if not objective_indices:raise RuntimeError('No receiver samples in the declared objective zone')
        count=max(1,math.ceil(.1*len(objective_indices)));score=float(np.sort(dbm[objective_indices])[:count].mean())
        record={"id":label,"channel":[[float(z.real),float(z.imag)] for z in channel],"pathGainLinear":gain.tolist(),"receivedPowerDbm":dbm.tolist(),
                "objectiveDbm":score,"weakReceiverCount":count,'objectiveReceiverIndices':objective_indices,"seconds":time.perf_counter()-t,"nativePathSlots":int(coeff.shape[1]),
                "validPathCounts":np.count_nonzero(np.abs(coeff)>0,axis=1).tolist()}
        # Retain actual unclustered path arrays for independent carrier/coherent-sum audit.
        np.savez_compressed(output/(label+'.npz'),coefficients=coeff,delaysSeconds=tau.numpy(),pathTypes=paths.types.numpy())
        save(output/(label+'.yaml'),record)
        return record
    progress('baseline_native_solve',candidateCount=0)
    baseline=evaluate('baseline');best=baseline;history=[]
    progress('baseline_complete',candidateCount=0,bestObjectiveDbm=best['objectiveDbm'])
    for index,site in enumerate(model['mountSites']):
        candidate=select_focus(site,model['receiversM'],baseline['pathGainLinear'],model['objectiveReceiverIndices'])
        if candidate is None:
            history.append({'id':f'candidate-{index+1:03}','status':'angle_ineligible','site':site});continue
        label=f'candidate-{index+1:03}'
        progress('candidate_native_solve',candidateCount=index,candidateTotal=len(model['mountSites']),bestObjectiveDbm=best['objectiveDbm'])
        ris=RIS('wall_ris',position=candidate['positionM'],orientation=candidate['orientationRad'],num_rows=8,num_cols=8)
        scene.add(ris);ris.focusing_lens(TX,candidate['focusM'])
        original_phase=ris.phase_profile.values.numpy().copy();phase_trials=[]
        for phase_index,offset in enumerate(model['phaseOffsetsRad']):
            ris.phase_profile.values=original_phase+offset
            trial=evaluate(label+f'-phase-{phase_index}')
            trial.update({'phaseOffsetRad':offset,'phaseProfileRad':ris.phase_profile.values.numpy().tolist()})
            save(output/(trial['id']+'.yaml'),trial);phase_trials.append(trial)
        winner=max(phase_trials,key=lambda r:r['objectiveDbm'])
        record=dict(winner,id=label);record.update({'status':'evaluated','placement':candidate,
                 'phaseTrials':[{'id':r['id'],'phaseOffsetRad':r['phaseOffsetRad'],'objectiveDbm':r['objectiveDbm'],'seconds':r['seconds']} for r in phase_trials],
                 'seconds':sum(r['seconds'] for r in phase_trials),'risSizeM':ris.size.numpy().tolist(),'improvementDb':record['objectiveDbm']-baseline['objectiveDbm']})
        (output/(label+'.npz')).write_bytes((output/(winner['id']+'.npz')).read_bytes())
        save(output/(label+'.yaml'),record);history.append(record)
        if record['objectiveDbm']>best['objectiveDbm']:best=record
        scene.remove('wall_ris')
        progress('candidate_complete',candidateCount=index+1,candidateTotal=len(model['mountSites']),bestObjectiveDbm=best['objectiveDbm'])
    result={"schema":"metaclaw.sionna-ris-result/1","status":"completed","request":request,"scene":model,"native":identity,
            "materialsAt60GHz":material_values,"baseline":baseline,"candidates":history,"best":best,
            "improvementDb":best['objectiveDbm']-baseline['objectiveDbm'],"timing":{"setupSeconds":scene_setup,"totalSeconds":time.perf_counter()-started},
            "evidence":{"nativeExecution":True,"coverage":"discrete receiver samples; coherent narrowband complex path sum", "reflectionDepthConvergence":False,"measuredRoomValidation":False,"hardwareRISValidation":False},
            "limitations":["Single 60GHz frequency and fixed seated-device receiver samples, not a spatially averaged radio map.",
                           "Up to two specular reflections; no diffraction, diffuse scattering, transmission or atmospheric absorption.",
                           "RIS uses ideal continuous phase and unit amplitude; no measured element loss, quantization or hardware bandwidth.",
                           "The 8×8 RIS aperture is about 20 mm. The 1 m receiver plane lies above the table, so a coverage gain is not guaranteed.",
                           "A finite wall-site search is not a global placement optimum; refinement and measurement remain separate checks."]}
    save(output/'result.yaml',result)
    members=[]
    for p in sorted(output.rglob('*')):
        if p.is_file() and p.name not in {'manifest.yaml','progress.yaml'}:
            raw=p.read_bytes();members.append({'path':p.relative_to(output).as_posix(),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
    save(output/'manifest.yaml',{'schema':'metaclaw.sionna-ris-manifest/1','files':members})
    progress('completed',candidateCount=len(history),bestObjectiveDbm=best['objectiveDbm'])
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--request',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    try: run(args.output,read(args.request,allow_legacy=False,max_bytes=2048))
    except Exception as exc:
        import traceback
        save(args.output/'error.yaml',{'status':'failed','error':str(exc),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
