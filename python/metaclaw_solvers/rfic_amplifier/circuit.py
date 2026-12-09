"""Deterministic Academy circuit translation and isolated native ngspice runner."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import psutil

from metaclaw_core import yaml_io
from metaclaw_core.rfic_amplifier_contract import validate_project
from .source_model import admitted_models, native_executable, reference_profile, EVIDENCE, MODEL_REVISION, MODEL_ROOT
from .run_policy import native_run
from .validation import available_source_peak_V, complex_transport, two_port_s, stability, model_limits


def parse_raw(path: Path) -> dict:
    """Read ngspice ASCII raw variables/values, failing on incomplete output."""
    lines = Path(path).read_text(encoding='utf-8',errors='replace').splitlines()
    header = {}
    for line in lines:
        if ':' in line:
            key,value = line.split(':',1)
            header[key.strip()] = value.strip()
        if line.strip() == 'Variables:':
            break
    nv, nt = int(header['No. Variables']), int(header['No. Points'])
    start = lines.index('Variables:') + 1
    names = [lines[start+i].split()[1].lower() for i in range(nv)]
    start = lines.index('Values:') + 1
    values = [line.strip() for line in lines[start:] if line.strip()]
    if len(values) != nv*nt:
        raise ValueError('Native raw output is incomplete')
    data = np.empty((nt,nv),dtype=complex)
    for p in range(nt):
        for n in range(nv):
            entry = values[p*nv+n].split()[-1]
            parts = entry.split(',')
            data[p,n] = complex(float(parts[0]),float(parts[1]) if len(parts)==2 else 0)
    if not np.all(np.isfinite(data)):
        raise ValueError('Nonfinite native raw output')
    return {name:data[:,n] for n,name in enumerate(names)}


def _kill_owned(process):
    try:
        root = psutil.Process(process.pid)
        children = root.children(recursive=True)
        for child in children:
            child.kill()
        root.kill()
        psutil.wait_procs([root,*children],timeout=3)
    except psutil.NoSuchProcess:
        pass


def _check_cancel(cancel_check):
    if cancel_check and cancel_check():
        raise InterruptedError('Native amplifier analysis cancelled')


def execute_deck(deck: str, run_dir: Path, *, case: str, family='circuit', cancel_check=None, timeout_seconds=None):
    """Known executable + reviewed deck, no shell; every numerical launch is ledgered."""
    _check_cancel(cancel_check)
    exe = native_executable()
    if exe is None:
        raise FileNotFoundError('ngspice native executable is unavailable')
    version = native_version()
    if not version.startswith('ngspice-'):
        raise RuntimeError('Native executable did not identify itself as ngspice')
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True,exist_ok=True)
    if (run_dir/'circuit.cir').exists():
        raise FileExistsError('Native run directory already contains a circuit snapshot')
    model_dir = run_dir/'models'
    model_dir.mkdir()
    for model in admitted_models():
        shutil.copyfile(model,model_dir/model.name)
    shutil.copyfile(MODEL_ROOT/'LICENSE',model_dir/'LICENSE')
    source_dir = run_dir/'source'
    source_dir.mkdir()
    for name in ('input_matching.sch','LICENSE'):
        shutil.copyfile(MODEL_ROOT/'academy'/name,source_dir/name)
    profile = reference_profile()
    yaml_io.write_yaml(source_dir/'mapping.yaml',dict(model_revision=MODEL_REVISION,
        sources=profile['sources'],instances=profile['instances'],
        adaptations=['Fixed series loss at Q=13 and 50 GHz for CQ1/LQ1.',
                     'Separate admitted supply/bias parameters; original tutorial values retained in profile.',
                     'Electrically neutral zero-volt terminal and RF-port current probes.']),overwrite=False)
    (run_dir/'circuit.cir').write_text(deck,encoding='ascii')
    env = dict(os.environ)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        env[key] = '2'
    # Avoid user-controlled .spiceinit and GUI plotting; explicit product deck only.
    args = [str(exe),'-n','-b','-o','native.log','circuit.cir']
    started = time.monotonic()
    with native_run(family,case,run_dir,engine='ngspice',timeout_seconds=timeout_seconds) as receipt:
        limits = receipt['limits']
        receipt.update(engine_version=version,peak_rss_bytes=0)
        with (run_dir/'stdout.log').open('wb') as out, (run_dir/'stderr.log').open('wb') as err:
            process = subprocess.Popen(args,cwd=run_dir,env=env,stdout=out,stderr=err,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            receipt['native_pid'] = process.pid
            try:
                while process.poll() is None:
                    _check_cancel(cancel_check)
                    if time.monotonic()-started > receipt['timeout_seconds']:
                        raise TimeoutError('Native circuit timeout reached')
                    try:
                        native = psutil.Process(process.pid)
                        memory = sum(p.memory_info().rss for p in [native,*native.children(recursive=True)] if p.is_running())
                    except psutil.NoSuchProcess:
                        memory = 0
                    receipt['peak_rss_bytes']=max(receipt['peak_rss_bytes'],memory)
                    if memory > limits['memory_bytes']:
                        raise RuntimeError('Native circuit memory limit reached')
                    if sum(p.stat().st_size for p in run_dir.rglob('*') if p.is_file()) > limits['artifact_bytes']:
                        raise RuntimeError('Native circuit artifact limit reached')
                    time.sleep(.05)
                receipt['exit_code'] = process.returncode
                _check_cancel(cancel_check)
            except BaseException:
                _kill_owned(process)
                receipt['exit_code'] = process.poll()
                raise
        log = (run_dir/'native.log').read_text(encoding='utf-8',errors='replace') if (run_dir/'native.log').exists() else ''
        receipt['artifact_bytes']=sum(p.stat().st_size for p in run_dir.rglob('*') if p.is_file())
        if receipt['artifact_bytes']>limits['artifact_bytes']:
            raise RuntimeError('Native circuit artifact limit reached')
        failures = ('fatal error','unknown parameter','unrecognized parameter','unknown device','unknown model','could not find a valid model',
                    'timestep too small','doanalyses:','error on line','syntax error','no such vector','simulation interrupted')
        if process.returncode or any(x in log.lower() for x in failures):
            raise RuntimeError(f'Native circuit failed; inspect {run_dir / "native.log"}')
        receipt['output_log'] = 'native.log'
    return dict(engine='ngspice',version=version,exit_code=process.returncode,
                elapsed_seconds=round(time.monotonic()-started,3))


def native_version():
    exe = native_executable()
    if exe is None:
        return 'unavailable'
    output = subprocess.run([str(exe),'-v'],capture_output=True,text=True,timeout=10,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    for line in (output.stdout+output.stderr).splitlines():
        if 'ngspice-' in line.lower():
            return line.strip('* ').strip()
    return 'unknown'


def device_model_load(run_dir: Path):
    """Initial native VBIC test, safely within the published model envelope."""
    deck = '''IHP npn13G2 isolated model admission
.lib "models/cornerHBT.lib" hbt_typ
.temp 27
VCC c 0 1.5
VBB b 0 0.85
VE e 0 0
VS bn 0 0
XQ c b e bn npn13G2 Nx=10
.control
set filetype=ascii
op
write op.raw all
quit
.endc
.end
'''
    solver = execute_deck(deck,run_dir,case='device_model_load_dc',timeout_seconds=60)
    raw = parse_raw(Path(run_dir)/'op.raw')
    current = -float(raw['i(vcc)'][0].real)
    violations = model_limits(.85,1.5,current)
    if violations or current <= 0:
        raise ValueError('Native model admission outside expected active region: '+str(violations))
    result = dict(native_model_load_passed=True,model_revision=MODEL_REVISION,
                  solver_version=solver['version'],collector_current_A=current,
                  VBE_V=.85,VCE_V=1.5,native_run_directory=str(Path(run_dir).resolve()),
                  recorded_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'))
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    yaml_io.write_yaml(EVIDENCE/'model-admission.yaml',result,overwrite=True)
    return result


def _sweep_powers(project,powers=None):
    if powers is None:
        maximum = float(project['source']['available_power_dBm'])
        powers = sorted(set([p for p in (-50,-40,-30,-25,-20) if p<=maximum]+[maximum]))
    result=list(powers)
    if not result or len(result)>6 or any(not math.isfinite(x) or not -50<=x<=-20 for x in result):
        raise ValueError('Transient sweep must contain 1..6 admitted powers')
    if result!=sorted(set(result)):
        raise ValueError('Transient powers must be unique and increasing')
    return result


def compile_circuit(project, *, nonlinear=False, drive_powers_dBm=None, refined=False):
    p = project['parameters']
    # Source Q elements are translated to fixed series R at the specified 50 GHz.
    rc = 1/(2*math.pi*50e9*45e-15*13)
    rl = 2*math.pi*50e9*96e-12/13
    common = f'''IHP Academy module2 source-derived amplifier, admitted 1.5V baseline
.lib "models/cornerHBT.lib" hbt_typ
.temp 27
.options reltol=1e-6 abstol=1e-12 vntol=1e-9 itl1=150 itl4=150
V1 VCC 0 {p['collector_supply_V']:.16g}
V3 VBIAS 0 {p['base_bias_supply_V']:.16g}
L8 VCC COLLECTOR_FEED 1u
VC COLLECTOR_FEED COLLECTOR 0
VB BASE_FEED BASE 0
VE EMITTER 0 0
VS SUBSTRATE 0 0
Xnpn13G3 COLLECTOR BASE EMITTER SUBSTRATE npn13G2 Nx=10
RCQ1 RF_IN CIN_LOSS {rc:.16g}
CQ1 CIN_LOSS MATCH 45f
RLQ1 MATCH LIN_LOSS {rl:.16g}
LQ1 LIN_LOSS VBIAS 96p
R1 MATCH BASE_FEED 5k
C13 MATCH BASE_FEED 100f
C12 COLLECTOR_FEED RF_OUT 1u
RSOURCE EXC_IN INPUT_FEED 50
VIP INPUT_FEED RF_IN 0
VOP OUTPUT_FEED RF_OUT 0
RLOAD OUTPUT_FEED EXC_OUT 50
'''
    f = float(project['analysis']['frequency_Hz'])
    if nonlinear:
        powers = _sweep_powers(project,drive_powers_dBm)
        period = 1/f
        step = period/(128 if refined else 64)
        stop = period*(1024 if refined else 512)
        commands = []
        for index,power in enumerate(powers):
            amplitude = available_source_peak_V(power) if project['source']['enabled'] else 0.0
            commands += [f'alter @vport1[sin] = [ 0 {amplitude:.16g} {f:.16g} ]',
                         f'tran {step:.16g} {stop:.16g} 0 {step:.16g}',
                         f'write tran{index}.raw v(rf_in) v(rf_out) v(base) v(collector) v(emitter) v(substrate) v(xnpn13g3.t) i(vip) i(vop) i(vc) i(vb) i(ve) i(vs) i(v1) i(v3)',
                         'destroy $curplot']
        return common+f'''VPORT1 EXC_IN 0 DC 0 AC 1 SIN(0 0 {f:.16g})
VPORT2 EXC_OUT 0 DC 0 AC 0
.control
set filetype=ascii
set numdgt=15
op
write op.raw all
ac lin 101 {f*.9:.16g} {f*1.1:.16g}
write ac1.raw all
alter @vport1[acmag] = 0
alter @vport2[acmag] = 1
ac lin 101 {f*.9:.16g} {f*1.1:.16g}
write ac2.raw all
{chr(10).join(commands)}
quit
.endc
.end
'''
    # Exactly requested carrier is present among 101 uniformly spaced samples.
    return common+f'''VPORT1 EXC_IN 0 DC 0 AC 1
VPORT2 EXC_OUT 0 DC 0 AC 0
.control
set filetype=ascii
op
write op.raw all
ac lin 101 {f*.9:.16g} {f*1.1:.16g}
write ac1.raw all
alter @vport1[acmag] = 0
alter @vport2[acmag] = 1
ac lin 101 {f*.9:.16g} {f*1.1:.16g}
write ac2.raw all
quit
.endc
.end
'''


def _dc(raw):
    def value(name):
        return float(raw[name.lower()][0].real)
    nodes = {name[2:-1].upper():float(v[0].real) for name,v in raw.items()
             if name.startswith('v(') and name!='v(xnpn13g3.t)'}
    branches = {name[2:-1].upper():float(v[0].real) for name,v in raw.items() if name.startswith('i(')}
    vbe = value('v(base)')-value('v(emitter)')
    vce = value('v(collector)')-value('v(emitter)')
    ic = value('i(vc)')
    violations = model_limits(vbe,vce,ic)
    temperature = 27+value('v(xnpn13g3.t)')
    if not -40<=temperature<=125:
        violations.append('Junction temperature outside model-valid -40..125 C')
    return dict(node_voltages_V=nodes,branch_currents_A=branches,
                supply_powers_delivered_W={'V1':-value('v(vcc)')*value('i(v1)'),
                                          'V3':-value('v(vbias)')*value('i(v3)')},
                devices=[dict(instance_id='npn13G3',model='npn13G2',
                              terminal_nodes={'c':'COLLECTOR','b':'BASE','e':'EMITTER','bn':'SUBSTRATE'},
                              terminal_voltages_V={k:value('v('+n+')') for k,n in [('c','collector'),('b','base'),('e','emitter'),('bn','substrate')]},
                              terminal_currents_into_A={'c':ic,'b':value('i(vb)'), 'e':-value('i(ve)'), 'bn':-value('i(vs)')},
                              VBE_V=vbe,VCE_V=vce,collector_current_A=ic,
                              junction_temperature_C=27+value('v(xnpn13g3.t)'),
                              self_heating_temperature_rise_K=value('v(xnpn13g3.t)'),
                              model_limit_violations=violations)])


def _small_signal(raw1, raw2, project):
    frequencies = raw1['frequency'].real
    if not np.array_equal(frequencies,raw2['frequency'].real):
        raise ValueError('Independent excitations have inconsistent frequencies')
    voltage = np.stack([np.stack([r['v(rf_in)'],r['v(rf_out)']],axis=1) for r in (raw1,raw2)],axis=2)
    current = np.stack([np.stack([r['i(vip)'],r['i(vop)']],axis=1) for r in (raw1,raw2)],axis=2)
    s = two_port_s(voltage,current)
    carrier = int(np.argmin(abs(frequencies-project['analysis']['frequency_Hz'])))
    if not math.isclose(float(frequencies[carrier]),project['analysis']['frequency_Hz'],rel_tol=1e-12,abs_tol=0):
        raise ValueError('Native AC output does not contain the requested carrier')
    scale = available_source_peak_V(project['source']['available_power_dBm'])/math.sqrt(2) if project['source']['enabled'] else 0.0
    driven_v,driven_i = voltage[carrier,:,0]*scale,current[carrier,:,0]*scale
    net_pin = float((driven_v[0]*np.conj(driven_i[0])).real)
    pout = float(-(driven_v[1]*np.conj(driven_i[1])).real)
    available = 1e-3*10**(project['source']['available_power_dBm']/10) if project['source']['enabled'] else 0.0
    return dict(frequencies_Hz=frequencies.tolist(),s_matrix=[[[complex_transport(z) for z in row] for row in m] for m in s],
                reference_resistances_ohm=[50.0,50.0],s21_gain_dB=(20*np.log10(np.maximum(abs(s[:,1,0]),1e-300))).tolist(),
                **stability(s),phasor_convention='RMS, exp(+j omega t), current into network',
                carrier=dict(frequency_Hz=float(frequencies[carrier]),
                             available_source_power_W=available,net_input_fundamental_W=net_pin,
                             output_fundamental_W=pout,
                             transducer_gain_dB=float(10*np.log10(pout/available)) if available>0 and pout>0 else None,
                             operating_gain_dB=float(10*np.log10(pout/net_pin)) if net_pin>0 and pout>0 else None,
                             port_voltages_rms_V=[complex_transport(z*scale) for z in voltage[carrier,:,0]],
                             port_currents_into_rms_A=[complex_transport(z*scale) for z in current[carrier,:,0]],
                             transistor_terminal_currents_into_rms_A={terminal:complex_transport(raw1['i('+probe+')'][carrier]*scale*sign)
                                for terminal,probe,sign in [('c','vc',1),('b','vb',1),('e','ve',-1),('bn','vs',-1)]},
                             node_voltages_rms_V={n[2:-1].upper():complex_transport(v[carrier]*scale) for n,v in raw1.items()
                                                 if n.startswith('v(') and n!='v(xnpn13g3.t)'}))


def _linearized_limits(dc,signal):
    carrier=signal['carrier']
    def z(v): return complex(v['re'],v['im'])
    nodes=carrier['node_voltages_rms_V']
    device=dc['devices'][0]
    be=math.sqrt(2)*abs(z(nodes['BASE'])-z(nodes['EMITTER']))
    ce=math.sqrt(2)*abs(z(nodes['COLLECTOR'])-z(nodes['EMITTER']))
    ic=math.sqrt(2)*abs(z(carrier['transistor_terminal_currents_into_rms_A']['c']))
    extrema=dict(VBE_V=[device['VBE_V']-be,device['VBE_V']+be],
                 VCE_V=[device['VCE_V']-ce,device['VCE_V']+ce],
                 collector_current_A=[device['collector_current_A']-ic,device['collector_current_A']+ic])
    violations=sorted(set(model_limits(extrema['VBE_V'][0],extrema['VCE_V'][0],extrema['collector_current_A'][0])+
                          model_limits(extrema['VBE_V'][1],extrema['VCE_V'][1],extrema['collector_current_A'][1])))
    carrier['linearized_device_extrema']=extrema
    carrier['linearized_model_limit_violations']=violations
    carrier['drive_scope']='Linearized response around the native DC point; not a large-signal stability claim'
    return violations


def _artifacts(run_dir):
    owned={'circuit.cir','native.log','op.raw','ac1.raw','ac2.raw','stdout.log','stderr.log','project.yaml'}
    return [dict(path=p.relative_to(run_dir).as_posix(),role='native_or_source_evidence')
            for p in sorted(Path(run_dir).rglob('*')) if p.is_file() and
            (p.relative_to(run_dir).parts[0] in ('models','source') or (p.parent==Path(run_dir) and p.name in owned) or
             (p.parent==Path(run_dir) and p.name.startswith('tran') and p.name.endswith('.raw')))]


def _transient_summary(raw,project,power):
    """Periodic Fourier quadrature of native time samples; no nonlinear surrogate."""
    f = project['analysis']['frequency_Hz']
    time_values = raw['time'].real
    if len(time_values)<100 or np.any(np.diff(time_values)<=0):
        raise ValueError('Incomplete or unordered transient output')
    end = float(time_values[-1])
    # Uniform interpolation makes quadrature independent of adaptive native steps.
    # 256 samples/cycle exceeds five-harmonic Nyquist; resolution is checked natively.
    count = 64*256
    grid = end-64/f+np.arange(count)/(256*f)
    if grid[0]<time_values[0]:
        raise ValueError('Transient did not cover the Fourier window')
    values = {name:np.interp(grid,time_values,v.real) for name,v in raw.items() if name!='time'}
    phase = np.exp(-2j*np.pi*f*grid)
    def phasor(name,h=1,window=slice(None)):
        return math.sqrt(2)*np.mean(values[name][window]*phase[window]**h)
    vin,iin,vout = phasor('v(rf_in)'),phasor('i(vip)'),phasor('v(rf_out)')
    pin = float((vin*np.conj(iin)).real)
    pout = abs(vout)**2/50
    source_available = 1e-3*10**(power/10) if project['source']['enabled'] else 0.0
    dc_powers = {key:float(-project['parameters'][parameter]*np.mean(values['i('+key.lower()+')']))
                 for key,parameter in [('V1','collector_supply_V'),('V3','base_bias_supply_V')]}
    pdc = sum(dc_powers.values())
    vbe = raw['v(base)'].real-raw['v(emitter)'].real
    vce = raw['v(collector)'].real-raw['v(emitter)'].real
    ic = raw['i(vc)'].real
    temperature = 27+raw['v(xnpn13g3.t)'].real
    violations = sorted(set(model_limits(vbe.min(),vce.min(),ic.min())+
                            model_limits(vbe.max(),vce.max(),ic.max())))
    if temperature.max()>125 or temperature.min() < -40:
        violations.append('Junction temperature outside model-valid -40..125 C')
    first,last = phasor('v(rf_out)',window=slice(0,count//2)),phasor('v(rf_out)',window=slice(count//2,None))
    settling = abs(first-last)/max(abs(last),1e-12)
    valid = bool(not violations and pdc>0 and settling<.01)
    return dict(available_source_power_dBm=power if project['source']['enabled'] else None,
                available_source_power_W=source_available,net_input_fundamental_W=pin,
                output_fundamental_W=float(pout),dc_supply_powers_delivered_W=dc_powers,dc_total_delivered_W=pdc,
                transducer_gain_dB=float(10*np.log10(pout/source_available)) if source_available>0 and pout>0 else None,
                operating_gain_dB=float(10*np.log10(pout/pin)) if pin>0 and pout>0 else None,
                fundamental_efficiency=float(pout/pdc) if valid else None,
                fundamental_PAE=float((pout-pin)/pdc) if valid else None,
                port_voltages_rms_V=[complex_transport(vin),complex_transport(vout)],
                port_currents_into_rms_A=[complex_transport(iin),complex_transport(phasor('i(vop)'))],
                output_harmonics=[dict(order=h,voltage_rms_V=complex_transport(phasor('v(rf_out)',h)),
                                       power_W=float(abs(phasor('v(rf_out)',h))**2/50)) for h in range(1,6)],
                device_extrema=dict(VBE_V=[float(vbe.min()),float(vbe.max())],VCE_V=[float(vce.min()),float(vce.max())],
                                    collector_current_A=[float(ic.min()),float(ic.max())],
                                    junction_temperature_C=[float(temperature.min()),float(temperature.max())]),
                model_limit_violations=violations,model_limits_passed=not violations,
                settling_relative_change=float(settling),settling_passed=bool(settling<.01),
                performance_valid=valid,phasor_convention='RMS, exp(+j omega t), current into network')


def run_nonlinear(project,run_dir,cancel_check=None,*,powers=None,refined=False):
    project = validate_project(project,reference_profile())
    powers = _sweep_powers(project,powers)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True,exist_ok=True)
    yaml_io.write_yaml(run_dir/'project.yaml',project,overwrite=False)
    solver = execute_deck(compile_circuit(project,nonlinear=True,drive_powers_dBm=powers,refined=refined),
                          run_dir,case='amplifier_transient_refined' if refined else 'amplifier_transient_sweep',
                          family='nonlinear',cancel_check=cancel_check)
    return _read_nonlinear(project,run_dir,powers,refined,solver,cancel_check)


def _read_nonlinear(project,run_dir,powers,refined,solver,cancel_check=None):
    dc = _dc(parse_raw(run_dir/'op.raw'))
    raw1,raw2 = parse_raw(run_dir/'ac1.raw'),parse_raw(run_dir/'ac2.raw')
    signal = _small_signal(raw1,raw2,project)
    points = []
    for index,power in enumerate(powers):
        _check_cancel(cancel_check)
        points.append(_transient_summary(parse_raw(run_dir/f'tran{index}.raw'),project,power))
    gain = [p['transducer_gain_dB'] for p in points]
    crossing = None
    if gain[0] is not None and all(p['performance_valid'] for p in points):
        for j in range(1,len(points)):
            if gain[j-1] > gain[0]-1 >= gain[j]:
                crossing = powers[j-1]+(powers[j]-powers[j-1])*(gain[j-1]-gain[0]+1)/(gain[j-1]-gain[j])
                break
    carrier = 50
    expected = complex(raw1['v(rf_out)'][carrier])*(-1j*available_source_peak_V(powers[0])/math.sqrt(2))
    actual_data = points[0]['port_voltages_rms_V'][1]
    actual = complex(actual_data['re'],actual_data['im'])
    lowdrive_error = abs(actual-expected)/max(abs(expected),1e-12) if project['source']['enabled'] else None
    crossing_status = 'crossing_interpolated' if crossing is not None else 'not reached in the simulated valid range'
    if not all(p['performance_valid'] for p in points):
        crossing_status = 'Not evaluated: sweep contains model-limit or settling failures'
    nonlinear = dict(method='Native ngspice VBIC nonlinear transient',points=points,
                     harmonic_orders=[1,2,3,4,5],passive_model_harmonic_coverage='Native lumped RLC; no finite-band EM extrapolation',
                     carrier_frequency_Hz=project['analysis']['frequency_Hz'],
                     cycles=1024 if refined else 512,maximum_step_s=1/project['analysis']['frequency_Hz']/(128 if refined else 64),
                     p1dB_available_dBm=crossing,p1dB_status=crossing_status,
                     low_drive_ac_relative_complex_error=lowdrive_error,
                     low_drive_ac_comparison_applies=bool(powers[0]==-50 and project['source']['enabled']))
    violations = sorted(set(v for point in points for v in point['model_limit_violations']))
    return dict(solver=solver,dc=dc,small_signal=signal,nonlinear=nonlinear,artifacts=_artifacts(run_dir),
                validation=dict(native_executed=True,model_limits_passed=not violations,model_limit_violations=violations,
                                settling_passed=all(p['settling_passed'] for p in points),
                                convergence_checked=False,independent_physical_validation=False),
                coverage=dict(electrical_basis='pdk_compact_and_source_ideal_passives',passive_em='not_extracted',
                              fields='unavailable',physical_representation='imported_core_only'))


def run_circuit(project, run_dir, cancel_check=None):
    project = validate_project(project,reference_profile())
    if project['analysis']['kind'] == 'nonlinear':
        return run_nonlinear(project,run_dir,cancel_check=cancel_check)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True,exist_ok=True)
    yaml_io.write_yaml(run_dir/'project.yaml',project,overwrite=False)
    solver = execute_deck(compile_circuit(project),run_dir,case='amplifier_dc_ac',cancel_check=cancel_check)
    dc = _dc(parse_raw(run_dir/'op.raw'))
    signal = _small_signal(parse_raw(run_dir/'ac1.raw'),parse_raw(run_dir/'ac2.raw'),project)
    violations = sorted(set(dc['devices'][0]['model_limit_violations']+_linearized_limits(dc,signal)))
    return dict(solver=solver,dc=dc,small_signal=signal,nonlinear=None,
                artifacts=_artifacts(run_dir),
                validation=dict(native_executed=True,model_limits_passed=not violations,model_limit_violations=violations,
                                independent_physical_validation=False,convergence_checked=False),
                coverage=dict(electrical_basis='pdk_compact_and_source_ideal_passives',passive_em='not_extracted',
                              fields='unavailable',physical_representation='imported_core_only'))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='New isolated native run directory')
    parser.add_argument('--project',type=Path,help='Validated amplifier project YAML; reference is the default')
    parser.add_argument('--model-load',action='store_true',help='Run the initial isolated transistor admission')
    args = parser.parse_args()
    if args.model_load:
        result = device_model_load(args.out)
    else:
        project = yaml_io.read_yaml(args.project) if args.project else reference_profile()['project']
        result = run_circuit(project,args.out)
    yaml_io.write_yaml(args.out/'result.yaml',result,overwrite=False)
    print(str((args.out/'result.yaml').resolve()))


if __name__ == '__main__':
    main()
