"""Bounded native basis deserialization; source/report admission remains caller-owned."""
from copy import deepcopy
import numpy as np
from metaclaw_core import yaml_io
from .exports import assemble_field_bundle


def _tensor(record):
    if not isinstance(record,dict) or set(record)!={'real','imag'}:
        raise ValueError('Native complex tensor requires real/imag arrays')
    real=np.asarray(record['real'],float);imag=np.asarray(record['imag'],float)
    if real.shape!=imag.shape or not np.isfinite(real).all() or not np.isfinite(imag).all():
        raise ValueError('Nonfinite or mismatched native complex tensor axes')
    return real+1j*imag


def import_native_basis(document,*,source,run_report):
    """Rebuild numerical contracts against already-admitted source/native evidence.

    This checks data consistency, not the authenticity of an arbitrary supplied
    report. The caller must obtain source/report/artifact from the same owned,
    retained native run. No scientific or process qualification is added.
    """
    if document.get('schema')!='metahz.rfdesign-native-array-fields/v1' or document.get('scientific_qualified') is not False:
        raise ValueError('Known unqualified native basis artifact required')
    if not (run_report.get('success') is True and run_report.get('solver_execution_verified') is True
        and run_report.get('convergence_verified') is True and run_report.get('native_reopen',{}).get('verified') is True
        and run_report.get('host_p0_closure',{}).get('terminal_verified') is True):
        raise ValueError('Successful owned native solve, convergence, reopen and resource closure required')
    if source.get('metadata',{}).get('canonical_design',{}).get('kind')!='rfic_array':
        raise ValueError('Frozen canonical array source required')
    run_id=run_report.get('run_id')
    if not isinstance(run_id,str) or not run_id:raise ValueError('Native run identity missing')
    plan=deepcopy(source['metadata']['rfic_array']['export_plan']);plan['source_simir']=deepcopy(source)
    network=deepcopy(document['network']);network['s']=_tensor(network['s'])
    if network.get('run_id')!=run_id:raise ValueError('Network and admitted native run differ')
    columns=deepcopy(document['columns'])
    for column in columns:column['peak_fields']=_tensor(column['peak_fields'])
    rebuilt=assemble_field_bundle(plan,columns,network,analysis_id=run_id,geometry_artifact_id=run_id+'/project',
        network_artifact_id=run_id+'/network',field_artifact_id=run_id+'/basis')
    retained=deepcopy(document['field_bundle'])
    for key in ('fields','network_s'):retained[key]=_tensor(retained[key])
    if set(retained)!=set(rebuilt):raise ValueError('Native basis contract fields differ')
    for key,value in rebuilt.items():
        equal=np.array_equal(value,retained[key]) if isinstance(value,np.ndarray) else value==retained[key]
        if not equal:raise ValueError('Retained basis differs from reconstructed columns: '+key)
    return {'field_bundle':rebuilt,'network':network,'columns':columns,'run_id':run_id,
            'data_consistency_verified':True,'scientific_qualified':False}


def load_native_basis(path,*,source,run_report):
    """Read at most the prospectively admitted export ceiling (never above64MiB)."""
    maximum=source['metadata']['canonical_design']['request']['execution']['maximum_export_bytes']
    if type(maximum) is not int or not 1024<=maximum<=64*1024**2:
        raise ValueError('Frozen bounded export allocation required')
    return import_native_basis(yaml_io.read_yaml(path,max_bytes=maximum),source=source,run_report=run_report)
