"""Fresh LF source/Analyze/ASOL binding; the historical C26 reader is unchanged."""
from pathlib import Path
import time
from . import coax_saved_fields as stored, coax_lf_expression as lf
from .coax_curvature import _scalars
from metaclaw_core.aedt_edit.document import AedtDocument


def require(ok, message):
    if not ok:
        raise ValueError('Fresh LF saved fields: '+message)


def before_analyze(simir, project_path, *, run_id):
    lf.source(simir)
    project = Path(project_path).resolve(strict=True)
    require(project.name == 'CanonicalDesign.aedt' and isinstance(run_id, str) and run_id,
        'Exact owned fresh project/run identity required')
    results = project.parent/(project.stem+'.aedtresults')
    require(not any(results.rglob('fields.evtrs')), 'Fresh LF analysis cannot reuse copied old fields')
    return dict(schema='metaclaw.coax-lf-fresh-analysis-binding/1', run_id=run_id,
        project_path=str(project), setup=simir['studies'][0]['id'], solution='ObservationFields',
        no_saved_fields_before_analyze=True, started_wall_ns=time.time_ns(),
        original_native_analyze_returned_true=False, old_C26_identity_admission_used=False)


def observe(simir, project_path, hfss, proof, *, quantities):
    lf.source(simir)
    project = Path(project_path).resolve(strict=True)
    require(proof.get('schema') == 'metaclaw.coax-lf-fresh-analysis-binding/1'
        and proof.get('no_saved_fields_before_analyze') is True
        and proof.get('original_native_analyze_returned_true') is True
        and proof.get('old_C26_identity_admission_used') is False
        and proof.get('project_path') == str(project) and proof.get('run_id')
        and proof.get('setup') == simir['studies'][0]['id'] and proof.get('solution') == 'ObservationFields'
        and type(proof.get('started_wall_ns')) is int and proof['started_wall_ns'] > 0,
        'Genuine fresh source/Analyze/path proof required')
    database = project.parent/(project.stem+'.aedtresults')/'HFSSDesign1.asol'
    raw = database.read_bytes()
    require(0 < len(raw) <= 1024*1024, 'Bounded new actual solution database required')
    document = AedtDocument(b"$begin 'AnsoftProject'\n"+raw+b"\n$end 'AnsoftProject'\n")
    _, blocks = stored._direct(document, ('AnsoftProject',))
    groups = [(name, _scalars(document, ('AnsoftProject',name)))
        for name in blocks if name.startswith('SolutionBlock')]
    def one(key, expected):
        found = [(name,v)for name,v in groups if v.get(key)==expected]
        require(len(found)==1, 'One exact new native '+key+' identity required')
        return found[0]
    _, setup = one('SimSetupName', proof['setup'])
    _, solution = one('SolutionName', proof['solution'])
    header_name, header = one('CircuitName', 'HFSSDesign1')
    variation = stored._named_record(document, ('AnsoftProject',header_name,'VariationIDs'), 'Map')
    native_variation = str(hfss.odesign.GetNominalVariation())
    # This physical coupon has no geometric design variables. PP variables
    # condition the same fields; they must not silently create another solution.
    require(native_variation == '' and variation.get('V') == "''",
        'LF physical nominal variation changed; PP context is separately bound')
    identity = dict(design='HFSSDesign1', setup=proof['setup'], solution=proof['solution'],
        setup_id=stored._integer(setup.get('SimSetupID'),quantities),
        solution_id=stored._integer(solution.get('SolutionID'),quantities),
        version_id=stored._integer(header.get('VersionID'),quantities),
        variation_id=stored._integer(variation.get('ID'),quantities), nominal_variation='')
    available = [str(v).replace(' : ',':') for v in hfss.osolution.GetValidISolutionList(False)]
    require(identity['setup']+':'+identity['solution'] in available,
        'Exact newly solved native field solution is unavailable')
    has_fields = hfss.osolution.HasFields(identity['setup']+':'+identity['solution'], native_variation)
    require(type(has_fields) in (bool,int) and has_fields in (True,1),
        'Actual new native saved fields are unavailable')
    value = stored._observe_bound_database(project, simir['metadata']['coax_coupling']['observation_frequencies_hz'],
        quantities=quantities, identity=identity)
    files = [Path(database)]+[Path(row[k])for row in value['fields'] for k in ['header']]
    files += [Path(v['path'])for row in value['fields'] for v in row['source_vectors']]
    require(all(p.stat().st_mtime_ns >= proof['started_wall_ns'] for p in files),
        'Old/copied native result timestamps cannot satisfy fresh LF solves')
    value.update(schema='metaclaw.coax-lf-fresh-field-database/1', fresh_source_binding=dict(proof),
        native_solution_roster=available, no_historical_C26_identity_substitution=True)
    return value

