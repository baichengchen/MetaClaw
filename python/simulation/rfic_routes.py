"""Application routes on the existing globally authenticated Flask runtime."""
from __future__ import annotations
from functools import wraps
from contextlib import nullcontext
from pathlib import Path
import threading
from flask import request, send_file
try:
    from .rfic_service import RficService, RficAmplifierService, RficNotFoundError
    from .rfic_inverse_service import RficInverseService
    from .rfic_circuit_t1_service import RficCircuitT1Service
    from .rfic_array_service import RficArrayService
    from .yaml_http import YamlRequest, require_yaml_accept, yaml_response
except ImportError:
    from rfic_service import RficService, RficAmplifierService, RficNotFoundError
    from rfic_inverse_service import RficInverseService
    from rfic_circuit_t1_service import RficCircuitT1Service
    from rfic_array_service import RficArrayService
    from yaml_http import YamlRequest, require_yaml_accept, yaml_response


def register_rfic_routes(app, *, runtime_dir: Path, principal_getter, admission_guard=nullcontext):
    instance = None
    amplifier_instance = None
    inverse_instance = None
    circuit_t1_instance = None
    array_instance = None
    lock = threading.Lock()

    def service():
        nonlocal instance
        with lock:
            if instance is None:
                instance = RficService(runtime_dir / "rfic-demo", admission_guard=admission_guard)
                app.extensions["metaclaw_rfic_service"] = instance
        return instance

    def amplifier():
        nonlocal amplifier_instance
        with lock:
            if amplifier_instance is None:
                amplifier_instance = RficAmplifierService(runtime_dir / 'rfic-amplifier', admission_guard=admission_guard)
                app.extensions["metaclaw_rfic_amplifier_service"] = amplifier_instance
        return amplifier_instance

    def inverse():
        nonlocal inverse_instance
        with lock:
            if inverse_instance is None:
                inverse_instance=RficInverseService(runtime_dir/'rfic-inverse', admission_guard=admission_guard)
                app.extensions["metaclaw_rfic_inverse_service"] = inverse_instance
        return inverse_instance

    def circuit_t1():
        nonlocal circuit_t1_instance
        with lock:
            if circuit_t1_instance is None:
                # Shares only the amplifier's operator-declared native dependency paths.
                circuit_t1_instance = RficCircuitT1Service(runtime_dir / 'rfic-circuit-t1', admission_guard=admission_guard,
                    shared_native_config=runtime_dir / 'rfic-amplifier' / 'native-worker.yaml')
                app.extensions["metaclaw_rfic_circuit_t1_service"] = circuit_t1_instance
        return circuit_t1_instance

    def guarded(handler):
        @wraps(handler)
        def wrapped(*args, **kwargs):
            require_yaml_accept()
            if request.args:
                return yaml_response({"error": "RFIC routes do not accept query parameters."}, 400)
            try:
                return handler(*args, **kwargs)
            except RficNotFoundError:
                return yaml_response({"error": "Unknown RFIC run or artifact."}, 404)
            except ValueError as exc:
                return yaml_response({"error": str(exc)}, 400)
            except RuntimeError as exc:
                return yaml_response({"error": str(exc)}, 409)
        return wrapped

    def array():
        nonlocal array_instance
        with lock:
            if array_instance is None:
                array_instance = RficArrayService(runtime_dir / 'rfic-array4x4', admission_guard=admission_guard)
                app.extensions['metaclaw_rfic_array_service'] = array_instance
        return array_instance

    @app.get('/api/rfic/array4x4/readiness')
    @guarded
    def array_readiness():
        return yaml_response(array().readiness(principal_getter()))

    @app.get('/api/rfic/array4x4/designs/<design_id>')
    @guarded
    def array_design(design_id):
        return yaml_response(array().design(design_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.get('/api/rfic/array4x4/designs/<design_id>/revisions/<revision_id>')
    @guarded
    def array_revision(design_id, revision_id):
        return yaml_response(array().design(design_id, principal_getter(), revision_id), max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/designs/<design_id>/transactions')
    @guarded
    def array_transaction(design_id):
        result = array().transact(design_id, YamlRequest(max_bytes=128 * 1024).parse(), principal_getter())
        code = 409 if result['status'] == 'conflict' else 422 if result['status'] == 'rejected' else 200
        return yaml_response(result, code, max_bytes=16 * 1024 * 1024)

    @app.get('/api/rfic/array4x4/designs/<design_id>/results')
    @guarded
    def array_results(design_id):
        return yaml_response(array().results(design_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/designs/<design_id>/beam-evaluations')
    @guarded
    def array_beam(design_id):
        return yaml_response(array().submit_beam(design_id, YamlRequest(max_bytes=128 * 1024).parse(), principal_getter()), 202)

    @app.get('/api/rfic/array4x4/jobs')
    @guarded
    def array_jobs():
        return yaml_response(array().list(principal_getter()))

    @app.post('/api/rfic/array4x4/designs/<design_id>/component-campaigns')
    @guarded
    def array_component_submit(design_id):
        return yaml_response(array().submit_component_campaign(design_id,
            YamlRequest(max_bytes=128 * 1024).parse(), principal_getter()), 202)

    @app.get('/api/rfic/array4x4/designs/<design_id>/component-campaigns')
    @guarded
    def array_component_campaigns(design_id):
        return yaml_response(array().component_campaigns(design_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.get('/api/rfic/array4x4/jobs/<run_id>')
    @guarded
    def array_job(run_id):
        return yaml_response(array().status(run_id, principal_getter()))

    @app.post('/api/rfic/array4x4/designs/<design_id>/process-geometries')
    @guarded
    def array_process_submit(design_id):
        return yaml_response(array().submit_process_geometry(design_id,
            YamlRequest(max_bytes=8192).parse(), principal_getter()), 202)

    @app.post('/api/rfic/array4x4/designs/<design_id>/learning-physical')
    @guarded
    def array_learning_submit(design_id):
        return yaml_response(array().submit_learning_physical(design_id,
            YamlRequest(max_bytes=1024 * 1024).parse(), principal_getter()), 202)

    @app.get('/api/rfic/array4x4/designs/<design_id>/learning-physical')
    @guarded
    def array_learning_jobs(design_id):
        return yaml_response(array().learning_physical_jobs(design_id, principal_getter()),
                             max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/designs/<design_id>/learning-filters')
    @guarded
    def array_learning_filter_submit(design_id):
        return yaml_response(array().submit_learning_filter(design_id,
            YamlRequest(max_bytes=1024 * 1024).parse(), principal_getter()), 202)

    @app.get('/api/rfic/array4x4/designs/<design_id>/learning-filters')
    @guarded
    def array_learning_filter_jobs(design_id):
        return yaml_response(array().learning_filter_jobs(design_id, principal_getter()),
                             max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/designs/<design_id>/learning-physical/<geometry_job_id>/evaluations')
    @guarded
    def array_learning_evaluation_submit(design_id,geometry_job_id):
        return yaml_response(array().submit_learning_evaluation(design_id,geometry_job_id,
            YamlRequest(max_bytes=8192).parse(),principal_getter()),202)

    @app.get('/api/rfic/array4x4/designs/<design_id>/learning-physical/<geometry_job_id>/evaluations')
    @guarded
    def array_learning_evaluations(design_id,geometry_job_id):
        return yaml_response(array().learning_evaluations(design_id,geometry_job_id,principal_getter()),
                             max_bytes=16*1024*1024)

    @app.get('/api/rfic/array4x4/designs/<design_id>/process-geometries')
    @guarded
    def array_process_geometries(design_id):
        return yaml_response(array().process_geometries(design_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/designs/<design_id>/process-extractions')
    @guarded
    def array_process_extraction_submit(design_id):
        return yaml_response(array().submit_process_extraction(design_id,
            YamlRequest(max_bytes=8192).parse(), principal_getter()), 202)

    @app.get('/api/rfic/array4x4/designs/<design_id>/process-extractions')
    @guarded
    def array_process_extractions(design_id):
        return yaml_response(array().process_extractions(design_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.get('/api/rfic/array4x4/process-geometries/<run_id>')
    @guarded
    def array_process_geometry(run_id):
        return yaml_response(array().process_geometry(run_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.get('/api/rfic/array4x4/process-geometries/<run_id>/routing-audit')
    @guarded
    def array_process_routing_audit(run_id):
        return yaml_response(array().process_routing_audit(run_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/process-geometries/<run_id>/bind')
    @guarded
    def array_process_bind(run_id):
        result = array().bind_process_geometry(run_id, YamlRequest(max_bytes=8192).parse(), principal_getter())
        code = 409 if result['status'] == 'conflict' else 422 if result['status'] == 'rejected' else 200
        return yaml_response(result, code, max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/component-campaigns/<run_id>/adopt')
    @guarded
    def array_component_adopt(run_id):
        result = array().adopt_component_candidate(run_id, YamlRequest(max_bytes=8192).parse(), principal_getter())
        code = 409 if result['status'] == 'conflict' else 422 if result['status'] == 'rejected' else 200
        return yaml_response(result, code, max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/component-campaigns/<run_id>/resume')
    @guarded
    def array_component_resume(run_id):
        return yaml_response(array().resume_component_campaign(run_id,
            YamlRequest(max_bytes=1024).parse(), principal_getter()), 202)

    @app.get('/api/rfic/array4x4/jobs/<run_id>/result')
    @guarded
    def array_job_result(run_id):
        return yaml_response(array().result(run_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.post('/api/rfic/array4x4/jobs/<run_id>/cancel')
    @guarded
    def array_job_cancel(run_id):
        if YamlRequest(max_bytes=1024).parse() != {}:
            raise ValueError('Cancel requires an empty YAML mapping')
        return yaml_response(array().cancel(run_id, principal_getter()))

    @app.post('/api/rfic/array4x4/designs/<design_id>/exports')
    @guarded
    def array_export(design_id):
        return yaml_response(array().export(design_id, YamlRequest(max_bytes=128 * 1024).parse(), principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.get('/api/rfic/array4x4/exports/<export_id>')
    @guarded
    def array_exported(export_id):
        return yaml_response(array().exported(export_id, principal_getter()), max_bytes=16 * 1024 * 1024)

    @app.get("/api/rfic/readiness")
    @guarded
    def rfic_readiness():
        return yaml_response(service().readiness())

    @app.get("/api/rfic/jobs")
    @guarded
    def rfic_jobs():
        return yaml_response(service().list(principal_getter()))

    @app.post("/api/rfic/jobs")
    @guarded
    def rfic_submit():
        body = YamlRequest(max_bytes=128 * 1024).parse()
        return yaml_response(service().submit(body, principal_getter()), 202)

    @app.get("/api/rfic/jobs/<run_id>")
    @guarded
    def rfic_status(run_id):
        return yaml_response(service().status(run_id, principal_getter()))

    @app.post("/api/rfic/jobs/<run_id>/cancel")
    @guarded
    def rfic_cancel(run_id):
        if YamlRequest(max_bytes=1024).parse() != {}:
            raise ValueError("Cancel requires an empty YAML mapping.")
        return yaml_response(service().cancel(run_id, principal_getter()))

    @app.get("/api/rfic/jobs/<run_id>/result")
    @guarded
    def rfic_result(run_id):
        return yaml_response(service().result(run_id, principal_getter()), max_bytes=12 * 1024 * 1024)

    @app.get("/api/rfic/jobs/<run_id>/artifacts/<name>")
    @guarded
    def rfic_artifact(run_id, name):
        path = service().artifact(run_id, name, principal_getter())
        response = send_file(path, as_attachment=True, download_name=name, conditional=False)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get('/api/rfic/amplifier/readiness')
    @guarded
    def rfic_amplifier_readiness():
        return yaml_response(amplifier().readiness())

    @app.get('/api/rfic/amplifier/model')
    @guarded
    def rfic_amplifier_model():
        return yaml_response(amplifier().model(), max_bytes=16*1024*1024)

    @app.post('/api/rfic/amplifier/model')
    @guarded
    def rfic_amplifier_resolve():
        return yaml_response(amplifier().model(YamlRequest(max_bytes=128*1024).parse()), max_bytes=16*1024*1024)

    @app.get('/api/rfic/amplifier/candidate')
    @guarded
    def rfic_amplifier_candidate():
        return yaml_response(amplifier().candidate(), max_bytes=16*1024*1024)

    @app.get('/api/rfic/amplifier/jobs')
    @guarded
    def rfic_amplifier_jobs():
        return yaml_response(amplifier().list(principal_getter()))

    @app.post('/api/rfic/amplifier/jobs')
    @guarded
    def rfic_amplifier_submit():
        body = YamlRequest(max_bytes=128*1024).parse()
        return yaml_response(amplifier().submit(body,principal_getter()),202)

    @app.get('/api/rfic/amplifier/jobs/<run_id>')
    @guarded
    def rfic_amplifier_status(run_id):
        return yaml_response(amplifier().status(run_id,principal_getter()))

    @app.post('/api/rfic/amplifier/jobs/<run_id>/cancel')
    @guarded
    def rfic_amplifier_cancel(run_id):
        if YamlRequest(max_bytes=1024).parse() != {}:
            raise ValueError('Cancel requires an empty YAML mapping')
        return yaml_response(amplifier().cancel(run_id,principal_getter()))

    @app.get('/api/rfic/amplifier/jobs/<run_id>/result')
    @guarded
    def rfic_amplifier_result(run_id):
        return yaml_response(amplifier().result(run_id,principal_getter()), max_bytes=16*1024*1024)

    @app.get('/api/rfic/amplifier/jobs/<run_id>/artifacts/<name>')
    @guarded
    def rfic_amplifier_artifact(run_id,name):
        response = send_file(amplifier().artifact(run_id,name,principal_getter()), as_attachment=True, download_name=name, conditional=False)
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.get('/api/rfic/inverse/readiness')
    @guarded
    def rfic_inverse_readiness():
        return yaml_response(inverse().readiness())

    @app.get('/api/rfic/inverse/campaign')
    @guarded
    def rfic_inverse_campaign():
        return yaml_response(inverse().campaign(),max_bytes=24*1024*1024)

    @app.get('/api/rfic/inverse/campaign/<campaign_id>')
    @guarded
    def rfic_inverse_campaign_restore(campaign_id):
        return yaml_response(inverse().campaign(campaign_id=campaign_id),max_bytes=24*1024*1024)

    @app.post('/api/rfic/inverse/campaign')
    @guarded
    def rfic_inverse_resolve():
        return yaml_response(inverse().campaign(YamlRequest(max_bytes=128*1024).parse()),max_bytes=24*1024*1024)

    @app.get('/api/rfic/inverse/jobs')
    @guarded
    def rfic_inverse_jobs():
        return yaml_response(inverse().list(principal_getter()))

    @app.post('/api/rfic/inverse/jobs')
    @guarded
    def rfic_inverse_submit():
        body = YamlRequest(max_bytes=128*1024).parse()
        return yaml_response(inverse().submit(body,principal_getter()),202)

    @app.get('/api/rfic/inverse/jobs/<run_id>')
    @guarded
    def rfic_inverse_status(run_id):
        return yaml_response(inverse().status(run_id,principal_getter()))

    @app.post('/api/rfic/inverse/jobs/<run_id>/cancel')
    @guarded
    def rfic_inverse_cancel(run_id):
        if YamlRequest(max_bytes=1024).parse()!={}:raise ValueError('Cancel requires an empty YAML mapping')
        return yaml_response(inverse().cancel(run_id,principal_getter()))

    @app.post('/api/rfic/inverse/jobs/<run_id>/resume')
    @guarded
    def rfic_inverse_resume(run_id):
        if YamlRequest(max_bytes=1024).parse()!={}:raise ValueError('Resume requires an empty YAML mapping')
        return yaml_response(inverse().resume(run_id,principal_getter()),202)

    @app.get('/api/rfic/inverse/jobs/<run_id>/result')
    @guarded
    def rfic_inverse_result(run_id):
        return yaml_response(inverse().result(run_id,principal_getter()),max_bytes=24*1024*1024)

    @app.get('/api/rfic/inverse/jobs/<run_id>/evaluations/<evaluation_id>')
    @guarded
    def rfic_inverse_evaluation(run_id,evaluation_id):
        return yaml_response(inverse().evaluation(run_id,evaluation_id,principal_getter()),max_bytes=16*1024*1024)

    @app.get('/api/rfic/inverse/jobs/<run_id>/artifacts/<name>')
    @guarded
    def rfic_inverse_artifact(run_id,name):
        response=send_file(inverse().artifact(run_id,name,principal_getter()),as_attachment=True,download_name=name,conditional=False)
        response.headers['Cache-Control']='no-store'
        return response

    @app.get('/api/rfic/circuit-t1/readiness')
    @guarded
    def rfic_circuit_t1_readiness():
        return yaml_response(circuit_t1().readiness(), max_bytes=4*1024*1024)

    @app.get('/api/rfic/circuit-t1/campaigns')
    @guarded
    def rfic_circuit_t1_campaigns():
        return yaml_response(circuit_t1().pairs(principal_getter()), max_bytes=8*1024*1024)

    @app.post('/api/rfic/circuit-t1/campaigns')
    @guarded
    def rfic_circuit_t1_create():
        body = YamlRequest(max_bytes=16*1024).parse()
        return yaml_response(circuit_t1().create_pair(body, principal_getter()), 202)

    @app.get('/api/rfic/circuit-t1/campaigns/<pair_id>')
    @guarded
    def rfic_circuit_t1_campaign(pair_id):
        return yaml_response(circuit_t1().pair(pair_id, principal_getter()), max_bytes=8*1024*1024)

    @app.get('/api/rfic/circuit-t1/jobs')
    @guarded
    def rfic_circuit_t1_jobs():
        return yaml_response(circuit_t1().list(principal_getter()))

    @app.post('/api/rfic/circuit-t1/jobs')
    @guarded
    def rfic_circuit_t1_submit():
        body = YamlRequest(max_bytes=16*1024).parse()
        return yaml_response(circuit_t1().submit(body, principal_getter()), 202)

    @app.get('/api/rfic/circuit-t1/jobs/<run_id>')
    @guarded
    def rfic_circuit_t1_status(run_id):
        return yaml_response(circuit_t1().status(run_id, principal_getter()))

    @app.post('/api/rfic/circuit-t1/jobs/<run_id>/cancel')
    @guarded
    def rfic_circuit_t1_cancel(run_id):
        if YamlRequest(max_bytes=1024).parse() != {}:
            raise ValueError('Cancel requires an empty YAML mapping')
        return yaml_response(circuit_t1().cancel(run_id, principal_getter()))

    @app.get('/api/rfic/circuit-t1/jobs/<run_id>/result')
    @guarded
    def rfic_circuit_t1_result(run_id):
        return yaml_response(circuit_t1().result(run_id, principal_getter()), max_bytes=16*1024*1024)

    @app.get('/api/rfic/circuit-t1/comparisons/<pair_id>')
    @guarded
    def rfic_circuit_t1_comparison(pair_id):
        return yaml_response(circuit_t1().comparison(pair_id, principal_getter()), max_bytes=16*1024*1024)

    return service
