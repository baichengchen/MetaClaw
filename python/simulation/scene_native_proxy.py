"""Bounded loopback transport to the separately configured native RIS service."""
from __future__ import annotations
import ipaddress
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from metaclaw_core.scene_coverage import (
    coverage_solver_catalog, resolve_coverage_route,
)
from metaclaw_core import yaml_wire


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('Native RIS redirects are not allowed')


def forward_native_ris(path,method,payload=None):
    """Prepare named coverage dispatch while preserving the legacy Sionna API."""
    route=resolve_coverage_route(path,method)
    if route is None:return {'error':'Unsupported native RIS route'},404
    if route.action=='catalog':return coverage_solver_catalog(),200
    if route.solver_id=='sionna':return _forward_sionna_native_ris(route.service_path,method,payload)
    return _forward_coverage_service(route.service_path,method,payload,solver_id='witwin-rayd')


def _forward_sionna_native_ris(path,method,payload=None):
    """Existing guarded loopback transport, shared by old and named Sionna routes."""
    return _forward_coverage_service(path,method,payload,solver_id='sionna')


def _forward_coverage_service(path,method,payload=None,*,solver_id):
    allowed=(method=='GET' and (path=='status' or re.fullmatch(r'jobs/[0-9a-f]{32}(?:/result)?',path))) or (method=='POST' and (path=='jobs' or re.fullmatch(r'jobs/[0-9a-f]{32}/cancel',path)))
    if not allowed:return {'error':'Unsupported native RIS route'},404
    descriptor=next(item for item in coverage_solver_catalog()['solvers'] if item['id']==solver_id)
    env_name='SIONNA_RIS_SERVICE_URL' if solver_id=='sionna' else 'WITWIN_RIS_SERVICE_URL'
    target=os.environ.get(env_name,'http://127.0.0.1:'+('8797' if solver_id=='sionna' else '8800'))
    try:
        parsed=urllib.parse.urlsplit(target)
        try:loopback=bool(parsed.hostname) and ipaddress.ip_address(parsed.hostname).is_loopback
        except ValueError:loopback=False
        if parsed.scheme!='http' or not loopback or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {'','/'}:
            raise ValueError(env_name+' must be a literal HTTP loopback origin')
        if method=='POST' and not isinstance(payload,dict):return {'error':'Expected a YAML mapping'},422
        body=yaml_wire.encode_payload(payload) if method=='POST' else None
        if body and len(body)>2048:return {'error':'Native RIS request is too large'},422
        req=urllib.request.Request(target.rstrip('/')+'/'+path,data=body,method=method,headers={
            'Content-Type':yaml_wire.CONTENT_TYPE,'Accept':yaml_wire.MEDIA_TYPE,'Accept-Encoding':'identity',
            yaml_wire.FORMAT_HEADER:yaml_wire.FORMAT_VERSION})
        opener=urllib.request.build_opener(_NoRedirect(),urllib.request.ProxyHandler({}))
        try:response=opener.open(req,timeout=10)
        except urllib.error.HTTPError as exc:response=exc
        with response:
            raw=response.read(8*1024*1024+1)
            if len(raw)>8*1024*1024:raise ValueError('Native RIS response exceeds the artifact bound')
            data=yaml_wire.decode_body(raw,content_type=response.headers.get('Content-Type'),
                content_encoding=response.headers.get('Content-Encoding','identity'),max_bytes=8*1024*1024)
            expected=descriptor['statusSchema'] if path=='status' else descriptor['resultSchema'] if path.endswith('/result') else descriptor['jobSchema']
            if response.status<400 and data.get('schema')!=expected:raise ValueError('The selected listener is not the native RIS service')
            if response.status<400 and (data.get('solverId',solver_id)!=solver_id or solver_id=='witwin-rayd' and data.get('solverId')!=solver_id):raise ValueError('Coverage service solver identity mismatch')
            return data,response.status
    except (ValueError,OSError,urllib.error.URLError) as exc:
        reason=f'{descriptor["label"]} service unavailable: {exc}'
        if path=='status':
            status={'schema':descriptor['statusSchema'],'ready':False,'reason':reason,'installation':f'Configure the separate {descriptor["label"]} environment and its trusted {env_name} loopback service.'}
            if solver_id!='sionna':status['solverId']=solver_id
            return status,200
        return {'error':reason},503
