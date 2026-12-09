"""Explicit recovery of complete owned DAD rows; never a fresh assembly claim.

Windows read pins prevent source-directory retirement while permitting the live
owner to append/finalize rows. No source byte or owner marker is changed. Only a
fully finalized unique row inventory can become an immutable recovery artifact.
"""
from __future__ import annotations

from datetime import datetime,timezone
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import stat
import threading
import time
import zipfile

import numpy as np
import psutil

from metaclaw_core.owned_scratch import (MARKER,PREFIX,checked_root,validate_owner,
                                        _marker,cleanup_orphans)

SCHEMA='metaclaw.surface-recovered-operator/1'
MAX_BYTES=4*1024**3
BUFFER_BYTES=32*1024**2
OPERATOR_POLICY_KEYS=('frequency_hz','epsilon_r','max_step_m','mesh_policy','local_refinement',
    'formulation','quadrature_order','quadrature_policy','adaptive_relative_tolerance',
    'source_block_size','rigid_pair_reuse','rigid_pair_cache_bytes','assembly_workers')
BASIS_CONVENTION='contacted_direct_sheet_correction_efie_pmchwt_unit_flux_rwg_v2'
OPERATOR_COMMAND_FLAGS={'max_step_m':'--step','mesh_policy':'--mesh-policy','local_refinement':'--local-refinement',
    'formulation':'--formulation','quadrature_order':'--order','quadrature_policy':'--quadrature-policy',
    'adaptive_relative_tolerance':'--adaptive-relative-tolerance','source_block_size':'--source-block-size',
    'assembly_workers':'--assembly-workers'}


def stamp(): return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def owner_alive(pid,created_s):
    try: return psutil.Process(pid).create_time()==created_s
    except psutil.NoSuchProcess: return False


def _read_json(path,limit):
    info=path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.is_symlink() or info.st_nlink!=1 or info.st_size>limit or getattr(info,'st_file_attributes',0)&0x400:
        raise ValueError('Operator metadata is not a bounded regular file')
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path,value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False); stream.flush(); os.fsync(stream.fileno())


class WindowsReadPin:
    """Read access with share READ|WRITE, deliberately without share DELETE."""
    def __init__(self,path,*,directory=False,share_write=True):
        if os.name!='nt': raise NotImplementedError('Operator retention pins require Windows')
        path=Path(path); checked_root(path if directory else path.parent)
        info=path.lstat()
        if path.is_symlink() or getattr(info,'st_file_attributes',0)&0x400 or (not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink!=1)):
            raise ValueError('Operator pin refuses links, reparse points or nonregular payloads')
        self._kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        create=self._kernel.CreateFileW
        create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        create.restype=wintypes.HANDLE
        self._kernel.CloseHandle.argtypes=[wintypes.HANDLE]; self._kernel.CloseHandle.restype=wintypes.BOOL
        flags=0x00200000 | (0x02000000 if directory else 0x80)
        handle=create(str(path),0x80000000,3 if share_write else 1,None,3,flags,None)
        if handle==ctypes.c_void_p(-1).value: raise ctypes.WinError(ctypes.get_last_error())
        self.handle=handle; self.stream=None
        try:
            if not directory:
                import msvcrt
                fd=msvcrt.open_osfhandle(int(handle),os.O_RDONLY|os.O_BINARY)
                self.handle=None
                self.stream=os.fdopen(fd,'rb',buffering=0)
                before=path.stat(); opened=os.fstat(self.stream.fileno())
                if (before.st_dev,before.st_ino)!=(opened.st_dev,opened.st_ino):
                    raise ValueError('Operator payload changed while acquiring its pin')
        except BaseException:
            self.close(); raise

    def close(self):
        if self.stream is not None: self.stream.close(); self.stream=None
        if self.handle is not None: self._kernel.CloseHandle(self.handle); self.handle=None
    def __enter__(self): return self
    def __exit__(self,*unused): self.close()


def validate_manifest(manifest,owner_record,n):
    if (type(n) is not int or n<=0 or 16*n*n>MAX_BYTES or not isinstance(manifest,dict)
            or set(manifest)!={'schema','n','expected_bytes','owner','blocks'}
            or manifest['schema']!='metaclaw.surface-exact-row-spool/1'
            or type(manifest['n']) is not int or manifest['n']!=n
            or type(manifest['expected_bytes']) is not int or manifest['expected_bytes']!=16*n*n
            or manifest['owner']!=owner_record or not isinstance(manifest['blocks'],list)
            or not 1<=len(manifest['blocks'])<=n):
        raise ValueError('Recovery requires a complete owner-bound operator manifest')
    seen=np.zeros(n,bool); offset=0
    for block in manifest['blocks']:
        if (not isinstance(block,dict) or set(block)!={'offset','rows','bytes'}
                or type(block['offset']) is not int or block['offset']!=offset
                or not isinstance(block['rows'],list) or not block['rows']
                or any(type(i) is not int or not 0<=i<n for i in block['rows'])
                or len(set(block['rows']))!=len(block['rows'])
                or seen[block['rows']].any()
                or type(block['bytes']) is not int or block['bytes']!=16*n*len(block['rows'])
                or block['bytes']>BUFFER_BYTES):
            raise ValueError('Recovered operator row inventory is incomplete, overlapping or unbounded')
        seen[block['rows']]=True; offset+=block['bytes']
    if not seen.all() or offset!=16*n*n:
        raise ValueError('Recovered operator row inventory does not cover every row exactly once')
    return manifest


class OperatorCapture:
    """Pin one explicitly ticketed live operator, then capture finalized rows."""
    def __init__(self,ticket_path,destination,recipe,*,process_checker=owner_alive,cancel=None):
        self.ticket=_read_json(Path(ticket_path),8192)
        if (not isinstance(self.ticket,dict) or set(self.ticket)!={'schema','root','job_id','owner'}
                or self.ticket['schema']!='metaclaw.surface-spool-job-owner/1'):
            raise ValueError('Explicit campaign owner ticket required')
        self.owner=validate_owner(self.ticket['owner']); self.root=checked_root(self.ticket['root'])
        self.process_checker=process_checker
        self.cancel=cancel or (lambda:False)
        if not process_checker(self.owner['pid'],self.owner['created_s']):
            raise ValueError('Operator capture requires the exact still-live original owner')
        matches=[]
        for path in self.root.iterdir():
            if not path.name.startswith(PREFIX): continue
            try: candidate,record=_marker(path,self.root,self.ticket['job_id'],self.owner)
            except (OSError,ValueError,TypeError): continue
            matches.append((candidate,record))
        if len(matches)!=1: raise ValueError('Expected exactly one live owned operator directory')
        self.source,self.owner_record=matches[0]
        self.directory_pin=self.row_pin=None
        self.destination=Path(destination).absolute(); checked_root(self.destination.parent,create=True)
        if self.destination.exists(): raise FileExistsError('Recovery artifact must use a new destination')
        self.recipe=recipe
        n=recipe.get('unknown_count') if isinstance(recipe,dict) else None
        if type(n) is not int or n<=0 or 16*n*n>MAX_BYTES:
            raise ValueError('Recovery recipe needs a bounded explicit unknown count')
        self.n=n; self.closed=False; self.pinned_at=stamp()
        try:
            self.directory_pin=WindowsReadPin(self.source,directory=True)
            self.row_pin=WindowsReadPin(self.source/'rows.bin')
            _,record=_marker(self.source,self.root,self.ticket['job_id'],self.owner)
            if record!=self.owner_record or not process_checker(self.owner['pid'],self.owner['created_s']):
                raise ValueError('Original owner changed while acquiring recovery pins')
            self.destination.mkdir()
            _write_json(self.destination/'capture-pinned.json',dict(schema=SCHEMA,pinned_at=self.pinned_at,
                source_owner_ticket=self.ticket,source_directory=str(self.source),recipe=self.recipe,
                numerical_artifact_complete=False,source_mutated=False))
        except BaseException:
            self.close(); raise

    def ready(self):
        path=self.source/'manifest.json'
        if not path.exists(): return False
        # The live writer publishes JSON directly; transient partial JSON is not
        # completion. Once the owner exits it is a malformed final inventory.
        try:
            manifest=_read_json(path,64*self.n+1024*self.n+8192)
            validate_manifest(manifest,self.owner_record,self.n)
        except (json.JSONDecodeError,ValueError):
            if self.process_checker(self.owner['pid'],self.owner['created_s']): return False
            raise
        return True

    def capture(self,*,assembly_evidence):
        if self.closed or not self.ready(): raise ValueError('Cannot capture an incomplete original operator')
        if self.process_checker(self.owner['pid'],self.owner['created_s']):
            raise ValueError('Original owner must finish and close before final recovery commit')
        if self.cancel(): raise InterruptedError('Operator capture cancelled')
        manifest=_read_json(self.source/'manifest.json',64*self.n+1024*self.n+8192)
        validate_manifest(manifest,self.owner_record,self.n)
        stream=self.row_pin.stream; before=os.fstat(stream.fileno())
        if before.st_size!=16*self.n*self.n: raise ValueError('Final operator payload is truncated')
        expected=before.st_size
        if __import__('shutil').disk_usage(self.destination.parent).free<expected+256*1024**2:
            raise OSError('Insufficient recovery space for exact rows plus safety reserve')
        target=self.destination/'rows.bin'; began=time.perf_counter(); count=0
        stream.seek(0); buffer=bytearray(min(BUFFER_BYTES,expected))
        with target.open('xb',buffering=0) as output:
            while count<expected:
                if self.cancel(): raise InterruptedError('Operator capture cancelled')
                wanted=min(len(buffer),expected-count); view=memoryview(buffer)[:wanted]
                read=stream.readinto(view)
                if read!=wanted: raise OSError('Short read while preserving complete operator')
                if not np.isfinite(np.frombuffer(view,dtype='<c16')).all():
                    raise ValueError('Recovered operator contains nonfinite coefficients')
                written=0
                while written<wanted:
                    length=output.write(view[written:])
                    if not length: raise OSError('Short recovery write')
                    written+=length
                count+=read
            output.flush(); os.fsync(output.fileno())
        after=os.fstat(stream.fileno())
        if ((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)
                !=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
                or _read_json(self.source/'manifest.json',64*self.n+1024*self.n+8192)!=manifest):
            raise ValueError('Original finalized operator changed during recovery')
        receipt=dict(schema=SCHEMA,recorded_at=stamp(),pinned_at=self.pinned_at,source_owner_ticket=self.ticket,
            source_directory=str(self.source),source_manifest=manifest,recipe=self.recipe,
            rows_file='rows.bin',row_dtype='<c16',row_storage='C_contiguous_declared_row_blocks',
            complete=True,bytes_copied=count,all_rows_finite=True,copy_elapsed_s=time.perf_counter()-began,
            peak_copy_buffer_bytes=len(buffer),original_assembly_evidence=assembly_evidence,
            recovered_operator=True,fresh_operator_assembly=False,source_mutated=False,
            independent_operator_validation=False)
        if self.cancel(): raise InterruptedError('Operator capture cancelled')
        _write_json(self.destination/'artifact.json',receipt)
        for path in (target,self.destination/'artifact.json',self.destination/'geometry.npz'):
            if path.exists(): path.chmod(stat.S_IREAD)
        return receipt

    def close(self):
        if self.row_pin is not None: self.row_pin.close(); self.row_pin=None
        if self.directory_pin is not None: self.directory_pin.close(); self.directory_pin=None
        self.closed=True

    def cleanup_dead_source(self):
        if not self.closed: raise ValueError('Release recovery pins before source retirement')
        return cleanup_orphans(self.root,self.ticket['job_id'],self.owner,self.process_checker)

    def __enter__(self): return self
    def __exit__(self,*unused): self.close()


class VerifiedOperatorArtifact:
    """Strict complete-row reader; binding must pass before any row is supplied.

    Each requested row follows canonical equation numbering, independent of the
    old assembly groups. One lock covers seek/read on the pinned stream, so two
    row-assembly threads cannot race. The complete payload is checked finite on
    open; file identity and metadata are checked again around every bounded read.
    """
    def __init__(self,path,*,cancel=None):
        self.path=checked_root(path); self.cancel=cancel or (lambda:False)
        self._lock=threading.Lock(); self._pin=None; self._bound=False
        metadata_before=self._stat(self.path/'artifact.json')
        self.record=_read_json(self.path/'artifact.json',32*1024**2)
        self._metadata_stat=self._stat(self.path/'artifact.json')
        if metadata_before!=self._metadata_stat:
            raise ValueError('Recovered metadata changed while it was being read')
        r=self.record
        if (not isinstance(r,dict) or r.get('schema')!=SCHEMA or r.get('complete') is not True
                or r.get('all_rows_finite') is not True or r.get('recovered_operator') is not True
                or r.get('fresh_operator_assembly') is not False or r.get('source_mutated') is not False
                or r.get('rows_file')!='rows.bin' or r.get('row_dtype')!='<c16'
                or r.get('row_storage')!='C_contiguous_declared_row_blocks'):
            raise ValueError('Only explicit complete recovered-operator artifacts can be read')
        self.recipe=r.get('recipe',{})
        if self.recipe.get('schema')!='metaclaw.surface-operator-recipe/1':
            raise ValueError('Recovered operator lacks an explicit physical recipe')
        index=self.recipe.get('state_index'); q=self.recipe.get('curvature_m_inv')
        binding=self.recipe.get('dispatch_binding',{})
        if (type(index) is not int or not 0<=index<=30 or type(q) not in (int,float)
                or q!=(index-15)*40/15 or binding.get('actual_owner_command_numerics_verified') is not True
                or binding.get('module')!='metaclaw_solvers.flexible_antenna.surface_validation'
                or binding.get('actual_numeric_options',{}).get('--curvature')!=q):
            raise ValueError('Recovered operator lacks actual producer state/dispatch binding')
        numerical=self.recipe.get('numerical_kwargs',{}); options=binding['actual_numeric_options']
        defaults=binding.get('frequency_epsilon_source_defaults',{})
        if self.recipe.get('basis_convention')!=BASIS_CONVENTION:
            raise ValueError('Recovered operator basis convention differs')
        for key,flag in OPERATOR_COMMAND_FLAGS.items():
            if key not in numerical or type(options.get(flag)) is not type(numerical[key]) or options[flag]!=numerical[key]:
                raise ValueError('Actual producer dispatch differs from the recovery recipe at '+key)
        for key,expected in (('frequency_hz',2.4e9),('epsilon_r',2.2)):
            if type(numerical.get(key)) is not float or numerical[key]!=expected or defaults.get(key)!=expected:
                raise ValueError('Actual producer physical defaults differ from the recovery recipe')
        cache_mib=options.get('--rigid-pair-cache-mib')
        if (type(cache_mib) is not int or cache_mib*1024**2!=numerical.get('rigid_pair_cache_bytes')
                or type(numerical.get('rigid_pair_reuse')) is not bool
                or binding.get('rigid_pair_reuse') is not numerical['rigid_pair_reuse']):
            raise ValueError('Actual producer reuse/cache controls differ from the recovery recipe')
        self.n=self.recipe.get('unknown_count'); manifest=r.get('source_manifest',{})
        ticket=r.get('source_owner_ticket',{}); owner=validate_owner(ticket.get('owner'))
        owner_record=manifest.get('owner',{})
        if (ticket.get('schema')!='metaclaw.surface-spool-job-owner/1'
                or owner_record.get('owner')!=owner or owner_record.get('root')!=ticket.get('root')
                or owner_record.get('job_id')!=ticket.get('job_id')):
            raise ValueError('Recovered operator owner lineage differs')
        validate_manifest(manifest,owner_record,self.n)
        if r.get('bytes_copied')!=16*self.n*self.n:
            raise ValueError('Recovered operator byte inventory differs')
        self._offsets=np.empty(self.n,dtype=np.int64)
        for block in manifest['blocks']:
            for position,row in enumerate(block['rows']):
                self._offsets[row]=block['offset']+16*self.n*position
        self._geometry_stat=self._stat(self.path/'geometry.npz')
        self._rows_stat=self._stat(self.path/'rows.bin')
        if self._rows_stat[2]!=16*self.n*self.n: raise ValueError('Recovered rows are truncated')
        self._diagnostics={'recovered_operator':True,'fresh_operator_assembly':False,
            'artifact_directory':str(self.path),'original_assembly_evidence':r['original_assembly_evidence'],
            'validation_bytes_read':0,'row_bytes_read':0,'read_calls':0,'peak_row_buffer_bytes':0,
            'validation_s':0.,'row_read_s':0.,'physical_binding_passed':False}
        evidence=r.get('original_assembly_evidence',{})
        self._diagnostics.update(
            producer_elapsed_to_complete_rows_s=evidence.get('original_elapsed_to_completed_row_assembly_s'),
            capture_copy_s=r.get('copy_elapsed_s'),
            producer_failure=evidence.get('producer_failure','original attempt failed before a completed solution; see source failure log'))
        began=time.perf_counter()
        try:
            self._pin=WindowsReadPin(self.path/'rows.bin',share_write=False) if os.name=='nt' else None
            self._stream=self._pin.stream if self._pin else (self.path/'rows.bin').open('rb',buffering=0)
            opened=os.fstat(self._stream.fileno())
            if (opened.st_dev,opened.st_ino,opened.st_size,opened.st_mtime_ns)!=self._rows_stat:
                raise ValueError('Recovered rows changed while their immutable handle was opened')
            buffer=bytearray(min(BUFFER_BYTES,16*self.n*self.n))
            remaining=16*self.n*self.n
            while remaining:
                self._check_cancel(); count=min(remaining,len(buffer)); view=memoryview(buffer)[:count]
                if self._stream.readinto(view)!=count: raise OSError('Short recovered operator scan')
                if not np.isfinite(np.frombuffer(view,dtype='<c16')).all():
                    raise ValueError('Recovered operator contains nonfinite coefficients')
                remaining-=count; self._diagnostics['validation_bytes_read']+=count
            self._verify_files(); self._diagnostics['validation_s']=time.perf_counter()-began
        except BaseException:
            self.close(); raise

    @staticmethod
    def _stat(path):
        value=path.lstat()
        if not stat.S_ISREG(value.st_mode) or path.is_symlink() or value.st_nlink!=1 or getattr(value,'st_file_attributes',0)&0x400:
            raise ValueError('Recovered operator files must be private regular files')
        return value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns

    def _check_cancel(self):
        if self.cancel(): raise InterruptedError('Recovered operator read cancelled')

    def _verify_files(self):
        self._check_cancel()
        for name,expected in (('rows.bin',self._rows_stat),('geometry.npz',self._geometry_stat),('artifact.json',self._metadata_stat)):
            if self._stat(self.path/name)!=expected: raise ValueError('Recovered operator file identity changed')

    def validate_binding(self,disc,expected_operator_policy):
        from .surface import ETA0,build_rwg
        from .quadrature import QUADRATURE_KERNEL_REVISION
        self._verify_files(); expected=expected_operator_policy; actual=self.recipe.get('numerical_kwargs',{})
        if self.recipe.get('operator_kernel_revision')!=QUADRATURE_KERNEL_REVISION:
            raise ValueError('Recovered operator kernel revision differs')
        for key in OPERATOR_POLICY_KEYS:
            if key not in expected or type(actual.get(key)) is not type(expected[key]) or actual[key]!=expected[key]:
                raise ValueError('Recovered operator physical/numerical policy differs at '+key)
        nc,nd=len(disc.conductor_basis_indices),disc.basis.count
        scaling=np.concatenate((np.ones(nc+nd),np.full(nd,ETA0)))
        if (nc+2*nd!=self.n or self.recipe.get('scaling')!=
                dict(kind='D_A_D',electric_scale=1.,magnetic_scale_eta_ohm=float(ETA0))):
            raise ValueError('Recovered operator unknown/scaling convention differs')
        path=self.path/'geometry.npz'
        with zipfile.ZipFile(path) as archive:
            items=archive.infolist()
            if len(items)!=8 or sum(item.file_size for item in items)>16*1024**2:
                raise ValueError('Recovered geometry archive exceeds bounds')
        expected_arrays={'vertices_m':disc.basis.vertices_m,'triangles':disc.basis.triangles,
            'basis_edges':disc.basis.basis_edges,'basis_triangles':disc.basis.basis_triangles,
            'conductor_basis_indices':disc.conductor_basis_indices,'source_face_mask':disc.source_face_mask,
            'port_vector':disc.port_vector,'scaling':scaling}
        with np.load(path,allow_pickle=False) as arrays:
            if set(arrays.files)!=set(expected_arrays): raise ValueError('Recovered geometry inventory differs')
            for key,value in expected_arrays.items():
                candidate=arrays[key]
                if candidate.dtype!=value.dtype or not np.array_equal(candidate,value):
                    raise ValueError('Recovered operator geometry/basis/source/scaling differs at '+key)
            rebuilt=build_rwg(arrays['vertices_m'],arrays['triangles'])
            if (not np.array_equal(rebuilt.triangle_basis,disc.basis.triangle_basis)
                    or not np.array_equal(rebuilt.triangle_signs,disc.basis.triangle_signs)):
                raise ValueError('Recovered unit-flux RWG orientation differs from the supplied basis')
        self._verify_files(); self._bound=True; self._diagnostics['physical_binding_passed']=True
        return self.diagnostics

    def read_rows(self,indices):
        rows=np.asarray(indices)
        if (not self._bound or rows.ndim!=1 or rows.dtype.kind not in 'iu' or not len(rows)
                or np.any(rows<0) or np.any(rows>=self.n) or len(np.unique(rows))!=len(rows)
                or 16*self.n*len(rows)>BUFFER_BYTES):
            raise ValueError('Recovered row request is unbound, invalid or exceeds32MiB')
        with self._lock:
            self._verify_files(); began=time.perf_counter()
            result=np.empty((len(rows),self.n),dtype=np.complex128)
            for position,row in enumerate(rows):
                self._check_cancel(); self._stream.seek(int(self._offsets[row]))
                view=memoryview(result[position]).cast('B'); completed=0
                while completed<len(view):
                    count=self._stream.readinto(view[completed:])
                    if not count: raise OSError('Short recovered operator row read')
                    completed+=count
            self._verify_files()
            if not np.isfinite(result).all(): raise ValueError('Recovered operator row became nonfinite')
            self._diagnostics['row_bytes_read']+=result.nbytes; self._diagnostics['read_calls']+=1
            self._diagnostics['row_read_s']+=time.perf_counter()-began
            self._diagnostics['peak_row_buffer_bytes']=max(self._diagnostics['peak_row_buffer_bytes'],result.nbytes)
            return result

    @property
    def diagnostics(self): return dict(self._diagnostics)

    def close(self):
        if self._pin is not None: self._pin.close(); self._pin=None
        elif getattr(self,'_stream',None) is not None: self._stream.close()

    def __enter__(self): return self
    def __exit__(self,*unused): self.close()
