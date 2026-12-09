"""Bounded HDL verification using explicitly resolved Icarus executables.

No native process starts during import or RTL generation. On Windows the
runner bounds aggregate process-tree memory with a Windows Job object.
"""
from __future__ import annotations
from datetime import datetime, timezone
from copy import deepcopy
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import time
from .rtl import generate_rtl
from .protocol import encode_request, frame
from .register_spec import STATUS_CODES
from metaclaw_core import yaml_io


class CampaignExecution:
    """Explicit adapter to the application's existing admitted worker service.

    Callbacks are trusted composition dependencies, not wire-supplied policy.
    The solver-side CLI supplies the canonical authority resolver and owned
    runner. Core also checks the resolved deadline against the persisted ledger;
    no boolean argument can remove the legacy timeout.
    """
    def __init__(self, ledger, *, authority_ref, case_prefix, resolve_execution, run_command):
        if (not isinstance(authority_ref,str) or not authority_ref.strip()
                or not isinstance(case_prefix,str) or not case_prefix.strip()
                or not callable(resolve_execution) or not callable(run_command)):
            raise ValueError('Explicit campaign authority, case and execution adapter required')
        self.ledger=ledger;self.authority_ref=authority_ref;self.case_prefix=case_prefix
        self.resolve_execution=resolve_execution;self.run_command=run_command

    def policy(self):
        saved=self.ledger.effective_execution_policy()
        resolved=self.resolve_execution(self.ledger,self.authority_ref,'software',120)
        expected=dict(policy_id=saved['policy_id'],authority_ref=saved['authority_ref'],
            deadline={'mode':'unbounded'},timeout_seconds=None,requested_timeout_seconds=120)
        if (not isinstance(saved.get('policy_id'),str) or not saved['policy_id']
                or 'software' not in saved.get('scope',{}).get('families',[])
                or saved.get('limits')!={key:{'mode':'unbounded'} for key in
                    ('per_job_seconds','aggregate_seconds','family_attempts')}
                or resolved!=expected):
            raise ValueError('Persisted admitted completion execution policy required')
        return deepcopy(resolved)

    def execute(self,args,root,name,env,*,cancel_check=None):
        policy=self.policy();job=root/'executions'/name
        # Only PATH additions are needed for the portable HDL child binaries.
        # The canonical runner supplies its reviewed OS environment; never
        # re-inherit provider credentials through the legacy env dictionary.
        try:
            result=self.run_command(self.ledger,authority_ref=self.authority_ref,
                family='software',case=self.case_prefix+':'+name,
                command=[str(a) for a in args],job_dir=job,timeout_seconds=120,
                memory_bytes=1024**3,operation='preparation' if name=='synthesis' else 'regression',
                subject='control_mapping',env={'PATH':env.get('PATH','')},
                cancelled=cancel_check if cancel_check is not None else (lambda:False))
            if (result.get('status')!='PROCESS_COMPLETED' or type(result.get('exit_code')) is not int
                    or result['exit_code']!=0 or result.get('execution_policy')!=policy
                    or result.get('command')!=[str(a) for a in args] or result.get('cwd')!=str(job)
                    or result.get('ledger_receipt',{}).get('worker_completion_status')!='stopped'):
                raise ValueError('Controller stage lacks a completed policy-bound owned-worker receipt')
            return result
        finally:
            # Preserve the actual central receipt (including failures/unknown
            # cleanup) as the authority. Compatibility logs are exact copies.
            for source,destination in [('stdout.log',f'{name}.stdout.log'),
                                       ('stderr.log',f'{name}.stderr.log'),
                                       ('execution.yaml',f'{name}.receipt.yaml')]:
                if (job/source).is_file():shutil.copyfile(job/source,root/destination)


def _budget(execution, *, attempts=False):
    value={'wall_seconds':120,'memory_bytes':1024**3,'gpu_bytes':0}
    if attempts:value['attempts']=1
    if execution is not None:
        if not isinstance(execution,CampaignExecution):raise ValueError('Explicit campaign adapter required')
        value.update(wall_seconds=None,deadline={'mode':'unbounded'},
                     execution_policy=execution.policy(),counting='each_executable_stage_in_existing_campaign')
    return value


def _input(root,name,execution):
    return str(root/name) if execution is not None else name


class _WindowsJob:
    """Kernel-enforced memory bound and owned-child cleanup, no external package."""
    def __init__(self,process):
        class Basic(ctypes.Structure):
            _fields_=[('PerProcessUserTimeLimit',ctypes.c_longlong),('PerJobUserTimeLimit',ctypes.c_longlong),
                      ('LimitFlags',ctypes.c_ulong),('MinimumWorkingSetSize',ctypes.c_size_t),
                      ('MaximumWorkingSetSize',ctypes.c_size_t),('ActiveProcessLimit',ctypes.c_ulong),
                      ('Affinity',ctypes.c_size_t),('PriorityClass',ctypes.c_ulong),('SchedulingClass',ctypes.c_ulong)]
        class IO(ctypes.Structure):
            _fields_=[(name,ctypes.c_ulonglong) for name in ('ReadOperationCount','WriteOperationCount',
                'OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]
        class Limits(ctypes.Structure):
            _fields_=[('BasicLimitInformation',Basic),('IoInfo',IO),('ProcessMemoryLimit',ctypes.c_size_t),
                ('JobMemoryLimit',ctypes.c_size_t),('PeakProcessMemoryUsed',ctypes.c_size_t),('PeakJobMemoryUsed',ctypes.c_size_t)]
        self.kind=Limits;self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p]
        self.kernel.CreateJobObjectW.restype=ctypes.c_void_p
        self.kernel.SetInformationJobObject.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_ulong]
        self.kernel.AssignProcessToJobObject.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
        self.kernel.QueryInformationJobObject.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_void_p]
        self.kernel.CloseHandle.argtypes=[ctypes.c_void_p]
        self.handle=self.kernel.CreateJobObjectW(None,None)
        if not self.handle:raise OSError(ctypes.get_last_error(),'CreateJobObject failed')
        data=Limits();data.BasicLimitInformation.LimitFlags=0x2000|0x200 # kill on close, aggregate job memory
        data.JobMemoryLimit=1024**3
        if not self.kernel.SetInformationJobObject(self.handle,9,ctypes.byref(data),ctypes.sizeof(data)):
            self.close();raise OSError(ctypes.get_last_error(),'SetInformationJobObject failed')
        if not self.kernel.AssignProcessToJobObject(self.handle,int(process._handle)):
            self.close();raise OSError(ctypes.get_last_error(),'AssignProcessToJobObject failed')
        resume=ctypes.WinDLL('ntdll').NtResumeProcess
        resume.argtypes=[ctypes.c_void_p];resume.restype=ctypes.c_long
        if resume(int(process._handle))<0:
            self.close();raise OSError('Could not resume owned bounded process')

    def peak(self):
        data=self.kind()
        if not self.kernel.QueryInformationJobObject(self.handle,9,ctypes.byref(data),ctypes.sizeof(data),None):
            raise OSError(ctypes.get_last_error(),'Cannot query job memory')
        return data.PeakJobMemoryUsed

    def close(self):
        if self.handle:self.kernel.CloseHandle(self.handle);self.handle=None


def generate_testbench():
    replacements={'@@ACK1@@':frame(STATUS_CODES['OK'],0x10,1).hex(),
                  '@@CRC_FAIL@@':frame(STATUS_CODES['BAD_CRC'],0,0).hex(),
                  '@@LEN_FAIL@@':frame(STATUS_CODES['BAD_LENGTH'],0,0).hex(),
                  '@@RESERVED@@':frame(STATUS_CODES['RESERVED_BITS'],0x12,0).hex(),
                  '@@BUSY@@':frame(STATUS_CODES['BUSY'],0x10,0).hex(),
                  '@@ACTIVE1@@':frame(STATUS_CODES['OK'],0x11,1).hex(),
                  '@@RESERVED_WRITE@@':encode_request('WRITE',0x12,2).hex(),
                  '@@BADCRC@@':(int.from_bytes(encode_request('WRITE',0x10,0xffff),'big')^1).to_bytes(5,'big').hex()}
    text=_BENCH
    for key,value in replacements.items(): text=text.replace(key,value)
    return text


def _rss(process):
    if os.name!='nt':
        status=Path(f'/proc/{process.pid}/status')
        if not status.exists(): return 0
        rows=status.read_text().splitlines()
        return next((int(r.split()[1])*1024 for r in rows if r.startswith('VmRSS:')),0)
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),
            ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
            ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
            ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
            ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
    values=Counters(); values.cb=ctypes.sizeof(values)
    query=ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    query.restype=ctypes.c_int
    if not query(int(process._handle),ctypes.byref(values),values.cb):
        if process.poll() is not None:return 0
        raise OSError('Cannot measure owned HDL process memory')
    return values.PeakWorkingSetSize


def _execute(args,root,name,env,deadline,*,cancel_check=None,execution=None):
    if execution is not None:
        return execution.execute(args,root,name,env,cancel_check=cancel_check)
    peak=0;start=time.monotonic();failure=None
    with (root/f'{name}.stdout.log').open('wb') as out,(root/f'{name}.stderr.log').open('wb') as err:
        p=subprocess.Popen(args,cwd=root,env=env,stdout=out,stderr=err,
                           creationflags=(subprocess.CREATE_NO_WINDOW|0x4) if os.name=='nt' else 0)
        job=None
        try:
            if os.name=='nt':job=_WindowsJob(p)
            while p.poll() is None:
                peak=max(peak,job.peak() if job else _rss(p))
                if peak>1024**3:raise MemoryError('HDL process exceeds 1 GiB memory ceiling')
                if time.monotonic()>deadline:raise TimeoutError('HDL verification exceeds 120 second aggregate ceiling')
                if cancel_check and cancel_check():raise InterruptedError('HDL verification cancelled')
                time.sleep(.01)
        except BaseException as exc:
            failure=exc
            if job is not None:
                job.close()
            elif os.name=='nt':
                # Only this runner's owned process tree, never a name-wide kill.
                subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True,timeout=5,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:p.kill()
            p.wait(timeout=5)
        finally:
            if job is not None and job.handle:
                peak=max(peak,job.peak());job.close()
    result={'command':[str(a) for a in args],'exit_code':p.returncode,'peak_rss_bytes':peak,
            'elapsed_seconds':time.monotonic()-start}
    if failure is not None:result['failure']={'type':type(failure).__name__,'message':str(failure)}
    yaml_io.write_yaml(root/f'{name}.receipt.yaml',result)
    if failure is not None:raise failure
    if p.returncode:raise RuntimeError(f'HDL {name} failed (exit {p.returncode}): {root / (name+".stderr.log")}')
    return result


def synthesize(output, *, tools_directory, liberty_file, cancel_check=None, execution=None):
    """One bounded synthesis/map attempt. No automatic retry or signoff claim."""
    import json
    tools=Path(tools_directory).resolve();library=Path(liberty_file).resolve();root=Path(output).resolve()
    exe=tools/('yosys.exe' if os.name=='nt' else 'yosys')
    if not exe.is_file() or not library.is_file():raise FileNotFoundError('Yosys and exact process liberty required')
    budget=_budget(execution,attempts=True)
    root.mkdir(parents=True,exist_ok=False)
    (root/'rfic_phase_control.v').write_text(generate_rtl(core_only=True),encoding='utf-8')
    shutil.copyfile(library,root/'technology.lib')
    script='\n'.join(['read_verilog rfic_phase_control.v','hierarchy -check -top rfic_phase_control',
        'synth -top rfic_phase_control', 'dfflibmap -liberty technology.lib','abc -liberty technology.lib',
        'clean','read_liberty -lib -ignore_miss_func technology.lib',
        'stat -liberty technology.lib','check -assert','write_json mapped.json',
        'write_verilog -noattr mapped.v',''])
    if execution is not None:
        for filename in ('rfic_phase_control.v','technology.lib','mapped.json','mapped.v'):
            # Yosys' script grammar accepts quoted forward-slash paths. JSON
            # quoting prevents whitespace or quote characters altering commands.
            script=script.replace(filename,json.dumps((root/filename).as_posix()))
    (root/'synthesis.ys').write_text(script,encoding='utf-8')
    env=dict(os.environ);env['PATH']=os.pathsep.join([str(tools),str(tools.parent/'lib'),env.get('PATH','')])
    report={'schema':'metahz.rfic-control-synthesis/1','status':'running',
        'created_at':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'budget':budget,
        'liberty_source':str(library),'physical_qualified':False,'place_route':'not_run','static_timing':'not_run',
        'pad_boundary':'MISO_DATA and MISO_OE; actual tri-state pad is unresolved'}
    try:
        report['execution']=_execute([str(exe),'-s',_input(root,'synthesis.ys',execution)],root,'synthesis',env,
            None if execution is not None else time.monotonic()+120,cancel_check=cancel_check,execution=execution)
        data=json.loads((root/'mapped.json').read_text(encoding='utf-8'))
        counts={}
        for cell in data['modules']['rfic_phase_control']['cells'].values():
            counts[cell['type']]=counts.get(cell['type'],0)+1
        report['cell_counts']=counts
        report['mapped_process_cells']=sum(n for name,n in counts.items() if name.startswith('sg13g2_'))
        report['unmapped_cell_types']=[name for name in counts if not name.startswith('sg13g2_')]
        log=(root/'synthesis.stdout.log').read_text(encoding='utf-8',errors='replace')
        if 'Found and reported 0 problems.' not in log or 'Warning: Wire ' in log:
            raise ValueError('Mapped netlist structural check was not clean')
        report['status']='mapped' if not report['unmapped_cell_types'] else 'partial_mapping'
        report['limitations']=['Mapped cell counts are not placed area or timing closure',
            'Pad/ESD/level-shifter and RF switch physical loading are unbound',
            'No place/route, extracted interconnect, static timing or fabrication qualification']
    except BaseException as exc:
        report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}';raise
    finally:yaml_io.write_yaml(root/'synthesis.yaml',report)
    return report


def verify(output, *, tools_directory, cancel_check=None, execution=None):
    tools=Path(tools_directory).resolve(); root=Path(output).resolve()
    executables={name:tools/(name+('.exe' if os.name=='nt' else '')) for name in ('iverilog','vvp')}
    if any(not p.is_file() for p in executables.values()):
        raise FileNotFoundError('Explicit Icarus iverilog/vvp executable directory required')
    budget=_budget(execution)
    root.mkdir(parents=True,exist_ok=False)
    (root/'rfic_phase_control.v').write_text(generate_rtl(),encoding='utf-8')
    (root/'control_tb.v').write_text(generate_testbench(),encoding='utf-8')
    env=dict(os.environ)
    # Official portable Windows environment adds both bin and lib (child ivl
    # executables need the DLLs in lib). This affects only owned subprocesses.
    env['PATH']=os.pathsep.join([str(tools),str(tools.parent/'lib'),env.get('PATH','')])
    result={'schema':'metahz.rfic-control-hdl-verification/1',
        'created_at':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'budget':budget,
        'evidence_domain':'analytical','physical_qualified':False,'static_timing_analysis':'not_run',
        'operations':[],'status':'running'}
    deadline=None if execution is not None else time.monotonic()+120
    try:
        result['operations'].append(_execute([str(executables['iverilog']),'-V'],root,'version',env,deadline,cancel_check=cancel_check,execution=execution))
        # Sweep the asynchronous relationship to the 25 ns control clock.
        for offset in (1,7,13,19,24):
            result['operations'].append(_execute([str(executables['iverilog']),'-g2012','-s','control_tb',
                f'-Pcontrol_tb.OFFSET={offset}','-o',_input(root,f'control-{offset}.vvp',execution),
                _input(root,'rfic_phase_control.v',execution),_input(root,'control_tb.v',execution)],
                root,f'compile-{offset}',env,deadline,cancel_check=cancel_check,execution=execution))
            result['operations'].append(_execute([str(executables['vvp']),_input(root,f'control-{offset}.vvp',execution)],root,
                f'simulate-{offset}',env,deadline,cancel_check=cancel_check,execution=execution))
            log=(root/f'simulate-{offset}.stdout.log').read_text()
            if 'CONTROL_RTL_PASS' not in log:raise RuntimeError('HDL testbench did not finish its assertion sequence')
        result['status']='passed';result['clock_offsets_ns']=[1,7,13,19,24]
    except BaseException as exc:
        result['status']='failed';result['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        yaml_io.write_yaml(root/'verification.yaml',result)
    return result


def verify_mapped(output, *, tools_directory, mapped_netlist, cell_verilog, cell_udp, cancel_check=None, execution=None):
    """One admitted mapped-cell functional run, explicitly zero-delay, no STA."""
    root=Path(output).resolve();tools=Path(tools_directory).resolve()
    inputs={'mapped.v':Path(mapped_netlist),'cells.v':Path(cell_verilog),'udp.v':Path(cell_udp)}
    if not all(p.is_file() for p in inputs.values()):raise FileNotFoundError('All mapped cell views required')
    budget=_budget(execution,attempts=True)
    root.mkdir(parents=True,exist_ok=False)
    for name,path in inputs.items():shutil.copyfile(path,root/name)
    bench=_GATE_BENCH
    bench=bench.replace('@@TRANSFER@@',_BENCH.split('task transfer;')[1].split('initial begin')[0])
    (root/'mapped_tb.v').write_text(bench,encoding='utf-8')
    env=dict(os.environ);env['PATH']=os.pathsep.join([str(tools),str(tools.parent/'lib'),env.get('PATH','')])
    suffix='.exe' if os.name=='nt' else ''
    result={'schema':'metahz.rfic-control-mapped-verification/1','status':'running',
        'created_at':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'budget':budget,
        'timing':'zero-delay cell functional simulation; no SDF or STA',
        'pad':'testbench behavioral tri-state only; physical pad unresolved','operations':[]}
    deadline=None if execution is not None else time.monotonic()+120
    try:
        result['operations'].append(_execute([str(tools/('iverilog'+suffix)),'-g2012','-s','mapped_tb',
            '-o',*[_input(root,name,execution) for name in ('mapped.vvp','udp.v','cells.v','mapped.v','mapped_tb.v')]],
            root,'compile',env,deadline,cancel_check=cancel_check,execution=execution))
        result['operations'].append(_execute([str(tools/('vvp'+suffix)),_input(root,'mapped.vvp',execution)],root,'simulate',env,deadline,cancel_check=cancel_check,execution=execution))
        if 'CONTROL_MAPPED_PASS' not in (root/'simulate.stdout.log').read_text():raise ValueError('Mapped assertions incomplete')
        result['status']='passed'
    except BaseException as exc:
        result['status']='failed';result['error']=f'{type(exc).__name__}: {exc}';raise
    finally:yaml_io.write_yaml(root/'verification.yaml',result)
    return result


_GATE_BENCH=r'''`timescale 1ns/1ps
module mapped_tb;
reg clk=0,reset_n=0,cs_n=1,sclk=0,mosi=0,hw_mute=0,fault_in=0;
wire miso,miso_data,miso_oe,rf_enable,busy;
wire [15:0] sel,sel_n;
reg [39:0] received;
always #12.5 clk=~clk;
assign miso=miso_oe ? miso_data : 1'bz;
rfic_phase_control dut(.CTRL_CLK(clk),.RESET_N(reset_n),.CS_N(cs_n),.SCLK(sclk),.MOSI(mosi),
 .HW_MUTE(hw_mute),.FAULT_IN(fault_in),.MISO_DATA(miso_data),.MISO_OE(miso_oe),
 .phase_sel(sel),.phase_sel_n(sel_n),.rf_enable(rf_enable),.busy(busy));
task transfer;@@TRANSFER@@
initial begin
 #114;reset_n=1;#1000;
 if(rf_enable!==0 || sel!==0 || sel_n!==16'hffff || miso!==1'bz) $fatal(1,"mapped reset/pad boundary");
 transfer(40'h0210000189,40,250);nop;
 if(received!==40'h00100001a5 || sel!==0) $fatal(1,"mapped shadow response");
 transfer(40'h021200015f,40,250);transfer(40'h030000003a,40,250);#2000;
 if(sel!==1 || sel_n!==16'hfffe || rf_enable!==1 || busy!==0) $fatal(1,"mapped first atomic update");
 transfer(40'h01110000df,40,250);nop;
 if(received!==40'h00110001ce) $fatal(1,"mapped active readback");
 transfer(40'h0210800038,40,250);transfer(40'h030000003a,40,250);#2000;
 if(sel!==16'h8000 || sel_n!==16'h7fff || !rf_enable) $fatal(1,"mapped ch15 order");
 hw_mute=1;#1;if(rf_enable) $fatal(1,"mapped raw hardware mute");hw_mute=0;
 fault_in=1;#100;
 if(rf_enable || sel!==0 || sel_n!==0) $fatal(1,"mapped external fault");
 reset_n=0;#100;fault_in=0;reset_n=1;#1000;
 if(rf_enable || sel!==0 || sel_n!==16'hffff) $fatal(1,"mapped reset recovery");
 $display("CONTROL_MAPPED_PASS");$finish;
end
initial begin #1000000;$fatal(1,"mapped testbench deadline");end
endmodule
'''


_BENCH=r'''`timescale 1ns/1ps
module control_tb;
parameter integer OFFSET=1;
reg clk=0,reset_n=0,cs_n=1,sclk=0,mosi=0,hw_mute=0,fault_in=0;
wire miso,miso_oe,rf_enable,busy;
wire [15:0] sel,sel_n;
reg [39:0] received;
integer n;
always #12.5 clk=~clk;
rfic_phase_control #(.MUTE_TICKS(5000),.BREAK_TICKS(4),.SETTLE_TICKS(8)) dut(
 .CTRL_CLK(clk),.RESET_N(reset_n),.CS_N(cs_n),.SCLK(sclk),.MOSI(mosi),.HW_MUTE(hw_mute),
 .FAULT_IN(fault_in),.MISO(miso),.MISO_OE(miso_oe),.phase_sel(sel),.phase_sel_n(sel_n),.rf_enable(rf_enable),.busy(busy));
task transfer;
 input [39:0] data;
 input integer bits;
 input integer half_period;
 integer i;
 begin
  cs_n=0; #(200);received=0;
  for(i=bits-1;i>=0;i=i-1) begin
   mosi=(i<40) ? data[i] : 1'b0;
   #(half_period); sclk=1; #1;
   received={received[38:0],miso};
   #(half_period-1);sclk=0;
  end
  #200;cs_n=1;#300;
 end
endtask
task nop;
 begin transfer(40'h0000000000,40,250);end
endtask
initial begin
 #OFFSET;#101;reset_n=1;#1000;
 if(rf_enable!==0 || sel!==0 || sel_n!==16'hffff) $fatal(1,"reset state");
 if(miso!==1'bz || miso_oe!==0) $fatal(1,"idle MISO tri-state");
 transfer(40'h0210000189,40,250);nop;
 if(received!==40'h@@ACK1@@ || dut.phase_active!==0) $fatal(1,"shadow write/read pipeline");
 transfer(40'h@@BADCRC@@,40,250);nop;
 if(received!==40'h@@CRC_FAIL@@ || dut.phase_shadow!==1) $fatal(1,"CRC corruption mutated shadow");
 transfer(40'h0210800038,39,250);nop;
 if(received!==40'h@@LEN_FAIL@@ || dut.phase_shadow!==1) $fatal(1,"short frame");
 transfer(40'h0210800038,41,250);nop;
 if(received!==40'h@@LEN_FAIL@@ || dut.phase_shadow!==1) $fatal(1,"overlong frame");
 transfer(40'h@@RESERVED_WRITE@@,40,250);nop;
 if(received!==40'h@@RESERVED@@ || dut.control_shadow!==0) $fatal(1,"reserved bits");
 transfer(40'h021200015f,40,250);
 transfer(40'h030000003a,40,250);
 if(!busy || rf_enable) $fatal(1,"commit not muted/busy");
 transfer(40'h0210800038,40,250);nop;
 if(received!==40'h@@BUSY@@ || dut.phase_shadow!==1) $fatal(1,"busy write");
 #150000;
 if(dut.phase_active!==1 || sel!==1 || sel_n!==16'hfffe || !rf_enable || dut.commit_sequence!==1)
  $fatal(1,"atomic commit failed");
 transfer(40'h01110000df,40,250);nop;
 if(received!==40'h@@ACTIVE1@@) $fatal(1,"active readback pipeline");
 hw_mute=1;#1;if(rf_enable) $fatal(1,"hardware mute latency");hw_mute=0;
 transfer(40'h0210800038,40,250);transfer(40'h030000003a,40,250);#150000;
 if(dut.phase_active!==16'h8000 || sel!==16'h8000 || sel_n!==16'h7fff) $fatal(1,"channel 15 order");
 // Deliberately violate the documented oversampling envelope. No shadow mutation permitted.
 transfer(40'h0210000189,40,20);nop;
 if(dut.phase_shadow!==16'h8000 || received[39:32]===0) $fatal(1,"fast SPI accepted");
 fault_in=1;#100;
 if(rf_enable || sel!==0 || sel_n!==0 || dut.fault_flags[0]!==1) $fatal(1,"fault priority");
 fault_in=0;reset_n=0;#100;reset_n=1;#1000;
 if(dut.phase_active!==0 || dut.commit_sequence!==0 || rf_enable) $fatal(1,"reset recovery");
 $display("CONTROL_RTL_PASS offset=%0d",OFFSET);$finish;
end
initial begin #3000000;$fatal(1,"testbench deadline");end
endmodule
'''
