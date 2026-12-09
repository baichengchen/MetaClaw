"""Reproducible source preparation only. There is no native execution verb."""
import argparse
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import create_project
from .preparation import lower_aperture,plan_basis_exports


def main(argv=None):
    p=argparse.ArgumentParser(description='Prepare finite RFIC aperture geometry and complex field export contract; no launch')
    p.add_argument('--project',help='Existing canonical project YAML; omitted creates labeled educational on-die source')
    p.add_argument('--created-at',required=True)
    p.add_argument('--channels',choices=['one','pair','full'],default='full')
    p.add_argument('--theta-count',type=int,default=16)
    p.add_argument('--phi-count',type=int,default=32)
    p.add_argument('--output',required=True)
    args=p.parse_args(argv);output=Path(args.output)
    if output.exists():p.error('Output exists; preserve source checkpoint with a new destination')
    project=yaml_io.read_yaml(args.project) if args.project else create_project()
    channels={'one':[0],'pair':[0,1],'full':list(range(16))}[args.channels]
    source=lower_aperture(project,created_at=args.created_at,channel_indices=channels)
    plan=plan_basis_exports(source,frequency_hz=[60e9],theta_count=args.theta_count,phi_count=args.phi_count)
    output.parent.mkdir(parents=True,exist_ok=True)
    yaml_io.write_yaml(output,{'schema':'metahz.rfdesign-hfss-preparation/v1','source':source,'export_plan':plan},max_bytes=16*1024*1024)
    return 0


if __name__=='__main__':raise SystemExit(main())
