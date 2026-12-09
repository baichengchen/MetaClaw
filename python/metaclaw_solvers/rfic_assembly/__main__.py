"""Retained-component analysis only; never launches a native solver."""
import argparse
from pathlib import Path
from metaclaw_core import yaml_io
from .partial import native_partial


def main(argv=None):
    parser=argparse.ArgumentParser(description='RFIC assembly retained-model numerical analysis')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('native-partial')
    p.add_argument('--amplifier',required=True)
    p.add_argument('--phase-zero',required=True)
    p.add_argument('--phase-one',required=True)
    p.add_argument('--word',type=lambda v:int(v,0),default=0)
    p.add_argument('--available-power-w',type=float,default=1e-6)
    p.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    output=Path(args.output)
    if output.exists():
        parser.error('Output already exists; preserve retained evidence by choosing a new path')
    result=native_partial(args.amplifier,args.phase_zero,args.phase_one,word=args.word,
                          available_power_w=args.available_power_w)
    output.parent.mkdir(parents=True,exist_ok=True)
    yaml_io.write_yaml(output,result,max_bytes=16*1024*1024)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
