"""Reproducible protocol records and explicitly simulated control transactions."""
import argparse
from metaclaw_core import yaml_io
from . import (register_map, control_interface_spec, encode_request,
               SimulatedTarget, PhaseArrayHost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('register-map', 'interface', 'simulate-apply'):
        p = sub.add_parser(name)
        p.add_argument('--architecture', required=True, choices=['monolithic_on_die', 'single_die_aip'])
        p.add_argument('--design-revision-id', required=True)
        p.add_argument('--out')
        if name == 'simulate-apply':
            p.add_argument('--word', required=True, type=lambda s: int(s, 0))
            p.add_argument('--rf-enable', action='store_true')
    p = sub.add_parser('frame')
    p.add_argument('--op', required=True)
    p.add_argument('--address', default=0, type=lambda s: int(s, 0))
    p.add_argument('--data', default=0, type=lambda s: int(s, 0))
    p=sub.add_parser('rtl')
    p.add_argument('--out',required=True)
    p=sub.add_parser('verify-rtl')
    p.add_argument('--out',required=True)
    p.add_argument('--tools-directory',required=True)
    p=sub.add_parser('synthesize')
    p.add_argument('--out',required=True)
    p.add_argument('--tools-directory',required=True)
    p.add_argument('--liberty-file',required=True)
    p=sub.add_parser('verify-mapped')
    for name in ('out','tools-directory','mapped-netlist','cell-verilog','cell-udp'):
        p.add_argument('--'+name,required=True)
    p=sub.add_parser('place')
    for name in ('out','mapped-json','cell-lef','design-revision-id','architecture'):
        p.add_argument('--'+name,required=True)
    p=sub.add_parser('library')
    p.add_argument('--pdk-root',required=True)
    p.add_argument('--out',required=True)
    args = parser.parse_args()
    if args.command=='rtl':
        from pathlib import Path
        from .rtl import generate_rtl
        with Path(args.out).open('x',encoding='utf-8') as stream:stream.write(generate_rtl())
        return 0
    if args.command=='verify-rtl':
        from .verification import verify
        verify(args.out,tools_directory=args.tools_directory)
        return 0
    if args.command=='library':
        from .library import inspect_standard_cells
        yaml_io.write_yaml(args.out,inspect_standard_cells(args.pdk_root))
        return 0
    if args.command=='synthesize':
        from .verification import synthesize
        synthesize(args.out,tools_directory=args.tools_directory,liberty_file=args.liberty_file)
        return 0
    if args.command=='verify-mapped':
        from .verification import verify_mapped
        verify_mapped(args.out,tools_directory=args.tools_directory,mapped_netlist=args.mapped_netlist,
                      cell_verilog=args.cell_verilog,cell_udp=args.cell_udp)
        return 0
    if args.command=='place':
        from .physical import place
        place(args.mapped_json,args.cell_lef,args.out,design_revision_id=args.design_revision_id,architecture=args.architecture)
        return 0
    if args.command == 'frame':
        print(encode_request(args.op, args.address, args.data).hex(' '))
        return 0
    if args.command == 'register-map':
        result = register_map(args.design_revision_id, args.architecture)
    else:
        result = control_interface_spec(args.design_revision_id, args.architecture)
        if args.command == 'simulate-apply':
            target = SimulatedTarget()
            host = PhaseArrayHost(target, progress=target.tick)
            result = {'interface': result, 'transaction': host.apply(args.word,
                rf_enable=args.rf_enable, request_id='cli-first-commit'), 'trace': host.trace}
    if args.out:
        yaml_io.write_yaml(args.out, result)
    else:
        print(yaml_io.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
