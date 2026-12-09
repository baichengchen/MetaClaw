"""Read-only readiness of the process's actual standard-cell views.

File availability is not synthesis, physical placement or timing evidence.
Local paths are caller supplied; the portable source identity is retained.
"""
from pathlib import Path
import re


def inspect_standard_cells(pdk_root):
    root=Path(pdk_root).resolve()
    library=root/'ihp-sg13g2/libs.ref/sg13g2_stdcell'
    paths={'verilog':'verilog/sg13g2_stdcell.v','udp':'verilog/sg13g2_udp.v',
           'spice':'spice/sg13g2_stdcell.spice','nominal_liberty':'lib/sg13g2_stdcell_typ_1p20V_25C.lib'}
    presence={key:(library/relative).is_file() for key,relative in paths.items()}
    modules=[];liberty=None
    if presence['verilog']:
        file=library/paths['verilog']
        if file.stat().st_size>16*1024**2:raise ValueError('Cell library exceeds bounded reader size')
        modules=sorted(re.findall(r'^module\s+(\w+)\s*\(',file.read_text(encoding='utf-8'),re.M))
    if presence['nominal_liberty']:
        text=(library/paths['nominal_liberty']).read_text(encoding='utf-8')
        liberty={key:(re.search(pattern,text).group(1) if re.search(pattern,text) else None)
            for key,pattern in {'name':r'library\s*\(([^)]+)\)',
                'revision':r'revision\s*:\s*"([^\"]+)"','time_unit':r'time_unit\s*:\s*"([^\"]+)"',
                'voltage_unit':r'voltage_unit\s*:\s*"([^\"]+)"'}.items()}
    required=['sg13g2_dfrbp_1','sg13g2_dfrbpq_1','sg13g2_inv_1','sg13g2_buf_1','sg13g2_mux2_1']
    return {'schema':'metahz.rfic-control-library-readiness/1',
        'source_repository':'https://github.com/IHP-GmbH/IHP-Open-PDK',
        'source_identity':'Same pinned IHP checkout used by the RFIC technology manifest; revision unchanged',
        'relative_root':'ihp-sg13g2/libs.ref/sg13g2_stdcell','files':paths,'presence':presence,
        'physical_views':{name:sorted(p.name for p in (library/name).glob('*') if p.is_file()) for name in ('gds','lef')},
        'corner_libraries':sorted(p.name for p in (library/'lib').glob('*.lib')),
        'nominal_liberty':liberty,'module_count':len(modules),
        'needed_primitives':{name:name in modules for name in required},
        'status':'views_available_unmapped' if all(presence.values()) else 'missing_required_views',
        'synthesis':'not_run','place_route':'not_run','static_timing':'not_run','fabrication_ready':False,
        'limitations':['RTL cells are not yet mapped to this library','Pad/ESD/level-shifter choices unresolved',
                       'Open PDK preview is not a fabrication signoff']}
