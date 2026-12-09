"""Prototype of the parts3d classification rules (the Rust crate implements the same table).

Input: census.jsonl. Output: per-family counts, cumulative coverage in family order, unclassified names,
and classified.jsonl (the census row plus family, kind, confidence, rule).

Order of evidence: (1) no-body names, (2) footprint name tokens (KiCad and IPC-7351 names), (3) the first
model file's name (same token rules), (4) pad geometry, (5) box.
"""
import collections
import json
import re
import sys

# Family order = coverage order reported in DESIGN.md.
FAMILIES = [
    'chip', 'nobody', 'sot', 'gullwing2', 'nolead', 'chip_led', 'molded_diode', 'pin_header', 'axial',
    'radial_disc', 'elec_can', 'qfp', 'bga', 'crystal', 'power_inductor', 'shell_connector',
    'coax', 'ffc', 'terminal_block', 'switch', 'dip', 'to_tht', 'dpak', 'tantalum', 'trimmer',
    'housing_connector', 'box',
]

NOBODY_LIB = {'MountingHole', 'TestPoint', 'Fiducial', 'Jumper', 'NetTie', 'Logos', 'OSHW', 'Symbol',
              'kibuzzard'}
NOBODY_NAME = re.compile(r'^(MountingHole|MTG\d|TestPoint|TP|Fiducial|FIDUCIAL|SolderJumper|NetTie|StitchingVia|'
                         r'kibuzzard|LOGO|Logo|LordsBoardsLogo|OSHW|KiCad-Logo|Mech|Tag|POLY|Spacer|BOSSARD|'
                         r'Bus|sim\d)', re.I)

CHIP_IMPERIAL = {'01005', '0201', '0402', '0603', '0805', '1008', '1206', '1210', '1806', '1812', '2010',
                 '2512', '2220', '2225', '0612', '1218', '2816', '3920'}


class CI(str):
    """Case-insensitive token (membership tests against the tables ignore case)."""

    def __eq__(self, o):
        return isinstance(o, str) and self.upper() == o.upper()

    def __hash__(self):
        return hash(self.upper())


def tokens(name):
    return [t for t in re.split(r'[_\-\s.,]+', name) if t]


def classify_name(name):
    """Returns (family, kind, rule) or None. `name` is the footprint name without nickname, or a model stem."""
    n = name
    u = n.upper()
    t = tokens(n)
    t0 = CI(t[0]) if t else CI('')
    # IPC-7351 names
    m = re.match(r'^(RES|CAP|IND|LED|DIO|FUS)C(\d{4})X(\d+)', u)
    if m:
        kind = {'RES': 'resistor', 'CAP': 'capacitor', 'IND': 'inductor', 'LED': 'led', 'DIO': 'diode',
                'FUS': 'fuse'}[m.group(1)]
        return ('chip_led' if kind == 'led' else 'chip', kind, 'ipc-chip')
    if re.match(r'^(CAP|RES|IND)M', u):
        return ('chip', 'melf', 'ipc-melf')
    if re.match(r'^CAPAE', u) or re.match(r'^CAPPRD', u):
        return ('elec_can', 'smd' if u.startswith('CAPAE') else 'radial', 'ipc-can')
    if re.match(r'^CAPPRB', u) or re.match(r'^CAPRR', u):
        return ('radial_disc', 'ceramic', 'ipc-radial')
    if re.match(r'^(SODFL|SOD|SOD\d)', u) and 'X' in u:
        return ('molded_diode', 'sod', 'ipc-sod')
    if re.match(r'^SOT\d+P\d+X\d+', u) or re.match(r'^SOT23', u) or t0 in ('SOT23EBC',):
        return ('sot', 'sot23', 'ipc-sot')
    if re.match(r'^SOT\d+P', u) and '223' in u:
        return ('dpak', 'sot223', 'ipc-sot223')
    if re.match(r'^(SOIC|SOP|SSOP|TSSOP|MSOP|TSOP)\d+P\d+X\d+', u):
        return ('gullwing2', 'so', 'ipc-so')
    if re.match(r'^(QFP|LQFP|TQFP|PQFP)\d+P', u):
        return ('qfp', 'qfp', 'ipc-qfp')
    if re.match(r'^(QFN|DFN|SON|USON|VSON|WSON|XSON|UQFN|VQFN|WQFN|PQFN|LGA)\d+P', u):
        return ('nolead', 'qfn', 'ipc-nolead')
    if re.match(r'^BGA\d+C\d+P', u) or re.match(r'^BGA\d+', u):
        return ('bga', 'bga', 'ipc-bga')
    # KiCad library names
    if t0 in ('R', 'C', 'L', 'FB', 'FUSE', 'D') and len(t) > 1 and t[1] in CHIP_IMPERIAL:
        kind = {'R': 'resistor', 'C': 'capacitor', 'L': 'inductor', 'FB': 'bead', 'FUSE': 'fuse', 'D': 'diode'}[t0]
        return ('chip', kind, 'kicad-chip')
    m = re.match(r'^(R|C|L)(\d{4})', u)
    if m and m.group(2) in CHIP_IMPERIAL:
        kind = {'R': 'resistor', 'C': 'capacitor', 'L': 'inductor'}[m.group(1)]
        return ('chip', kind, 'short-chip')
    if t0 in CHIP_IMPERIAL or (t0.isdigit() and len(t0) == 4 and t0 in {'1005', '1608', '2012', '3216', '3225'}):
        return ('chip', 'unknown', 'bare-size')
    if t0 in ('SM0402', 'SM0603', 'SM0805', 'SM1206', 'SM1206POL', 'SM2010'):
        return ('chip', 'unknown', 'sm-chip')
    if t0 == 'LED' and len(t) > 1 and t[1] in CHIP_IMPERIAL:
        return ('chip_led', 'led', 'kicad-led')
    if t0 == 'LED' and len(t) > 1 and re.match(r'^D\d', t[1]):
        return ('axial' if False else 'radial_disc', 'led_tht', 'kicad-led-tht')
    if t0 in ('CP',) and len(t) > 1 and t[1] in ('Elec', 'Radial', 'Axial'):
        if t[1] == 'Axial':
            return ('axial', 'elec', 'kicad-cp-axial')
        return ('elec_can', 'smd' if t[1] == 'Elec' else 'radial', 'kicad-cp')
    if t0 == 'CP' and len(t) > 1 and t[1] == 'EIA':
        return ('tantalum', 'tantalum', 'kicad-tantalum')
    if t0 in ('C', 'R', 'D', 'L') and len(t) > 1 and t[1] in ('Axial',):
        return ('axial', {'C': 'capacitor', 'R': 'resistor', 'D': 'diode', 'L': 'inductor'}[t0], 'kicad-axial')
    if t0 in ('D',) and len(t) > 1 and t[1] in ('DO', 'A', 'T'):
        return ('axial', 'diode', 'kicad-diode-tht')
    if t0 in ('C',) and len(t) > 1 and t[1] in ('Disc', 'Rect', 'Radial'):
        return ('radial_disc', 'ceramic' if t[1] == 'Disc' else 'film', 'kicad-radial')
    if t0 in ('D',) and len(t) > 1 and t[1] in ('SOD', 'SMA', 'SMB', 'SMC', 'MiniMELF', 'MELF', 'PowerDI',
                                                    'SOD-123', 'SOD123'):
        return ('molded_diode', t[1].lower(), 'kicad-diode-smd')
    if t0 in ('SOD', 'SMA', 'SMB', 'SMC', 'SOD123', 'SOD323', 'SOD523', 'SOD523F'):
        return ('molded_diode', 'sod', 'diode-name')
    if t0 in ('SOT', 'TSOT', 'SC') and len(t) > 1:
        if t[1] in ('223',):
            return ('dpak', 'sot223', 'kicad-sot223')
        if t[1] in ('89',):
            return ('dpak', 'sot89', 'kicad-sot89')
        return ('sot', 'sot23', 'kicad-sot')
    if re.match(r'^(SOT|TSOT)\d', u) or u.startswith('SOT833') or u.startswith('SC70'):
        return ('sot', 'sot23', 'sot-name')
    if t0 in ('TO',) and len(t) > 1:
        if t[1] in ('252', '263', '268') or u.startswith('TO-252') or u.startswith('TO-263'):
            return ('dpak', 'dpak', 'kicad-dpak')
        return ('to_tht', t[1], 'kicad-to')
    if t0 in ('SOIC', 'SOP', 'SSOP', 'TSSOP', 'MSOP', 'TSOP', 'HTSSOP', 'VSSOP', 'QSOP', 'HSOP', 'SO'):
        return ('gullwing2', t0.lower(), 'kicad-so')
    if t0 in ('LQFP', 'TQFP', 'PQFP', 'QFP', 'HTQFP', 'VQFP'):
        return ('qfp', t0.lower(), 'kicad-qfp')
    if t0 in ('QFN', 'DFN', 'VQFN', 'WQFN', 'UQFN', 'TQFN', 'HVQFN', 'DHVQFN', 'SON', 'USON', 'VSON', 'WSON', 'XSON',
              'XDFN', 'UDFN', 'WDFN', 'TDFN', 'MLP44', 'MLF', 'LGA', 'PowerPAK', 'Vishay', 'PQFN', 'TEXAS', 'MLP',
              'Diodes', 'Infineon', 'DirectFET', 'LFCSP', 'TPS127', 'DFN2510A') or u.startswith('LFCSP'):
        if t0 in ('TEXAS', 'Vishay', 'Diodes', 'Infineon') and not any(
                k in u for k in ('QFN', 'SON', 'DFN', 'POWERPAK', 'PQFN', 'TSDSON', 'SUPERSO', 'LGA')):
            return None
        return ('nolead', t0.lower(), 'kicad-nolead')
    if t0 in ('BGA', 'TFBGA', 'LFBGA', 'FBGA', 'UFBGA', 'VFBGA', 'WLCSP', 'CSP', 'XBGA', 'FCBGA', 'DSBGA'):
        return ('bga', t0.lower(), 'kicad-bga')
    if t0 in ('Crystal', 'Oscillator', 'OSC', 'XTAL'):
        tht = 'HC49' in u or 'THT' in u or 'HC-49' in u
        return ('crystal', 'tht' if tht and 'SMD' not in u else 'smd', 'kicad-crystal')
    if t0 in ('L',) and len(t) > 1 and t[1] in ('Coilcraft', 'Bourns', 'Wuerth', 'WE', 'Taiyo', 'TDK', 'Murata',
                                              'Sumida', 'Vishay', 'Eaton', 'Laird', 'Abracon', 'Pulse', 'Sunlord',
                                              'Changjiang', 'Fastron', 'Neosid', 'Cenker', 'Ferrocore', 'Chilisin',
                                              'Kemet', 'Littelfuse', 'Texas', 'Tracopower'):
        return ('power_inductor', 'shielded', 'kicad-inductor-vendor')
    if t0 in ('IND',) or (t0 == 'L' and len(t) > 1 and re.match(r'^\d+(\.\d+)?x', t[1])):
        return ('power_inductor', 'shielded', 'inductor-name')
    if t0 in ('PinHeader', 'PinSocket', 'Pin', 'HDR', 'Header'):
        return ('pin_header', 'socket' if t0 == 'PinSocket' else 'header', 'kicad-header')
    if t0 in ('USB', 'RJ45', 'RJ', 'DSUB', 'Jack', 'BarrelJack', 'SD', 'microSD', 'HDMI', 'DisplayPort', 'SIM',
              'Conn') and t0 != 'Conn' or u.startswith('USB') or u.startswith('DSUB') or u.startswith('JACK'):
        return ('shell_connector', t0.lower(), 'kicad-shell')
    if t0 in ('SMA', 'U.FL', 'UFL', 'MMCX', 'SMB', 'BNC', 'MCX', 'IPEX') or 'U.FL' in u or 'SMA_' in u or 'subclick' in n:
        return ('coax', 'coax', 'coax-name')
    if 'FFC' in u or 'FPC' in u:
        return ('ffc', 'ffc', 'ffc-name')
    if t0 in ('TerminalBlock', 'Altech') or u.startswith('TERMINALBLOCK'):
        return ('terminal_block', 'screw', 'tb-name')
    if t0 in ('SW', 'Button', 'PB', 'Switch') or u.startswith('SW_'):
        return ('switch', 'tactile', 'switch-name')
    if t0 in ('DIP',) or u.startswith('DIP-'):
        return ('dip', 'dip', 'dip-name')
    if t0 in ('Potentiometer', 'Trimmer'):
        return ('trimmer', 'pot', 'pot-name')
    if t0 in ('JST', 'Molex', 'MOLEX', 'HARWIN', 'HIROSE', 'SAMTEC', 'TYCO', 'TE', 'CONN', 'HARTING', 'Harwin',
              'Hirose', 'Samtec', 'Connector', 'Wuerth', 'AMASS'):
        if 'U.FL' in u or 'UFL' in u:
            return ('coax', 'ufl', 'coax-vendor')
        return ('housing_connector', t0.lower(), 'vendor-connector')
    if t0 in ('PLCC',) or u.startswith('PLCC'):
        return ('qfp', 'plcc', 'plcc-name')
    if t0 in ('SOIJ',):
        return ('gullwing2', 'soij', 'kicad-so')
    if 'LED' in u and t0 in ('Duo', 'LED'):
        return ('chip_led', 'led', 'led-vendor')
    if t0 in ('Fuse',) and len(t) > 1 and t[1] in CHIP_IMPERIAL:
        return ('chip', 'fuse', 'kicad-fuse')
    return None


def edge_rows(smd):
    """2 when >= 80 % of pads sit on two parallel lines, 4 when on four lines forming a rectangle, else 0."""
    xs = collections.Counter(round(p['x'], 2) for p in smd)
    ys = collections.Counter(round(p['y'], 2) for p in smd)
    n = len(smd)
    top_x = xs.most_common(2)
    top_y = ys.most_common(2)
    if len(top_x) == 2 and top_x[0][1] + top_x[1][1] >= 0.8 * n and abs(top_x[0][0] + top_x[1][0]) < 0.05:
        return 2
    if len(top_y) == 2 and top_y[0][1] + top_y[1][1] >= 0.8 * n and abs(top_y[0][0] + top_y[1][0]) < 0.05:
        return 2
    if len(top_x) == 2 and len(top_y) == 2:
        if top_x[0][1] + top_x[1][1] + top_y[0][1] + top_y[1][1] >= 0.8 * n:
            return 4
    return 0


def pad_geometry(r):
    """Fallback by pads (footprint-local)."""
    pads = [p for p in r['pads'] if p['w'] > 0]
    smd = [p for p in pads if p['k'] == 'smd']
    th = [p for p in pads if p['k'] == 'thru_hole']
    if not pads:
        return ('nobody', 'nopads', 'geom-nopads')
    if len(smd) == 2 and not th:
        a, b = smd
        if abs(a['w'] - b['w']) < 1e-3 and abs(a['h'] - b['h']) < 1e-3 and a['s'] in ('rect', 'roundrect'):
            if (abs(a['y'] - b['y']) < 1e-3 or abs(a['x'] - b['x']) < 1e-3):
                return ('chip', 'unknown', 'geom-2pad')
    if len(pads) == 1 and pads[0]['k'] in ('smd', 'np_thru_hole', 'thru_hole') and not r['models']:
        return ('nobody', 'single', 'geom-single')
    if len(smd) >= 6 and not th:
        xs = collections.Counter(round(p['x'], 2) for p in smd)
        ys = collections.Counter(round(p['y'], 2) for p in smd)
        # two rows -> gull-wing / no-lead; four sides -> quad; grid -> bga
        circ = sum(1 for p in smd if p['s'] == 'circle')
        if circ >= 0.8 * len(smd) and len(xs) >= 3 and len(ys) >= 3:
            return ('bga', 'grid', 'geom-grid')
    if len(smd) >= 4 and not th:
        side = edge_rows(smd)
        if side:
            fab = r['fab'] or r['crtyd']
            beyond = False
            if fab:
                ext = max(max(abs(p['x']) + p['w'] / 2, abs(p['y']) + p['h'] / 2) for p in smd)
                beyond = ext > max(abs(fab[0]), abs(fab[1]), abs(fab[2]), abs(fab[3])) + 0.25
            if side == 2:
                return ('gullwing2' if beyond else 'nolead', 'rows2', 'geom-rows2')
            return ('qfp' if beyond else 'nolead', 'rows4', 'geom-rows4')
    if th and not smd:
        if len(th) >= 2:
            xs = collections.Counter(round(p['x'], 2) for p in th)
            ys = collections.Counter(round(p['y'], 2) for p in th)
            pitch = sorted({round(abs(a['x'] - b['x']) + abs(a['y'] - b['y']), 2) for a in th for b in th if a is not b})
            if pitch and abs(pitch[0] - 2.54) < 0.02 and (len(xs) <= 2 or len(ys) <= 2):
                return ('pin_header', 'header', 'geom-254')
    return None


def classify(r):
    lib = r['lib']
    nick, _, name = lib.rpartition(':')
    if nick in NOBODY_LIB or NOBODY_NAME.match(name):
        return ('nobody', 'named', 'name-nobody', 0.95)
    c = classify_name(name)
    if c:
        return c + (0.9,)
    for m in r['models']:
        stem = re.split(r'[/\\]', m['path'])[-1]
        stem = re.sub(r'\.(step|stp|wrl|ste)$', '', stem, flags=re.I)
        stem = stem.replace('kicad-embed://', '')
        c = classify_name(stem)
        if c:
            return c + (0.8,)
    c = pad_geometry(r)
    if c:
        return c + (0.5,)
    return ('box', 'unknown', 'fallback', 0.0)


def main():
    rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
    fam = collections.Counter()
    rule = collections.Counter()
    unk = collections.Counter()
    with open(sys.argv[2], 'w', encoding='utf-8') as o:
        for r in rows:
            f, k, ru, conf = classify(r)
            fam[f] += 1
            rule[ru] += 1
            if f == 'box':
                unk[r['lib']] += 1
            r.update(family=f, kind=k, rule=ru, conf=conf)
            o.write(json.dumps(r) + '\n')
    n = len(rows)
    print('footprints', n)
    order = sorted([f for f in fam if f != 'box'], key=lambda f: -fam[f]) + ['box']
    cum = 0
    print('| # | family | parts | cumulative | % |')
    for i, f in enumerate(order, 1):
        if f != 'box':
            cum += fam[f]
        print(f'| {i} | {f} | {fam[f]} | {cum if f != "box" else "-"} | {100 * cum / n:.1f} |')
    print('\nrules', rule.most_common())
    print('\nunclassified', sum(unk.values()), 'distinct', len(unk))
    for k, v in unk.most_common(60):
        print(f'{v:5d} {k}')


if __name__ == '__main__':
    main()
