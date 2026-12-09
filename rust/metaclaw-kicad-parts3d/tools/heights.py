"""Derive the height table from the STEP bounding boxes (step_bbox.jsonl) and the classifier's rules.

Key of a name (the same function the crate implements, DESIGN.md section 3):
  family / type / size
  type = the package keyword (first name token, upper case; for chips the kind R C L ...)
  size = imperial code for chips ("0402"), else the body token "AxB" (mm, as written, e.g. "7x7", "3.9x4.9"),
         else "-".
Output rows (heights.tsv): family, type, size, n, height_median, height_min, height_max, below_median
(height = STEP max z, below = -STEP min z, i.e. pins under the seating plane, THT).
Rows: one per (family, type, size) with n >= 1, plus one (family, type, "-") per type and (family, "-", "-").
"""
import collections
import json
import re
import statistics
import sys

sys.path.insert(0, __file__.rsplit('/', 1)[0] if '/' in __file__ else '.')
from classify import CHIP_IMPERIAL, classify_name, tokens  # noqa: E402

BODY = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)(?:x(\d+(?:\.\d+)?))?(?:mm)?(?![\d.])')


SIZED = {'chip', 'chip_led', 'elec_can', 'crystal', 'power_inductor', 'tantalum', 'molded_diode', 'sot',
         'gullwing2', 'pin_header', 'to_tht', 'radial_disc', 'qfp', 'nolead', 'bga', 'dip'}
METRIC = {'0402': '01005', '0603': '0201', '1005': '0402', '1608': '0603', '2012': '0805', '3216': '1206',
          '3225': '1210', '4532': '1812', '5025': '2010', '6332': '2512', '4520': '1808', '5750': '2220',
          '2016': '0806', '1310': '0504'}


def orient(name):
    u = name.upper()
    if 'HORIZONTAL' in u:
        return 'H'
    if 'SMD' in u:
        return 'S'
    return 'V'


def key_of(family, name):
    """(family, type, variant): the lookup key of the height table (DESIGN.md 3.2)."""
    t = tokens(name)
    u = name.upper()
    typ = t[0].upper() if t else '-'
    size = '-'
    m = BODY.search(name)
    body = (float(m.group(1)), float(m.group(2))) if m else None
    if family in ('chip', 'chip_led'):
        for tok in t[1:] + [t[0][1:] if len(t[0]) > 1 else '']:
            if tok in CHIP_IMPERIAL:
                size = tok
                break
            if tok in METRIC:
                size = METRIC[tok]
                break
        m2 = re.match(r'^(RES|CAP|IND|LED|DIO|FUS)C(\d{4})', u)
        if m2:
            typ = m2.group(1)
            size = METRIC.get(m2.group(2), m2.group(2))
        typ = {'RES': 'R', 'CAP': 'C', 'IND': 'L', 'LED': 'LED', 'DIO': 'D', 'FUS': 'FUSE', 'FB': 'L'}.get(typ, typ)
        if family == 'chip_led':
            typ = 'LED'
    elif family == 'sot':
        m2 = re.search(r'(?:SOT|SC)-?(\d+(?:-\d+)?)', u)
        size = m2.group(1) if m2 else '-'
    elif family in ('gullwing2', 'qfp', 'nolead', 'bga') and body:
        size = f'{body[0]:g}' if family == 'gullwing2' else f'{body[0]:g}x{body[1]:g}'
    elif family == 'pin_header':
        m2 = re.search(r'P(\d+(?:\.\d+)?)MM', u)
        size = (m2.group(1) if m2 else '-') + '/' + orient(name)
    elif family == 'to_tht':
        size = (t[1].upper() if len(t) > 1 else '-') + '/' + orient(name)
    elif family == 'crystal':
        size = (t[1].upper() if len(t) > 1 else '-') + '/' + orient(name)
    elif family in ('elec_can', 'radial_disc', 'dip'):
        m2 = re.search(r'_D(\d+(?:\.\d+)?)MM', u)
        if m2:
            size = 'D' + f'{float(m2.group(1)):g}'
        elif body:
            size = f'{body[0]:g}x{body[1]:g}'
        if family == 'dip':
            size = 'W' + (re.search(r'W(\d+(?:\.\d+)?)MM', u).group(1) if re.search(r'W(\d+(?:\.\d+)?)MM', u) else '-')
    elif body:
        size = f'{body[0]:g}x{body[1]:g}'
    return family, typ, size


def main():
    rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
    errors = [r for r in rows if 'error' in r]
    print('models', len(rows), 'errors', len(errors))
    groups = collections.defaultdict(list)
    fam_n = collections.Counter()
    for r in rows:
        if 'error' in r:
            continue
        stem = r['path'].split('/')[-1]
        stem = re.sub(r'\.(step|stp)$', '', stem, flags=re.I)
        c = classify_name(stem)
        fam = c[0] if c else 'box'
        if fam == 'nobody':
            continue
        fam_n[fam] += 1
        h = r['max'][2]
        below = -r['min'][2]
        k = key_of(fam, stem)
        groups[k].append((h, below))
        groups[(k[0], k[1], '-')].append((h, below))
        if k[0] == 'chip' and k[2] != '-':
            groups[(k[0], '*', k[2])].append((h, below))
        groups[(k[0], '-', '-')].append((h, below))
    print('classified models by family', fam_n.most_common())
    out = open(sys.argv[2], 'w', encoding='utf-8')
    out.write('family\ttype\tsize\tn\theight\tmin\tmax\tbelow\n')
    lines = 0
    for k in sorted(groups):
        v = groups[k]
        hs = [a for a, _ in v]
        bs = [b for _, b in v]
        # Size rows only where they differ from their type row by more than 10 %: keeps the table small.
        if k[2] != '-':
            if k[0] not in SIZED:
                continue
            parent = statistics.median([a for a, _ in groups[(k[0], k[1] if k[1] != '*' else '-', '-')]])
            if k[1] != '*' and abs(statistics.median(hs) - parent) <= 0.1 * parent:
                continue
        if k[1] != '-' and k[2] == '-' and len(v) < (3 if k[0] in ('box', 'housing_connector') else 2):
            continue
        out.write(f'{k[0]}\t{k[1]}\t{k[2]}\t{len(v)}\t{statistics.median(hs):.3f}\t{min(hs):.3f}\t{max(hs):.3f}\t'
                  f'{statistics.median(bs):.3f}\n')
        lines += 1
    print('table lines', lines)


if __name__ == '__main__':
    main()
