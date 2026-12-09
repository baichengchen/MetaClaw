"""Synthetic boards for the edit engine, generated in each test's temporary folder.

Octagon outline 60 x 40 mm (eight straight edges), F.Cu signal over a B.Cu ground fill
(0.5 mm FR-4, eps_r 4.2), net RF in two segments, a neighbouring AUX track
beside the second segment only, a two-pad part and a large blocker U1 whose
courtyard covers the band along the top edge.
"""
import itertools
import re

OCTAGON = [(8, 0), (52, 0), (60, 8), (60, 32), (52, 40), (8, 40), (0, 32), (0, 8)]
RF_SEG1 = "00000000-0000-0000-0000-00000000a001"
RF_SEG2 = "00000000-0000-0000-0000-00000000a002"
AUX_SEG = "00000000-0000-0000-0000-00000000a003"
GND_ZONE = "00000000-0000-0000-0000-00000000a004"
AUX_OFFSET = 0.7          # centre-line distance of AUX from RF segment 2 (mm)
AUX_WIDTH = 0.2

HEAD = '''(kicad_pcb
\t(version 20260206)
\t(generator "metaclaw-test")
\t(generator_version "10.0")
\t(general
\t\t(thickness 0.57)
\t)
\t(paper "A4")
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(2 "B.Cu" signal)
\t\t(5 "F.SilkS" user "F.Silkscreen")
\t\t(7 "B.SilkS" user "B.Silkscreen")
\t\t(1 "F.Mask" user)
\t\t(3 "B.Mask" user)
\t\t(25 "Edge.Cuts" user)
\t\t(31 "F.CrtYd" user "F.Courtyard")
\t\t(29 "B.CrtYd" user "B.Courtyard")
\t\t(35 "F.Fab" user)
\t\t(33 "B.Fab" user)
\t)
\t(setup
\t\t(stackup
\t\t\t(layer "F.Cu" (type "copper") (thickness 0.035))
\t\t\t(layer "dielectric 1" (type "core") (thickness 0.5) (material "FR4") (epsilon_r 4.2) (loss_tangent 0.02))
\t\t\t(layer "B.Cu" (type "copper") (thickness 0.035))
\t\t)
\t\t(pad_to_mask_clearance 0)
\t)
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "RF")
\t(net 3 "AUX")
'''


def _fp(ref, x, y, pads, courtyard):
    x0, y0, x1, y1 = courtyard
    body = "".join(pads)
    return (f'\t(footprint "test:{ref}" (layer "F.Cu") (uuid "FIXTURE_ID") (at {x} {y})\n'
            f'\t\t(property "Reference" "{ref}" (at 0 0 0) (layer "F.Fab") (uuid "FIXTURE_ID") '
            f'(effects (font (size 0.5 0.5) (thickness 0.1))))\n'
            f'\t\t(property "Value" "{ref}" (at 0 0 0) (layer "F.Fab") (hide yes) (uuid "FIXTURE_ID") '
            f'(effects (font (size 0.5 0.5) (thickness 0.1))))\n'
            f'\t\t(fp_rect (start {x0} {y0}) (end {x1} {y1}) (stroke (width 0.05) (type solid)) (fill no) '
            f'(layer "F.CrtYd") (uuid "FIXTURE_ID"))\n{body}\t)\n')


def _pad(number, x, y, w, h, net):
    return (f'\t\t(pad "{number}" smd rect (at {x} {y}) (size {w} {h}) (layers "F.Cu" "F.Mask") '
            f'(net "{net}") (uuid "FIXTURE_ID"))\n')


def _seg(identity, a, b, width, net, layer="F.Cu"):
    return (f'\t(segment (start {a[0]} {a[1]}) (end {b[0]} {b[1]}) (width {width}) (layer "{layer}") '
            f'(net "{net}") (uuid "{identity}"))\n')


def board_text(newline="\n", blocker=True):
    body = HEAD
    body += _fp("J1", 4, 20, [_pad("1", 0, 0, 1, 0.6, "RF")], (-0.7, -0.5, 0.7, 0.5))
    body += _fp("J2", 56, 20, [_pad("1", 0, 0, 1, 0.6, "RF")], (-0.7, -0.5, 0.7, 0.5))
    body += _fp("R1", 30, 30, [_pad("1", 0.5, 0, 0.5, 0.6, "AUX"), _pad("2", -0.5, 0, 0.5, 0.6, "GND")],
                (-1.2, -0.7, 1.2, 0.7))
    if blocker:
        body += _fp("U1", 30, 4.5, [], (-20, -3.5, 20, 0.5))
    body += _seg(RF_SEG1, (4, 20), (30, 20), 0.3, "RF")
    body += _seg(RF_SEG2, (30, 20), (56, 20), 0.3, "RF")
    body += _seg(AUX_SEG, (33, 20 + AUX_OFFSET), (48, 20 + AUX_OFFSET), AUX_WIDTH, "AUX")
    body += _seg("00000000-0000-0000-0000-00000000a005", (48, 20 + AUX_OFFSET), (48, 30), AUX_WIDTH, "AUX")
    body += _seg("00000000-0000-0000-0000-00000000a006", (48, 30), (30.5, 30), AUX_WIDTH, "AUX")
    for i, (a, b) in enumerate(zip(OCTAGON, OCTAGON[1:] + OCTAGON[:1])):
        body += (f'\t(gr_line (start {a[0]} {a[1]}) (end {b[0]} {b[1]}) (stroke (width 0.05) (type solid)) '
                 f'(layer "Edge.Cuts") (uuid "FIXTURE_ID"))\n')
    from shapely.geometry import Polygon
    inner = [(round(x, 6), round(y, 6)) for x, y in
             Polygon(OCTAGON).buffer(-0.5, join_style=2).exterior.coords[:-1]]
    pts = " ".join(f"(xy {x} {y})" for x, y in inner)
    outer = " ".join(f"(xy {x} {y})" for x, y in OCTAGON)
    body += (f'\t(zone (net "GND") (layer "B.Cu") (uuid "{GND_ZONE}") (hatch edge 0.5) (priority 0)\n'
             f'\t\t(connect_pads (clearance 0.3)) (min_thickness 0.2) (filled_areas_thickness no)\n'
             f'\t\t(fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))\n'
             f'\t\t(polygon (pts {outer}))\n'
             f'\t\t(filled_polygon (layer "B.Cu") (pts {pts}))\n\t)\n')
    body += ")\n"
    ids = itertools.count(1)
    text = re.sub("FIXTURE_ID", lambda _: f"00000000-0000-0000-0000-{next(ids):012d}", body)
    return text.replace("\n", newline)


def write(folder, name="edit.kicad_pcb", newline="\n", blocker=True):
    path = folder / name
    path.write_bytes(board_text(newline, blocker).encode("utf-8"))
    return path
