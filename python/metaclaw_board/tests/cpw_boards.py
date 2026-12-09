"""Synthetic coplanar boards, generated in each test's temporary folder.

Rectangle 60 x 40 mm, F.Cu signal RF (0.3 mm, from x 4 to 56 at y 20) over a
B.Cu ground fill (0.5 mm FR-4, eps_r 4.2, the stack of ``edit_boards``), with a
same-layer F.Cu GND pour above and/or below the track at chosen gaps. The pour
is drawn as filled (no KiCad refill is needed to read it) with a stated
clearance to other nets. Optional GND stitching vias.
"""
import itertools
import re

from . import edit_boards as EB

Y, X0, X1, WIDTH = 20.0, 4.0, 56.0, 0.3
RF_SEG = "00000000-0000-0000-0000-00000000c001"
POUR = "00000000-0000-0000-0000-00000000c002"


def _rect(x0, y0, x1, y1):
    return " ".join(f"(xy {x} {y})" for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def board_text(gap_top=0.3, gap_bottom=0.3, clearance=0.3, vias=(), top_polygon=None, island_removal_mode=None):
    """Board text. ``gap_top`` is the pour gap at smaller y (the left side heading +x), None for no pour.

    ``top_polygon`` (a list of (x, y)) replaces the upper pour rectangle;
    ``island_removal_mode`` is written into the F.Cu zone when given.
    """
    body = EB.HEAD
    body += EB._fp("J1", X0, Y, [EB._pad("1", 0, 0, 1, 0.3, "RF")], (-0.7, -0.5, 0.7, 0.5))
    body += EB._fp("J2", X1, Y, [EB._pad("1", 0, 0, 1, 0.3, "RF")], (-0.7, -0.5, 0.7, 0.5))
    body += EB._seg(RF_SEG, (X0, Y), (X1, Y), WIDTH, "RF")
    body += (f'\t(gr_rect (start 0 0) (end 60 40) (stroke (width 0.05) (type solid)) (fill no) '
             f'(layer "Edge.Cuts") (uuid "FIXTURE_ID"))\n')
    for x, y in vias:
        body += (f'\t(via (at {x} {y}) (size 0.4) (drill 0.2) (layers "F.Cu" "B.Cu") (net "GND") '
                 f'(uuid "FIXTURE_ID"))\n')
    fills = []
    if top_polygon is not None:
        fills.append(" ".join(f"(xy {x} {y})" for x, y in top_polygon))
    elif gap_top is not None:
        fills.append(_rect(0.5, 0.5, 59.5, round(Y - WIDTH / 2 - gap_top, 6)))
    if gap_bottom is not None:
        fills.append(_rect(0.5, round(Y + WIDTH / 2 + gap_bottom, 6), 59.5, 39.5))
    if fills:
        body += (f'\t(zone (net "GND") (layer "F.Cu") (uuid "{POUR}") (hatch edge 0.5) (priority 1)\n'
                 f'\t\t(connect_pads (clearance {clearance})) (min_thickness 0.2) (filled_areas_thickness no)\n'
                 f'\t\t(fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5)'
                 + ("" if island_removal_mode is None else f' (island_removal_mode {island_removal_mode})') + ')\n'
                 f'\t\t(polygon (pts {_rect(0, 0, 60, 40)}))\n'
                 + "".join(f'\t\t(filled_polygon (layer "F.Cu") (pts {pts}))\n' for pts in fills) + '\t)\n')
    body += ('\t(zone (net "GND") (layer "B.Cu") (uuid "FIXTURE_ID") (hatch edge 0.5) (priority 0)\n'
             '\t\t(connect_pads (clearance 0.3)) (min_thickness 0.2) (filled_areas_thickness no)\n'
             '\t\t(fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))\n'
             f'\t\t(polygon (pts {_rect(0, 0, 60, 40)}))\n'
             f'\t\t(filled_polygon (layer "B.Cu") (pts {_rect(0.5, 0.5, 59.5, 39.5)}))\n\t)\n')
    body += ")\n"
    ids = itertools.count(1)
    return re.sub("FIXTURE_ID", lambda _: f"00000000-0000-0000-0000-{next(ids):012d}", body)


def write(folder, name="cpw.kicad_pcb", **options):
    path = folder / name
    path.write_bytes(board_text(**options).encode("utf-8"))
    return path
