"""Write the synthetic test boards. KiCad 7 syntax, which later KiCad versions also read."""
import itertools
import re
import sys
from pathlib import Path

def _id():
    return "FIXTURE_ID"


HEAD = '''(kicad_pcb (version 20221018) (generator metaclaw)
  (general (thickness 0.324))
  (paper "A4")
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (36 "B.SilkS" user "B.Silkscreen")
    (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user)
    (39 "F.Mask" user)
    (44 "Edge.Cuts" user)
    (46 "B.CrtYd" user "B.Courtyard")
    (47 "F.CrtYd" user "F.Courtyard")
    (48 "B.Fab" user)
    (49 "F.Fab" user)
  )
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 0.254) (material "RO4350B") (epsilon_r 3.66) (loss_tangent 0.0037))
      (layer "B.Cu" (type "copper") (thickness 0.035))
      (copper_finish "None")
      (dielectric_constraints no)
    )
    (pad_to_mask_clearance 0)
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF")
'''


def port(ref, x, y):
    return f'''  (footprint "kit:PORT" (layer "F.Cu") (tstamp {_id()}) (at {x} {y})
    (fp_text reference "{ref}" (at 0 -1.5) (layer "F.SilkS") (effects (font (size 1 1) (thickness 0.15))) (tstamp {_id()}))
    (fp_text value "PORT" (at 0 1.5) (layer "F.Fab") (effects (font (size 1 1) (thickness 0.15))) (tstamp {_id()}))
    (pad "1" smd rect (at 0 0) (size 1 0.55) (layers "F.Cu" "F.Mask") (net 2 "RF") (tstamp {_id()}))
  )
'''


def seg(a, b, w=0.55):
    return f'  (segment (start {a[0]} {a[1]}) (end {b[0]} {b[1]}) (width {w}) (layer "F.Cu") (net 2) (tstamp {_id()}))\n'


def board(w, h, body):
    m = 0.2
    text = HEAD + body + f'''  (gr_rect (start 0 0) (end {w} {h}) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts") (tstamp {_id()}))
  (zone (net 1) (net_name "GND") (layer "B.Cu") (tstamp {_id()}) (hatch edge 0.5)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (filled_areas_thickness no)
    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))
    (polygon (pts (xy 0 0) (xy {w} 0) (xy {w} {h}) (xy 0 {h})))
    (filled_polygon (layer "B.Cu") (pts (xy {m} {m}) (xy {w - m} {m}) (xy {w - m} {h - m}) (xy {m} {h - m})))
  )
)
'''
    # Every board owns its counter, so output is independent of call/test order.
    ids = itertools.count(1)
    return re.sub("FIXTURE_ID", lambda _: f"00000000-0000-0000-0000-{next(ids):012d}", text)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fx_line.kicad_pcb").write_text(board(30, 10, port("J1", 5, 5) + port("J2", 25, 5) + seg((5, 5), (25, 5))), encoding="utf-8", newline="\n")
    (out / "fx_stub.kicad_pcb").write_text(board(30, 16, port("J1", 5, 5) + port("J2", 25, 5) + seg((5, 5), (25, 5))
                                                 + seg((15, 5), (15, 12))), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "fixtures")
