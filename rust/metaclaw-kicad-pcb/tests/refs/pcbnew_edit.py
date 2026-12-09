"""Referee for the footprint commands: pcbnew moves, rotates and flips footprints, and dumps pads and texts.

Usage: python.exe pcbnew_edit.py <board.kicad_pcb> <ops.json> <out.json> [<saved.kicad_pcb>]

ops.json is a list of [reference, op, args]: ["R1", "move", [dx_mm, dy_mm]], ["R1", "rotate", deg],
["R1", "flip", "top_bottom" | "left_right"]; an empty list only dumps. Each footprint turns and flips about
its own position. The dump has, per footprint (by uuid): position (nm), orientation, side, and per pad
(by uuid) position (nm), orientation, layer names; per text field (by uuid) position, angle, mirrored,
layer, horizontal justification. The wx log goes to stderr first so KiCad shows no modal box.
"""
import json
import sys

import wx

wx.Log.SetActiveTarget(wx.LogStderr())

import pcbnew  # noqa: E402

MM = 1000000


def layer_name(board, layer):
    try:
        return pcbnew.BOARD.GetStandardLayerName(layer)
    except Exception:
        return board.GetLayerName(layer)


def main():
    board_path, ops_path, out_path = sys.argv[1:4]
    saved = sys.argv[4] if len(sys.argv) > 4 else None
    board = pcbnew.LoadBoard(board_path)
    ops = json.load(open(ops_path))
    for ref, op, arg in ops:
        fp = board.FindFootprintByReference(ref)
        if fp is None:
            raise SystemExit("no footprint " + ref)
        if op == "move":
            fp.Move(pcbnew.VECTOR2I(int(round(arg[0] * MM)), int(round(arg[1] * MM))))
        elif op == "rotate":
            fp.Rotate(fp.GetPosition(), pcbnew.EDA_ANGLE(float(arg), pcbnew.DEGREES_T))
        elif op == "flip":
            d = pcbnew.FLIP_DIRECTION_LEFT_RIGHT if arg == "left_right" else pcbnew.FLIP_DIRECTION_TOP_BOTTOM
            fp.Flip(fp.GetPosition(), d)
        else:
            raise SystemExit("unknown op " + op)
    out = {}
    enabled = board.GetEnabledLayers()
    for fp in board.GetFootprints():
        pos = fp.GetPosition()
        pads = {}
        for pad in fp.Pads():
            p = pad.GetPosition()
            pads[pad.m_Uuid.AsString()] = {
                "x": p.x, "y": p.y, "angle": pad.GetOrientationDegrees(),
                "layers": sorted(layer_name(board, l) for l in pad.GetLayerSet().Seq() if enabled.Contains(l)),
            }
        texts = {}
        for f in fp.GetFields():
            tp = f.GetPosition()
            texts[f.m_Uuid.AsString()] = {
                "x": tp.x, "y": tp.y, "angle": f.GetTextAngleDegrees(), "mirrored": f.IsMirrored(),
                "layer": layer_name(board, f.GetLayer()), "hjustify": int(f.GetHorizJustify()),
            }
        out[fp.m_Uuid.AsString()] = {
            "reference": fp.GetReference(), "x": pos.x, "y": pos.y,
            "rotation": fp.GetOrientationDegrees(), "side": "B" if fp.IsFlipped() else "F",
            "pads": pads, "texts": texts,
        }
    json.dump(out, open(out_path, "w"))
    if saved:
        pcbnew.SaveBoard(saved, board)


main()
