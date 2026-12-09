"""Referee for pad shapes and footprint graphics after footprint edits.

Usage: python.exe pcbnew_shapes.py <board.kicad_pcb> <ops.json> <out.json>

ops.json as for pcbnew_edit.py ([reference, "move" | "rotate" | "flip", arg]); an empty list only dumps.
Dump, per pad (by uuid): the copper shape on the pad's first copper layer as KiCad builds it
(`TransformShapeToPolygon`, error inside, the board's max error): area (nm^2), bounding box and centroid
(nm); the hole's bounding box when the pad has one. Per footprint graphic (by uuid): layer name and
bounding box. The wx log goes to stderr first so KiCad shows no modal box.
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


def poly_stats(ps):
    area = 0.0
    cx = 0.0
    cy = 0.0
    xs = []
    ys = []
    for i in range(ps.OutlineCount()):
        for ring_index in range(ps.HoleCount(i) + 1):
            ring = ps.Outline(i) if ring_index == 0 else ps.Hole(i, ring_index - 1)
            n = ring.PointCount()
            a = 0.0
            sx = 0.0
            sy = 0.0
            for k in range(n):
                p = ring.CPoint(k)
                q = ring.CPoint((k + 1) % n)
                cr = float(p.x) * float(q.y) - float(q.x) * float(p.y)
                a += cr
                sx += (p.x + q.x) * cr
                sy += (p.y + q.y) * cr
                xs.append(p.x)
                ys.append(p.y)
            area += a / 2.0
            cx += sx / 6.0
            cy += sy / 6.0
    if not xs or area == 0:
        return None
    return {"area": abs(area), "cx": cx / area, "cy": cy / area,
            "bbox": [min(xs), min(ys), max(xs), max(ys)]}


def main():
    board_path, ops_path, out_path = sys.argv[1:4]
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
    max_error = board.GetDesignSettings().m_MaxError
    out = {"max_error": max_error, "pads": {}, "graphics": {}}
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            cu = [l for l in pad.GetLayerSet().CuStack()]
            entry = {"footprint": fp.GetReference(), "number": pad.GetNumber()}
            if cu:
                ps = pcbnew.SHAPE_POLY_SET()
                pad.TransformShapeToPolygon(ps, cu[0], 0, max_error, pcbnew.ERROR_INSIDE)
                ps.Simplify()
                entry["copper"] = poly_stats(ps)
                entry["layer"] = layer_name(board, cu[0])
            if pad.HasHole():
                hs = pcbnew.SHAPE_POLY_SET()
                pad.TransformHoleToPolygon(hs, 0, max_error, pcbnew.ERROR_INSIDE)
                st = poly_stats(hs)
                if st:
                    entry["hole"] = st["bbox"]
            out["pads"][pad.m_Uuid.AsString()] = entry
        for g in fp.GraphicalItems():
            bb = g.GetBoundingBox()
            out["graphics"][g.m_Uuid.AsString()] = {
                "footprint": fp.GetReference(),
                "class": g.GetClass(),
                "layer": layer_name(board, g.GetLayer()),
                "bbox": [bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom()],
            }
    json.dump(out, open(out_path, "w"))


main()
