"""Dump what pcbnew (KiCad's own reader) sees in boards, for comparison with metaclaw-kicad-pcb.

Usage: python.exe pcbnew_dump.py <out.json> <board.kicad_pcb> [<board.kicad_pcb> ...]

Writes one JSON object: {path: record}. Lengths in nanometres (KiCad's internal unit), angles in degrees.
The wx log is sent to stderr first; otherwise KiCad shows modal message boxes (missing fonts) and the run stops.
"""
import json
import sys
import time

import wx

wx.Log.SetActiveTarget(wx.LogStderr())

import pcbnew  # noqa: E402


def layer_name(board, layer):
    try:
        return pcbnew.BOARD.GetStandardLayerName(layer)
    except Exception:
        return board.GetLayerName(layer)


def layers_of(board, lset):
    enabled = board.GetEnabledLayers()
    return sorted(layer_name(board, l) for l in lset.Seq() if enabled.Contains(l))


def dump(path):
    t0 = time.time()
    board = pcbnew.LoadBoard(path)
    load_s = time.time() - t0
    counts = {"footprints": 0, "pads": 0, "segments": 0, "arcs": 0, "vias": 0, "zones": 0,
              "keepout_zones": 0, "fill_points": 0, "filled_polygons": 0, "nets": board.GetNetCount(),
              "drawings": 0, "groups": 0}
    footprints = []
    for fp in board.GetFootprints():
        counts["footprints"] += 1
        pos = fp.GetPosition()
        pads = []
        for pad in fp.Pads():
            counts["pads"] += 1
            p = pad.GetPosition()
            pads.append({"number": pad.GetNumber(), "x": p.x, "y": p.y,
                         "angle": pad.GetOrientationDegrees(),
                         "layers": layers_of(board, pad.GetLayerSet()),
                         "net": pad.GetNetname()})
        zones = []
        for z in fp.Zones():
            bb = z.GetBoundingBox()
            zones.append([bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom()])
        ref = fp.Reference()
        rp = ref.GetPosition()
        footprints.append({"reference": fp.GetReference(), "uuid": fp.m_Uuid.AsString(),
                           "x": pos.x, "y": pos.y, "rotation": fp.GetOrientationDegrees(),
                           "side": "B" if fp.IsFlipped() else "F", "pads": pads, "zones": zones,
                           "ref_text": {"x": rp.x, "y": rp.y, "angle": ref.GetTextAngleDegrees()}})
    for t in board.GetTracks():
        cls = t.GetClass()
        if cls == "PCB_VIA":
            counts["vias"] += 1
        elif cls == "PCB_ARC":
            counts["arcs"] += 1
        else:
            counts["segments"] += 1
    for z in board.Zones():
        counts["zones"] += 1
        if z.GetIsRuleArea():
            counts["keepout_zones"] += 1
        for l in z.GetLayerSet().Seq():
            if z.HasFilledPolysForLayer(l):
                polys = z.GetFilledPolysList(l)
                counts["fill_points"] += polys.FullPointCount()
                counts["filled_polygons"] += polys.OutlineCount()
    counts["drawings"] = len(list(board.GetDrawings()))
    counts["groups"] = len(list(board.Groups()))
    nets = {}
    for name, net in board.GetNetInfo().NetsByName().items():
        if str(name) == "":
            continue
        try:
            nets[str(name)] = net.GetNetClassName()
        except Exception:
            nets[str(name)] = ""
    return {"load_s": load_s, "counts": counts, "footprints": footprints, "nets": nets}


def main():
    out = {}
    for path in sys.argv[2:]:
        try:
            out[path] = dump(path)
        except Exception as e:  # recorded, the comparison reports it
            out[path] = {"error": repr(e)}
        print(f"{path}: {out[path].get('counts', out[path].get('error'))}", file=sys.stderr, flush=True)
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
