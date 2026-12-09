"""Board display data extracted from the kit; independent of HTTP and job owners."""
from __future__ import annotations

from types import SimpleNamespace
from shapely.geometry import box

from . import geom
from .region import guess_reference


def board_json(board, cfg=None, *, include_inventory=False, components=None):
    """Return the kit-compatible initial board payload from explicit library inputs.

    ``cfg`` is a supplied dictionary, never a machine configuration file. The
    legacy ``harp_ready`` field reflects its command value only; it does not
    establish runtime readiness or launch anything. ``components`` is the
    already computed ``objects.components(board)``, which the inventory reuses.
    """
    result = _board_json(SimpleNamespace(board=board, cfg=cfg or {},
                                        ref=guess_reference(board), _board=None))
    if include_inventory:
        from .blocks import inventory
        from .parts import parts
        result.update(inventory=inventory(board, components=components), parts=parts(board))
    return result


def _board_json(self):
    if self._board is None:
        b = self.board
        info = {}
        bounds = {}

        def include(net, bb):
            old = bounds.get(net)
            bounds[net] = bb if old is None else (min(old[0], bb[0]), min(old[1], bb[1]),
                                                 max(old[2], bb[2]), max(old[3], bb[3]))

        for t in b.tracks:
            d = info.setdefault(t.net, {"tracks": 0, "length": 0.0, "layers": set(), "pads": 0,
                                       "refs": set(), "widths": set()})
            d["tracks"] += 1
            d["length"] += geom.track_length(t)
            d["layers"].add(t.layer)
            d["widths"].add(t.width)
            pts = geom.track_points(t)
            include(t.net, (min(p[0] for p in pts) - t.width / 2, min(p[1] for p in pts) - t.width / 2,
                            max(p[0] for p in pts) + t.width / 2, max(p[1] for p in pts) + t.width / 2))
        for fp in b.footprints:
            for p in fp.pads:
                if p.layers:
                    include(p.net, geom.pad_polygon(fp, p).bounds)
                if p.net in info:
                    info[p.net]["pads"] += 1
                    info[p.net]["refs"].add(fp.ref)
        for v in b.vias:
            include(v.net, (v.x - v.size / 2, v.y - v.size / 2, v.x + v.size / 2, v.y + v.size / 2))
        for f in b.fills:
            if f.pts:
                include(f.net, (min(p[0] for p in f.pts), min(p[1] for p in f.pts),
                                max(p[0] for p in f.pts), max(p[1] for p in f.pts)))
        every = box(min(bb[0] for bb in bounds.values()), min(bb[1] for bb in bounds.values()),
                    max(bb[2] for bb in bounds.values()), max(bb[3] for bb in bounds.values())) if bounds else None
        out = geom.outline(b, fallback=every)
        nets = [{"name": n, "tracks": d["tracks"], "length": round(d["length"], 2), "layers": sorted(d["layers"]),
                 "pads": d["pads"], "refs": sorted(d["refs"]), "widths": sorted(d["widths"]),
                 "ref": n in self.ref, "bbox": [round(v, 3) for v in bounds.get(n, (0, 0, 0, 0))]}
                for n, d in sorted(info.items()) if n]
        vc = self.cfg.get("viewer", {})
        self._board = {
            "name": b.path.name, "kicad_version": b.version, "bbox": [round(v, 3) for v in out.bounds],
            "outline": geom.svg_path(out), "reference": self.ref, "nets": nets,
            "stack": [{"name": s.name, "kind": s.kind, "thickness": s.thickness, "eps_r": s.eps_r} for s in b.stack],
            "stack_assumed": b.stack_assumed, "unfilled_zones": b.unfilled_zones,
            "layers": [{"name": l} for l in b.copper_layers],
            "defaults": {"f_min": vc.get("f_min", 1e8), "f_max": vc.get("f_max", 2e10), "n": vc.get("n_points", 201),
                         "harp_ready": bool(self.cfg.get("harp", {}).get("command"))},
        }
    return self._board
