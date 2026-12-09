"""Engine-neutral board inventory and exclusive physical-object ownership.

The inventory describes connectivity, not a solved network. Lands belong to
interconnects; component and external ports only reference those lands. Signal
barrels are inventoried separately but cannot be extracted at a barrel seam
until de-embedding exists. All coordinates and distances are KiCad mm.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

from . import geom, objects
from .parts import ic_function
from .region import REF_NAME, guess_reference

TYPES = ("interconnect", "transition", "component2", "componentN", "rfic", "external")
EVIDENCE = ("field_converged", "field_unconverged", "vendor_data", "user_entry",
            "analytic_estimate", "ideal", "unmodelled")


class InventoryError(ValueError):
    """A physical ownership or seam contract cannot be satisfied."""


class _Union:
    def __init__(self, count):
        self.parent = list(range(count))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def validate_seam(left, right):
    """Refuse an assembly seam without an identical, known reference conductor."""
    if left.get("admissible") is False or right.get("admissible") is False:
        raise InventoryError("Seam is explicitly inadmissible")
    a, b = left.get("reference_conductor"), right.get("reference_conductor")
    if not isinstance(a, str) or not a or not isinstance(b, str) or not b or a != b:
        raise InventoryError("Seam reference conductor is missing or mismatched")
    for key in ("node", "net", "land_owner"):
        a, b = left.get(key), right.get(key)
        if not isinstance(a, str) or not a or not isinstance(b, str) or not b or a != b:
            raise InventoryError(f"Seam {key} is missing or mismatched")


def land_policy(model_kind=None, reference_plane=None):
    """WB1 admits intrinsic circuit models only; field lands require WB13 clipping."""
    if reference_plane not in (None, "pad_edge", "includes_land", "unknown"):
        raise InventoryError("Unknown vendor reference plane")
    if model_kind == "body_fixture" or reference_plane == "includes_land":
        raise InventoryError("pad_inclusive requires WB13 land-edge clipping; not available")
    if model_kind == "touchstone" and reference_plane is None:
        raise InventoryError("Vendor Touchstone requires an explicit reference_plane")
    return {"land_owner": "interconnect", "port_kind": "pad", "intrinsic": True,
            "reference_plane": reference_plane,
            "limitations": ["land may be counted twice"] if reference_plane == "unknown" else []}


def coverage(blocks, expected):
    """Count every object, rejecting duplicate, missing and extraneous ownership."""
    owners = defaultdict(list)
    by_type = {kind: 0 for kind in TYPES}
    by_evidence = {kind: 0 for kind in EVIDENCE}
    identifiers = set()
    for block in blocks:
        if block["id"] in identifiers:
            raise InventoryError("Duplicate block id: " + block["id"])
        identifiers.add(block["id"])
        by_type[block["type"]] += 1
        for key in block["objects"]:
            owners[key].append(block["id"])
            by_evidence[block["evidence_class"]] += 1
    orphans = sorted(set(expected) - set(owners))
    duplicates = sorted(key for key, value in owners.items() if len(value) != 1)
    unexpected = sorted(set(owners) - set(expected))
    if orphans or duplicates or unexpected:
        raise InventoryError(f"Coverage refused: {len(orphans)} orphans, "
                             f"{len(duplicates)} duplicates, {len(unexpected)} unexpected objects")
    return {"objects": {key: {"type": expected[key], "owner": owners[key][0]} for key in expected},
            "counts": dict(Counter(expected.values())), "total": len(expected),
            "by_block_type": by_type, "by_evidence_class": by_evidence,
            "orphans": orphans, "duplicates": duplicates, "unexpected": unexpected}


def _block(identity, kind, name, **extra):
    return {"id": identity, "type": kind, "name": name, "objects": [], "ports": [],
            "evidence_class": "unmodelled", "model_kind": None, "limitations": [], **extra}


def inventory(board, *, reference=None, margin=None, components=None):
    """Decompose each net/layer island, then group nearby two-terminal lands.

    Physical IDs use source UUIDs where available and source-order indices for
    pads/fills. They are stable for an unchanged board, not revision identities.
    A multi-layer land is owned once by its first copper-layer island; its other
    layer appearances and the barrel are explicit references, not second owners.
    ``components`` is ``objects.components(board)`` when the caller has it already.
    """
    if margin is not None and (not isinstance(margin, (float, int)) or
                               not math.isfinite(margin) or margin <= 0):
        raise InventoryError("margin must be a positive finite distance in mm")
    named_refs = sorted({n for n in [*board.nets(), *(v.net for v in board.vias)] if REF_NAME.match(n)})
    refs = list((named_refs or guess_reference(board)) if reference is None else reference)
    if any(not isinstance(n, str) or not n for n in refs) or len(set(refs)) != len(refs):
        raise InventoryError("Reference nets must be unique nonempty names")
    if components is None:
        components = objects.components(board)
    via_rows = objects.vias(board)
    expected, groups, pads, tracks, fills = {}, defaultdict(list), {}, [], []
    pads_of = defaultdict(list)            # component id -> its pad keys, in pad order

    def register(key, kind):
        if key in expected:
            raise InventoryError("Duplicate physical object id: " + key)
        expected[key] = kind
        return key

    def add(key, layer, net, shape):
        if shape.is_empty or not shape.is_valid:
            raise InventoryError("Empty or invalid copper geometry: " + key)
        groups[(net, layer)].append((key, shape))

    for i, t in enumerate(board.tracks):
        key = register("track:" + (t.uuid or str(i)), "track")
        tracks.append(key)
        add(key, t.layer, t.net, geom.track_polygon(t))
    for i, f in enumerate(board.fills):
        key = register(f"fill:{i}", "fill")
        fills.append(key)
        add(key, f.layer, f.net, Polygon(f.pts).buffer(0))
    for fp, row in zip(board.footprints, components):
        register("footprint:" + row["id"], "footprint")
        for i, pad in enumerate(fp.pads):
            key = register(f"pad:{row['id']}:{i}", "pad")
            shape = geom.pad_polygon(fp, pad)
            pads[key] = {"pad": pad, "footprint": fp, "component": row, "shape": shape,
                         "node": f"{fp.ref or row['id']}.{pad.number or '@' + str(i)}"}
            pads_of[row["id"]].append(key)
            for layer in pad.layers:
                add(key, layer, pad.net, shape)
    for via, row in zip(board.vias, via_rows):
        key = register("via:" + row["id"], "via")
        for layer in row["layers"]:
            add(key, layer, via.net, Point(via.x, via.y).buffer(via.size / 2, geom.QS))

    # Touching copper is joined only within a net and layer. Pads and barrel
    # discs participate even though ownership is assigned exactly once later.
    # Each touching pair is tested once, by bounding boxes first and then exactly with the
    # larger (more coordinates) shape prepared; the union-find roots are the smallest member
    # indices, so the islands and their order do not depend on the pair order.
    islands, location = [], {}
    for (net, layer), members in sorted(groups.items()):
        shapes = np.empty(len(members), dtype=object)
        shapes[:] = [entry[1] for entry in members]
        union = _Union(len(shapes))
        if len(shapes) > 1:
            left, right = STRtree(shapes).query(shapes)
            keep = left < right
            left, right = left[keep], right[keep]
            if len(left):
                counts = shapely.get_num_coordinates(shapes)
                swap = counts[left] < counts[right]
                big, small = np.where(swap, right, left), np.where(swap, left, right)
                prepared = np.unique(big)
                shapely.prepare(shapes[prepared])
                hits = shapely.intersects(shapes[big], shapes[small])
                shapely.destroy_prepared(shapes[prepared])
                for i, j in zip(left[hits].tolist(), right[hits].tolist()):
                    union.join(i, j)
        clusters = defaultdict(list)
        for i in range(len(members)):
            clusters[union.find(i)].append(i)
        bounds = shapely.bounds(shapes)
        for cluster in clusters.values():
            index = len(islands)
            box_of = bounds[cluster]
            # The bounds of the members' union, without forming it; only reference islands keep
            # their member shapes (``conductor`` tests a pad against them).
            islands.append({"net": net, "layer": layer,
                            "bounds": [float(box_of[:, 0].min()), float(box_of[:, 1].min()),
                                       float(box_of[:, 2].max()), float(box_of[:, 3].max())],
                            "parts": [shapes[i] for i in cluster] if net in refs else None,
                            "members": [members[i][0] for i in cluster]})
            for i in cluster:
                location[(members[i][0], layer)] = index

    union = _Union(len(islands))
    grouped_by = defaultdict(set)
    component_kinds, terminals_by_component = {}, {}
    widest = {}                            # (layer, net) -> widest track
    for t in board.tracks:
        widest[(t.layer, t.net)] = max(t.width, widest.get((t.layer, t.net), t.width))
    for fp, row in zip(board.footprints, components):
        terminals = defaultdict(list)
        for key in pads_of[row["id"]]:
            data = pads[key]
            if data["pad"].layers:
                # An unconnected pad is an individual terminal, never joined to
                # every other unnamed pad just because KiCad uses net 0.
                terminals[data["pad"].net or key].append(key)
        nets = {pads[key]["pad"].net for values in terminals.values() for key in values
                if pads[key]["pad"].net}
        # A U part or a part of five or more nets is an RF IC unless its Value names a
        # known non-RF IC family (live-probe problem 10: a 74LVC1G08 gate is not an RF IC).
        rf_candidate = fp.ref.upper().startswith("U") or len(nets) >= 5
        kind = ("rfic" if rf_candidate and ic_function(fp.value) is None else
                "component2" if len(terminals) == 2 else
                "componentN" if len(terminals) >= 3 else "external")
        component_kinds[row["id"]], terminals_by_component[row["id"]] = kind, terminals
        if kind == "component2":
            a, b = list(terminals.values())
            for ak in a:
                for bk in b:
                    pa, pb = pads[ak]["pad"], pads[bk]["pad"]
                    if not pa.net or not pb.net or pa.net in refs or pb.net in refs:
                        continue  # reference copper stays the reference structure
                    for layer in set(pa.layers) & set(pb.layers):
                        others = [l for l in board.copper_layers if l != layer]
                        height = min((board.between(layer, l)[0] for l in others), default=1.0)
                        width = max([widest[k] for k in ((layer, pa.net), (layer, pb.net)) if k in widest]
                                    or [0.3])
                        distance = margin if margin is not None else max(5 * height, 2 * width, 0.5)
                        if pads[ak]["shape"].distance(pads[bk]["shape"]) < distance:
                            ai, bi = location[(ak, layer)], location[(bk, layer)]
                            union.join(ai, bi)
                            grouped_by[ai].add(row["id"])
                            grouped_by[bi].add(row["id"])

    blocks, island_blocks = [], {}
    clustered = defaultdict(list)
    for i in range(len(islands)):
        clustered[union.find(i)].append(i)
    for indices in clustered.values():
        identity = f"interconnect:{indices[0]}"
        nets = sorted({islands[i]["net"] for i in indices})
        block = _block(identity, "interconnect", ", ".join(n or "unconnected" for n in nets),
                       nets=nets, layers=sorted({islands[i]["layer"] for i in indices}),
                       reference_structure=all(n in refs for n in nets), islands=[],
                       grouped_by=sorted({c for i in indices for c in grouped_by[i]}))
        for i in indices:
            island = islands[i]
            island_blocks[i] = block
            block["islands"].append({"net": island["net"], "layer": island["layer"],
                                     "bbox": list(island["bounds"]),
                                     "members": island["members"]})
        blocks.append(block)
    owners = {}

    def own(block, key):
        if key in owners:
            raise InventoryError("Duplicate physical ownership: " + key)
        block["objects"].append(key)
        owners[key] = block["id"]

    for key, t in zip(tracks, board.tracks):
        own(island_blocks[location[(key, t.layer)]], key)
    for key, f in zip(fills, board.fills):
        own(island_blocks[location[(key, f.layer)]], key)
    for key, data in pads.items():
        if data["pad"].layers:
            own(island_blocks[location[(key, data["pad"].layers[0])]], key)

    # Reference islands, searched by bounding box first: a pad meets an island when it meets
    # one of the island's member shapes (the same islands, ties and order as their union).
    reference_owner = [i for i, island in enumerate(islands) if island["net"] in refs for _ in island["parts"]]
    reference_parts = np.empty(len(reference_owner), dtype=object)
    reference_parts[:] = [part for island in islands if island["net"] in refs for part in island["parts"]]
    reference_tree = STRtree(reference_parts) if reference_owner else None
    shapely.prepare(reference_parts)       # planes are tested against many small pads

    def conductor(key, layer):
        """Nearest actual overlapping reference island; never invent a plane."""
        shape = pads[key]["shape"]
        candidates = []
        hits = reference_tree.query(shape) if reference_tree is not None else np.empty(0, dtype=int)
        hits = hits[shapely.intersects(reference_parts[hits], shape)] if len(hits) else hits
        for i in sorted({reference_owner[int(j)] for j in hits}):
            island = islands[i]
            if island["layer"] != layer:
                candidates.append((board.between(layer, island["layer"])[0], i, island))
        if not candidates:
            return None
        _, i, island = min(candidates, key=lambda c: (c[0], c[1]))
        return f"{island_blocks[i]['id']}@{island['layer']}:{island['net']}"

    # Per-pad seam records retain distinct pins; component ports merge same-net
    # pads. This lets WB2 use C35.1 etc. without silently merging RFIC pin maps.
    node_bindings = defaultdict(set)
    for data in pads.values():
        node_bindings[data["node"]].add((data["component"]["id"], data["pad"].net))
    seam_rows = {}
    for key, data in pads.items():
        pad = data["pad"]
        if not pad.layers:
            continue
        layer = pad.layers[0]
        seam = {"node": data["node"], "net": pad.net, "kind": "pad", "layer": layer,
                "layers": list(pad.layers), "position": list(geom.pad_center(
                    data["footprint"].x, data["footprint"].y, data["footprint"].angle, pad.x, pad.y)),
                "pad_id": key, "land_owner": owners[key], "reference_conductor": conductor(key, layer),
                "reference_ohms": 50.0, "admissible": len(node_bindings[data["node"]]) == 1}
        seam_rows[key] = seam
        if pad.net not in refs:
            block = island_blocks[location[(key, layer)]]
            block["ports"].append(seam.copy())
            if seam["reference_conductor"] is None and "reference conductor unresolved" not in block["limitations"]:
                block["limitations"].append("reference conductor unresolved")
    shapely.destroy_prepared(reference_parts)

    for fp, row in zip(board.footprints, components):
        kind = component_kinds[row["id"]]
        block = _block("component:" + row["id"], kind, fp.ref or row["id"],
                       component_id=row["id"], reference=fp.ref, value=fp.value,
                       net_count=len({p.net for p in fp.pads if p.net}), pad_count=len(fp.pads),
                       land_policy=land_policy(), pin_map=[], model_kind="ports_only" if kind == "rfic" else None)
        if kind != "rfic" and (function := ic_function(fp.value)) is not None:
            block["ic_function"] = function   # a known non-RF IC family (parts.ic_function)
        own(block, "footprint:" + row["id"])
        for key in pads_of[row["id"]]:
            data = pads[key]
            pad = data["pad"]
            if not pad.layers:
                own(block, key)
            block["pin_map"].append({"pad_id": key, "number": pad.number, "net": pad.net,
                                      "node": data["node"], "role": "ground" if pad.net in refs else
                                      "nc" if not pad.net else "unknown", "land_owner": owners[key],
                                      "port": None})
        for net, keys in terminals_by_component[row["id"]].items():
            if kind != "component2" and pads[keys[0]]["pad"].net in refs:
                continue
            seam = dict(seam_rows[keys[0]])
            seam["pad_ids"] = list(keys)
            seam["nodes"] = list(dict.fromkeys(seam_rows[k]["node"] for k in keys))
            seam["seams"] = [dict(seam_rows[k]) for k in keys]
            seam["reference_conductors"] = list(dict.fromkeys(seam_rows[k]["reference_conductor"] for k in keys))
            block["ports"].append(seam)
            members = set(keys)
            for pin in block["pin_map"]:
                if pin["pad_id"] in members:
                    pin["port"] = seam["node"]
        blocks.append(block)
        if kind == "rfic" or (kind != "external" and fp.ref.upper().startswith(("J", "P"))):
            for port in block["ports"]:
                if port["net"] in refs:
                    continue
                external = _block("external:" + row["id"] + ":" + str(len(block["ports"])) + ":" + port["node"], "external",
                                  "seen at pin " + port["node"], component_id=row["id"],
                                  model_kind="ports_only", ports=[dict(port)])
                external["limitations"] = ["unmodelled end; no load is assumed"]
                blocks.append(external)

    setup = board.root.find("setup")
    source_stack = setup.find("stackup") if setup is not None else None
    source_layers = {node.vals()[0]: node for node in source_stack.find_all("layer")
                     if node.vals()} if source_stack is not None else {}
    stack = []
    for s in board.stack:
        node = source_layers.get(s.name) if not board.stack_assumed else None
        stack.append({"name": s.name, "kind": s.kind, "thickness_mm": s.thickness,
                      "eps_r": s.eps_r, "tan_d": s.tan_d,
                      "eps_r_source": "file" if node is not None and node.find("epsilon_r") is not None else "assumed",
                      "tan_d_source": "file" if node is not None and node.find("loss_tangent") is not None else "assumed"})
    classes, barrels = {}, []
    islands_of = defaultdict(list)         # net -> its island indices
    for i, island in enumerate(islands):
        islands_of[island["net"]].append(i)

    def barrel(key, net, size, drill, layers, position, source):
        # Antipads/plating are not inferred from a drill diameter. WB9 reads them.
        class_key = f"{source}:{size[0]:g}x{size[1]:g}/{drill:g}@" + ",".join(layers)
        cls = classes.setdefault(class_key, {"id": class_key, "source_kind": source,
                    "pad_size_mm": list(size), "drill_mm": drill, "layers": list(layers),
                    "stack": stack, "antipad": None, "nearest_ground_pattern": None,
                    "reuse_admissible": False, "count": 0, "ground": 0, "signal": 0})
        ground = net in refs
        cls["count"] += 1
        cls["ground" if ground else "signal"] += 1
        links = list(dict.fromkeys(island_blocks[location[(key, layer)]]["id"] for layer in layers))
        record = {"object_id": key, "source_kind": source, "net": net, "ground": ground,
                  "position": list(position), "layers": list(layers), "class_id": class_key,
                  "islands": links, "standalone_admissible": False,
                  "limitations": ["no seam at barrel before de-embedding", "antipad and plating unknown"]}
        barrels.append(record)
        if ground:
            owner = island_blocks[location[(key, layers[0])]]
            if key not in owners:
                own(owner, key)
            owner.setdefault("ground_barrels", []).append(key)
        else:
            block = _block("transition:" + key, "transition", net + " barrel", nets=[net],
                           barrels=[record], class_id=class_key, model_kind="ideal_short",
                           evidence_class="ideal", solve_scope="whole_net",
                           whole_net_islands=sorted({island_blocks[i]["id"] for i in islands_of[net]}),
                           standalone_admissible=False,
                           limitations=["ideal short (not simulated)", "feed and port discontinuity included",
                                        "no seam at barrel before de-embedding", "antipad and plating unknown"])
            if key not in owners:
                own(block, key)
            # Leave-layer interfaces are connectivity references, not admitted
            # HARP ports. A whole-net stack scene must use the terminal pad ports.
            for layer in layers:
                members = islands[location[(key, layer)]]["members"]
                leaves = any(k != key and not k.startswith("via:") for k in members)
                if leaves:
                    block["ports"].append({"node": f"{key}@{layer}", "net": net, "layer": layer,
                                           "kind": "barrel_interface", "admissible": False,
                                           "reference_conductor": None, "land_owner": owners[key]})
            blocks.append(block)
        record["owner"] = owners[key]

    for via, row in zip(board.vias, via_rows):
        barrel("via:" + row["id"], via.net, (via.size, via.size), via.drill,
               row["layers"], (via.x, via.y), "via")
    for key, data in pads.items():
        pad = data["pad"]
        if pad.kind == "thru_hole" and pad.drill > 0 and len(pad.layers) > 1:
            barrel(key, pad.net, (pad.w, pad.h), pad.drill, list(pad.layers),
                   seam_rows[key]["position"], "through_hole_pad")

    pad_records = [{"id": key, "node": data["node"], "net": data["pad"].net,
                    "component_id": data["component"]["id"], "land_owner": owners[key],
                    "layers": list(data["pad"].layers), "seam": seam_rows.get(key)} for key, data in pads.items()]
    result = {"schema": "metaclaw.board-inventory/1", "blocks": blocks, "pads": pad_records, "stack": stack,
              "barrels": barrels, "via_classes": list(classes.values()), "reference_nets": refs,
              "coverage": coverage(blocks, expected), "limitations": [
                  "inventory only; no field or network solve", "coupling between blocks is not modelled",
                  "field-model land clipping requires WB13", "standalone transitions require de-embedding"]}
    result["via_counts"] = {"total": len(via_rows),
                            "ground": sum(v.net in refs for v in board.vias),
                            "signal": sum(v.net not in refs for v in board.vias),
                            "signal_nets": sorted({v.net for v in board.vias if v.net not in refs}),
                            "through_hole_pads": sum(b["source_kind"] == "through_hole_pad" for b in barrels)}
    return result
