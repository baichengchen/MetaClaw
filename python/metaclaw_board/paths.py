"""Signal paths through the WB1 copper islands and intrinsic two-terminal parts.

Net labels alone do not connect disconnected copper. Grounded two-terminal parts
are loads; connectors and unmodelled IC pins are measurement ends, never loads.
"""
from __future__ import annotations

from collections import defaultdict
import re

from .blocks import InventoryError


def channels(inventory):
    """Split grouped interconnects by electrical net and physical connectivity."""
    result = []
    for block in inventory["blocks"]:
        if block["type"] != "interconnect" or block.get("reference_structure"):
            continue
        islands = block["islands"]
        groups = [{i} for i in range(len(islands))]
        # Layer islands meet only through their shared physical pad/via objects.
        while True:
            merged = False
            for a in range(len(groups)):
                ma = {m for i in groups[a] for m in islands[i]["members"]}
                for b in range(a + 1, len(groups)):
                    mb = {m for i in groups[b] for m in islands[i]["members"]}
                    if ma & mb:
                        groups[a] |= groups.pop(b)
                        merged = True
                        break
                if merged:
                    break
            if not merged:
                break
        for index, group in enumerate(groups):
            selected = [islands[i] for i in sorted(group)]
            nets = {s["net"] for s in selected}
            if len(nets) != 1:
                raise InventoryError("One physical island names different nets")
            net = next(iter(nets))
            if not net or net in inventory["reference_nets"]:
                continue
            members = {m for s in selected for m in s["members"]}
            ports = [p for p in block["ports"] if p["pad_id"] in members]
            if not ports:
                continue
            result.append({"id": f"{block['id']}/channel:{index}", "block_id": block["id"],
                           "block_ids": [block["id"]],
                           "net": net, "ports": ports, "islands": selected,
                           "members": sorted(members)})
    # WB1 keeps separate layer owners at a barrel. The electrical channel still
    # crosses the shared physical via/pad; no seam at the barrel is invented.
    while True:
        merged = False
        for a, left in enumerate(result):
            for b in range(a + 1, len(result)):
                right = result[b]
                if left["net"] == right["net"] and set(left["members"]) & set(right["members"]):
                    left["members"] = sorted(set(left["members"]) | set(right["members"]))
                    left["islands"].extend(right["islands"])
                    left["ports"].extend(p for p in right["ports"] if p not in left["ports"])
                    left["block_ids"] = sorted(set(left["block_ids"]) | set(right["block_ids"]))
                    result.pop(b)
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break
    return result


def differential_pairs(inventory):
    """Name-based proposals only: never silently confirm or convert a pair."""
    nets = {c["net"] for c in channels(inventory)}
    proposals = []
    for net in sorted(nets):
        match = re.fullmatch(r"(.+?)(?:(_P)|([P+]))", net, re.I)
        if match:
            other = match[1] + ("_N" if match[2] else "-" if match[3] == "+" else "N")
            if other in nets:
                proposals.append({"positive": net, "negative": other, "confirmed": False,
                                  "assembled": False,
                                  "reason": "Name-based proposal; user confirmation and WB14 mixed-mode mapping required"})
    return proposals


def find_paths(inventory, start=None, *, max_hops=32):
    """Walk from an external terminal, returning each reachable terminal path."""
    if type(max_hops) is not int or not 1 <= max_hops <= 256:
        raise ValueError("max_hops must be an integer in [1, 256]")
    copper = channels(inventory)
    by_node = {}
    for channel in copper:
        for port in channel["ports"]:
            node = port["node"]
            if node in by_node and by_node[node]["id"] != channel["id"]:
                raise InventoryError(f"Ambiguous copper channel at {node}")
            by_node[node] = channel
    ends = {node for b in inventory["blocks"] if b["type"] == "external"
            for p in b["ports"] for node in p.get("nodes", [p["node"]])}
    series, shunts = defaultdict(list), defaultdict(list)
    refs = set(inventory["reference_nets"])
    for block in inventory["blocks"]:
        if block["type"] in ("rfic", "componentN"):
            ends.update(n for p in block["ports"] for n in p.get("nodes", [p["node"]]))
        if block["type"] != "component2" or block.get("reference", "").upper().startswith(("J", "P")):
            continue
        ports = block["ports"]
        ground = [p for p in ports if p["net"] in refs]
        signal = [p for p in ports if p["net"] not in refs]
        if len(signal) == 1 and ground:
            for node in signal[0].get("nodes", [signal[0]["node"]]):
                shunts[node].append(block["id"])
        elif len(signal) == 2:
            for here, there in (signal, signal[::-1]):
                for node in here.get("nodes", [here["node"]]):
                    series[node].append((block, there["node"]))
    if start is not None and (not isinstance(start, str) or start not in ends or start not in by_node):
        raise ValueError(f"Start terminal {start!r} is not an external signal terminal")
    starts = [start] if start is not None else sorted(ends & by_node.keys())
    found, seen = [], set()

    def emit(origin, end, steps, visited, reason=None):
        key = (origin, end, tuple((s["type"], s["id"]) for s in steps))
        if key in seen:
            return
        seen.add(key)
        load_ids = sorted({load for c in copper if c["id"] in visited
                           for p in c["ports"] for load in shunts[p["node"]]})
        found.append({"schema": "metaclaw.board-path/1", "id": f"{origin}->{end}",
                      "start": origin, "end": end, "steps": steps, "shunts": load_ids,
                      "stop_reason": reason or "external or unmodelled pin; no load assumed"})

    def walk(origin, entry, steps, visited, used):
        channel = by_node.get(entry)
        if channel is None or channel["id"] in visited:
            return
        visited = visited | {channel["id"]}
        if len(used) >= max_hops:
            emit(origin, entry, steps, visited, "hop limit; remaining network unassembled")
            return
        for port in channel["ports"]:
            node = port["node"]
            if node == entry:
                continue
            next_steps = steps + [{"type": "interconnect", "id": channel["id"],
                                   "net": channel["net"], "entry": entry, "exit": node}]
            if node in ends and node != origin:
                emit(origin, node, next_steps, visited)
                continue
            for component, target in series[node]:
                if component["id"] not in used:
                    walk(origin, target, next_steps + [{"type": "component2", "id": component["id"],
                         "reference": component["reference"], "entry": node, "exit": target}],
                         visited, used | {component["id"]})

    for origin in starts:
        walk(origin, origin, [], set(), set())
    return found


def find_path(inventory, start, end=None, *, max_hops=32):
    matches = [p for p in find_paths(inventory, start, max_hops=max_hops)
               if end is None or p["end"] == end]
    if len(matches) != 1:
        raise ValueError(f"Expected one path from {start} to {end or 'an external terminal'}; found {len(matches)}")
    return matches[0]
