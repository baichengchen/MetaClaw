"""Byte-preserving board edits on the lossless S-expression tree.

A :class:`Document` holds the exact file text. Every operation changes only the
nodes it names; ``Document.text()`` reproduces all other bytes unchanged,
including CRLF line ends, tabs and embedded data. Operations return change
records and never write a file; revisions.py owns storage.
"""
from __future__ import annotations

import math
from pathlib import Path
import uuid as uuidlib

from . import sexpr
from .sexpr import Atom, Node, quote

MIN_WIDTH_MM, MAX_WIDTH_MM = 0.001, 25.0


class EditError(ValueError):
    """An edit that cannot be expressed on this board; nothing was changed."""


def load_text(path):
    """Exact file text: bytes decoded as UTF-8 with no newline translation."""
    return Path(path).read_bytes().decode("utf-8")


def fmt(value):
    """KiCad's millimetre formatting: at most six decimals (1 nm), no trailing zeros."""
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def node_uuid(node):
    for key in ("uuid", "tstamp"):
        child = node.find(key)
        if child is not None and child.vals():
            return child.vals()[0]
    return ""


class Document:
    def __init__(self, text):
        if not isinstance(text, str):
            raise EditError("Board text must be a string")
        self.root, self.tail = sexpr.parse(text)
        if self.root is None or self.root.head != "kicad_pcb":
            raise EditError("Not a KiCad board file")
        self.newline = "\r\n" if "\r\n" in text else "\n"
        self.shared = False
        self.frozen = False
        self._texts = None            # id(top-level node) -> (node, its exact text), for nodes that never change

    @classmethod
    def load(cls, path):
        return cls(load_text(path))

    @classmethod
    def from_base(cls, base, text):
        """The frozen document of ``text``, parsing only what differs from the frozen document ``base``.

        A top-level item whose exact text (with the whitespace before it) is
        also an item of ``base`` is that item itself; every other item is
        parsed from its own text. The tree equals ``Document(text)``'s tree
        token for token, because a top-level item is delimited by its own
        parentheses. Returns None when that cannot be shown cheaply (``base``
        not frozen, items between atoms of the root, or a text that the result
        does not reproduce); the caller then parses the whole text.
        """
        if not isinstance(text, str) or not getattr(base, "frozen", False) or not base._texts:
            return None
        items = base.root.items
        first = next((i for i, c in enumerate(items) if isinstance(c, Node)), len(items))
        if first == 0 or any(not isinstance(c, Node) for c in items[first:]):
            return None
        prefix = base.root.ws + "(" + "".join(a.ws + a.text for a in items[:first])
        if not text.startswith(prefix):
            return None
        try:
            spans = sexpr.top_level_spans(text)
        except ValueError:
            return None
        if not spans or spans[0][1] < len(prefix):
            return None
        close = text.rfind(")")
        ws_close, tail = text[spans[-1][2]:close], text[close + 1:]
        if close < spans[-1][2] or ws_close.strip() or tail.strip():
            return None
        known = {}
        for node, node_text in base._texts.values():
            known.setdefault(node_text, node)
        nodes, texts, position = [], {}, len(prefix)
        for _, start, end in spans:
            gap = text[position:start]
            if gap.strip():
                return None
            node_text = gap + text[start:end]
            node = known.get(node_text)
            if node is None or id(node) in texts:           # changed, new, or a second copy of the same text
                try:
                    node, rest = sexpr.parse(node_text)
                except ValueError:
                    return None
                if not isinstance(node, Node) or rest:
                    return None
            nodes.append(node)
            texts[id(node)] = (node, node_text)
            position = end
        doc = cls.__new__(cls)
        doc.root = Node(list(items[:first]) + nodes, base.root.ws, ws_close)
        doc.tail = tail
        if doc.root.head != "kicad_pcb":
            return None
        doc.newline = "\r\n" if "\r\n" in text else "\n"
        doc.shared, doc.frozen, doc._texts = False, True, texts
        return doc if doc.text() == text else None

    def fork(self):
        """A document that starts as this one and never changes it (copy on write).

        The fork has its own list of top-level items and shares the items
        themselves. Operations replace a top-level item by a changed copy
        (:meth:`own`) or insert, remove or replace whole items, so this
        document's tree and text stay exactly as they are.
        """
        other = Document.__new__(Document)
        other.root = Node(list(self.root.items), self.root.ws, self.root.ws_close)
        other.tail, other.newline, other.shared = self.tail, self.newline, True
        other.frozen, other._texts = False, self._texts if self.frozen else None
        return other

    def freeze(self, text=None):
        """Make this document read-only and remember the text of each top-level item.

        A frozen document refuses every edit; its forks reuse the remembered
        text of the items they share with it, so their :meth:`text` writes only
        what the edit changed. ``text`` is the exact text this document was
        parsed from (the items' texts are then sliced from it).
        """
        texts = {}
        nodes = self.top()
        spans = sexpr.top_level_spans(text) if text is not None else None
        if spans is not None and len(spans) == len(nodes):
            for node, (_, start, end) in zip(nodes, spans):
                texts[id(node)] = (node, node.ws + text[start:end])
        else:
            text = None
            for node in nodes:
                texts[id(node)] = (node, sexpr.dumps(node))
        self.frozen, self._texts = True, texts
        if text is not None and self.text() != text:          # never trust a slice that does not reproduce the file
            self._texts = {id(node): (node, sexpr.dumps(node)) for node in nodes}
        return self

    def _writable(self):
        if self.frozen:
            raise EditError("This document is read-only; edit a fork of it")

    def node_text(self, node):
        """Exact text of a top-level item, with the whitespace before it."""
        hit = self._texts.get(id(node)) if self._texts is not None else None
        return hit[1] if hit is not None and hit[0] is node else sexpr.dumps(node)

    def own(self, node):
        """``node`` (a top-level item) as an item this document may change in place."""
        self._writable()
        if not self.shared:
            return node
        private = sexpr.clone(node)
        self.root.items[next(i for i, c in enumerate(self.root.items) if c is node)] = private
        return private

    def text(self):
        if self._texts is None:
            return sexpr.dumps(self.root, self.tail)
        root = self.root
        out = [root.ws, "("]
        for child in root.items:
            out.append(self.node_text(child) if isinstance(child, Node) else child.ws + child.text)
        out += [root.ws_close, ")", self.tail]
        return "".join(out)

    def copy(self):
        return Document(self.text())

    # ---- lookup ------------------------------------------------------------
    def top(self):
        return [c for c in self.root.items[1:] if isinstance(c, Node)]

    def find_top(self, identity):
        return next((c for c in self.top() if node_uuid(c) == identity), None)

    def indent(self):
        """Whitespace KiCad places before a top-level item in this file."""
        first = next((c for c in self.top() if c.head in ("footprint", "segment", "net", "layers")), None)
        return first.ws if first is not None else self.newline + "\t"

    # ---- generic node edits -------------------------------------------------
    def parse_block(self, block):
        """Parse a single node written with LF line ends, converted to this file's line ends."""
        text = block.replace("\r\n", "\n").replace("\n", self.newline)
        node, tail = sexpr.parse(text)
        if node is None or tail.strip():
            raise EditError("Inserted block must be one S-expression")
        return node

    def insert(self, node, index):
        self._writable()
        node.ws = self.indent()
        self.root.items.insert(index, node)

    def remove(self, identity):
        self._writable()
        node = self.find_top(identity)
        if node is None:
            raise EditError(f"Object {identity} is not on this board")
        self.root.items.remove(node)
        return node

    def replace(self, identity, new_node):
        self._writable()
        node = self.find_top(identity)
        if node is None:
            raise EditError(f"Object {identity} is not on this board")
        new_node.ws = node.ws
        self.root.items[self.root.items.index(node)] = new_node
        return node


def _net(node, nets):
    child = node.find("net")
    if child is None:
        return ""
    atoms = [a for a in child.items[1:] if isinstance(a, Atom)]
    if len(atoms) >= 2:
        return atoms[1].value
    if not atoms:
        return ""
    if atoms[0].quoted:
        return atoms[0].value
    try:
        return nets.get(int(atoms[0].text), "")
    except ValueError:
        return atoms[0].value


def net_table(doc):
    out = {}
    for n in doc.root.find_all("net"):
        vals = n.vals()
        if len(vals) >= 2 and vals[0].lstrip("-").isdigit():
            out[int(vals[0])] = vals[1]
    return out


def tracks(doc):
    """Top-level segment and arc nodes as (node, uuid, net, layer, width)."""
    nets, rows = net_table(doc), []
    for node in doc.top():
        if node.head not in ("segment", "arc"):
            continue
        layer = node.find("layer")
        width = node.find("width")
        if layer is None or width is None or not layer.vals():
            continue
        rows.append((node, node_uuid(node), _net(node, nets), layer.vals()[0], float(width.vals()[0])))
    return rows


def set_track_width(doc, net, layer, width, segments=None, rows=None):
    """Set ``width`` (mm) on the chosen segments of ``net`` on ``layer``.

    ``segments`` is a list of track UUIDs; ``None`` selects every segment and arc of
    the net on that layer. Returns per-segment change records. Unknown, duplicate
    or foreign segment IDs refuse the whole edit. ``rows`` is the track table of
    this document from one :func:`tracks` call, for a caller that sets several
    widths; it is kept in step with the changes.
    """
    if type(width) not in (int, float) or not math.isfinite(width) or not MIN_WIDTH_MM <= width <= MAX_WIDTH_MM:
        raise EditError(f"width must be finite and in [{MIN_WIDTH_MM}, {MAX_WIDTH_MM}] mm")
    if rows is None:
        rows = tracks(doc)
    chosen = [r for r in rows if r[2] == net and r[3] == layer]
    if segments is not None:
        if not isinstance(segments, list) or not segments or any(not isinstance(s, str) for s in segments):
            raise EditError("segments must be a nonempty list of track ids")
        if len(set(segments)) != len(segments):
            raise EditError("segments contains a duplicate id")
        by_id = {r[1]: r for r in rows}
        for s in segments:
            if s not in by_id:
                raise EditError(f"Track {s} is not on this board")
            if by_id[s][2] != net or by_id[s][3] != layer:
                raise EditError(f"Track {s} is on {by_id[s][2]!r}/{by_id[s][3]}, not {net!r}/{layer}")
        chosen = [by_id[s] for s in segments]
    if not chosen:
        raise EditError(f"Net {net!r} has no tracks on {layer}")
    text = fmt(width)
    changes = []
    for row in chosen:
        node, identity, _, _, old = row
        if node.find("width").items[1].text == text:
            continue
        private = doc.own(node)
        private.find("width").items[1].text = text
        # The table stays true for a later call: the row holds the item this document owns and its new width.
        rows[next(i for i, r in enumerate(rows) if r is row)] = (private,) + row[1:4] + (float(text),)
        changes.append({"change": "modified", "kind": "track", "id": identity, "net": net, "layer": layer,
                        "before": {"width_mm": old}, "after": {"width_mm": float(text)}})
    return changes


# ---- mounting holes ---------------------------------------------------------

M3 = {"name": "MountingHole_3.2mm_M3", "drill_mm": 3.2, "pad_mm": 6.4, "courtyard_radius_mm": 3.45,
      "comment_radius_mm": 3.2, "library": "MountingHole"}
# Text copied from KiCad 10.0.8's MountingHole.pretty/MountingHole_3.2mm_M3{,_Pad}.kicad_mod
# (generated by kicad-footprint-generator mountinghole.py); tests compare geometry with the
# installed library when it is present.
_DESCR = {False: "Mounting Hole 3.2mm, M3, no annular, generated by kicad-footprint-generator mountinghole.py",
          True: "Mounting Hole 3.2mm, M3, generated by kicad-footprint-generator mountinghole.py"}


def hole_spec(plated=False, net=None, drill_mm=None, pad_mm=None, library_link=False):
    """A mounting-hole specification equivalent to KiCad's MountingHole_3.2mm_M3 (or _Pad)."""
    spec = dict(M3)
    spec["plated"] = bool(plated)
    if drill_mm is not None or pad_mm is not None:
        raise EditError("Only KiCad's MountingHole_3.2mm_M3 geometry is supported")
    spec["footprint"] = f"{M3['library']}:{M3['name']}" + ("_Pad" if plated else "")
    # Without a link KiCad's DRC library check ("library not in the configuration")
    # does not depend on the local footprint-library table; the geometry is unchanged.
    spec["library_link"] = bool(library_link)
    spec["net"] = net if plated else None
    if plated and (not isinstance(net, str) or not net):
        raise EditError("A plated mounting hole needs the net of its pad (for example the ground net)")
    spec["copper_radius_mm"] = spec["pad_mm"] / 2 if plated else spec["drill_mm"] / 2
    return spec


def _uuid():
    return str(uuidlib.uuid4())


def mounting_hole_block(spec, x, y, reference, identities=None):
    """KiCad 10 board text for one mounting-hole footprint at (x, y), LF line ends.

    The Reference property is hidden so the label adds no silkscreen to the board.
    """
    ids = list(identities) if identities else [_uuid() for _ in range(9)]
    plated = spec["plated"]
    name = spec["name"] + ("_Pad" if plated else "")
    font = ("\t\t\t(effects\n\t\t\t\t(font\n\t\t\t\t\t(size 1 1)\n\t\t\t\t\t(thickness 0.15)\n"
            "\t\t\t\t)\n\t\t\t)\n")
    small = "\t\t\t(effects\n\t\t\t\t(font\n\t\t\t\t\t(size 1.27 1.27)\n\t\t\t\t)\n\t\t\t)\n"
    if plated:
        pad = (f'\t\t(pad "1" thru_hole circle\n\t\t\t(at 0 0)\n\t\t\t(size {fmt(spec["pad_mm"])} {fmt(spec["pad_mm"])})\n'
               f'\t\t\t(drill {fmt(spec["drill_mm"])})\n\t\t\t(layers "*.Cu" "*.Mask")\n'
               f'\t\t\t(remove_unused_layers no)\n\t\t\t(net {quote(spec["net"])})\n\t\t\t(zone_connect 2)\n'
               f'\t\t\t(uuid "{ids[8]}")\n\t\t)\n')
    else:
        pad = (f'\t\t(pad "" np_thru_hole circle\n\t\t\t(at 0 0)\n\t\t\t(size {fmt(spec["drill_mm"])} {fmt(spec["drill_mm"])})\n'
               f'\t\t\t(drill {fmt(spec["drill_mm"])})\n\t\t\t(layers "*.Cu" "*.Mask")\n\t\t\t(uuid "{ids[8]}")\n\t\t)\n')
    lib_id = f'{spec["library"]}:{name}' if spec.get("library_link") else name
    return (f'(footprint "{lib_id}"\n'
            f'\t\t(layer "F.Cu")\n\t\t(uuid "{ids[0]}")\n\t\t(at {fmt(x)} {fmt(y)})\n'
            f'\t\t(descr "{_DESCR[plated]}")\n\t\t(tags "mountinghole M3")\n'
            f'\t\t(property "Reference" {quote(reference)}\n\t\t\t(at 0 -4.15 0)\n\t\t\t(layer "F.SilkS")\n'
            f'\t\t\t(hide yes)\n\t\t\t(uuid "{ids[1]}")\n{font}\t\t)\n'
            f'\t\t(property "Value" "{name}"\n\t\t\t(at 0 4.15 0)\n\t\t\t(layer "F.Fab")\n'
            f'\t\t\t(uuid "{ids[2]}")\n{font}\t\t)\n'
            f'\t\t(property "Datasheet" ""\n\t\t\t(at 0 0 0)\n\t\t\t(layer "F.Fab")\n\t\t\t(hide yes)\n'
            f'\t\t\t(uuid "{ids[3]}")\n{small}\t\t)\n'
            f'\t\t(property "Description" ""\n\t\t\t(at 0 0 0)\n\t\t\t(layer "F.Fab")\n\t\t\t(hide yes)\n'
            f'\t\t\t(uuid "{ids[4]}")\n{small}\t\t)\n'
            f'\t\t(attr exclude_from_pos_files exclude_from_bom)\n'
            f'\t\t(duplicate_pad_numbers_are_jumpers no)\n'
            f'\t\t(fp_circle\n\t\t\t(center 0 0)\n\t\t\t(end {fmt(spec["comment_radius_mm"])} 0)\n'
            f'\t\t\t(stroke\n\t\t\t\t(width 0.15)\n\t\t\t\t(type solid)\n\t\t\t)\n\t\t\t(fill no)\n'
            f'\t\t\t(layer "Cmts.User")\n\t\t\t(uuid "{ids[5]}")\n\t\t)\n'
            f'\t\t(fp_circle\n\t\t\t(center 0 0)\n\t\t\t(end {fmt(spec["courtyard_radius_mm"])} 0)\n'
            f'\t\t\t(stroke\n\t\t\t\t(width 0.05)\n\t\t\t\t(type solid)\n\t\t\t)\n\t\t\t(fill no)\n'
            f'\t\t\t(layer "F.CrtYd")\n\t\t\t(uuid "{ids[6]}")\n\t\t)\n'
            f'\t\t(fp_text user "${{REFERENCE}}"\n\t\t\t(at 0 0 0)\n\t\t\t(layer "F.Fab")\n'
            f'\t\t\t(uuid "{ids[7]}")\n{font}\t\t)\n'
            f'{pad}\t\t(embedded_fonts no)\n\t)')


def references(doc):
    out = set()
    for fp in doc.root.find_all("footprint"):
        for prop in fp.find_all("property"):
            vals = prop.vals()
            if len(vals) >= 2 and vals[0] == "Reference":
                out.add(vals[1])
        for text in fp.find_all("fp_text"):
            vals = text.vals()
            if len(vals) >= 2 and vals[0] == "reference":
                out.add(vals[1])
    return out


def next_reference(doc, prefix="H", taken=(), known=None):
    """The first free ``prefix``N; ``known`` is ``references(doc)`` when the caller already has it."""
    used = (references(doc) if known is None else set(known)) | set(taken)
    n = 1
    while f"{prefix}{n}" in used:
        n += 1
    return f"{prefix}{n}"


def _layer_of(node):
    layer = node.find("layer")
    return layer.vals()[0] if layer is not None and layer.vals() else ""


def add_mounting_hole(doc, x, y, spec, reference=None, identities=None, known=None):
    """Insert one mounting-hole footprint where KiCad keeps it: front side first, then by UUID.

    ``known`` is the set of references in ``doc`` when the caller keeps it (it is
    updated with the new one); without it the document is read again.
    """
    for v, label in ((x, "x_mm"), (y, "y_mm")):
        if type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e5:
            raise EditError(f"{label} must be a finite coordinate in mm")
    used = references(doc) if known is None else known
    reference = reference or next_reference(doc, known=used)
    if reference in used:
        raise EditError(f"Reference {reference} is already used")
    if known is not None:
        known.add(reference)
    node = doc.parse_block(mounting_hole_block(spec, x, y, reference, identities))
    identity = node_uuid(node)
    footprints = [i for i, c in enumerate(doc.root.items) if isinstance(c, Node) and c.head == "footprint"]
    # KiCad writes the front-side footprints first, then the back-side ones, each group in UUID
    # order (seen in KiCad 10.0.8 saves): the hole, a front-side footprint, goes into the first group.
    front = [i for i in footprints if _layer_of(doc.root.items[i]) == "F.Cu"]
    after = [i for i in front if node_uuid(doc.root.items[i]) > identity]
    if after:
        index = after[0]
    elif front:
        index = front[-1] + 1
    elif footprints:
        index = footprints[0]
    else:
        index = next((i for i, c in enumerate(doc.root.items) if isinstance(c, Node)
                      and c.head in ("segment", "arc", "via", "zone", "gr_line")), len(doc.root.items))
    doc.insert(node, index)
    return {"change": "added", "kind": "mounting_hole", "id": identity, "reference": reference,
            "net": spec["net"], "layer": "*.Cu", "footprint": spec["footprint"],
            "before": None, "after": {"position_mm": [float(fmt(x)), float(fmt(y))], "drill_mm": spec["drill_mm"],
                                      "pad_mm": spec["pad_mm"] if spec["plated"] else None, "plated": spec["plated"],
                                      "courtyard_radius_mm": spec["courtyard_radius_mm"]}}


def remove_object(doc, identity):
    node = doc.remove(identity)
    return {"change": "removed", "kind": node.head, "id": identity, "before": {"text_bytes": len(sexpr.dumps(node))},
            "after": None}


def zones_from_text(text):
    """(values of the ``version`` node or None, {zone uuid: its "(zone ...)" text}) of a board text.

    Only the top-level blocks are located (:func:`sexpr.top_level_spans`); no
    tree of the whole file is built. A zone's text is exactly what
    ``sexpr.dumps`` gives for its parsed node without the leading whitespace.
    """
    version, zones = None, {}
    for head, start, end in sexpr.top_level_spans(text):
        if head == "version" and version is None:
            version = sexpr.parse(text[start:end])[0].vals()
        elif head == "zone":
            block = text[start:end]
            ids = {}
            for key, a, b in sexpr.top_level_spans(block):
                if key in ("uuid", "tstamp") and key not in ids:
                    ids[key] = sexpr.parse(block[a:b])[0].vals()
            identity = next((ids[key][0] for key in ("uuid", "tstamp") if ids.get(key)), "")
            zones[identity] = block
    return version, zones


def splice_zones(doc, refilled):
    """Copy KiCad-refilled zones into ``doc`` where they differ; returns changed zone UUIDs.

    ``refilled`` is KiCad's saved board as a :class:`Document`, or the zone
    texts of :func:`zones_from_text` (then only the zones that differ are parsed).
    """
    if isinstance(refilled, Document):
        theirs = {}
        for z in refilled.root.find_all("zone"):
            theirs[node_uuid(z)] = z                      # a repeated id keeps the last zone, as before
    else:
        theirs = refilled
    changed = []
    first = {}
    for index, node in enumerate(doc.root.items):
        if isinstance(node, Node) and node_uuid(node):
            first.setdefault(node_uuid(node), index)
    for zone in doc.root.find_all("zone"):
        identity = node_uuid(zone)
        other = theirs.get(identity)
        if other is None:
            raise EditError(f"KiCad refill output lacks zone {identity}")
        if isinstance(other, str):
            other = sexpr.parse(other)[0] if other != doc.node_text(zone).lstrip() else None
        elif sexpr.dumps(other).lstrip() == doc.node_text(zone).lstrip():
            other = None
        if other is not None:
            if identity in first:        # the top-level item with this id, as Document.replace finds it
                doc._writable()
                old = doc.root.items[first[identity]]
                other.ws = old.ws
                doc.root.items[first[identity]] = other
            else:
                doc.replace(identity, other)
            changed.append(identity)
    return changed


# ---- vias and components (WEB-038) ---------------------------------------------
# General edits beyond the three planners. Each one changes only the atoms or the
# top-level items it names, so every other byte of the file is reproduced.

MIN_VIA_MM, MAX_VIA_MM = 0.05, 10.0
FREE_YES_VERSION = 20240108      # KiCad 8 writes "(free yes)"; older files write a bare "(free)"
_AFTER_VIAS = ("zone", "group", "generated", "embedded_fonts", "embedded_files")


def _first_number(node, key):
    """(atom, value) of the first numeric atom of child ``key``; (None, None) when it has none."""
    child = node.find(key) if node is not None else None
    for atom in (child.items[1:] if child is not None else ()):
        if isinstance(atom, Atom) and not atom.quoted:
            try:
                return atom, float(atom.text)
            except ValueError:
                continue
    return None, None


def _position(node):
    """([x atom, y atom], x, y) of a node's ``(at x y ...)``; (None, None, None) when it has none."""
    at = node.find("at")
    atoms = [a for a in (at.items[1:] if at is not None else ()) if isinstance(a, Atom)]
    try:
        return atoms[:2], float(atoms[0].text), float(atoms[1].text)
    except (IndexError, ValueError):
        return None, None, None


def _length(value, label, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise EditError(f"{label} must be finite and in [{low}, {high}] mm")
    return float(fmt(value))


def _coordinate(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e5:
        raise EditError(f"{label} must be a finite coordinate in mm")
    return float(fmt(value))


def _ids(values, label):
    if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v for v in values):
        raise EditError(f"{label} must be a nonempty list of ids")
    if len(set(values)) != len(values):
        raise EditError(f"{label} contains a duplicate id")
    return values


def vias(doc):
    """Top-level vias as dicts: node, id, net, x, y, size, drill (None when the file leaves one out), layers."""
    nets, rows = net_table(doc), []
    for node in doc.top():
        if node.head != "via":
            continue
        _, x, y = _position(node)
        layers = node.find("layers")
        rows.append({"node": node, "id": node_uuid(node), "net": _net(node, nets), "x": x, "y": y,
                     "size": _first_number(node, "size")[1], "drill": _first_number(node, "drill")[1],
                     "layers": layers.vals() if layers is not None else []})
    return rows


def _chosen_vias(doc, identities, net, label):
    rows = vias(doc)
    if identities is not None:
        by_id = {r["id"]: r for r in rows if r["id"]}
        chosen = []
        for identity in _ids(identities, "vias"):
            if identity not in by_id:
                raise EditError(f"Via {identity} is not on this board")
            if net is not None and by_id[identity]["net"] != net:
                raise EditError(f"Via {identity} is on {by_id[identity]['net']!r}, not {net!r}")
            chosen.append(by_id[identity])
        return chosen
    if not isinstance(net, str) or not net:
        raise EditError(f"{label} needs vias (a list of via ids) or net")
    chosen = [r for r in rows if r["net"] == net]
    if not chosen:
        raise EditError(f"Net {net!r} has no vias")
    return chosen


def _via_layers(row):
    return "-".join(row["layers"]) if row["layers"] else "*.Cu"


def set_via_size(doc, size=None, drill=None, vias=None, net=None):
    """Set the pad diameter and/or the drill (mm) of the chosen vias.

    ``vias`` is a list of via ids; without it every via of ``net`` is chosen
    (with both, each id must be on ``net``). Only the number atoms of ``size``
    and ``drill`` change. A via whose drill would not be smaller than its pad,
    or that has no explicit ``size``/``drill`` to change, refuses the whole edit.
    """
    if size is None and drill is None:
        raise EditError("set_via_size needs size_mm, drill_mm or both")
    size = _length(size, "size_mm", MIN_VIA_MM, MAX_VIA_MM) if size is not None else None
    drill = _length(drill, "drill_mm", MIN_VIA_MM, MAX_VIA_MM) if drill is not None else None
    chosen = _chosen_vias(doc, vias, net, "set_via_size")
    for row in chosen:                        # refuse before anything changes
        for key, wanted in (("size", size), ("drill", drill)):
            if row[key] is None and (wanted is not None or key == "size"):
                raise EditError(f"Via {row['id']} has no explicit {key} in the file")
        new_size = size if size is not None else row["size"]
        new_drill = drill if drill is not None else row["drill"]
        if new_drill is not None and new_drill >= new_size:
            raise EditError(f"Via {row['id']}: drill {fmt(new_drill)} mm must be smaller than its pad "
                            f"{fmt(new_size)} mm")
    changes = []
    for row in chosen:
        node, wanted = row["node"], {"size": size, "drill": drill}
        if all(v is None or _first_number(node, k)[0].text == fmt(v) for k, v in wanted.items()):
            continue
        private = doc.own(node)
        for key, value in wanted.items():
            if value is not None:
                _first_number(private, key)[0].text = fmt(value)
        changes.append({"change": "modified", "kind": "via", "id": row["id"], "net": row["net"],
                        "layer": _via_layers(row), "position_mm": [row["x"], row["y"]],
                        "before": {"size_mm": row["size"], "drill_mm": row["drill"]},
                        "after": {"size_mm": size if size is not None else row["size"],
                                  "drill_mm": drill if drill is not None else row["drill"]}})
    return changes


def _routed(doc):
    return [n for n in doc.top() if n.head in ("segment", "arc", "via")]


def net_names(doc):
    """Every net name this document declares or uses on a track, via, pad or zone."""
    table = net_table(doc)
    names = {name for name in table.values() if name}
    for node in doc.top():
        if node.head in ("segment", "arc", "via", "zone"):
            names.add(_net(node, table))
        elif node.head == "footprint":
            names.update(_net(pad, table) for pad in node.find_all("pad"))
    names.discard("")
    return names


def net_reference(doc, net):
    """The ``(net ...)`` child, as text, that this file writes on a routed item of ``net``.

    Copied from a track or via already on the net when there is one. Otherwise
    the file's own convention decides (a quoted name, or the number of its net
    table); a file that shows neither refuses, so no convention is guessed.
    """
    if not isinstance(net, str) or not net:
        raise EditError("net must be a nonempty net name")
    table = net_table(doc)
    style = None
    samples = _routed(doc) + [pad for fp in doc.top() if fp.head == "footprint" for pad in fp.find_all("pad")]
    for node in samples:
        child = node.find("net")
        atoms = [a for a in (child.items[1:] if child is not None else ()) if isinstance(a, Atom)]
        if not atoms:
            continue
        if node.head != "pad" and _net(node, table) == net:
            return sexpr.dumps(child).lstrip()
        if style is None:
            # A pad written (net 3 "GND") belongs to a file whose tracks write (net 3).
            style = "name" if len(atoms) == 1 and atoms[0].quoted else "number"
    if net not in net_names(doc):
        raise EditError(f"Net {net!r} is not on this board")
    if style == "name":
        return f"(net {quote(net)})"
    number = next((k for k, v in sorted(table.items()) if v == net), None)
    if style == "number" and number is not None:
        return f"(net {number})"
    raise EditError(f"This file does not show how it writes the net of a routed item; net {net!r} cannot be "
                    "referenced without guessing")


def _multiline(doc):
    """Whether this file writes one child per line (KiCad 8 and later) in its routed items."""
    for node in _routed(doc) or doc.top():
        return any("\n" in c.ws for c in node.items[1:])
    return True


def _id_key(doc):
    for node in doc.top():
        for key in ("uuid", "tstamp"):
            if node.find(key) is not None:
                return key
    return "uuid"


def _version(doc):
    node = doc.root.find("version")
    try:
        return int(node.vals()[0]) if node is not None else 0
    except (ValueError, IndexError):
        return 0


def via_block(doc, x, y, size, drill, net, identity=None, free=True):
    """Board text of one through via in this file's own style (line layout, net reference, id key)."""
    children = [f"(at {fmt(x)} {fmt(y)})", f"(size {fmt(size)})", f"(drill {fmt(drill)})", '(layers "F.Cu" "B.Cu")']
    if free:                                  # a via that keeps its net without a track (stitching)
        children.append("(free yes)" if _version(doc) >= FREE_YES_VERSION else "(free)")
    children += [net_reference(doc, net), f'({_id_key(doc)} "{identity or _uuid()}")']
    if _multiline(doc):
        return "(via\n" + "".join(f"\t\t{child}\n" for child in children) + "\t)"
    return "(via " + " ".join(children) + ")"


def add_via(doc, x, y, size, drill, net, identity=None, free=True):
    """Insert one through via (F.Cu to B.Cu) where KiCad keeps vias: after the last via or track."""
    x, y = _coordinate(x, "x_mm"), _coordinate(y, "y_mm")
    size = _length(size, "size_mm", MIN_VIA_MM, MAX_VIA_MM)
    drill = _length(drill, "drill_mm", MIN_VIA_MM, MAX_VIA_MM)
    if drill >= size:
        raise EditError(f"drill {fmt(drill)} mm must be smaller than the via pad {fmt(size)} mm")
    for row in vias(doc):
        if row["x"] is not None and math.hypot(row["x"] - x, row["y"] - y) < 1e-6:
            raise EditError(f"Via {row['id']} is already at ({fmt(x)}, {fmt(y)})")
    node = doc.parse_block(via_block(doc, x, y, size, drill, net, identity, free))
    items = doc.root.items
    routed = [i for i, c in enumerate(items) if isinstance(c, Node) and c.head in ("segment", "arc", "via")]
    last_via = [i for i in routed if items[i].head == "via"]
    if last_via or routed:
        index = (last_via or routed)[-1] + 1
    else:
        index = next((i for i, c in enumerate(items) if isinstance(c, Node) and c.head in _AFTER_VIAS), len(items))
    doc.insert(node, index)
    return {"change": "added", "kind": "via", "id": node_uuid(node), "net": net, "layer": "F.Cu-B.Cu",
            "before": None, "after": {"position_mm": [x, y], "size_mm": size, "drill_mm": drill, "free": bool(free)}}


def remove_vias(doc, identities=None, net=None):
    """Remove the chosen vias (ids, or every via of ``net``); nothing else changes."""
    chosen = _chosen_vias(doc, identities, net, "remove_vias")
    if any(not row["id"] for row in chosen):
        raise EditError("A via without an id cannot be removed by this edit")
    changes = []
    for row in chosen:
        doc.remove(row["id"])
        changes.append({"change": "removed", "kind": "via", "id": row["id"], "net": row["net"],
                        "layer": _via_layers(row),
                        "before": {"position_mm": [row["x"], row["y"]], "size_mm": row["size"],
                                   "drill_mm": row["drill"]}, "after": None})
    return changes


def _reference_of(node):
    for prop in node.find_all("property"):
        vals = prop.vals()
        if len(vals) >= 2 and vals[0] == "Reference":
            return vals[1]
    for text in node.find_all("fp_text"):
        vals = text.vals()
        if len(vals) >= 2 and vals[0] == "reference":
            return vals[1]
    return ""


def find_footprint(doc, component):
    """The one top-level footprint whose id or reference is ``component``."""
    if not isinstance(component, str) or not component:
        raise EditError("component must be a footprint id or a reference")
    nodes = [n for n in doc.top() if n.head == "footprint"]
    matches = [n for n in nodes if node_uuid(n) == component] or [n for n in nodes if _reference_of(n) == component]
    if not matches:
        raise EditError(f"Component {component} is not on this board")
    if len(matches) > 1:
        raise EditError(f"{len(matches)} components are called {component}; name one by its id")
    return matches[0]


def _locked(node):
    if any(isinstance(a, Atom) and a.text == "locked" for a in node.items[1:]):
        return True
    child = node.find("locked")
    return child is not None and child.vals()[:1] != ["no"]


def move_footprint(doc, component, x, y):
    """Move one footprint to (x, y) mm without turning it; only the two numbers of its ``at`` change.

    Pads, texts and graphics of a footprint are stored relative to it, so they
    follow. A rule area inside a footprint is stored in board coordinates and
    would stay behind: such a footprint is refused, as is a locked one.
    """
    x, y = _coordinate(x, "x_mm"), _coordinate(y, "y_mm")
    node = find_footprint(doc, component)
    identity, reference = node_uuid(node), _reference_of(node)
    name = reference or identity
    if not identity:
        raise EditError(f"Component {name} has no id; it cannot be tracked through an edit")
    if _locked(node):
        raise EditError(f"Component {name} is locked")
    if node.find("zone") is not None:
        raise EditError(f"Component {name} carries a rule area, which KiCad stores in board coordinates; "
                        "moving it here would leave the rule area behind")
    atoms, old_x, old_y = _position(node)
    if atoms is None:
        raise EditError(f"Component {name} has no position in the file")
    if fmt(old_x) == fmt(x) and fmt(old_y) == fmt(y):
        raise EditError(f"Component {name} is already at ({fmt(x)}, {fmt(y)})")
    private = doc.own(node)
    atoms, _, _ = _position(private)
    atoms[0].text, atoms[1].text = fmt(x), fmt(y)
    return {"change": "modified", "kind": "footprint", "id": identity, "reference": reference,
            "layer": _layer_of(node), "before": {"position_mm": [old_x, old_y]},
            "after": {"position_mm": [x, y]}}
