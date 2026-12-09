"""Token dump of KiCad files by the Python reference tree (python/metaclaw_board/sexpr.py).

Usage: python py_dump.py <file>...  (python/ on PYTHONPATH). For each file it prints
  F <lists> <atoms> <quoted>
then one line per atom in document order: "R <raw>" or, when the raw text holds a byte that would break the
line format, "H <hex of the UTF-8 raw text>"; quoted atoms whose value the reference decodes the way KiCad
does (escapes only among \\ \" \n \t) are followed by "V <hex of the UTF-8 value>". A file the reference
cannot read prints "E <message>".
"""
import re
import sys

from metaclaw_board import sexpr

SAFE_ESCAPES = re.compile(r'\\[^\\"nt]')


def line(raw):
    if any(c in raw for c in "\r\n\x0b\x0c") or raw != raw.strip():
        return "H " + raw.encode("utf-8").hex()
    return "R " + raw


def main():
    out = sys.stdout
    for path in sys.argv[1:]:
        with open(path, "rb") as f:
            text = f.read().decode("utf-8")
        try:
            root, _tail = sexpr.parse(text)
        except Exception as e:  # the reference refuses the file
            out.write(f"E {e}\n")
            continue
        lists = 0
        atoms = []
        stack = [root]
        while stack:
            x = stack.pop()
            if isinstance(x, sexpr.Atom):
                atoms.append(x)
            else:
                lists += 1
                stack.extend(reversed(x.items))
        quoted = sum(1 for a in atoms if a.quoted)
        out.write(f"F {lists} {len(atoms)} {quoted}\n")
        for a in atoms:
            out.write(line(a.text) + "\n")
            if a.quoted and not SAFE_ESCAPES.search(a.text):
                out.write("V " + a.value.encode("utf-8").hex() + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    main()
