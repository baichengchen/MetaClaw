# Native AEDT script. Run by ansysedt.exe -RunScriptAndExit.
#
# This file intentionally avoids PyAEDT so it can create AEDT project files even
# when PyAEDT's external design-insertion layer is unavailable.

if "CAPSULE_EXECUTION_ID" not in globals() or "capsule_write_record" not in globals():
    raise RuntimeError("Use the source-only native_stage.py entrypoint before native execution")
import os
import time
import traceback

LOG = os.environ.get("METACLAW_CAPSULE_AEDT_LOG", os.path.join(os.getcwd(), "capsule_resonators_60ghz_aedt_build.log"))


def log(message):
    directory = os.path.dirname(LOG)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(LOG, "a") as f:
        f.write("[%s] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), message))


log("native AEDT script imported")

try:
    import ScriptEnv
    log("ScriptEnv import ok")
except Exception:
    log("ScriptEnv import failed")
    log(traceback.format_exc())
    raise


TOTAL_T = 2.00
SKIN_T = 0.20
CONDUCTOR_T = 1.80
CAPSULE_SHELL_T = 0.10
CAPSULE_FILL_T = 2.00
AIR_MARGIN = 2.50
FRAME_W = 0.50

OUTPUT = os.environ["METACLAW_CAPSULE_AEDT_OUTPUT"]

MANIFEST = os.environ.get(
    "METACLAW_CAPSULE_AEDT_MANIFEST",
    os.path.join(os.path.dirname(OUTPUT), "capsule_resonators_60ghz_manifest.yaml"),
)

FILL_EPSR = os.environ.get("METACLAW_CAPSULE_FILL_EPSR", "3.0")
FILL_TAND = os.environ.get("METACLAW_CAPSULE_FILL_TAND", "0.05")
SHELL_EPSR = os.environ.get("METACLAW_CAPSULE_SHELL_EPSR", "3.2")
SHELL_TAND = os.environ.get("METACLAW_CAPSULE_SHELL_TAND", "0.02")
TAG_FILTER = [
    item.strip()
    for item in os.environ.get(
        "METACLAW_CAPSULE_TAGS",
        "mini_reentrant_post,mini_h_gap,mini_spiral_slot,mini_triple_strip",
    ).split(",")
    if item.strip()
]


def mm(value):
    return "%.6fmm" % float(value)


def material(name):
    return '"%s"' % name


def box(name, mat, cx, cy, z, sx, sy, sz, color, transparency, solve_inside=True):
    return {
        "name": name,
        "material": mat,
        "x": cx - sx / 2.0,
        "y": cy - sy / 2.0,
        "z": z,
        "dx": sx,
        "dy": sy,
        "dz": sz,
        "color": color,
        "transparency": transparency,
        "solve_inside": solve_inside,
    }


def cond(name, cx, cy, sx, sy):
    return box("cond_" + name, "pec", cx, cy, SKIN_T, sx, sy, CONDUCTOR_T, "(255 135 20)", 0.05, False)


def mini_spiral_boxes():
    pts = [
        (-1.70, -1.15),
        (1.70, -1.15),
        (1.70, 1.15),
        (-1.15, 1.15),
        (-1.15, -0.60),
        (1.05, -0.60),
        (1.05, 0.55),
    ]
    out = []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if abs(y0 - y1) < 1e-9:
            out.append(cond("spiral_h_%d" % (i + 1), (x0 + x1) / 2.0, y0, abs(x1 - x0) + 0.50, 0.50))
        else:
            out.append(cond("spiral_v_%d" % (i + 1), x0, (y0 + y1) / 2.0, 0.50, abs(y1 - y0) + 0.50))
    out.append(cond("center_left", -0.40, 0.0, 0.50, 0.80))
    out.append(cond("center_right", 0.40, 0.0, 0.50, 0.80))
    return out


def shifted(source, dx, dy, prefix):
    out = []
    for b in source:
        c = dict(b)
        c["name"] = "cond_%s_%s" % (prefix, b["name"].replace("cond_", ""))
        c["x"] += dx
        c["y"] += dy
        out.append(c)
    return out


TAGS = {
    "mini_reentrant_post": {
        "width": 4.80,
        "height": 3.60,
        "note": "Smallest tag: two tall reentrant posts with loading pads.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.55, 0.0, 0.60, 2.20),
            cond("right_post", 0.55, 0.0, 0.60, 2.20),
            cond("left_top_load", -1.35, 0.95, 1.10, 0.50),
            cond("right_top_load", 1.35, 0.95, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -0.95, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -0.95, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60a": {
        "width": 4.80,
        "height": 3.60,
        "note": "60 GHz tuning candidate A: slightly shortened reentrant path.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.55, 0.0, 0.60, 2.15),
            cond("right_post", 0.55, 0.0, 0.60, 2.15),
            cond("left_top_load", -1.35, 0.925, 1.10, 0.50),
            cond("right_top_load", 1.35, 0.925, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -0.925, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -0.925, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60b": {
        "width": 4.80,
        "height": 3.60,
        "note": "60 GHz tuning candidate B: shortened reentrant path.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.55, 0.0, 0.60, 2.10),
            cond("right_post", 0.55, 0.0, 0.60, 2.10),
            cond("left_top_load", -1.35, 0.90, 1.10, 0.50),
            cond("right_top_load", 1.35, 0.90, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -0.90, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -0.90, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60c": {
        "width": 4.80,
        "height": 3.60,
        "note": "60 GHz tuning candidate C: most shortened reentrant path.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.55, 0.0, 0.60, 2.05),
            cond("right_post", 0.55, 0.0, 0.60, 2.05),
            cond("left_top_load", -1.35, 0.875, 1.10, 0.50),
            cond("right_top_load", 1.35, 0.875, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -0.875, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -0.875, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60d": {
        "width": 4.80,
        "height": 3.60,
        "note": "60 GHz tuning candidate D: slightly lengthened reentrant path.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.55, 0.0, 0.60, 2.25),
            cond("right_post", 0.55, 0.0, 0.60, 2.25),
            cond("left_top_load", -1.35, 0.975, 1.10, 0.50),
            cond("right_top_load", 1.35, 0.975, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -0.975, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -0.975, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60e": {
        "width": 4.80,
        "height": 3.80,
        "note": "60 GHz tuning candidate E: lengthened path with taller keepout frame.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.55, 0.0, 0.60, 2.35),
            cond("right_post", 0.55, 0.0, 0.60, 2.35),
            cond("left_top_load", -1.35, 1.05, 1.10, 0.50),
            cond("right_top_load", 1.35, 1.05, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -1.05, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -1.05, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60f": {
        "width": 4.80,
        "height": 4.00,
        "note": "60 GHz tuning candidate F: longest reentrant path with taller frame.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.55, 0.0, 0.60, 2.45),
            cond("right_post", 0.55, 0.0, 0.60, 2.45),
            cond("left_top_load", -1.35, 1.10, 1.10, 0.50),
            cond("right_top_load", 1.35, 1.10, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -1.10, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -1.10, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60g": {
        "width": 4.80,
        "height": 3.60,
        "note": "60 GHz tuning candidate G: wider 0.60 mm capacitive gap.",
        "port": {"x": -0.30, "y": 0.0, "z": 0.45, "dx": 0.60, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.60, 0.0, 0.60, 2.20),
            cond("right_post", 0.60, 0.0, 0.60, 2.20),
            cond("left_top_load", -1.35, 0.95, 1.10, 0.50),
            cond("right_top_load", 1.35, 0.95, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -0.95, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -0.95, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60h": {
        "width": 4.80,
        "height": 3.60,
        "note": "60 GHz tuning candidate H: narrower 0.40 mm capacitive gap.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.50, 0.0, 0.60, 2.20),
            cond("right_post", 0.50, 0.0, 0.60, 2.20),
            cond("left_top_load", -1.35, 0.95, 1.10, 0.50),
            cond("right_top_load", 1.35, 0.95, 1.10, 0.50),
            cond("left_bottom_load", -1.35, -0.95, 1.10, 0.50),
            cond("right_bottom_load", 1.35, -0.95, 1.10, 0.50),
        ],
    },
    "mini_reentrant_60i": {
        "width": 4.80,
        "height": 3.60,
        "note": "60 GHz tuning candidate I: 0.40 mm gap with slightly lighter loading pads.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 1.10},
        "boxes": [
            cond("left_post", -0.50, 0.0, 0.60, 2.20),
            cond("right_post", 0.50, 0.0, 0.60, 2.20),
            cond("left_top_load", -1.35, 0.95, 1.00, 0.50),
            cond("right_top_load", 1.35, 0.95, 1.00, 0.50),
            cond("left_bottom_load", -1.35, -0.95, 1.00, 0.50),
            cond("right_bottom_load", 1.35, -0.95, 1.00, 0.50),
        ],
    },
    "weak_reentrant_60a": {
        "width": 5.60,
        "height": 3.60,
        "note": "Weakly coupled reentrant candidate A: 0.40 mm feed gap, 0.40 mm feed-to-resonator coupling.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 0.80},
        "boxes": [
            cond("left_feed", -0.40, 0.0, 0.40, 0.80),
            cond("right_feed", 0.40, 0.0, 0.40, 0.80),
            cond("left_post", -1.25, 0.0, 0.50, 2.20),
            cond("right_post", 1.25, 0.0, 0.50, 2.20),
            cond("left_top_load", -1.70, 0.95, 1.00, 0.50),
            cond("right_top_load", 1.70, 0.95, 1.00, 0.50),
            cond("left_bottom_load", -1.70, -0.95, 1.00, 0.50),
            cond("right_bottom_load", 1.70, -0.95, 1.00, 0.50),
        ],
    },
    "weak_reentrant_60b": {
        "width": 5.60,
        "height": 3.60,
        "note": "Weakly coupled reentrant candidate B: weaker 0.50 mm feed-to-resonator coupling.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 0.80},
        "boxes": [
            cond("left_feed", -0.40, 0.0, 0.40, 0.80),
            cond("right_feed", 0.40, 0.0, 0.40, 0.80),
            cond("left_post", -1.35, 0.0, 0.50, 2.20),
            cond("right_post", 1.35, 0.0, 0.50, 2.20),
            cond("left_top_load", -1.70, 0.95, 1.00, 0.50),
            cond("right_top_load", 1.70, 0.95, 1.00, 0.50),
            cond("left_bottom_load", -1.70, -0.95, 1.00, 0.50),
            cond("right_bottom_load", 1.70, -0.95, 1.00, 0.50),
        ],
    },
    "weak_reentrant_60c": {
        "width": 5.60,
        "height": 3.80,
        "note": "Weakly coupled reentrant candidate C: longer resonator with taller frame.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 0.80},
        "boxes": [
            cond("left_feed", -0.40, 0.0, 0.40, 0.80),
            cond("right_feed", 0.40, 0.0, 0.40, 0.80),
            cond("left_post", -1.25, 0.0, 0.50, 2.35),
            cond("right_post", 1.25, 0.0, 0.50, 2.35),
            cond("left_top_load", -1.70, 1.05, 1.00, 0.50),
            cond("right_top_load", 1.70, 1.05, 1.00, 0.50),
            cond("left_bottom_load", -1.70, -1.05, 1.00, 0.50),
            cond("right_bottom_load", 1.70, -1.05, 1.00, 0.50),
        ],
    },
    "weak_reentrant_60d": {
        "width": 5.60,
        "height": 3.80,
        "note": "Weakly coupled reentrant candidate D: longer and weaker-coupled resonator.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 0.80},
        "boxes": [
            cond("left_feed", -0.40, 0.0, 0.40, 0.80),
            cond("right_feed", 0.40, 0.0, 0.40, 0.80),
            cond("left_post", -1.35, 0.0, 0.50, 2.35),
            cond("right_post", 1.35, 0.0, 0.50, 2.35),
            cond("left_top_load", -1.70, 1.05, 1.00, 0.50),
            cond("right_top_load", 1.70, 1.05, 1.00, 0.50),
            cond("left_bottom_load", -1.70, -1.05, 1.00, 0.50),
            cond("right_bottom_load", 1.70, -1.05, 1.00, 0.50),
        ],
    },
    "coupled_reentrant_60a": {
        "width": 5.60,
        "height": 3.60,
        "note": "Selective 60 GHz candidate A: longer coupling feed pads.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 1.10},
        "boxes": [
            cond("left_feed", -0.40, 0.0, 0.40, 1.40),
            cond("right_feed", 0.40, 0.0, 0.40, 1.40),
            cond("left_post", -1.25, 0.0, 0.50, 2.20),
            cond("right_post", 1.25, 0.0, 0.50, 2.20),
            cond("left_top_load", -1.70, 0.95, 1.00, 0.50),
            cond("right_top_load", 1.70, 0.95, 1.00, 0.50),
            cond("left_bottom_load", -1.70, -0.95, 1.00, 0.50),
            cond("right_bottom_load", 1.70, -0.95, 1.00, 0.50),
        ],
    },
    "coupled_reentrant_60b": {
        "width": 5.60,
        "height": 3.60,
        "note": "Selective 60 GHz candidate B: full-height coupling feed pads.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 1.10},
        "boxes": [
            cond("left_feed", -0.40, 0.0, 0.40, 2.20),
            cond("right_feed", 0.40, 0.0, 0.40, 2.20),
            cond("left_post", -1.25, 0.0, 0.50, 2.20),
            cond("right_post", 1.25, 0.0, 0.50, 2.20),
            cond("left_top_load", -1.70, 0.95, 1.00, 0.50),
            cond("right_top_load", 1.70, 0.95, 1.00, 0.50),
            cond("left_bottom_load", -1.70, -0.95, 1.00, 0.50),
            cond("right_bottom_load", 1.70, -0.95, 1.00, 0.50),
        ],
    },
    "coupled_reentrant_60c": {
        "width": 5.60,
        "height": 3.60,
        "note": "Selective 60 GHz candidate C: full-height feed with shorter resonator.",
        "port": {"x": -0.20, "y": 0.0, "z": 0.45, "dx": 0.40, "dz": 1.10},
        "boxes": [
            cond("left_feed", -0.40, 0.0, 0.40, 2.20),
            cond("right_feed", 0.40, 0.0, 0.40, 2.20),
            cond("left_post", -1.25, 0.0, 0.50, 2.05),
            cond("right_post", 1.25, 0.0, 0.50, 2.05),
            cond("left_top_load", -1.70, 0.875, 1.00, 0.50),
            cond("right_top_load", 1.70, 0.875, 1.00, 0.50),
            cond("left_bottom_load", -1.70, -0.875, 1.00, 0.50),
            cond("right_bottom_load", 1.70, -0.875, 1.00, 0.50),
        ],
    },
    "mini_h_gap": {
        "width": 5.20,
        "height": 3.60,
        "note": "Compact H-shaped reentrant gap with asymmetric loading stubs.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": [
            cond("left_rail", -1.55, 0.0, 0.50, 2.20),
            cond("right_rail", 1.55, 0.0, 0.50, 2.20),
            cond("left_center_arm", -0.75, 0.0, 1.10, 0.50),
            cond("right_center_arm", 0.75, 0.0, 1.10, 0.50),
            cond("left_top_stub", -0.95, 0.90, 1.20, 0.50),
            cond("right_bottom_stub", 0.95, -0.90, 1.20, 0.50),
        ],
    },
    "mini_spiral_slot": {
        "width": 5.20,
        "height": 4.00,
        "note": "Open spiral with center capacitive post pair.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": mini_spiral_boxes(),
    },
    "mini_triple_strip": {
        "width": 8.20,
        "height": 3.60,
        "note": "Narrow three-signature strip.",
        "port": {"x": -0.25, "y": 0.0, "z": 0.45, "dx": 0.50, "dz": 1.10},
        "boxes": shifted([cond("left", -0.42, 0.0, 0.50, 1.80), cond("right", 0.42, 0.0, 0.50, 1.80)], -2.60, 0.0, "pair")
        + shifted(
            [
                cond("left_rail", -0.70, 0.0, 0.50, 2.20),
                cond("right_rail", 0.70, 0.0, 0.50, 2.20),
                cond("left_arm", -0.35, 0.0, 0.50, 0.50),
                cond("right_arm", 0.35, 0.0, 0.50, 0.50),
            ],
            0.0,
            0.0,
            "hgap",
        )
        + shifted(
            [
                cond("bottom", 0.0, -0.95, 1.90, 0.50),
                cond("left", -0.70, 0.0, 0.50, 1.90),
                cond("right", 0.70, 0.0, 0.50, 1.90),
                cond("top_left", -0.45, 0.95, 0.50, 0.50),
                cond("top_right", 0.45, 0.95, 0.50, 0.50),
            ],
            2.60,
            0.0,
            "ring",
        ),
    },
}


def add_material(def_manager, name, epsr, tand):
    try:
        def_manager.AddMaterial(
            [
                "NAME:" + name,
                "CoordinateSystemType:=",
                "Cartesian",
                ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
                "permittivity:=",
                str(epsr),
                "dielectric_loss_tangent:=",
                str(tand),
            ]
        )
    except Exception:
        try:
            def_manager.EditMaterial(
                name,
                [
                    "NAME:" + name,
                    "CoordinateSystemType:=",
                    "Cartesian",
                    ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
                    "permittivity:=",
                    str(epsr),
                    "dielectric_loss_tangent:=",
                    str(tand),
                ],
            )
        except Exception:
            pass


def create_box(editor, b):
    editor.CreateBox(
        [
            "NAME:BoxParameters",
            "XPosition:=",
            mm(b["x"]),
            "YPosition:=",
            mm(b["y"]),
            "ZPosition:=",
            mm(b["z"]),
            "XSize:=",
            mm(b["dx"]),
            "YSize:=",
            mm(b["dy"]),
            "ZSize:=",
            mm(b["dz"]),
        ],
        [
            "NAME:Attributes",
            "Name:=",
            b["name"],
            "Flags:=",
            "",
            "Color:=",
            b["color"],
            "Transparency:=",
            b["transparency"],
            "PartCoordinateSystem:=",
            "Global",
            "UDMId:=",
            "",
            "MaterialValue:=",
            material(b["material"]),
            "SolveInside:=",
            bool(b.get("solve_inside", True)),
        ],
    )


def add_sample(editor, tag):
    sx = tag["width"] + 1.0
    sy = tag["height"] + 1.0
    create_box(
        editor,
        {
            "name": "capsule_fill_under_test",
            "material": "Capsule_Fill",
            "x": -sx / 2,
            "y": -sy / 2,
            "z": -(CAPSULE_SHELL_T + CAPSULE_FILL_T),
            "dx": sx,
            "dy": sy,
            "dz": CAPSULE_FILL_T,
            "color": "(230 180 90)",
            "transparency": 0.45,
            "solve_inside": True,
        },
    )
    create_box(
        editor,
        {
            "name": "capsule_shell",
            "material": "Capsule_Shell",
            "x": -sx / 2,
            "y": -sy / 2,
            "z": -CAPSULE_SHELL_T,
            "dx": sx,
            "dy": sy,
            "dz": CAPSULE_SHELL_T,
            "color": "(245 245 245)",
            "transparency": 0.55,
            "solve_inside": True,
        },
    )


def add_pla(editor, tag):
    sx = tag["width"]
    sy = tag["height"]
    frame_h = TOTAL_T - SKIN_T
    inner_x = -sx / 2 + FRAME_W
    inner_w = sx - 2 * FRAME_W
    create_box(
        editor,
        {
            "name": "pla_capsule_side_skin",
            "material": "Bambu_PLA",
            "x": -sx / 2,
            "y": -sy / 2,
            "z": 0.0,
            "dx": sx,
            "dy": sy,
            "dz": SKIN_T,
            "color": "(70 145 220)",
            "transparency": 0.40,
            "solve_inside": True,
        },
    )
    frames = [
        {"name": "pla_frame_top", "x": inner_x, "y": sy / 2 - FRAME_W, "z": SKIN_T, "dx": inner_w, "dy": FRAME_W, "dz": frame_h},
        {"name": "pla_frame_bottom", "x": inner_x, "y": -sy / 2, "z": SKIN_T, "dx": inner_w, "dy": FRAME_W, "dz": frame_h},
        {"name": "pla_frame_left", "x": -sx / 2, "y": -sy / 2, "z": SKIN_T, "dx": FRAME_W, "dy": sy, "dz": frame_h},
        {"name": "pla_frame_right", "x": sx / 2 - FRAME_W, "y": -sy / 2, "z": SKIN_T, "dx": FRAME_W, "dy": sy, "dz": frame_h},
    ]
    for item in frames:
        item.update({"material": "Bambu_PLA", "color": "(70 145 220)", "transparency": 0.65, "solve_inside": True})
        create_box(editor, item)


def add_port(editor, tag):
    p = tag["port"]
    editor.CreateRectangle(
        [
            "NAME:RectangleParameters",
            "IsCovered:=",
            True,
            "XStart:=",
            mm(p["x"]),
            "YStart:=",
            mm(p["y"]),
            "ZStart:=",
            mm(p["z"]),
            "Width:=",
            mm(p["dx"]),
            "Height:=",
            mm(p["dz"]),
            "WhichAxis:=",
            "Y",
        ],
        [
            "NAME:Attributes",
            "Name:=",
            "GapPortSheet",
            "Flags:=",
            "",
            "Color:=",
            "(20 220 255)",
            "Transparency:=",
            0.20,
            "PartCoordinateSystem:=",
            "Global",
            "UDMId:=",
            "",
            "MaterialValue:=",
            material("vacuum"),
            "SolveInside:=",
            True,
        ],
    )


def add_wave_port_rectangles(editor, tag):
    sx = tag["width"] + 2 * AIR_MARGIN
    sy = tag["height"] + 2 * AIR_MARGIN
    z_min = -(CAPSULE_SHELL_T + CAPSULE_FILL_T + AIR_MARGIN)
    z_max = TOTAL_T + AIR_MARGIN
    for name, z in (("Port1_Rectangle", z_min), ("Port2_Rectangle", z_max)):
        editor.CreateRectangle(
            [
                "NAME:RectangleParameters",
                "IsCovered:=",
                True,
                "XStart:=",
                mm(-sx / 2),
                "YStart:=",
                mm(-sy / 2),
                "ZStart:=",
                mm(z),
                "Width:=",
                mm(sx),
                "Height:=",
                mm(sy),
                "WhichAxis:=",
                "Z",
            ],
            [
                "NAME:Attributes",
                "Name:=",
                name,
                "Flags:=",
                "",
                "Color:=",
                "(120 255 120)",
                "Transparency:=",
                0.35,
                "PartCoordinateSystem:=",
                "Global",
                "UDMId:=",
                "",
                "MaterialValue:=",
                material("vacuum"),
                "SolveInside:=",
                True,
            ],
        )


def positive_overlap(a, b):
    for axis, size in (("x", "dx"), ("y", "dy"), ("z", "dz")):
        lo = max(a[axis], b[axis])
        hi = min(a[axis] + a[size], b[axis] + b[size])
        if hi - lo <= 1e-9:
            return False
    return True


def conductor_overlap_groups(boxes):
    groups = []
    remaining = list(boxes)
    while remaining:
        group = [remaining.pop(0)]
        changed = True
        while changed:
            changed = False
            keep = []
            for candidate in remaining:
                if any(positive_overlap(candidate, existing) for existing in group):
                    group.append(candidate)
                    changed = True
                else:
                    keep.append(candidate)
            remaining = keep
        if len(group) > 1:
            groups.append([item["name"] for item in group])
    return groups


def unite_objects(editor, object_names):
    if len(object_names) < 2:
        return
    try:
        editor.Unite(
            ["NAME:Selections", "Selections:=", ",".join(object_names)],
            ["NAME:UniteParameters", "KeepOriginals:=", False],
        )
        log("united conductors: %s" % ",".join(object_names))
    except Exception:
        log("conductor unite failed for: %s" % ",".join(object_names))
        log(traceback.format_exc())


def add_air(editor, tag):
    sx = tag["width"] + 2 * AIR_MARGIN
    sy = tag["height"] + 2 * AIR_MARGIN
    z_min = -(CAPSULE_SHELL_T + CAPSULE_FILL_T + AIR_MARGIN)
    z_max = TOTAL_T + AIR_MARGIN
    create_box(
        editor,
        {
            "name": "air_region",
            "material": "air",
            "x": -sx / 2,
            "y": -sy / 2,
            "z": z_min,
            "dx": sx,
            "dy": sy,
            "dz": z_max - z_min,
            "color": "(180 220 255)",
            "transparency": 0.90,
            "solve_inside": True,
        },
    )


def assign_boundaries_and_setup(design, tag):
    boundary = design.GetModule("BoundarySetup")
    wave_port_template = [
        "Objects:=",
        None,
        "NumModes:=",
        1,
        "UseLineModeAlignment:=",
        False,
        "DoDeembed:=",
        False,
        "RenormalizeAllTerminals:=",
        True,
        [
            "NAME:Modes",
            [
                "NAME:Mode1",
                "ModeNum:=",
                1,
                "UseIntLine:=",
                False,
                "AlignmentGroup:=",
                0,
                "CharImp:=",
                "Zpi",
                "RenormImp:=",
                "50ohm",
            ],
        ],
        "ShowReporterFilter:=",
        False,
        "ReporterFilter:=",
        [True],
        "UseAnalyticAlignment:=",
        False,
    ]
    for port_name, sheet_name in (("Port1", "Port1_Rectangle"), ("Port2", "Port2_Rectangle")):
        args = ["NAME:" + port_name] + list(wave_port_template)
        args[2] = [sheet_name]
        boundary.AssignWavePort(args)

    try:
        editor = design.SetActiveEditor("3D Modeler")
        side_faces = []
        z_min = -(CAPSULE_SHELL_T + CAPSULE_FILL_T + AIR_MARGIN)
        z_max = TOTAL_T + AIR_MARGIN
        for face in editor.GetFaceIDs("air_region"):
            center = editor.GetFaceCenter(face)
            zc = float(center[2])
            if abs(zc - z_min) > 1e-6 and abs(zc - z_max) > 1e-6:
                side_faces.append(int(face))
        if side_faces:
            boundary.AssignRadiation(["NAME:Radiation_SideFaces", "Faces:=", side_faces])
    except Exception:
        boundary.AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])

    analysis = design.GetModule("AnalysisSetup")
    analysis.InsertSetup(
        "HfssDriven",
        [
            "NAME:Setup60GHz",
            "SolveType:=",
            "Single",
            "Frequency:=",
            "60GHz",
            "MaxDeltaS:=",
            0.02,
            "UseMatrixConv:=",
            False,
            "MaximumPasses:=",
            12,
            "MinimumPasses:=",
            2,
            "MinimumConvergedPasses:=",
            2,
            "PercentRefinement:=",
            30,
            "IsEnabled:=",
            True,
        ],
    )
    analysis.InsertFrequencySweep(
        "Setup60GHz",
        [
            "NAME:Sweep55_70GHz",
            "IsEnabled:=",
            True,
            "RangeType:=",
            "LinearStep",
            "RangeStart:=",
            "55GHz",
            "RangeEnd:=",
            "70GHz",
            "RangeStep:=",
            "0.1GHz",
            "Type:=",
            "Interpolating",
            "SaveFields:=",
            False,
            "SaveRadFields:=",
            False,
        ],
    )

    try:
        report = design.GetModule("ReportSetup")
        report.CreateReport(
            "WavePort_Sparams_dB",
            "Modal Solution Data",
            "Rectangular Plot",
            "Setup60GHz : Sweep55_70GHz",
            [],
            ["Freq:=", ["All"]],
            ["X Component:=", "Freq", "Y Component:=", ["dB(S(Port1,Port1))", "dB(S(Port2,Port1))"]],
            [],
        )
    except Exception:
        pass


def build_design(project, name, tag):
    log("InsertDesign start %s" % name)
    project.InsertDesign("HFSS", name, "DrivenModal", "")
    log("InsertDesign done %s" % name)
    design = project.SetActiveDesign(name)
    log("SetActiveDesign done %s" % name)
    editor = design.SetActiveEditor("3D Modeler")
    log("SetActiveEditor done %s" % name)
    editor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
    log("units set %s" % name)
    add_sample(editor, tag)
    log("sample added %s" % name)
    add_pla(editor, tag)
    log("pla added %s" % name)
    for b in tag["boxes"]:
        log("creating conductor %s" % b["name"])
        create_box(editor, b)
    log("conductors added %s" % name)
    for group in conductor_overlap_groups(tag["boxes"]):
        unite_objects(editor, group)
    log("conductor boolean cleanup done %s" % name)
    add_port(editor, tag)
    log("port sheet added %s" % name)
    add_air(editor, tag)
    log("air added %s" % name)
    add_wave_port_rectangles(editor, tag)
    log("wave port rectangles added %s" % name)
    assign_boundaries_and_setup(design, tag)
    log("boundaries/setup added %s" % name)


def main():
    log("main start")
    out_dir = os.path.dirname(OUTPUT)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
    log("ScriptEnv initialized")
    desktop = globals().get("oDesktop", None)
    if desktop is None:
        desktop = getattr(ScriptEnv, "oDesktop", None)
    if desktop is None:
        raise RuntimeError("AEDT ScriptEnv did not expose oDesktop")
    project = desktop.NewProject()
    log("new project created")
    def_manager = project.GetDefinitionManager()
    add_material(def_manager, "Bambu_PLA", "2.57", "0.015")
    add_material(def_manager, "Capsule_Shell", SHELL_EPSR, SHELL_TAND)
    add_material(def_manager, "Capsule_Fill", FILL_EPSR, FILL_TAND)

    selected = []
    for name in TAG_FILTER:
        if name in TAGS:
            selected.append(name)
            log("building design %s" % name)
            build_design(project, name, TAGS[name])

    capsule_require_new([OUTPUT, MANIFEST])
    log("saving project to %s" % OUTPUT)
    project.SaveAs(OUTPUT, True)
    log("project saved")
    manifest = {
        "project": OUTPUT,
        "generated_at_unix": int(time.time()),
        "backend": "native_ansysedt_script",
        "frequency_ghz": 60.0,
        "sweep_ghz": {"start": 55.0, "stop": 70.0, "step": 0.1},
        "materials": {
            "Bambu_PLA": {"epsr": 2.57, "tan_delta": 0.015},
            "Conductive_PLA": "PEC",
            "Capsule_Shell": {"epsr": float(SHELL_EPSR), "tan_delta": float(SHELL_TAND)},
            "Capsule_Fill": {"epsr": float(FILL_EPSR), "tan_delta": float(FILL_TAND)},
        },
        "layer_stack_mm": [
            {"name": "capsule_fill_under_test", "z_min": -(CAPSULE_SHELL_T + CAPSULE_FILL_T), "z_max": -CAPSULE_SHELL_T},
            {"name": "capsule_shell", "z_min": -CAPSULE_SHELL_T, "z_max": 0.0},
            {"name": "Bambu_PLA_skin", "z_min": 0.0, "z_max": 0.20},
            {"name": "conductive_PLA_PEC", "z_min": 0.20, "z_max": 2.00},
        ],
        "designs": [
            {"name": name, "width_mm": TAGS[name]["width"], "height_mm": TAGS[name]["height"], "note": TAGS[name]["note"]}
            for name in selected
        ],
        "simulation_setup": {
            "solution_type": "HFSS Driven Modal",
            "excitation": "Two 50 ohm wave ports on the lower/upper airbox faces, matching MetaClaw's wave-port convention",
            "boundary": "Radiation boundary on airbox side faces when face IDs are available",
            "mesh": "Adaptive HFSS mesh; no overlapping helper solids are created",
            "report": "dB(S(Port1,Port1)) and dB(S(Port2,Port1))",
        },
    }
    capsule_write_record(MANIFEST, manifest)
    log("manifest saved to %s" % MANIFEST)

    try:
        desktop.QuitApplication()
        log("desktop quit requested")
    except Exception:
        log("desktop quit failed")
        log(traceback.format_exc())
        pass


try:
    main()
except Exception:
    log("native AEDT script failed")
    log(traceback.format_exc())
    raise
