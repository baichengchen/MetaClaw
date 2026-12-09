"""Parametric 60 GHz capsule resonator geometry for HFSS/PyAEDT.

Units are millimeters.  The coordinate convention is:

- z = 0: capsule-facing surface of the printed tag.
- z < 0: capsule shell and fill under test.
- z > 0: printed PLA/conductive-PLA resonator body.
"""

from __future__ import annotations

from dataclasses import dataclass


TAG_TOTAL_T = 2.00
TAG_SKIN_T = 0.20
CONDUCTOR_Z0 = TAG_SKIN_T
CONDUCTOR_T = TAG_TOTAL_T - TAG_SKIN_T
TRACE_W = 0.50
FRAME_W = 0.50
CAPSULE_SHELL_T = 0.10
CAPSULE_FILL_T = 2.00
AIR_MARGIN = 2.50


@dataclass(frozen=True)
class Box:
    name: str
    material: str
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    color: tuple[int, int, int] = (180, 180, 180)
    transparency: float = 0.5
    solve_inside: bool = True


@dataclass(frozen=True)
class PortSheet:
    name: str
    x: float
    y: float
    z: float
    dx: float
    dz: float


@dataclass(frozen=True)
class ResonatorTag:
    name: str
    width: float
    height: float
    conductor_boxes: tuple[Box, ...]
    port: PortSheet
    note: str


def conductor(name: str, cx: float, cy: float, sx: float, sy: float) -> Box:
    return Box(
        name=f"cond_{name}",
        material="pec",
        x=cx - sx / 2,
        y=cy - sy / 2,
        z=CONDUCTOR_Z0,
        dx=sx,
        dy=sy,
        dz=CONDUCTOR_T,
        color=(255, 135, 20),
        transparency=0.05,
        solve_inside=False,
    )


def pla_boxes(tag: ResonatorTag) -> list[Box]:
    sx = tag.width
    sy = tag.height
    frame_h = TAG_TOTAL_T - TAG_SKIN_T
    inner_x = -sx / 2 + FRAME_W
    inner_w = sx - 2 * FRAME_W
    return [
        Box("pla_capsule_side_skin", "Bambu_PLA", -sx / 2, -sy / 2, 0.0, sx, sy, TAG_SKIN_T, (70, 145, 220), 0.40),
        Box("pla_frame_top", "Bambu_PLA", inner_x, sy / 2 - FRAME_W, TAG_SKIN_T, inner_w, FRAME_W, frame_h, (70, 145, 220), 0.65),
        Box("pla_frame_bottom", "Bambu_PLA", inner_x, -sy / 2, TAG_SKIN_T, inner_w, FRAME_W, frame_h, (70, 145, 220), 0.65),
        Box("pla_frame_left", "Bambu_PLA", -sx / 2, -sy / 2, TAG_SKIN_T, FRAME_W, sy, frame_h, (70, 145, 220), 0.65),
        Box("pla_frame_right", "Bambu_PLA", sx / 2 - FRAME_W, -sy / 2, TAG_SKIN_T, FRAME_W, sy, frame_h, (70, 145, 220), 0.65),
    ]


def sample_boxes(tag: ResonatorTag) -> list[Box]:
    sx = tag.width + 1.0
    sy = tag.height + 1.0
    return [
        Box(
            "capsule_fill_under_test",
            "Capsule_Fill",
            -sx / 2,
            -sy / 2,
            -(CAPSULE_SHELL_T + CAPSULE_FILL_T),
            sx,
            sy,
            CAPSULE_FILL_T,
            (230, 180, 90),
            0.45,
        ),
        Box(
            "capsule_shell",
            "Capsule_Shell",
            -sx / 2,
            -sy / 2,
            -CAPSULE_SHELL_T,
            sx,
            sy,
            CAPSULE_SHELL_T,
            (245, 245, 245),
            0.55,
        ),
    ]


def air_box(tag: ResonatorTag) -> Box:
    sx = tag.width + 2 * AIR_MARGIN
    sy = tag.height + 2 * AIR_MARGIN
    z_min = -(CAPSULE_SHELL_T + CAPSULE_FILL_T + AIR_MARGIN)
    z_max = TAG_TOTAL_T + AIR_MARGIN
    return Box("air_region", "air", -sx / 2, -sy / 2, z_min, sx, sy, z_max - z_min, (180, 220, 255), 0.90)


MINI_REENTRANT_POST = ResonatorTag(
    name="mini_reentrant_post",
    width=4.80,
    height=3.60,
    note="Smallest tag: two tall reentrant posts with loading pads.",
    port=PortSheet("GapPortSheet", x=-0.25, y=0.0, z=0.45, dx=0.50, dz=1.10),
    conductor_boxes=(
        conductor("left_post", -0.55, 0.0, 0.60, 2.20),
        conductor("right_post", 0.55, 0.0, 0.60, 2.20),
        conductor("left_top_load", -1.35, 0.95, 1.10, 0.50),
        conductor("right_top_load", 1.35, 0.95, 1.10, 0.50),
        conductor("left_bottom_load", -1.35, -0.95, 1.10, 0.50),
        conductor("right_bottom_load", 1.35, -0.95, 1.10, 0.50),
    ),
)


def reentrant_post_variant(name: str, post_len: float, load_y: float, note: str, height: float = 3.60) -> ResonatorTag:
    return reentrant_post_gap_variant(name, post_len, load_y, gap=0.50, note=note, height=height)


def reentrant_post_gap_variant(
    name: str,
    post_len: float,
    load_y: float,
    gap: float,
    note: str,
    height: float = 3.60,
    load_w: float = 1.10,
) -> ResonatorTag:
    post_w = 0.60
    post_x = gap / 2 + post_w / 2
    return ResonatorTag(
        name=name,
        width=4.80,
        height=height,
        note=note,
        port=PortSheet("GapPortSheet", x=-gap / 2, y=0.0, z=0.45, dx=gap, dz=1.10),
        conductor_boxes=(
            conductor("left_post", -post_x, 0.0, post_w, post_len),
            conductor("right_post", post_x, 0.0, post_w, post_len),
            conductor("left_top_load", -1.35, load_y, load_w, 0.50),
            conductor("right_top_load", 1.35, load_y, load_w, 0.50),
            conductor("left_bottom_load", -1.35, -load_y, load_w, 0.50),
            conductor("right_bottom_load", 1.35, -load_y, load_w, 0.50),
        ),
    )


MINI_REENTRANT_60_A = reentrant_post_variant(
    "mini_reentrant_60a",
    post_len=2.15,
    load_y=0.925,
    note="60 GHz tuning candidate A: slightly shortened reentrant path.",
)

MINI_REENTRANT_60_B = reentrant_post_variant(
    "mini_reentrant_60b",
    post_len=2.10,
    load_y=0.90,
    note="60 GHz tuning candidate B: shortened reentrant path.",
)

MINI_REENTRANT_60_C = reentrant_post_variant(
    "mini_reentrant_60c",
    post_len=2.05,
    load_y=0.875,
    note="60 GHz tuning candidate C: most shortened reentrant path.",
)

MINI_REENTRANT_60_D = reentrant_post_variant(
    "mini_reentrant_60d",
    post_len=2.25,
    load_y=0.975,
    note="60 GHz tuning candidate D: slightly lengthened reentrant path.",
)

MINI_REENTRANT_60_E = reentrant_post_variant(
    "mini_reentrant_60e",
    post_len=2.35,
    load_y=1.05,
    note="60 GHz tuning candidate E: lengthened path with taller keepout frame.",
    height=3.80,
)

MINI_REENTRANT_60_F = reentrant_post_variant(
    "mini_reentrant_60f",
    post_len=2.45,
    load_y=1.10,
    note="60 GHz tuning candidate F: longest reentrant path with taller frame.",
    height=4.00,
)

MINI_REENTRANT_60_G = reentrant_post_gap_variant(
    "mini_reentrant_60g",
    post_len=2.20,
    load_y=0.95,
    gap=0.60,
    note="60 GHz tuning candidate G: wider 0.60 mm capacitive gap.",
)

MINI_REENTRANT_60_H = reentrant_post_gap_variant(
    "mini_reentrant_60h",
    post_len=2.20,
    load_y=0.95,
    gap=0.40,
    note="60 GHz tuning candidate H: narrower 0.40 mm capacitive gap.",
)

MINI_REENTRANT_60_I = reentrant_post_gap_variant(
    "mini_reentrant_60i",
    post_len=2.20,
    load_y=0.95,
    gap=0.40,
    load_w=1.00,
    note="60 GHz tuning candidate I: 0.40 mm gap with slightly lighter loading pads.",
)


def weak_coupled_reentrant_variant(
    name: str,
    resonator_x: float,
    post_len: float,
    load_y: float,
    note: str,
    *,
    load_w: float = 1.00,
    feed_h: float = 0.80,
    height: float = 3.60,
) -> ResonatorTag:
    return ResonatorTag(
        name=name,
        width=5.60,
        height=height,
        note=note,
        port=PortSheet("GapPortSheet", x=-0.20, y=0.0, z=0.45, dx=0.40, dz=1.10),
        conductor_boxes=(
            conductor("left_feed", -0.40, 0.0, 0.40, feed_h),
            conductor("right_feed", 0.40, 0.0, 0.40, feed_h),
            conductor("left_post", -resonator_x, 0.0, 0.50, post_len),
            conductor("right_post", resonator_x, 0.0, 0.50, post_len),
            conductor("left_top_load", -1.70, load_y, load_w, 0.50),
            conductor("right_top_load", 1.70, load_y, load_w, 0.50),
            conductor("left_bottom_load", -1.70, -load_y, load_w, 0.50),
            conductor("right_bottom_load", 1.70, -load_y, load_w, 0.50),
        ),
    )


WEAK_REENTRANT_60_A = weak_coupled_reentrant_variant(
    "weak_reentrant_60a",
    resonator_x=1.25,
    post_len=2.20,
    load_y=0.95,
    note="Weakly coupled reentrant candidate A: 0.40 mm feed gap, 0.40 mm feed-to-resonator coupling.",
)

WEAK_REENTRANT_60_B = weak_coupled_reentrant_variant(
    "weak_reentrant_60b",
    resonator_x=1.35,
    post_len=2.20,
    load_y=0.95,
    note="Weakly coupled reentrant candidate B: weaker 0.50 mm feed-to-resonator coupling.",
)

WEAK_REENTRANT_60_C = weak_coupled_reentrant_variant(
    "weak_reentrant_60c",
    resonator_x=1.25,
    post_len=2.35,
    load_y=1.05,
    height=3.80,
    note="Weakly coupled reentrant candidate C: longer resonator with taller frame.",
)

WEAK_REENTRANT_60_D = weak_coupled_reentrant_variant(
    "weak_reentrant_60d",
    resonator_x=1.35,
    post_len=2.35,
    load_y=1.05,
    height=3.80,
    note="Weakly coupled reentrant candidate D: longer and weaker-coupled resonator.",
)

COUPLED_REENTRANT_60_A = weak_coupled_reentrant_variant(
    "coupled_reentrant_60a",
    resonator_x=1.25,
    post_len=2.20,
    load_y=0.95,
    feed_h=1.40,
    note="Selective 60 GHz candidate A: longer coupling feed pads.",
)

COUPLED_REENTRANT_60_B = weak_coupled_reentrant_variant(
    "coupled_reentrant_60b",
    resonator_x=1.25,
    post_len=2.20,
    load_y=0.95,
    feed_h=2.20,
    note="Selective 60 GHz candidate B: full-height coupling feed pads.",
)

COUPLED_REENTRANT_60_C = weak_coupled_reentrant_variant(
    "coupled_reentrant_60c",
    resonator_x=1.25,
    post_len=2.05,
    load_y=0.875,
    feed_h=2.20,
    note="Selective 60 GHz candidate C: full-height feed with shorter resonator.",
)

COUPLED_REENTRANT_60_D = weak_coupled_reentrant_variant(
    "coupled_reentrant_60d",
    resonator_x=1.25,
    post_len=2.20,
    load_y=0.95,
    feed_h=2.60,
    height=4.20,
    note="Selective 60 GHz candidate D: stronger 2.60 mm coupling feed.",
)

COUPLED_REENTRANT_60_E = weak_coupled_reentrant_variant(
    "coupled_reentrant_60e",
    resonator_x=1.25,
    post_len=2.20,
    load_y=0.95,
    feed_h=2.80,
    height=4.40,
    note="Selective 60 GHz candidate E: strongest 2.80 mm coupling feed.",
)

COUPLED_TUNED_60_A = weak_coupled_reentrant_variant(
    "coupled_tuned_60a",
    resonator_x=1.25,
    post_len=2.50,
    load_y=1.15,
    feed_h=2.60,
    height=4.80,
    note="Selective tuned 60 GHz candidate A: lengthened resonator path.",
)

COUPLED_TUNED_60_B = weak_coupled_reentrant_variant(
    "coupled_tuned_60b",
    resonator_x=1.25,
    post_len=2.70,
    load_y=1.25,
    feed_h=2.60,
    height=5.20,
    note="Selective tuned 60 GHz candidate B: longer resonator path.",
)

COUPLED_TUNED_60_C = weak_coupled_reentrant_variant(
    "coupled_tuned_60c",
    resonator_x=1.25,
    post_len=2.60,
    load_y=1.20,
    feed_h=2.80,
    height=5.00,
    note="Selective tuned 60 GHz candidate C: lengthened path with stronger feed.",
)


def slender_direct_variant(
    name: str,
    post_len: float,
    note: str,
    *,
    width: float = 3.60,
    height: float = 3.40,
    gap: float = 0.40,
    load_w: float = 0.0,
    load_y: float = 0.0,
) -> ResonatorTag:
    post_w = 0.40
    post_x = gap / 2 + post_w / 2
    boxes = [
        conductor("left_post", -post_x, 0.0, post_w, post_len),
        conductor("right_post", post_x, 0.0, post_w, post_len),
    ]
    if load_w > 0:
        boxes.extend(
            [
                conductor("left_top_load", -0.85, load_y, load_w, 0.40),
                conductor("right_top_load", 0.85, load_y, load_w, 0.40),
                conductor("left_bottom_load", -0.85, -load_y, load_w, 0.40),
                conductor("right_bottom_load", 0.85, -load_y, load_w, 0.40),
            ]
        )
    return ResonatorTag(
        name=name,
        width=width,
        height=height,
        note=note,
        port=PortSheet("GapPortSheet", x=-gap / 2, y=0.0, z=0.45, dx=gap, dz=1.10),
        conductor_boxes=tuple(boxes),
    )


SLENDER_DIRECT_60_A = slender_direct_variant(
    "slender_direct_60a",
    post_len=2.00,
    note="Selective 60 GHz slender candidate A: two directly-fed 0.40 mm posts.",
)

SLENDER_DIRECT_60_B = slender_direct_variant(
    "slender_direct_60b",
    post_len=2.40,
    height=3.80,
    note="Selective 60 GHz slender candidate B: longer directly-fed posts.",
)

SLENDER_DIRECT_60_C = slender_direct_variant(
    "slender_direct_60c",
    post_len=2.00,
    load_w=0.80,
    load_y=0.85,
    note="Selective 60 GHz slender candidate C: small loading pads.",
)

SLENDER_DIRECT_60_D = slender_direct_variant(
    "slender_direct_60d",
    post_len=2.40,
    gap=0.60,
    height=3.80,
    note="Selective 60 GHz slender candidate D: 0.60 mm feed gap, longer posts.",
)

SLENDER_DIRECT_60_E = slender_direct_variant(
    "slender_direct_60e",
    post_len=2.80,
    gap=0.60,
    width=4.00,
    height=4.20,
    note="Selective 60 GHz slender candidate E: 0.60 mm gap, longest posts.",
)

SLENDER_DIRECT_60_F = slender_direct_variant(
    "slender_direct_60f",
    post_len=2.80,
    gap=0.80,
    width=4.20,
    height=4.20,
    note="Selective 60 GHz slender candidate F: 0.80 mm feed gap, longest posts.",
)


def end_coupled_slender_variant(
    name: str,
    post_len: float,
    feed_y: float,
    height: float,
    note: str,
    *,
    width: float = 3.60,
) -> ResonatorTag:
    return ResonatorTag(
        name=name,
        width=width,
        height=height,
        note=note,
        port=PortSheet("GapPortSheet", x=-0.20, y=feed_y, z=0.45, dx=0.40, dz=1.10),
        conductor_boxes=(
            conductor("left_feed", -0.40, feed_y, 0.40, 0.40),
            conductor("right_feed", 0.40, feed_y, 0.40, 0.40),
            conductor("left_post", -0.40, 0.0, 0.40, post_len),
            conductor("right_post", 0.40, 0.0, 0.40, post_len),
        ),
    )


END_COUPLED_60_A = end_coupled_slender_variant(
    "end_coupled_60a",
    post_len=2.40,
    feed_y=-1.60,
    height=4.80,
    note="Selective 60 GHz end-coupled candidate A: 0.40 mm feed pads coupled to 2.40 mm posts.",
)

END_COUPLED_60_B = end_coupled_slender_variant(
    "end_coupled_60b",
    post_len=2.60,
    feed_y=-1.80,
    height=5.20,
    note="Selective 60 GHz end-coupled candidate B: longer parasitic posts.",
)

END_COUPLED_60_C = end_coupled_slender_variant(
    "end_coupled_60c",
    post_len=2.80,
    feed_y=-2.00,
    height=5.60,
    note="Selective 60 GHz end-coupled candidate C: longest parasitic posts.",
)


def end_coupled_long_variant(
    name: str,
    post_len: float,
    feed_len: float,
    coupling_gap: float,
    note: str,
    *,
    width: float = 3.60,
) -> ResonatorTag:
    post_y = (coupling_gap + feed_len) / 2
    feed_y = -post_len / 2 - coupling_gap / 2
    height = post_len + feed_len + coupling_gap + 1.40
    return ResonatorTag(
        name=name,
        width=width,
        height=height,
        note=note,
        port=PortSheet("GapPortSheet", x=-0.20, y=feed_y, z=0.45, dx=0.40, dz=1.10),
        conductor_boxes=(
            conductor("left_feed", -0.40, feed_y, 0.40, feed_len),
            conductor("right_feed", 0.40, feed_y, 0.40, feed_len),
            conductor("left_post", -0.40, post_y, 0.40, post_len),
            conductor("right_post", 0.40, post_y, 0.40, post_len),
        ),
    )


END_COUPLED_LONG_60_A = end_coupled_long_variant(
    "end_coupled_long_60a",
    post_len=3.20,
    feed_len=0.80,
    coupling_gap=0.40,
    note="Narrow 60 GHz candidate: longer parasitic posts with 0.80 mm end feed pads.",
)

END_COUPLED_LONG_60_B = end_coupled_long_variant(
    "end_coupled_long_60b",
    post_len=3.80,
    feed_len=0.80,
    coupling_gap=0.40,
    note="Narrow 60 GHz candidate: 3.80 mm parasitic posts with weak end coupling.",
)

END_COUPLED_LONG_60_C = end_coupled_long_variant(
    "end_coupled_long_60c",
    post_len=4.40,
    feed_len=0.80,
    coupling_gap=0.40,
    note="Narrow 60 GHz candidate: longest weakly end-coupled parasitic posts.",
)

END_COUPLED_LONG_60_D = end_coupled_long_variant(
    "end_coupled_long_60d",
    post_len=3.80,
    feed_len=1.20,
    coupling_gap=0.40,
    note="Narrow 60 GHz candidate: stronger 1.20 mm end feed pads.",
)


def split_loop_probe_variant(
    name: str,
    outer_w: float,
    outer_h: float,
    feed_h: float,
    split_gap: float,
    note: str,
    *,
    trace: float = 0.40,
    feed_w: float = 0.40,
    port_gap: float = 0.40,
    enclosure_margin: float = 1.40,
) -> ResonatorTag:
    bottom_arm_w = (outer_w - split_gap) / 2
    feed_x = port_gap / 2 + feed_w / 2
    tag_w = max(outer_w + enclosure_margin, 2 * feed_x + feed_w + enclosure_margin, 3.60)
    tag_h = max(outer_h + enclosure_margin, feed_h + enclosure_margin, 3.60)
    return ResonatorTag(
        name=name,
        width=tag_w,
        height=tag_h,
        note=note,
        port=PortSheet("GapPortSheet", x=-port_gap / 2, y=0.0, z=0.45, dx=port_gap, dz=1.10),
        conductor_boxes=(
            conductor("left_feed", -feed_x, 0.0, feed_w, feed_h),
            conductor("right_feed", feed_x, 0.0, feed_w, feed_h),
            conductor("loop_left", -outer_w / 2 + trace / 2, 0.0, trace, outer_h),
            conductor("loop_right", outer_w / 2 - trace / 2, 0.0, trace, outer_h),
            conductor("loop_top", 0.0, outer_h / 2 - trace / 2, outer_w, trace),
            conductor(
                "loop_bottom_left",
                -split_gap / 2 - bottom_arm_w / 2,
                -outer_h / 2 + trace / 2,
                bottom_arm_w,
                trace,
            ),
            conductor(
                "loop_bottom_right",
                split_gap / 2 + bottom_arm_w / 2,
                -outer_h / 2 + trace / 2,
                bottom_arm_w,
                trace,
            ),
        ),
    )


SPLIT_LOOP_60_A = split_loop_probe_variant(
    "split_loop_60a",
    outer_w=2.80,
    outer_h=2.80,
    feed_h=1.20,
    split_gap=0.80,
    note="Omega loop candidate A: compact split loop with weak central probe.",
)

SPLIT_LOOP_60_B = split_loop_probe_variant(
    "split_loop_60b",
    outer_w=3.20,
    outer_h=3.20,
    feed_h=1.60,
    split_gap=0.80,
    note="Omega loop candidate B: larger loop with 0.40 mm probe clearance.",
)

SPLIT_LOOP_60_C = split_loop_probe_variant(
    "split_loop_60c",
    outer_w=3.60,
    outer_h=3.60,
    feed_h=2.00,
    split_gap=0.80,
    note="Omega loop candidate C: longer loop and stronger central coupling.",
)

SPLIT_LOOP_60_D = split_loop_probe_variant(
    "split_loop_60d",
    outer_w=4.00,
    outer_h=4.00,
    feed_h=2.40,
    split_gap=0.80,
    note="Omega loop candidate D: largest loop while preserving 0.40 mm clearances.",
)

SPLIT_LOOP_60_E = split_loop_probe_variant(
    "split_loop_60e",
    outer_w=4.60,
    outer_h=4.60,
    feed_h=2.40,
    split_gap=0.80,
    note="Omega loop candidate E: scaled loop to pull the 69 GHz mode toward 60 GHz.",
)

SPLIT_LOOP_60_F = split_loop_probe_variant(
    "split_loop_60f",
    outer_w=4.60,
    outer_h=4.60,
    feed_h=2.80,
    split_gap=0.80,
    note="Omega loop candidate F: scaled loop with stronger but printable central coupling.",
)

SPLIT_LOOP_CAP_60_A = split_loop_probe_variant(
    "split_loop_cap_60a",
    outer_w=3.80,
    outer_h=3.80,
    feed_h=2.00,
    split_gap=0.40,
    note="Capacitively loaded omega loop A: minimum printable split gap.",
)

SPLIT_LOOP_CAP_60_B = split_loop_probe_variant(
    "split_loop_cap_60b",
    outer_w=4.00,
    outer_h=4.00,
    feed_h=2.00,
    split_gap=0.40,
    note="Capacitively loaded omega loop B: tuned from split_loop_60d with weaker probe.",
)

SPLIT_LOOP_CAP_60_C = split_loop_probe_variant(
    "split_loop_cap_60c",
    outer_w=4.00,
    outer_h=4.00,
    feed_h=2.40,
    split_gap=0.40,
    note="Capacitively loaded omega loop C: tuned from split_loop_60d with same probe.",
)

SPLIT_LOOP_CAP_60_D = split_loop_probe_variant(
    "split_loop_cap_60d",
    outer_w=4.40,
    outer_h=4.40,
    feed_h=2.40,
    split_gap=0.40,
    note="Capacitively loaded omega loop D: larger loop and minimum printable split.",
)

SPLIT_LOOP_SCALED_60_A = split_loop_probe_variant(
    "split_loop_scaled_60a",
    outer_w=5.20,
    outer_h=5.20,
    feed_h=2.00,
    split_gap=0.80,
    note="Scaled omega loop A: larger loop with weaker central feed for a narrower 60 GHz notch.",
)

SPLIT_LOOP_SCALED_60_B = split_loop_probe_variant(
    "split_loop_scaled_60b",
    outer_w=5.20,
    outer_h=5.20,
    feed_h=2.40,
    split_gap=0.80,
    note="Scaled omega loop B: larger loop with medium central feed.",
)

SPLIT_LOOP_SCALED_60_C = split_loop_probe_variant(
    "split_loop_scaled_60c",
    outer_w=5.60,
    outer_h=5.60,
    feed_h=2.00,
    split_gap=0.80,
    note="Scaled omega loop C: longest loop with weak central feed.",
)

SPLIT_LOOP_SCALED_60_D = split_loop_probe_variant(
    "split_loop_scaled_60d",
    outer_w=5.60,
    outer_h=5.60,
    feed_h=2.40,
    split_gap=0.80,
    note="Scaled omega loop D: longest loop with medium central feed.",
)

SPLIT_LOOP_WEAK_60_A = split_loop_probe_variant(
    "split_loop_weak_60a",
    outer_w=5.60,
    outer_h=5.60,
    feed_h=0.80,
    split_gap=0.80,
    note="Weak-probe omega loop A: 5.60 mm loop with very weak 0.80 mm feed.",
)

SPLIT_LOOP_WEAK_60_B = split_loop_probe_variant(
    "split_loop_weak_60b",
    outer_w=5.60,
    outer_h=5.60,
    feed_h=1.20,
    split_gap=0.80,
    note="Weak-probe omega loop B: 5.60 mm loop with weak 1.20 mm feed.",
)

SPLIT_LOOP_WEAK_60_C = split_loop_probe_variant(
    "split_loop_weak_60c",
    outer_w=5.60,
    outer_h=5.60,
    feed_h=1.60,
    split_gap=0.80,
    note="Weak-probe omega loop C: 5.60 mm loop with moderate 1.60 mm feed.",
)

SPLIT_LOOP_WEAK_60_D = split_loop_probe_variant(
    "split_loop_weak_60d",
    outer_w=6.00,
    outer_h=6.00,
    feed_h=1.20,
    split_gap=0.80,
    note="Weak-probe omega loop D: 6.00 mm loop with weak 1.20 mm feed.",
)

SPLIT_LOOP_WEAK_60_E = split_loop_probe_variant(
    "split_loop_weak_60e",
    outer_w=6.00,
    outer_h=6.00,
    feed_h=1.60,
    split_gap=0.80,
    note="Weak-probe omega loop E: 6.00 mm loop with moderate 1.60 mm feed.",
)

SPLIT_LOOP_LARGE_60_A = split_loop_probe_variant(
    "split_loop_large_60a",
    outer_w=6.40,
    outer_h=6.40,
    feed_h=1.60,
    split_gap=0.80,
    note="Large weak-probe omega loop A: larger resonator path without over-coupled feed.",
)

SPLIT_LOOP_LARGE_60_B = split_loop_probe_variant(
    "split_loop_large_60b",
    outer_w=6.80,
    outer_h=6.80,
    feed_h=1.60,
    split_gap=0.80,
    note="Large weak-probe omega loop B: longer path, weak feed.",
)

SPLIT_LOOP_LARGE_60_C = split_loop_probe_variant(
    "split_loop_large_60c",
    outer_w=6.80,
    outer_h=6.80,
    feed_h=2.00,
    split_gap=0.80,
    note="Large weak-probe omega loop C: longer path, medium feed.",
)

SPLIT_LOOP_LARGE_60_D = split_loop_probe_variant(
    "split_loop_large_60d",
    outer_w=7.20,
    outer_h=7.20,
    feed_h=1.60,
    split_gap=0.80,
    note="Large weak-probe omega loop D: longest path, weak feed.",
)

SPLIT_LOOP_FINAL_60_A = split_loop_probe_variant(
    "split_loop_final_60a",
    outer_w=7.40,
    outer_h=7.40,
    feed_h=1.60,
    split_gap=0.80,
    note="Final narrow 60 GHz omega loop A: larger trim from split_loop_large_60d.",
)

SPLIT_LOOP_FINAL_60_B = split_loop_probe_variant(
    "split_loop_final_60b",
    outer_w=7.50,
    outer_h=7.50,
    feed_h=1.60,
    split_gap=0.80,
    note="Final narrow 60 GHz omega loop B: lower-frequency trim.",
)

SPLIT_LOOP_FINAL_60_C = split_loop_probe_variant(
    "split_loop_final_60c",
    outer_w=7.20,
    outer_h=7.20,
    feed_h=1.70,
    split_gap=0.80,
    note="Final narrow 60 GHz omega loop C: feed-strength trim from split_loop_large_60d.",
)

SPLIT_LOOP_FINAL_60_D = split_loop_probe_variant(
    "split_loop_final_60d",
    outer_w=7.40,
    outer_h=7.40,
    feed_h=1.70,
    split_gap=0.80,
    note="Final narrow 60 GHz omega loop D: frequency and feed trim.",
)

SPLIT_LOOP_MATCHED_60_A = split_loop_probe_variant(
    "split_loop_matched_60a",
    outer_w=7.30,
    outer_h=7.30,
    feed_h=1.80,
    split_gap=0.80,
    note="Matched 60 GHz omega loop A: feed interpolation for narrow -10 dB response.",
)

SPLIT_LOOP_MATCHED_60_B = split_loop_probe_variant(
    "split_loop_matched_60b",
    outer_w=7.30,
    outer_h=7.30,
    feed_h=1.90,
    split_gap=0.80,
    note="Matched 60 GHz omega loop B: stronger feed interpolation.",
)

SPLIT_LOOP_MATCHED_60_C = split_loop_probe_variant(
    "split_loop_matched_60c",
    outer_w=7.50,
    outer_h=7.50,
    feed_h=1.80,
    split_gap=0.80,
    note="Matched 60 GHz omega loop C: frequency-aligned loop with medium feed.",
)

SPLIT_LOOP_MATCHED_60_D = split_loop_probe_variant(
    "split_loop_matched_60d",
    outer_w=7.50,
    outer_h=7.50,
    feed_h=2.00,
    split_gap=0.80,
    note="Matched 60 GHz omega loop D: frequency-aligned loop with stronger feed.",
)

FAB_TOLERANT_60_A = split_loop_probe_variant(
    "fab_tolerant_60a",
    outer_w=6.80,
    outer_h=6.80,
    feed_h=1.60,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant omega loop A: 0.80 mm conductors/gap, 1.20 mm split, compact tune.",
)

FAB_TOLERANT_60_B = split_loop_probe_variant(
    "fab_tolerant_60b",
    outer_w=7.20,
    outer_h=7.20,
    feed_h=1.60,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant omega loop B: 0.80 mm features, mid loop tune.",
)

FAB_TOLERANT_60_C = split_loop_probe_variant(
    "fab_tolerant_60c",
    outer_w=7.60,
    outer_h=7.60,
    feed_h=1.60,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant omega loop C: 0.80 mm features, longer loop tune.",
)

FAB_TOLERANT_60_D = split_loop_probe_variant(
    "fab_tolerant_60d",
    outer_w=7.20,
    outer_h=7.20,
    feed_h=2.00,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant omega loop D: mid loop with stronger feed probe.",
)

FAB_TOLERANT_60_E = split_loop_probe_variant(
    "fab_tolerant_60e",
    outer_w=7.60,
    outer_h=7.60,
    feed_h=2.00,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant omega loop E: longer loop with stronger feed probe.",
)

FAB_TOLERANT_FINAL_60_A = split_loop_probe_variant(
    "fab_tolerant_final_60a",
    outer_w=7.60,
    outer_h=7.60,
    feed_h=2.10,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant final A: 7.60 mm loop with 2.10 mm feed trim.",
)

FAB_TOLERANT_FINAL_60_B = split_loop_probe_variant(
    "fab_tolerant_final_60b",
    outer_w=7.60,
    outer_h=7.60,
    feed_h=2.20,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant final B: 7.60 mm loop with 2.20 mm feed trim.",
)

FAB_TOLERANT_FINAL_60_C = split_loop_probe_variant(
    "fab_tolerant_final_60c",
    outer_w=7.80,
    outer_h=7.80,
    feed_h=2.00,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant final C: 7.80 mm loop with 2.00 mm feed trim.",
)

FAB_TOLERANT_FINAL_60_D = split_loop_probe_variant(
    "fab_tolerant_final_60d",
    outer_w=7.80,
    outer_h=7.80,
    feed_h=2.20,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note="Fabrication-tolerant final D: 7.80 mm loop with 2.20 mm feed trim.",
)


FINGER_OPEN_OMEGA_60_A = split_loop_probe_variant(
    "finger_open_omega_60a",
    outer_w=7.20,
    outer_h=7.20,
    feed_h=1.60,
    split_gap=0.80,
    note=(
        "Finger open-surface omega resonator A: one-port radar feed on the printed side, "
        "fringing E-field through the PLA skin into the capsule-facing side."
    ),
)

FINGER_OPEN_OMEGA_60_B = split_loop_probe_variant(
    "finger_open_omega_60b",
    outer_w=7.50,
    outer_h=7.50,
    feed_h=2.00,
    split_gap=0.80,
    note=(
        "Finger open-surface omega resonator B: matched 60 GHz reflection dip, "
        "capsule remains outside the resonator volume."
    ),
)

FINGER_OPEN_OMEGA_FAB_60_A = split_loop_probe_variant(
    "finger_open_omega_fab_60a",
    outer_w=7.60,
    outer_h=7.60,
    feed_h=1.60,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note=(
        "Fabrication-tolerant finger omega resonator A: 0.80 mm conductors/gaps "
        "and a 1.20 mm open sensing split aimed at the capsule side."
    ),
)

FINGER_OPEN_OMEGA_FAB_60_B = split_loop_probe_variant(
    "finger_open_omega_fab_60b",
    outer_w=7.60,
    outer_h=7.60,
    feed_h=2.00,
    split_gap=1.20,
    trace=0.80,
    feed_w=0.80,
    port_gap=0.80,
    enclosure_margin=2.20,
    note=(
        "Fabrication-tolerant finger omega resonator B: stronger one-port coupling "
        "for a clear 60 GHz reflection response with printable 0.80 mm features."
    ),
)


def printable_reentrant_tolerance_variant(name: str, printed_w: float, note: str) -> ResonatorTag:
    """Compact 3D reentrant tag with fixed toolpath centers and varied actual bead width."""
    nominal_w = 0.50
    nominal_gap = 0.50
    center_sep = nominal_w + nominal_gap
    actual_gap = center_sep - printed_w
    post_x = center_sep / 2
    post_len = 2.20
    load_y = 0.95
    load_w = 0.95
    load_x = 1.15
    return ResonatorTag(
        name=name,
        width=4.80,
        height=3.60,
        note=note,
        port=PortSheet("GapPortSheet", x=-actual_gap / 2, y=0.0, z=0.45, dx=actual_gap, dz=1.10),
        conductor_boxes=(
            conductor("left_post", -post_x, 0.0, printed_w, post_len),
            conductor("right_post", post_x, 0.0, printed_w, post_len),
            conductor("left_top_load", -load_x, load_y, load_w, printed_w),
            conductor("right_top_load", load_x, load_y, load_w, printed_w),
            conductor("left_bottom_load", -load_x, -load_y, load_w, printed_w),
            conductor("right_bottom_load", load_x, -load_y, load_w, printed_w),
        ),
    )


def planar_split_patch_tolerance_variant(name: str, printed_w: float, note: str) -> ResonatorTag:
    """2D split-patch comparison tag with fixed centerlines and varied actual printed width."""
    nominal_w = 0.50
    nominal_gap = 0.50
    delta = printed_w - nominal_w
    actual_gap = nominal_gap - delta
    total_x = 2.20 + 2 * delta
    patch_y = 1.60 + 2 * delta
    half_w = (total_x - actual_gap) / 2
    gap_center = actual_gap / 2 + half_w / 2
    film_t = 0.20

    def patch(name_part: str, cx: float) -> Box:
        return Box(
            name=f"cond_{name_part}",
            material="pec",
            x=cx - half_w / 2,
            y=-patch_y / 2,
            z=CONDUCTOR_Z0,
            dx=half_w,
            dy=patch_y,
            dz=film_t,
            color=(255, 135, 20),
            transparency=0.05,
            solve_inside=False,
        )

    return ResonatorTag(
        name=name,
        width=4.00,
        height=3.60,
        note=note,
        port=PortSheet("GapPortSheet", x=-actual_gap / 2, y=0.0, z=0.25, dx=actual_gap, dz=0.15),
        conductor_boxes=(
            patch("left_patch", -gap_center),
            patch("right_patch", gap_center),
        ),
    )


def pec_box(name: str, cx: float, cy: float, z: float, sx: float, sy: float, dz: float) -> Box:
    return Box(
        name=f"cond_{name}",
        material="pec",
        x=cx - sx / 2,
        y=cy - sy / 2,
        z=z,
        dx=sx,
        dy=sy,
        dz=dz,
        color=(255, 135, 20),
        transparency=0.05,
        solve_inside=False,
    )


def outward_pad(
    name: str,
    side: int,
    post_x: float,
    cy: float,
    z: float,
    printed_w: float,
    pad_x: float,
    pad_y: float,
    dz: float,
) -> Box:
    # Keep the inner pad edge aligned to the printed post edge so the CAD gap is not silently reduced.
    cx = side * (post_x + (pad_x - printed_w) / 2)
    return pec_box(name, cx, cy, z, pad_x, pad_y, dz)


def compact_vertical_post_tolerance_variant(
    name: str,
    printed_w: float,
    note: str,
    *,
    via_h: float = CONDUCTOR_T,
    pad_y: float = 0.95,
) -> ResonatorTag:
    """Direct-fed vertical post resonator: smallest 3D sanity check for 0.50 mm beads."""
    nominal_w = 0.50
    nominal_gap = 0.50
    center_sep = nominal_w + nominal_gap
    actual_gap = center_sep - printed_w
    post_x = center_sep / 2
    layer_t = 0.30
    pad_x = 0.60
    top_z = CONDUCTOR_Z0 + via_h - layer_t
    port_z = CONDUCTOR_Z0 + min(max(via_h * 0.45, layer_t + 0.05), via_h - layer_t - 0.05)
    boxes = [
        pec_box("left_via", -post_x, 0.0, CONDUCTOR_Z0, printed_w, printed_w, via_h),
        pec_box("right_via", post_x, 0.0, CONDUCTOR_Z0, printed_w, printed_w, via_h),
    ]
    for z, prefix in ((CONDUCTOR_Z0, "bottom"), (top_z, "top")):
        boxes.extend(
            [
                outward_pad(f"left_{prefix}_hat", -1, post_x, 0.0, z, printed_w, pad_x, pad_y, layer_t),
                outward_pad(f"right_{prefix}_hat", 1, post_x, 0.0, z, printed_w, pad_x, pad_y, layer_t),
            ]
        )
    return ResonatorTag(
        name=name,
        width=max(2.80, 2 * (post_x + pad_x - printed_w / 2 + FRAME_W + 0.05)),
        height=2.40,
        note=note,
        port=PortSheet("GapPortSheet", x=-actual_gap / 2, y=0.0, z=port_z, dx=actual_gap, dz=0.70),
        conductor_boxes=tuple(boxes),
    )


def compact_topfed_vertical_tolerance_variant(
    name: str,
    printed_w: float,
    note: str,
    *,
    feed_y: float,
    resonator_y: float,
    cap_x: float,
    cap_y: float,
    feed_len: float,
) -> ResonatorTag:
    """Top-fed 3D parasitic resonator with fixed 0.50 mm toolpath centerlines."""
    nominal_w = 0.50
    nominal_gap = 0.50
    center_sep = nominal_w + nominal_gap
    actual_gap = center_sep - printed_w
    post_x = center_sep / 2
    layer_t = 0.30
    feed_z = TAG_TOTAL_T - layer_t
    boxes: list[Box] = [
        pec_box("left_feed_top", -post_x, feed_y, feed_z, printed_w, feed_len, layer_t),
        pec_box("right_feed_top", post_x, feed_y, feed_z, printed_w, feed_len, layer_t),
        pec_box("left_res_via", -post_x, resonator_y, CONDUCTOR_Z0, printed_w, printed_w, CONDUCTOR_T),
        pec_box("right_res_via", post_x, resonator_y, CONDUCTOR_Z0, printed_w, printed_w, CONDUCTOR_T),
    ]
    for z, prefix in ((CONDUCTOR_Z0, "bottom"), (feed_z, "top")):
        boxes.extend(
            [
                outward_pad(
                    f"left_res_{prefix}_hat",
                    -1,
                    post_x,
                    resonator_y,
                    z,
                    printed_w,
                    cap_x,
                    cap_y,
                    layer_t,
                ),
                outward_pad(
                    f"right_res_{prefix}_hat",
                    1,
                    post_x,
                    resonator_y,
                    z,
                    printed_w,
                    cap_x,
                    cap_y,
                    layer_t,
                ),
            ]
        )
    y_min = min(resonator_y - cap_y / 2, feed_y - feed_len / 2)
    y_max = max(resonator_y + cap_y / 2, feed_y + feed_len / 2)
    return ResonatorTag(
        name=name,
        width=max(2.80, 2 * (post_x + cap_x - printed_w / 2 + FRAME_W + 0.05)),
        height=max(2.80, y_max - y_min + 1.20),
        note=note,
        port=PortSheet("GapPortSheet", x=-actual_gap / 2, y=feed_y, z=1.72, dx=actual_gap, dz=0.20),
        conductor_boxes=tuple(boxes),
    )


PRINT3D_REENTRANT_050_W045 = printable_reentrant_tolerance_variant(
    "print3d_reentrant_050_w045",
    0.45,
    "Compact 3D reentrant tolerance case: actual conductive bead width 0.45 mm, centerlines fixed from 0.50 mm CAD.",
)

PRINT3D_REENTRANT_050_NOM = printable_reentrant_tolerance_variant(
    "print3d_reentrant_050_nom",
    0.50,
    "Compact 3D reentrant nominal case: 0.50 mm conductive bead width and 0.50 mm central gap.",
)

PRINT3D_REENTRANT_050_W055 = printable_reentrant_tolerance_variant(
    "print3d_reentrant_050_w055",
    0.55,
    "Compact 3D reentrant tolerance case: actual conductive bead width 0.55 mm, centerlines fixed from 0.50 mm CAD.",
)

PATCH2D_SPLIT_050_W045 = planar_split_patch_tolerance_variant(
    "patch2d_split_050_w045",
    0.45,
    "2D split-patch tolerance case: actual printed conductive width 0.45 mm and widened feed/sensing gap.",
)

PATCH2D_SPLIT_050_NOM = planar_split_patch_tolerance_variant(
    "patch2d_split_050_nom",
    0.50,
    "2D split-patch nominal case: 0.50 mm printable center gap and 0.20 mm conductive layer.",
)

PATCH2D_SPLIT_050_W055 = planar_split_patch_tolerance_variant(
    "patch2d_split_050_w055",
    0.55,
    "2D split-patch tolerance case: actual printed conductive width 0.55 mm and narrowed feed/sensing gap.",
)

COMPACT3D_VPOST_050_W045 = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_050_w045",
    0.45,
    "Compact direct-fed 3D vertical post tolerance case: 0.45 mm actual bead width.",
)

COMPACT3D_VPOST_050_NOM = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_050_nom",
    0.50,
    "Compact direct-fed 3D vertical post nominal case: 0.50 mm bead, 0.50 mm gap, 2 mm stack.",
)

COMPACT3D_VPOST_050_W055 = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_050_w055",
    0.55,
    "Compact direct-fed 3D vertical post tolerance case: 0.55 mm actual bead width.",
)

COMPACT3D_VPOST_H160_050_W045 = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h160_050_w045",
    0.45,
    "Tuned compact 3D vertical post tolerance case: 1.60 mm conductor height, 0.45 mm actual bead width.",
    via_h=1.60,
)

COMPACT3D_VPOST_H160_050_NOM = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h160_050_nom",
    0.50,
    "Tuned compact 3D vertical post nominal case: 1.60 mm conductor height, 0.50 mm bead.",
    via_h=1.60,
)

COMPACT3D_VPOST_H160_050_W055 = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h160_050_w055",
    0.55,
    "Tuned compact 3D vertical post tolerance case: 1.60 mm conductor height, 0.55 mm actual bead width.",
    via_h=1.60,
)

COMPACT3D_VPOST_H150_050_NOM = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h150_050_nom",
    0.50,
    "Tuning check compact 3D vertical post: 1.50 mm conductor height, 0.50 mm bead.",
    via_h=1.50,
)

COMPACT3D_VPOST_H170_050_NOM = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h170_050_nom",
    0.50,
    "Tuning check compact 3D vertical post: 1.70 mm conductor height, 0.50 mm bead.",
    via_h=1.70,
)

COMPACT3D_VPOST_H160_LIGHT_050_NOM = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h160_light_050_nom",
    0.50,
    "Tuning check compact 3D vertical post: 1.60 mm conductor height with shorter 0.70 mm hats.",
    via_h=1.60,
    pad_y=0.70,
)

COMPACT3D_VPOST_H154_LIGHT_050_W045 = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h154_light_050_w045",
    0.45,
    "Final compact 3D vertical post tolerance case: 1.54 mm conductor height, 0.70 mm hats, 0.45 mm actual bead width.",
    via_h=1.54,
    pad_y=0.70,
)

COMPACT3D_VPOST_H154_LIGHT_050_NOM = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h154_light_050_nom",
    0.50,
    "Final compact 3D vertical post nominal case: 1.54 mm conductor height, 0.70 mm hats, 0.50 mm bead.",
    via_h=1.54,
    pad_y=0.70,
)

COMPACT3D_VPOST_H154_LIGHT_050_W055 = compact_vertical_post_tolerance_variant(
    "compact3d_vpost_h154_light_050_w055",
    0.55,
    "Final compact 3D vertical post tolerance case: 1.54 mm conductor height, 0.70 mm hats, 0.55 mm actual bead width.",
    via_h=1.54,
    pad_y=0.70,
)

COMPACT3D_TOPFED_A_050_W045 = compact_topfed_vertical_tolerance_variant(
    "compact3d_topfed_a_050_w045",
    0.45,
    "Top-fed compact 3D parasitic tolerance A: weak top coupling, 0.45 mm actual bead width.",
    feed_y=0.70,
    resonator_y=-0.45,
    cap_x=0.70,
    cap_y=0.85,
    feed_len=0.55,
)

COMPACT3D_TOPFED_A_050_NOM = compact_topfed_vertical_tolerance_variant(
    "compact3d_topfed_a_050_nom",
    0.50,
    "Top-fed compact 3D parasitic nominal A: weak top coupling, 0.50 mm bead.",
    feed_y=0.70,
    resonator_y=-0.45,
    cap_x=0.70,
    cap_y=0.85,
    feed_len=0.55,
)

COMPACT3D_TOPFED_A_050_W055 = compact_topfed_vertical_tolerance_variant(
    "compact3d_topfed_a_050_w055",
    0.55,
    "Top-fed compact 3D parasitic tolerance A: weak top coupling, 0.55 mm actual bead width.",
    feed_y=0.70,
    resonator_y=-0.45,
    cap_x=0.70,
    cap_y=0.85,
    feed_len=0.55,
)

COMPACT3D_TOPFED_B_050_W045 = compact_topfed_vertical_tolerance_variant(
    "compact3d_topfed_b_050_w045",
    0.45,
    "Top-fed compact 3D parasitic tolerance B: stronger top coupling, 0.45 mm actual bead width.",
    feed_y=0.62,
    resonator_y=-0.45,
    cap_x=0.80,
    cap_y=1.00,
    feed_len=0.70,
)

COMPACT3D_TOPFED_B_050_NOM = compact_topfed_vertical_tolerance_variant(
    "compact3d_topfed_b_050_nom",
    0.50,
    "Top-fed compact 3D parasitic nominal B: stronger top coupling, 0.50 mm bead.",
    feed_y=0.62,
    resonator_y=-0.45,
    cap_x=0.80,
    cap_y=1.00,
    feed_len=0.70,
)

COMPACT3D_TOPFED_B_050_W055 = compact_topfed_vertical_tolerance_variant(
    "compact3d_topfed_b_050_w055",
    0.55,
    "Top-fed compact 3D parasitic tolerance B: stronger top coupling, 0.55 mm actual bead width.",
    feed_y=0.62,
    resonator_y=-0.45,
    cap_x=0.80,
    cap_y=1.00,
    feed_len=0.70,
)


MINI_H_GAP = ResonatorTag(
    name="mini_h_gap",
    width=5.20,
    height=3.60,
    note="Compact H-shaped reentrant gap with asymmetric loading stubs.",
    port=PortSheet("GapPortSheet", x=-0.25, y=0.0, z=0.45, dx=0.50, dz=1.10),
    conductor_boxes=(
        conductor("left_rail", -1.55, 0.0, 0.50, 2.20),
        conductor("right_rail", 1.55, 0.0, 0.50, 2.20),
        conductor("left_center_arm", -0.75, 0.0, 1.10, 0.50),
        conductor("right_center_arm", 0.75, 0.0, 1.10, 0.50),
        conductor("left_top_stub", -0.95, 0.90, 1.20, 0.50),
        conductor("right_bottom_stub", 0.95, -0.90, 1.20, 0.50),
    ),
)


def _mini_spiral_boxes() -> tuple[Box, ...]:
    pts = [
        (-1.70, -1.15),
        (1.70, -1.15),
        (1.70, 1.15),
        (-1.15, 1.15),
        (-1.15, -0.60),
        (1.05, -0.60),
        (1.05, 0.55),
    ]
    boxes: list[Box] = []
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(pts, pts[1:]), start=1):
        if abs(y0 - y1) < 1e-9:
            boxes.append(conductor(f"spiral_h_{i}", (x0 + x1) / 2, y0, abs(x1 - x0) + TRACE_W, TRACE_W))
        else:
            boxes.append(conductor(f"spiral_v_{i}", x0, (y0 + y1) / 2, TRACE_W, abs(y1 - y0) + TRACE_W))
    boxes.extend(
        [
            conductor("center_left", -0.40, 0.0, 0.50, 0.80),
            conductor("center_right", 0.40, 0.0, 0.50, 0.80),
        ]
    )
    return tuple(boxes)


MINI_SPIRAL_SLOT = ResonatorTag(
    name="mini_spiral_slot",
    width=5.20,
    height=4.00,
    note="Open spiral with center capacitive post pair.",
    port=PortSheet("GapPortSheet", x=-0.25, y=0.0, z=0.45, dx=0.50, dz=1.10),
    conductor_boxes=_mini_spiral_boxes(),
)


def _mini_triple_strip_boxes() -> tuple[Box, ...]:
    boxes: list[Box] = []

    def add_shifted(source: list[Box], dx: float, dy: float, prefix: str) -> None:
        for box in source:
            boxes.append(
                Box(
                    name=f"cond_{prefix}_{box.name.removeprefix('cond_')}",
                    material=box.material,
                    x=box.x + dx,
                    y=box.y + dy,
                    z=box.z,
                    dx=box.dx,
                    dy=box.dy,
                    dz=box.dz,
                    color=box.color,
                    transparency=box.transparency,
                    solve_inside=box.solve_inside,
                )
            )

    add_shifted(
        [
            conductor("left", -0.42, 0.0, 0.50, 1.80),
            conductor("right", 0.42, 0.0, 0.50, 1.80),
        ],
        -2.60,
        0.0,
        "pair",
    )
    add_shifted(
        [
            conductor("left_rail", -0.70, 0.0, 0.50, 2.20),
            conductor("right_rail", 0.70, 0.0, 0.50, 2.20),
            conductor("left_arm", -0.35, 0.0, 0.50, 0.50),
            conductor("right_arm", 0.35, 0.0, 0.50, 0.50),
        ],
        0.0,
        0.0,
        "hgap",
    )
    add_shifted(
        [
            conductor("bottom", 0.0, -0.95, 1.90, 0.50),
            conductor("left", -0.70, 0.0, 0.50, 1.90),
            conductor("right", 0.70, 0.0, 0.50, 1.90),
            conductor("top_left", -0.45, 0.95, 0.50, 0.50),
            conductor("top_right", 0.45, 0.95, 0.50, 0.50),
        ],
        2.60,
        0.0,
        "ring",
    )
    return tuple(boxes)


MINI_TRIPLE_STRIP = ResonatorTag(
    name="mini_triple_strip",
    width=8.20,
    height=3.60,
    note="Narrow three-signature strip.",
    port=PortSheet("GapPortSheet", x=-0.25, y=0.0, z=0.45, dx=0.50, dz=1.10),
    conductor_boxes=_mini_triple_strip_boxes(),
)


TAGS: dict[str, ResonatorTag] = {
    tag.name: tag
    for tag in (
        MINI_REENTRANT_POST,
        MINI_REENTRANT_60_A,
        MINI_REENTRANT_60_B,
        MINI_REENTRANT_60_C,
        MINI_REENTRANT_60_D,
        MINI_REENTRANT_60_E,
        MINI_REENTRANT_60_F,
        MINI_REENTRANT_60_G,
        MINI_REENTRANT_60_H,
        MINI_REENTRANT_60_I,
        WEAK_REENTRANT_60_A,
        WEAK_REENTRANT_60_B,
        WEAK_REENTRANT_60_C,
        WEAK_REENTRANT_60_D,
        COUPLED_REENTRANT_60_A,
        COUPLED_REENTRANT_60_B,
        COUPLED_REENTRANT_60_C,
        COUPLED_REENTRANT_60_D,
        COUPLED_REENTRANT_60_E,
        COUPLED_TUNED_60_A,
        COUPLED_TUNED_60_B,
        COUPLED_TUNED_60_C,
        SLENDER_DIRECT_60_A,
        SLENDER_DIRECT_60_B,
        SLENDER_DIRECT_60_C,
        SLENDER_DIRECT_60_D,
        SLENDER_DIRECT_60_E,
        SLENDER_DIRECT_60_F,
        END_COUPLED_60_A,
        END_COUPLED_60_B,
        END_COUPLED_60_C,
        END_COUPLED_LONG_60_A,
        END_COUPLED_LONG_60_B,
        END_COUPLED_LONG_60_C,
        END_COUPLED_LONG_60_D,
        SPLIT_LOOP_60_A,
        SPLIT_LOOP_60_B,
        SPLIT_LOOP_60_C,
        SPLIT_LOOP_60_D,
        SPLIT_LOOP_60_E,
        SPLIT_LOOP_60_F,
        SPLIT_LOOP_CAP_60_A,
        SPLIT_LOOP_CAP_60_B,
        SPLIT_LOOP_CAP_60_C,
        SPLIT_LOOP_CAP_60_D,
        SPLIT_LOOP_SCALED_60_A,
        SPLIT_LOOP_SCALED_60_B,
        SPLIT_LOOP_SCALED_60_C,
        SPLIT_LOOP_SCALED_60_D,
        SPLIT_LOOP_WEAK_60_A,
        SPLIT_LOOP_WEAK_60_B,
        SPLIT_LOOP_WEAK_60_C,
        SPLIT_LOOP_WEAK_60_D,
        SPLIT_LOOP_WEAK_60_E,
        SPLIT_LOOP_LARGE_60_A,
        SPLIT_LOOP_LARGE_60_B,
        SPLIT_LOOP_LARGE_60_C,
        SPLIT_LOOP_LARGE_60_D,
        SPLIT_LOOP_FINAL_60_A,
        SPLIT_LOOP_FINAL_60_B,
        SPLIT_LOOP_FINAL_60_C,
        SPLIT_LOOP_FINAL_60_D,
        SPLIT_LOOP_MATCHED_60_A,
        SPLIT_LOOP_MATCHED_60_B,
        SPLIT_LOOP_MATCHED_60_C,
        SPLIT_LOOP_MATCHED_60_D,
        FAB_TOLERANT_60_A,
        FAB_TOLERANT_60_B,
        FAB_TOLERANT_60_C,
        FAB_TOLERANT_60_D,
        FAB_TOLERANT_60_E,
        FAB_TOLERANT_FINAL_60_A,
        FAB_TOLERANT_FINAL_60_B,
        FAB_TOLERANT_FINAL_60_C,
        FAB_TOLERANT_FINAL_60_D,
        FINGER_OPEN_OMEGA_60_A,
        FINGER_OPEN_OMEGA_60_B,
        FINGER_OPEN_OMEGA_FAB_60_A,
        FINGER_OPEN_OMEGA_FAB_60_B,
        PRINT3D_REENTRANT_050_W045,
        PRINT3D_REENTRANT_050_NOM,
        PRINT3D_REENTRANT_050_W055,
        PATCH2D_SPLIT_050_W045,
        PATCH2D_SPLIT_050_NOM,
        PATCH2D_SPLIT_050_W055,
        COMPACT3D_VPOST_050_W045,
        COMPACT3D_VPOST_050_NOM,
        COMPACT3D_VPOST_050_W055,
        COMPACT3D_VPOST_H160_050_W045,
        COMPACT3D_VPOST_H160_050_NOM,
        COMPACT3D_VPOST_H160_050_W055,
        COMPACT3D_VPOST_H150_050_NOM,
        COMPACT3D_VPOST_H170_050_NOM,
        COMPACT3D_VPOST_H160_LIGHT_050_NOM,
        COMPACT3D_VPOST_H154_LIGHT_050_W045,
        COMPACT3D_VPOST_H154_LIGHT_050_NOM,
        COMPACT3D_VPOST_H154_LIGHT_050_W055,
        COMPACT3D_TOPFED_A_050_W045,
        COMPACT3D_TOPFED_A_050_NOM,
        COMPACT3D_TOPFED_A_050_W055,
        COMPACT3D_TOPFED_B_050_W045,
        COMPACT3D_TOPFED_B_050_NOM,
        COMPACT3D_TOPFED_B_050_W055,
        MINI_H_GAP,
        MINI_SPIRAL_SLOT,
        MINI_TRIPLE_STRIP,
    )
}
