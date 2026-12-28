"""Reproduce all three Figure 01 panels in the shared publication line style.

The robot dimensions come from scene.xml.  The pipeline is vector artwork;
only the two original RGB example frames are embedded raster images.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np

from publication_figures import INK, RED, save, setup_style


ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "scene.xml"
FIGURE = ROOT / "output" / "research" / "figures" / "fig01_system_and_pipeline.png"
ASSET_DIR = ROOT / "output" / "research" / "figure_assets"
MANIFEST = ROOT / "output" / "research" / "data" / "figure01_redraw_manifest.json"

DEEP_BLUE = "#174A7E"
MID_BLUE = "#2F6FA7"
CHASSIS = "#C7CCD2"
CHASSIS_TOP = "#E4E7EA"
METAL = "#AEB7C3"
ARM = "#EDF0F3"
WHEEL = "#535A62"
HUB = "#C5CBD2"
PALE_BLUE = "#EAF1F7"
YELLOW = "#D7A92D"
OUTLINE = .8
FLOW = 1.0
DASH = (0, (4, 2.5))


def _vec(text):
    return np.asarray([float(value) for value in text.split()], dtype=float)


def _sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _xml_model():
    root = ET.parse(SCENE).getroot()
    chassis = root.find(".//body[@name='chassis']")

    def geom(name):
        item = root.find(f".//geom[@name='{name}']")
        value = {
            "size": _vec(item.attrib["size"]),
            "pos": _vec(item.attrib.get("pos", "0 0 0")),
        }
        if "fromto" in item.attrib:
            value["fromto"] = _vec(item.attrib["fromto"]).reshape(2, 3)
        return value

    wheel_positions = {}
    suspension = {}
    corners = {}
    for code in ("fl", "fr", "rl", "rr"):
        body = chassis.find(f"./body[@name='susp_{code}']")
        wheel_positions[code] = _vec(body.attrib["pos"])
        joint = body.find(f"./joint[@name='{code}_sus']")
        suspension[code] = {
            "range": _vec(joint.attrib["range"]),
            "stiffness": float(joint.attrib["stiffness"]),
        }
        guide = geom(f"guide_{code}_g")
        carrier = geom(f"carrier_{code}_g")
        axle = geom(f"axle_{code}_g")
        carrier["pos"] = wheel_positions[code] + carrier["pos"]
        axle["fromto"] = wheel_positions[code] + axle["fromto"]
        corners[code] = {"guide": guide, "carrier": carrier, "axle": axle,
                         "tire_visual": geom(f"wheel_{code}_vis"),
                         "hub": geom(f"hub_{code}_g")}
    link1 = root.find(".//geom[@name='link1_g']")
    link2 = root.find(".//geom[@name='link2_g']")
    l1_fromto = _vec(link1.attrib["fromto"])
    l2_fromto = _vec(link2.attrib["fromto"])
    return {
        "chassis": geom("chassis_g"),
        "battery": geom("battery_g"),
        "wheel": geom("wheel_fl_g"),
        "hub": geom("hub_fl_g"),
        "wheel_positions": wheel_positions,
        "suspension": suspension,
        "corners": corners,
        "guide": geom("guide_fl_g"),
        "carrier": geom("carrier_fl_g"),
        "pedestal": geom("pedestal_g"),
        "turret": geom("turret_g"),
        "l1": float(np.linalg.norm(l1_fromto[3:] - l1_fromto[:3])),
        "l2": float(np.linalg.norm(l2_fromto[3:] - l2_fromto[:3])),
        "wrist": geom("wrist_g"),
        "palm": geom("palm_g"),
        "finger": geom("finger_left_vis"),
        "pad": geom("finger_left_pad_g"),
    }


def _project(point):
    """Oblique projection used by panel (a), in MuJoCo body coordinates."""
    x, y, z = np.asarray(point, dtype=float)
    return np.asarray([x + .38 * y, z + .22 * y])


def _polygon(ax, points, **kwargs):
    xy = np.asarray([_project(point) for point in points])
    patch = patches.Polygon(xy, closed=True, **kwargs)
    ax.add_patch(patch)
    return patch


def _prism(ax, x0, x1, y0, y1, z0, z1, *, zorder=3,
           colors=None, lw=OUTLINE):
    # Far side, near side and top are kept visually distinct.
    far, front, top, side = colors or ("#BCC3CA", CHASSIS, CHASSIS_TOP, "#B5BDC5")
    _polygon(ax, [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
             fc=far, ec=INK, lw=lw, zorder=zorder)
    _polygon(ax, [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
             fc=front, ec=INK, lw=lw, zorder=zorder + .2)
    _polygon(ax, [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
             fc=top, ec=INK, lw=lw, zorder=zorder + .4)
    _polygon(ax, [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
             fc=side, ec=INK, lw=lw, zorder=zorder + .3)


def _box(ax, part, *, zorder, colors, lw=.6):
    lo, hi = part["pos"] - part["size"], part["pos"] + part["size"]
    _prism(ax, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2],
           zorder=zorder, colors=colors, lw=lw)


def _axial_cylinder(ax, center, radius, half_width, *, zorder,
                    face, barrel, lw=.65, seam=True):
    """A cylinder along the XML y-axis, with true circular x-z end faces.

    The same cabinet projection is used for chassis, shaft and tire; there
    is no independent ellipse scaling or disconnected 2-D suspension line.
    """
    center = np.asarray(center, float)
    theta = np.linspace(0, 2 * np.pi, 97)
    circle = np.column_stack((radius * np.cos(theta), np.zeros_like(theta),
                              radius * np.sin(theta)))
    back = center + circle + np.asarray([0., half_width, 0.])
    front = center + circle - np.asarray([0., half_width, 0.])
    # Hull of the two projected circles is a capsule: center offset gives the
    # visible tread width, while the front cap remains exactly circular.
    a, b = _project(center + [0, half_width, 0]), _project(center - [0, half_width, 0])
    offset_angle = np.arctan2(*(a - b)[::-1])
    back_arc = np.linspace(offset_angle - np.pi / 2, offset_angle + np.pi / 2, 49)
    front_arc = np.linspace(offset_angle + np.pi / 2, offset_angle + 3 * np.pi / 2, 49)
    hull = np.vstack((a + radius * np.column_stack((np.cos(back_arc), np.sin(back_arc))),
                      b + radius * np.column_stack((np.cos(front_arc), np.sin(front_arc)))))
    ax.add_patch(patches.Polygon(hull, closed=True, fc=barrel, ec=INK,
                                 lw=lw, joinstyle="round", zorder=zorder))
    if seam:
        # A single tread seam gives thickness without a shaded mesh or noisy
        # individual tread blocks at publication scale.
        angle = np.linspace(offset_angle - 1.12, offset_angle + 1.12, 35)
        mid = .53 * a + .47 * b
        ax.plot(mid[0] + radius * np.cos(angle), mid[1] + radius * np.sin(angle),
                color="#757D85", lw=.4, zorder=zorder + .05)
    _polygon(ax, front, fc=face, ec=INK, lw=lw, zorder=zorder + .1)


def _wheel_assembly(ax, model, code, *, zorder):
    corner = model["corners"][code]
    pos = model["wheel_positions"][code]
    # Fixed housing overlaps the lower chassis; the moving carrier is seated
    # inside that housing. Its lower end carries the horizontal short shaft.
    _box(ax, corner["guide"], zorder=zorder,
         colors=("#747D87", "#858E98", "#A8B0B8", "#68727C"))
    _box(ax, corner["carrier"], zorder=zorder + .5,
         colors=(METAL, "#D4D9DE", "#E9ECEF", "#A7B1BA"), lw=.5)
    p0, p1 = corner["axle"]["fromto"]
    _axial_cylinder(ax, .5 * (p0 + p1), corner["axle"]["size"][0],
                    abs(p1[1] - p0[1]) / 2, zorder=zorder + 1.,
                    face=HUB, barrel=METAL, lw=.45, seam=False)
    # Collision radius determines the ground envelope; visual geometry supplies
    # the tire width. The tiny 1 mm visual/collision radius difference is not
    # represented as an artificial wheel-ground gap in a structural schematic.
    _axial_cylinder(ax, pos, model["wheel"]["size"][0],
                    corner["tire_visual"]["size"][1], zorder=zorder + 1.2,
                    face=WHEEL, barrel="#424950")
    tire_half = corner["tire_visual"]["size"][1]
    hub_half = corner["hub"]["size"][1]
    # Only the collar outside the near tire face is visible. Rendering the
    # entire buried hub on top would create a false long shaft across the tire.
    visible_hub_center = pos - [0, .5 * (tire_half + hub_half), 0]
    _axial_cylinder(ax, visible_hub_center, corner["hub"]["size"][0],
                    max(0., hub_half - tire_half) / 2, zorder=zorder + 1.5,
                    face="#CED5DC", barrel="#A7B1BA", lw=.5, seam=False)
    cap = _project(pos - [0, corner["hub"]["size"][1] + .001, 0])
    ax.add_patch(patches.Circle(cap, corner["axle"]["size"][0],
                                fc="#8E9BA7", ec=INK, lw=.4, zorder=zorder + 1.7))


def _connection_geometry_checks(model):
    """Check the geometry actually drawn, independently of its appearance."""
    chassis = model["chassis"]
    clo, chi = chassis["pos"] - chassis["size"], chassis["pos"] + chassis["size"]
    result = {}
    for code, part in model["corners"].items():
        wheel = model["wheel_positions"][code]
        guide, carrier = part["guide"], part["carrier"]
        glo, ghi = guide["pos"] - guide["size"], guide["pos"] + guide["size"]
        slo, shi = carrier["pos"] - carrier["size"], carrier["pos"] + carrier["size"]
        a, b = part["axle"]["fromto"]
        at_carrier = np.array([wheel[0], carrier["pos"][1], wheel[2]])
        checks = {
            "guide_attached_to_chassis": bool(np.all(np.minimum(chi, ghi) - np.maximum(clo, glo) > 0)),
            "carrier_seated_inside_guide": bool(np.all(slo >= glo - 1e-9) and np.all(shi <= ghi + 1e-9)),
            "shaft_at_wheel_axis_height": bool(np.allclose([a[0], b[0]], wheel[0]) and np.allclose([a[2], b[2]], wheel[2])),
            "shaft_intersects_carrier": bool(np.all(at_carrier >= slo) and np.all(at_carrier <= shi) and min(a[1], b[1]) <= at_carrier[1] <= max(a[1], b[1])),
            "shaft_reaches_wheel_center": bool(min(a[1], b[1]) <= wheel[1] <= max(a[1], b[1])),
            "collision_envelope_meets_ground": bool(abs(wheel[2] - model["wheel"]["size"][0]) < 1e-9),
        }
        if not all(checks.values()):
            raise ValueError(f"Disconnected wheel schematic: {code}: {checks}")
        result[code] = checks
    return result


def _dimension(ax, p0, p1, text, *, text_offset=(0, 0), rotation=0):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="|-|", color=INK, lw=.65))
    midpoint = .5 * (np.asarray(p0) + np.asarray(p1)) + np.asarray(text_offset)
    ax.text(*midpoint, text, ha="center", va="center", fontsize=6.7,
            rotation=rotation, color=INK,
            bbox=dict(fc="white", ec="none", alpha=.88, pad=.5))


def _draw_oblique(ax, model):
    ax.set_aspect("equal")
    ax.axis("off")

    chassis = model["chassis"]
    cs, cp = chassis["size"], chassis["pos"]
    x0, x1 = cp[0] - cs[0], cp[0] + cs[0]
    y0, y1 = cp[1] - cs[1], cp[1] + cs[1]
    z0, z1 = cp[2] - cs[2], cp[2] + cs[2]
    radius = model["wheel"]["size"][0]
    wheel_width = 2 * model["wheel"]["size"][1]

    # Ground plane and four contact shadows.
    _polygon(ax, [(-.32, -.24, 0), (.36, -.24, 0), (.36, .24, 0), (-.32, .24, 0)],
             fc="#F4F5F6", ec="none", zorder=0)
    for code, pos in model["wheel_positions"].items():
        uv = _project((pos[0], pos[1], .004))
        ax.add_patch(patches.Ellipse(uv, .105, .021, angle=0,
                                     fc=INK, ec="none", alpha=.09, zorder=.5))

    # Draw complete far-side assemblies behind the chassis, then complete
    # near-side assemblies in front. Far guides must not appear on the near
    # chassis face as disconnected vertical bars.
    for code, pos in model["wheel_positions"].items():
        if pos[1] > 0:
            _wheel_assembly(ax, model, code, zorder=.9)
    _prism(ax, x0, x1, y0, y1, z0, z1, zorder=3.2)
    for code, pos in model["wheel_positions"].items():
        if pos[1] < 0:
            _wheel_assembly(ax, model, code, zorder=4.1)

    # Internal battery is shown as a dashed outline on the near side.
    battery = model["battery"]
    bs, bp = battery["size"], battery["pos"]
    b0 = _project((bp[0] - bs[0], y0 - .002, bp[2] - bs[2]))
    b1 = _project((bp[0] + bs[0], y0 - .002, bp[2] + bs[2]))
    ax.add_patch(patches.Rectangle(b0, b1[0] - b0[0], b1[1] - b0[1],
                                   fill=False, ec="#606971", lw=.65,
                                   ls=(0, (2, 1)), zorder=5.8))
    # Battery mass is labelled in the unobstructed top view; avoid placing a
    # duplicate label behind the suspension guide in this projection.

    # Pedestal and yaw turret, dimensioned directly from XML.
    pedestal = model["pedestal"]
    pr, ph = pedestal["size"]
    pedestal_bottom = .19
    base_center = _project((0, 0, pedestal_bottom + ph))
    ax.add_patch(patches.Rectangle((base_center[0] - pr, pedestal_bottom),
                                   2 * pr, 2 * ph, fc=METAL,
                                   ec=INK, lw=.65, zorder=7))
    ax.add_patch(patches.Ellipse((base_center[0], pedestal_bottom + 2 * ph),
                                 2 * pr, .027, fc=CHASSIS_TOP, ec=INK,
                                 lw=.55, zorder=7.2))
    tr, th = model["turret"]["size"]
    turret_center_z = .19 + .10 + .006
    ax.add_patch(patches.Rectangle((-tr, turret_center_z - th), 2 * tr, 2 * th,
                                   fc=ARM, ec=INK, lw=.65, zorder=7.3))
    ax.add_patch(patches.Ellipse((0, turret_center_z + th), 2 * tr, .024,
                                 fc="white", ec=INK, lw=.55, zorder=7.5))

    # Four-DoF arm pose: q0 yaw, q1 shoulder, q2 elbow, q3 wrist.
    p0 = np.asarray([0.0, .29])
    p1 = p0 + model["l1"] * np.asarray([np.cos(np.deg2rad(73)),
                                         np.sin(np.deg2rad(73))])
    p2 = p1 + model["l2"] * np.asarray([np.cos(np.deg2rad(-36)),
                                         np.sin(np.deg2rad(-36))])
    for a, b, width in ((p0, p1, 10.0), (p1, p2, 8.5)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=width + 1.5,
                solid_capstyle="round", zorder=8)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=ARM, lw=width,
                solid_capstyle="round", zorder=8.1)
    for point, radius_joint, label in ((p0, .025, "$j_1$"),
                                        (p1, .023, "$j_2$"),
                                        (p2, .020, "$j_3$")):
        ax.add_patch(patches.Circle(point, radius_joint, fc=METAL, ec=INK,
                                    lw=.55, zorder=8.4))
        ax.text(point[0] - (.082 if label == "$j_1$" else .043),
                point[1] + (.045 if label == "$j_1$" else .018), label, fontsize=6.7,
                ha="right", color=INK, zorder=9)
    # Keep Chinese outside mathtext: the PDF/SVG math font has no CJK glyphs.
    ax.text(-.10, .265, "$j_0$", color=INK, fontsize=6.7, ha="right")

    # Wrist, palm, two fingers and contact pads.
    wrist = p2
    ax.add_patch(patches.Rectangle((wrist[0] - .038, wrist[1] - .020), .076, .040,
                                   fc=METAL, ec=INK, lw=.65, zorder=8.5))
    palm_y = wrist[1] - .032
    ax.add_patch(patches.Rectangle((wrist[0] - .058, palm_y - .010), .116, .020,
                                   fc=METAL, ec=INK, lw=.65, zorder=8.5))
    for sign in (-1, 1):
        fx = wrist[0] + sign * .037
        ax.add_patch(patches.Rectangle((fx - .010, palm_y - .075), .020, .070,
                                       fc=METAL, ec=INK, lw=.65, zorder=8.6))
        pad_x = fx - sign * .008
        ax.add_patch(patches.Rectangle((pad_x - .005, palm_y - .070), .010, .055,
                                       fc=DEEP_BLUE, ec="none", zorder=8.7))
    payload_y = palm_y - .063
    ax.add_patch(patches.Rectangle((wrist[0] - .027, payload_y - .027), .054, .054,
                                   fc=YELLOW, ec=INK, lw=.55, zorder=8.2))

    # Forces and concise structural callouts.
    # Show the visible-side contact forces; rear-side arrows would cross the
    # battery label and give the impression of forces originating in the body.
    for code in ("rr", "fr"):
        pos = model["wheel_positions"][code]
        contact = _project((pos[0], pos[1], 0))
        # Keep the reaction-force glyph below its point of application so it
        # cannot be mistaken for a suspension member through the wheel hub.
        ax.annotate("", xy=contact, xytext=(contact[0], contact[1] - .055),
                    arrowprops=dict(arrowstyle="-|>", color=DEEP_BLUE, lw=1.05),
                    zorder=9)
    ax.text(.19, -.092, "$N_i$", color=DEEP_BLUE, fontsize=6.4,
            ha="left", va="center", zorder=9.5)
    ax.text(.233, -.092, "：轮地法向力", color=DEEP_BLUE, fontsize=6.4,
            ha="left", va="center", zorder=9.5)
    com = _project((-.035, 0, .225))
    ax.scatter(*com, marker="*", s=34, c=RED, ec=INK, lw=.4, zorder=9)
    ax.annotate("", xy=(com[0], com[1] - .13), xytext=(com[0], com[1] + .035),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.0), zorder=9.2)
    ax.text(com[0] + .012, com[1] - .035, "$W$", color=RED, fontsize=6.0,
            zorder=9.4)

    guide = model["corners"]["rr"]["guide"]
    guide_tip = _project(guide["pos"] + [0, -guide["size"][1], .036])
    ax.text(-.43, .37, "独立滑动悬架\n±15 mm；3 kN/m",
            fontsize=6.4, color=INK, ha="left", va="center")
    ax.plot([-.30, -.30, guide_tip[0]], [.342, guide_tip[1], guide_tip[1]],
            color=INK, lw=.65, zorder=7)
    hub_point = model["wheel_positions"]["fr"] - [0, model["hub"]["size"][1], 0]
    ax.annotate("短半轴与轮毂\n同轴连接",
                xy=_project(hub_point), xytext=(.32, .015),
                arrowprops=dict(arrowstyle="->", color=INK, lw=.6,
                                mutation_scale=5, shrinkB=4),
                fontsize=6.4, color=INK, ha="left", va="center", zorder=7)
    ax.annotate("双指夹爪\n接触指垫",
                xy=(wrist[0] + .047, palm_y - .050), xytext=(.36, .55),
                arrowprops=dict(arrowstyle="-", color=INK, lw=.65,
                                connectionstyle="angle,angleA=180,angleB=90,rad=0"),
                fontsize=6.4, color=INK, ha="left", va="center")

    ax.set_xlim(-.45, .54)
    ax.set_ylim(-.13, .66)


def _draw_top(ax, model):
    ax.set_aspect("equal")
    ax.axis("off")
    chassis = model["chassis"]
    cs, cp = chassis["size"], chassis["pos"]
    radius = model["wheel"]["size"][0]
    half_width = model["wheel"]["size"][1]

    wheel_xy = np.asarray([pos[:2] for pos in model["wheel_positions"].values()])
    # Convex support polygon follows the four contact centers exactly.
    support = np.asarray([
        model["wheel_positions"][code][:2]
        for code in ("rr", "fr", "fl", "rl")
    ])
    ax.add_patch(patches.Polygon(support, closed=True, fc=PALE_BLUE,
                                 ec=DEEP_BLUE, lw=OUTLINE, ls=DASH, zorder=1))
    ax.add_patch(patches.Rectangle((cp[0] - cs[0], cp[1] - cs[1]),
                                   2 * cs[0], 2 * cs[1], fc="#DCE2E8",
                                   ec=INK, lw=OUTLINE, zorder=2))

    # Battery volume is visible in top projection rather than omitted.
    battery = model["battery"]
    bs, bp = battery["size"], battery["pos"]
    ax.add_patch(patches.Rectangle((bp[0] - bs[0], bp[1] - bs[1]),
                                   2 * bs[0], 2 * bs[1], fc="#AAB3BE",
                                   ec=INK, lw=.45, hatch="///", alpha=.45, zorder=2.5))
    ax.text(-.110, -.103, "电池 3.0 kg", color=INK, fontsize=6.0,
            ha="center", va="center", zorder=7,
            bbox=dict(fc="white", ec="none", pad=.8))

    # Fixed guide, moving carrier, short axle, wheel and hub for all corners.
    name_map = {"fl": "FL", "fr": "FR", "rl": "RL", "rr": "RR"}
    for code, pos3 in model["wheel_positions"].items():
        x, y = pos3[:2]
        sign = np.sign(y)
        corner = model["corners"][code]
        for part, fill, depth in ((corner["guide"], "#858E98", 1.4),
                                   (corner["carrier"], METAL, 1.5)):
            px, py = part["pos"][:2]
            sx, sy = part["size"][:2]
            ax.add_patch(patches.Rectangle((px - sx, py - sy), 2 * sx, 2 * sy,
                                           fc=fill, ec=INK, lw=.45, zorder=depth))
        a, b = corner["axle"]["fromto"]
        axle_r = corner["axle"]["size"][0]
        ax.add_patch(patches.Rectangle((x - axle_r, min(a[1], b[1])),
                                       2 * axle_r, abs(b[1] - a[1]),
                                       fc=METAL, ec=INK, lw=.4, zorder=1.6))
        visual_half_width = corner["tire_visual"]["size"][1]
        ax.add_patch(patches.FancyBboxPatch((x - radius, y - visual_half_width),
                                            2 * radius, 2 * visual_half_width,
                                            boxstyle="round,pad=0,rounding_size=.004", fc=WHEEL,
                                            ec=INK, lw=.65, zorder=5))
        for offset in (-.009, .009):
            ax.plot([x - radius + .005, x + radius - .005], [y + offset, y + offset],
                    color="#77818B", lw=.4, zorder=5.1)
        # A y-axis hub projects as a collar in plan, never a circular face.
        hub_r, hub_half = corner["hub"]["size"]
        for edge in (-1, 1):
            outer, inner = y + edge * hub_half, y + edge * visual_half_width
            ax.add_patch(patches.Rectangle((x - hub_r, min(outer, inner)),
                                           2 * hub_r, abs(outer - inner),
                                           fc=HUB, ec=INK, lw=.35, zorder=5.2))
        label_y = y + sign * .041
        ax.text(x, label_y, rf"$N_{{{name_map[code]}}}$", color=DEEP_BLUE,
                fontsize=6.5, ha="center", va="center")

    # Pedestal/turret and arm top projection for the same pose as panel (a).
    pr = model["pedestal"]["size"][0]
    tr = model["turret"]["size"][0]
    ax.add_patch(patches.Circle((0, 0), pr, fc=METAL, ec=INK, lw=.6, zorder=5.4))
    ax.add_patch(patches.Circle((0, 0), tr, fc=ARM, ec=INK, lw=.55, zorder=5.6))
    ax.text(0, 0, "$j_0$", fontsize=5.7, ha="center", va="center", zorder=6)
    yaw = np.deg2rad(22)
    horizontal_l1 = model["l1"] * np.cos(np.deg2rad(73))
    horizontal_l2 = model["l2"] * np.cos(np.deg2rad(36))
    direction = np.asarray([np.cos(yaw), np.sin(yaw)])
    p0 = np.asarray([0.0, 0.0])
    p1 = p0 + horizontal_l1 * direction
    p2 = p1 + horizontal_l2 * direction
    for a, b, width in ((p0, p1, 7.0), (p1, p2, 6.0)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=width + 1.2,
                solid_capstyle="round", zorder=5.8)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=ARM, lw=width,
                solid_capstyle="round", zorder=5.9)
    for point in (p1, p2):
        ax.add_patch(patches.Circle(point, .019, fc=METAL, ec=INK,
                                    lw=.4, zorder=6.1))
    normal = np.asarray([-direction[1], direction[0]])
    palm_left, palm_right = p2 - .035 * normal, p2 + .035 * normal
    ax.plot([palm_left[0], palm_right[0]], [palm_left[1], palm_right[1]],
            color=INK, lw=4.2, solid_capstyle="butt", zorder=6.2)
    for sign in (-1, 1):
        start = p2 + sign * .035 * normal
        end = start + .058 * direction
        ax.plot([start[0], end[0]], [start[1], end[1]], color=INK,
                lw=2.8, zorder=6.2)
        pad_start = start + .020 * direction
        ax.plot([pad_start[0], end[0]], [pad_start[1], end[1]],
                color=DEEP_BLUE, lw=1.2, zorder=6.3)
    payload = p2 + .040 * direction
    ax.add_patch(patches.Rectangle((payload[0] - .026, payload[1] - .026),
                                   .052, .052, angle=np.rad2deg(yaw),
                                   rotation_point="center", fc=YELLOW,
                                   ec=INK, lw=.5, zorder=5.5))
    ax.add_patch(patches.Arc((0, 0), .16, .16, theta1=0, theta2=22,
                             color=DEEP_BLUE, lw=.75, ls=(0, (2, 1)), zorder=6.4))
    ax.text(.088, -.015, "$q_0$", color=DEEP_BLUE, fontsize=6.5)

    # COM and static support margin.
    com = np.asarray([-.035, -.018])
    ax.scatter(*com, marker="*", s=48, c=RED, ec=INK, lw=.45, zorder=7)
    ax.text(com[0] + .013, com[1] - .008, "G", color=RED,
            fontsize=6.2, ha="left", va="center", zorder=7.2)
    nearest_edge_x = -abs(model["wheel_positions"]["rl"][0])
    ax.annotate("", xy=(nearest_edge_x, com[1]), xytext=com,
                arrowprops=dict(arrowstyle="|-|", color=DEEP_BLUE, lw=.7))
    ax.text((nearest_edge_x + com[0]) / 2, com[1] + .016, "$d_s$",
            color=DEEP_BLUE, fontsize=5.6, ha="center")

    # Body axes and exact XML dimensions.
    ax.annotate("", xy=(.335, -.235), xytext=(.245, -.235),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    ax.annotate("", xy=(.245, -.130), xytext=(.245, -.235),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    ax.text(.34, -.235, "$x_B$", fontsize=6.5, ha="left", va="center")
    ax.text(.245, -.120, "$y_B$", fontsize=6.5, ha="center")
    x_front = model["wheel_positions"]["fl"][0]
    x_rear = model["wheel_positions"]["rl"][0]
    y_left = model["wheel_positions"]["fl"][1]
    y_right = model["wheel_positions"]["fr"][1]
    _dimension(ax, (x_rear, .275), (x_front, .275),
               f"轴距 {x_front-x_rear:.2f} m", text_offset=(0, .017))
    _dimension(ax, (-.255, y_right), (-.255, y_left),
               f"轮距 {y_left-y_right:.2f} m", text_offset=(-.018, 0), rotation=90)
    ax.text(-.17, .098, "四轮支承域", color=DEEP_BLUE,
            fontsize=6.0, ha="left",
            bbox=dict(fc="white", ec="none", alpha=.82, pad=.8))
    ax.set_xlim(-.30, .39)
    ax.set_ylim(-.28, .315)


def _draw_pipeline(ax):
    """Keep task and mechanics feedback explicit with vector text and edges."""
    ax.set(xlim=(-.005, 1.045), ylim=(-.07, 1.02))
    ax.axis("off")
    node_labels = []

    def node(x, y, w, h, text, *, accent=False, fontsize=6.8):
        rect = patches.Rectangle((x, y), w, h,
                                 fc=PALE_BLUE if accent else "white",
                                 ec=DEEP_BLUE if accent else INK,
                                 lw=OUTLINE, zorder=4)
        ax.add_patch(rect)
        label = ax.text(x + w / 2, y + h / 2, text, fontsize=fontsize,
                        ha="center", va="center", linespacing=1.5,
                        color=INK, zorder=5)
        node_labels.append((rect, label))

    def frame(x, y, w, h, text, asset):
        ax.add_patch(patches.Rectangle((x, y), w, h, fc="white", ec=INK,
                                       lw=OUTLINE, zorder=4))
        image_ax = ax.inset_axes([x + .006, y + .072, w - .012, h - .080],
                                transform=ax.transData, zorder=5)
        image_ax.imshow(plt.imread(ASSET_DIR / asset), interpolation="antialiased")
        image_ax.axis("off")
        ax.text(x + w / 2, y + .035, text, fontsize=6.8,
                ha="center", va="center", color=INK, zorder=5)

    def arrow(points, *, color=INK, dashed=False):
        """One unbroken polyline with a single, consistent terminal arrow."""
        from matplotlib.path import Path as MplPath
        path = MplPath(points, [MplPath.MOVETO] +
                       [MplPath.LINETO] * (len(points) - 1))
        ax.add_patch(patches.FancyArrowPatch(
            path=path, arrowstyle="-|>", mutation_scale=7,
            color=color, lw=FLOW, linestyle=DASH if dashed else "-",
            capstyle="butt", joinstyle="miter", zorder=3))

    node(.000, .845, .110, .105, "语言指令")
    frame(.000, .550, .110, .260, r"RGB$_t$", "fig01_rgb_t.png")
    node(.155, .640, .140, .180, "语义编码\n颜色／区域定位")
    frame(.335, .600, .130, .260, "场景状态", "fig01_scene_t1.png")
    node(.510, .640, .140, .180, "滚动任务规划\n选择下一物块")
    node(.700, .640, .140, .180, "U-B4\n路径与速度搜索", accent=True)
    node(.890, .640, .110, .180, "导航·抓取\n运输·放置")

    arrow([(.110, .8975), (.132, .8975), (.132, .770), (.155, .770)])
    arrow([(.110, .680), (.155, .680)])
    for start, end in ((.295, .335), (.465, .510), (.650, .700), (.840, .890)):
        arrow([(start, .730), (end, .730)])
    ax.text(.865, .775, r"$\pi_t$", ha="center", fontsize=7.3, color=INK)

    node(.155, .170, .140, .200, "载荷·臂姿·轮速\n四轮接触")
    node(.335, .170, .130, .200, "力学状态\n轮载·侧滑")
    node(.510, .170, .140, .200, "不确定性边界\n轮载下界·滑移上界", fontsize=6.4)
    node(.700, .170, .140, .200, "降速／重规划\n安全约束不变", accent=True)
    node(.890, .170, .110, .200, "下一帧\n抓放结果")
    for start, end in ((.295, .335), (.465, .510), (.650, .700)):
        arrow([(start, .270), (end, .270)])
    arrow([(.770, .370), (.770, .640)], color=RED)
    ax.text(.758, .505, "可行性复验", fontsize=6.6, ha="right", va="center", color=RED)
    arrow([(.945, .640), (.945, .370)])

    # The observation branch feeds both task state and mechanics, without
    # suggesting unimplemented real-world sensors or online model retraining.
    arrow([(1.000, .270), (1.025, .270), (1.025, .975),
           (.400, .975), (.400, .860)], color=DEEP_BLUE, dashed=True)
    ax.text(.685, .994, "场景更新：已抓取／已放置／下一目标",
            color=DEEP_BLUE, fontsize=6.7, ha="center", va="bottom")
    arrow([(.945, .170), (.945, .055), (.225, .055), (.225, .170)],
          color=RED, dashed=True)
    ax.text(.585, -.025, "执行反馈：轮速、姿态、接触与抓放结果",
            color=RED, fontsize=6.7, ha="center", va="center")
    return node_labels


def main():
    setup_style()
    # Same typography and thin axis/annotation strokes as figures 03 and 08.
    plt.rcParams.update({"hatch.linewidth": .35})
    model = _xml_model()
    wheel_connection_checks = _connection_geometry_checks(model)
    scene_hash = _sha256(SCENE)

    fig = plt.figure(figsize=(7.6, 5.95), facecolor="white")
    _draw_oblique(fig.add_axes([.035, .475, .495, .465]), model)
    _draw_top(fig.add_axes([.565, .485, .400, .445]), model)
    # Fixed figure coordinates keep both titles aligned despite equal-aspect axes.
    fig.text(.035, .961, "(a) MuJoCo移动机械臂结构与受力", fontsize=9.5,
             ha="left", va="bottom")
    fig.text(.565, .961, "(b) 四轮支承域与俯视几何", fontsize=9.5,
             ha="left", va="bottom")
    chassis_dims = " × ".join(f"{size:.2f}" for size in 2 * model["chassis"]["size"])
    fig.text(.035, .470,
             f"车体 {chassis_dims} m；轮半径 {model['wheel']['size'][0]:.3f} m；自由基座 6 DoF",
             fontsize=6.4, ha="left", va="center", color=INK)
    fig.text(.565, .470, "传力链：导向座—滑块—短半轴—轮轴", fontsize=6.4,
             ha="left", va="center", color=INK)
    fig.text(.035, .413, "(c) 语言任务与轮地力学反馈闭环", fontsize=9.5,
             ha="left", va="bottom")
    pipeline_ax = fig.add_axes([.035, .025, .940, .355])
    labels = _draw_pipeline(pipeline_ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for rect, label in labels:
        outer = rect.get_window_extent(renderer)
        inner = label.get_window_extent(renderer)
        if (inner.x0 < outer.x0 + 1 or inner.x1 > outer.x1 - 1 or
                inner.y0 < outer.y0 + 1 or inner.y1 > outer.y1 - 1):
            raise RuntimeError(f"Pipeline label exceeds its node: {label.get_text()}")

    outputs = save(fig, "fig01_system_and_pipeline")
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "publication-style redraw; model, controls and experiment data unchanged",
        "scene_xml_sha256": scene_hash,
        "generator_sha256": _sha256(Path(__file__)),
        "wheel_connection_checks": wheel_connection_checks,
        "wheel_drawing": {
            "geometry_source": "per-wheel guide/carrier/axle/hub entries in scene.xml",
            "short_axle": "XML y-axis segment at wheel-center z, not a diagonal suspension link",
            "projection": "single cabinet projection for chassis, mount, shaft and cylinder",
            "visibility": "far assembly behind chassis; near assembly in front",
            "tire_envelope": "collision radius and visual cylinder width; no artificial 1 mm visual-radius gap",
            "force_arrows": "outside the wheel silhouette",
        },
        "publication_style": {
            "reference_figures": ["fig03_turning_dynamics", "fig08_static_model_validation"],
            "font_families": ["Times New Roman", "SimSun"],
            "outline_pt": OUTLINE,
            "flow_pt": FLOW,
            "annotation_pt": .65,
            "blue": DEEP_BLUE,
            "grayscale_structure": True,
            "pipeline_text_and_lines": "vector",
            "pipeline_node_text_bounds_passed": True,
        },
        "image_assets": [{"path": str((ASSET_DIR / name).relative_to(ROOT)).replace("\\", "/"),
                          "sha256": _sha256(ASSET_DIR / name)}
                         for name in ("fig01_rgb_t.png", "fig01_scene_t1.png")],
        "xml_dimensions_m": {
            "chassis_full_size": (2 * model["chassis"]["size"]).tolist(),
            "wheel_radius": float(model["wheel"]["size"][0]),
            "wheel_width": float(2 * model["wheel"]["size"][1]),
            "wheelbase": float(
                model["wheel_positions"]["fl"][0] -
                model["wheel_positions"]["rl"][0]),
            "track": float(
                model["wheel_positions"]["fl"][1] -
                model["wheel_positions"]["fr"][1]),
            "suspension_range": model["suspension"]["fl"]["range"].tolist(),
            "suspension_stiffness_npm": model["suspension"]["fl"]["stiffness"],
            "upper_arm_length": model["l1"],
            "forearm_length": model["l2"],
        },
        "represented_structure": [
            "free chassis",
            "four fixed guides and four independent vertical slide suspensions",
            "four moving carriers, short half-axles, wheel hinges, wheels and hubs",
            "internal battery",
            "pedestal, yaw turret, shoulder, elbow, wrist and symmetric two-finger gripper",
            "four-wheel support polygon, COM projection and body axes",
        ],
        "outputs": [
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in outputs
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps({
        "outputs": [str(path) for path in outputs],
        "manifest": str(MANIFEST),
        "scene_xml_sha256": manifest["scene_xml_sha256"],
    }, ensure_ascii=False, indent=2))
    return outputs


if __name__ == "__main__":
    main()
