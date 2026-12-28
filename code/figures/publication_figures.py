"""用已保存的真实实验数据生成统一的中文论文图（PNG/PDF/SVG）。"""
from __future__ import annotations

import json
import pathlib
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors, patches
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
import numpy as np

from config import (ARM_OFFSET, CHASSIS_CENTER_Z, CHASSIS_HALF_D, CHASSIS_HALF_H,
                    CHASSIS_HALF_W, L1, L2, MAP_XYMAX,
                    MAP_XYMIN, OBS, OBS_INFLATE, PLACE_POS, PLACE_RADIUS,
                    ROBOT_RADIUS, WHEEL_RADIUS, WHEEL_X, WHEEL_Y)
from sim import WHEELS


ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "output" / "research"
DATA = OUT / "data"
FIG = OUT / "figures"
ASSET = OUT / "figure_assets"

INK = "#111111"
BLUE = "#1976D2"
RED = "#D62728"
# 全套图的线条仅使用黑、蓝、红；旧变量保留为语义别名，避免颜色漂移。
ORANGE = RED
TEAL = BLUE
GRAY = INK
GRID = INK
PALE_BLUE = "#EAF3FC"
PALE_ORANGE = "#FCE8E8"
BLOCK = {"red": "#C95A52", "blue": "#477DB3", "yellow": "#D7A92D"}
METHOD_COLORS = {
    "b0_astar_greedy": INK, "b1_lattice_greedy": BLUE,
    "b2_lattice_rolling": RED, "b3_astar_rolling": INK,
    "b4_stable_rolling": BLUE,
}
METHOD_MARKERS = {
    "b0_astar_greedy": "o", "b1_lattice_greedy": "s",
    "b2_lattice_rolling": "^", "b3_astar_rolling": "v",
    "b4_stable_rolling": "D",
}
METHOD_LINESTYLES = {
    "b0_astar_greedy": (0, (1, 1)), "b1_lattice_greedy": (0, (4, 2)),
    "b2_lattice_rolling": (0, (6, 2)), "b3_astar_rolling": (0, (3, 1, 1, 1)),
    "b4_stable_rolling": "-",
}
METHOD_CODES = {
    "b0_astar_greedy": "B0", "b1_lattice_greedy": "B1",
    "b2_lattice_rolling": "B2", "b3_astar_rolling": "B3",
    "b4_stable_rolling": "B4",
}
METHOD_NAMES = {
    "b0_astar_greedy": "B0  二维A*＋贪心",
    "b1_lattice_greedy": "B1  SE(2)＋贪心",
    "b2_lattice_rolling": "B2  SE(2)＋滚动规划",
    "b3_astar_rolling": "B3  二维A*＋滚动规划",
    "b4_stable_rolling": "B4  力学约束A*＋滚动规划",
}


def load(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def setup_style():
    # 论文排版：拉丁字母、数字和数学符号使用 Times New Roman，
    # 中文字符通过 Matplotlib 的逐字形回退使用宋体（SimSun）。
    latin_family = "Times New Roman"
    chinese_family = "SimSun"
    for family in (latin_family, chinese_family):
        findfont(FontProperties(family=family), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": [latin_family, chinese_family],
        "font.serif": [latin_family, chinese_family],
        "mathtext.fontset": "stix", "axes.unicode_minus": False,
        "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.linewidth": 0.8, "lines.linewidth": 1.35,
        "grid.color": GRID, "grid.linewidth": 0.45, "grid.alpha": 0.12,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.dpi": 150, "savefig.dpi": 400,
    })
    return latin_family, chinese_family


def clean_axis(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, tag, label):
    ax.text(0.0, 1.025, f"({tag}) {label}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9.5, color=INK)


def save(fig, stem):
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = FIG / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        paths.append(path)
    plt.close(fig)
    print(f"[publication figure] {stem} (.png/.pdf/.svg)", flush=True)
    return paths


def map_base(ax, blocks=None):
    ax.set_aspect("equal")
    for ox, oy, hw, hh in OBS:
        ax.add_patch(patches.Rectangle((ox-hw, oy-hh), 2*hw, 2*hh,
                                       fc="#E5E5E5", ec=INK, lw=.8, zorder=2))
        d = ROBOT_RADIUS + OBS_INFLATE
        ax.add_patch(patches.Rectangle((ox-hw-d, oy-hh-d), 2*(hw+d), 2*(hh+d),
                                       fill=False, ec=BLUE, lw=.75,
                                       ls=(0, (2, 2)), zorder=1))
    ax.add_patch(patches.Circle(PLACE_POS, PLACE_RADIUS, fc="#EAF3FC",
                                ec=BLUE, lw=1.0, zorder=1))
    if blocks:
        markers = {"red": "o", "blue": "s", "yellow": "^"}
        for color, xy in blocks.items():
            ax.scatter(*xy, marker=markers[color], s=28, fc=BLOCK[color],
                       ec=INK, lw=.5, zorder=5)
    ax.set(xlim=(MAP_XYMIN[0], MAP_XYMAX[0]), ylim=(MAP_XYMIN[1], MAP_XYMAX[1]),
           xlabel="横向位置 x（m）", ylabel="纵向位置 y（m）")
    ax.grid(True, color=GRID, lw=.45, alpha=.12, zorder=0)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(.7)


def figure01():
    fig = plt.figure(figsize=(7.25, 5.75), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=(1.30, 1.05),
                          width_ratios=(1.42, 1.0))

    # (a) 按 scene.xml 尺寸绘制侧视模型。法向力与重力用引线移到车体外，
    # 避免力箭头遮挡底盘、机械臂和载荷几何。
    ax = fig.add_subplot(gs[0, 0]); ax.set_aspect("equal"); ax.axis("off")
    ground_y = 0.0
    ax.add_patch(patches.Ellipse((.02, .012), .62, .035, fc=INK, ec="none",
                                 alpha=.055, zorder=0))
    ax.plot([-.34, .60], [ground_y, ground_y], color=INK, lw=1.0)
    for x in np.arange(-.32, .60, .055):
        ax.plot([x, x + .025], [ground_y - .012, ground_y], color=INK, lw=.55, alpha=.25)

    # 四轮在侧视图中成对投影；虚线表示远侧轮。
    for x in (-WHEEL_X, WHEEL_X):
        ax.add_patch(patches.Circle((x + .012, WHEEL_RADIUS + .006), WHEEL_RADIUS,
                                    fc="white", ec=INK, lw=.8, ls=(0, (2, 1)), alpha=.45, zorder=2))
        ax.add_patch(patches.Circle((x, WHEEL_RADIUS), WHEEL_RADIUS,
                                    fc="#303840", ec=INK, lw=.8, zorder=4))
        ax.add_patch(patches.Circle((x, WHEEL_RADIUS), .018,
                                    fc="#C8D0D6", ec=INK, lw=.5, zorder=5))
        ax.plot([x, x], [.085, .155], color=INK, lw=2.0, zorder=3)
        ax.plot([x - .012, x + .012], [.115, .132], color=INK, lw=.75, zorder=3)

    chassis_z0, chassis_h = CHASSIS_CENTER_Z - CHASSIS_HALF_H, 2 * CHASSIS_HALF_H
    ax.add_patch(patches.FancyBboxPatch(
        (-CHASSIS_HALF_W+.008, chassis_z0-.008), 2*CHASSIS_HALF_W, chassis_h,
        boxstyle="round,pad=.004", fc=INK, ec="none", alpha=.10, zorder=2))
    ax.add_patch(patches.FancyBboxPatch(
        (-CHASSIS_HALF_W, chassis_z0), 2 * CHASSIS_HALF_W, chassis_h,
        boxstyle="round,pad=.004", fc="#667887", ec=INK, lw=1.0, zorder=3))
    ax.plot([-CHASSIS_HALF_W+.015, CHASSIS_HALF_W-.015],
            [chassis_z0+chassis_h-.015]*2, color="white", lw=.75, alpha=.50, zorder=4)
    ax.add_patch(patches.Rectangle((-.170, .098), .150, .054,
                                   fc="#46535E", ec=INK, lw=.45, zorder=4))
    ax.text(-.095, .125, "电池", color="white", ha="center", va="center", fontsize=6.6)

    # 可绕竖直轴旋转的机械臂基座及两段机械臂。
    ax.add_patch(patches.Rectangle((-.064, .19), .128, .10,
                                   fc="#404A53", ec=INK, lw=.9, zorder=4))
    ax.add_patch(patches.FancyBboxPatch((-.057, .254), .114, .084,
                                        boxstyle="round,pad=.006",
                                        fc="#718596", ec=INK, lw=.8, zorder=5))
    ax.add_patch(patches.Arc((0,ARM_OFFSET[2]),.13,.075,theta1=18,theta2=170,
                             color=BLUE,lw=1.0,zorder=7))
    ax.annotate("",xy=(-.058,.325),xytext=(-.044,.337),
                arrowprops=dict(arrowstyle="-|>",color=BLUE,lw=.9))
    ax.text(-.115,.35,"基座偏航 q₀",fontsize=6.8,color=BLUE,ha="center")
    p0 = np.array([0.0, ARM_OFFSET[2]])
    p1 = p0 + L1 * np.array([np.cos(np.deg2rad(76)), np.sin(np.deg2rad(76))])
    p2 = p1 + L2 * np.array([np.cos(np.deg2rad(-38)), np.sin(np.deg2rad(-38))])
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=INK, lw=9,
            solid_capstyle="round", zorder=5)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=BLUE, lw=8,
            solid_capstyle="round", zorder=5)
    for p in (p0, p1, p2):
        ax.add_patch(patches.Circle(tuple(p), .025, fc="white", ec=INK, lw=.8, zorder=6))
    ax.text(*(0.52 * (p0 + p1) + np.array([-.035, .015])), f"L₁={L1:.2f} m",
            rotation=76, ha="center", va="center", fontsize=6.6, color=INK)
    ax.text(*(0.50 * (p1 + p2) + np.array([.015, .025])), f"L₂={L2:.2f} m",
            rotation=-38, ha="center", va="center", fontsize=6.6, color=INK)

    # 夹爪与0.05 kg名义物块。
    palm_y = p2[1] - .035
    ax.plot([p2[0] - .045, p2[0] + .045], [palm_y, palm_y], color=INK, lw=4, zorder=6)
    for x in (p2[0] - .038, p2[0] + .038):
        ax.plot([x, x], [palm_y, palm_y - .075], color=INK, lw=2.5, zorder=6)
    payload_c = np.array([p2[0], palm_y - .095])
    ax.add_patch(patches.Rectangle((payload_c[0] - .03, payload_c[1] - .03), .06, .06,
                                   fc=BLOCK["yellow"], ec=INK, lw=.8, zorder=5))

    # 外置受力箭头及虚线引线。
    reaction_x = (-.225, .235)
    for wheel_x, force_x, sub in zip((-WHEEL_X, WHEEL_X), reaction_x, ("r", "f")):
        ax.plot([wheel_x, force_x], [.005, .028], color=BLUE, lw=.65, ls=(0, (2, 2)))
        ax.annotate("", xy=(force_x, .185), xytext=(force_x, .025),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.35))
        axle = "后轴" if sub == "r" else "前轴"
        ax.text(force_x, .198, f"{axle}合力  N{sub}", color=BLUE,
                ha="center", va="bottom", fontsize=6.8)

    com = np.array([-.035, .205])
    ax.scatter(*com, marker="*", s=38, c=RED, edgecolors=INK, linewidths=.5, zorder=8)
    ax.text(com[0]+.017,com[1]+.018,"G",color=RED,fontsize=7.0,ha="left",va="bottom")
    ax.plot([com[0], -.325], [com[1], .265], color=RED, lw=.7, ls=(0, (2, 2)))
    ax.annotate("", xy=(-.325, .055), xytext=(-.325, .265),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.35))
    ax.text(-.310, .145, "$W$", color=RED, ha="left", va="center", fontsize=7.0,
            bbox=dict(fc="white",ec="none",alpha=.82,pad=1))

    payload_force_x = .555
    ax.plot([payload_c[0] + .03, payload_force_x], [payload_c[1], payload_c[1]],
            color=RED, lw=.7, ls=(0, (2, 2)))
    ax.annotate("", xy=(payload_force_x, payload_c[1] - .105),
                xytext=(payload_force_x, payload_c[1] + .055),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.35))
    ax.text(payload_force_x + .010, payload_c[1] - .02, "Wₚ", color=RED,
            ha="left", va="center", fontsize=6.8,
            bbox=dict(fc="white",ec="none",alpha=.82,pad=1))

    ax.plot([WHEEL_X, WHEEL_X], [.0, -.027], color=INK, lw=.65, ls=(0, (2, 2)))
    ax.annotate("", xy=(.405, -.027), xytext=(WHEEL_X, -.027),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.35))
    ax.text(.275, -.052, "驱动／摩擦 Fₓ", color=INK, ha="center", va="top", fontsize=6.8)
    ax.text(-.365, -.078, "虚线轮：远侧轮；尺寸源自scene.xml", fontsize=6.2,
            color=INK, ha="left", alpha=.68)
    ax.set(xlim=(-.38, .60), ylim=(-.10, .82))
    panel(ax, "a", "模型小车侧视受力图")

    # (b) 四个真实轮心位置与支承域俯视图。
    ax = fig.add_subplot(gs[0, 1]); ax.set_aspect("equal"); ax.axis("off")
    support = np.array([[-WHEEL_X, -WHEEL_Y], [WHEEL_X, -WHEEL_Y],
                        [WHEEL_X, WHEEL_Y], [-WHEEL_X, WHEEL_Y]])
    ax.add_patch(patches.Polygon(support, closed=True, fc=PALE_BLUE, ec=BLUE,
                                 lw=1.1, ls=(0, (4, 2)), zorder=1))
    ax.add_patch(patches.FancyBboxPatch((-CHASSIS_HALF_W, -CHASSIS_HALF_D),
                                        2 * CHASSIS_HALF_W, 2 * CHASSIS_HALF_D,
                                        boxstyle="round,pad=.004", fc="#D9E1E7",
                                        ec=INK, lw=.9, zorder=2))
    wheel_positions = {
        "RL": (-WHEEL_X, WHEEL_Y), "FL": (WHEEL_X, WHEEL_Y),
        "RR": (-WHEEL_X, -WHEEL_Y), "FR": (WHEEL_X, -WHEEL_Y),
    }
    label_shift = {"RL": (-.055, .035), "FL": (.055, .035),
                   "RR": (-.055, -.046), "FR": (.055, -.046)}
    for name, (x, y) in wheel_positions.items():
        ax.add_patch(patches.FancyBboxPatch((x - WHEEL_RADIUS, y - .02),
                                            2 * WHEEL_RADIUS, .04,
                                            boxstyle="round,pad=.002", fc="#303840",
                                            ec=INK, lw=.7, zorder=4))
        ax.scatter(x, y, s=19, c=BLUE, edgecolors=INK, linewidths=.45, zorder=5)
        dx, dy = label_shift[name]
        ax.text(x + dx, y + dy, rf"$N_{{{name}}}$", color=BLUE, fontsize=6.7,
                ha="center", va="center")
    ax.add_patch(patches.Circle((0, 0), .042, fc="#657A8B", ec=INK, lw=.7, zorder=4))
    ax.text(0, 0, "基座", color="white", fontsize=6.2, ha="center", va="center", zorder=5)
    ax.plot([0, .11, .245], [0, .055, .055], color=BLUE, lw=5.5,
            solid_capstyle="round", zorder=4)
    ax.add_patch(patches.Rectangle((.225, .025), .06, .06,
                                   fc=BLOCK["yellow"], ec=INK, lw=.7, zorder=5))
    com_top = (-.045, -.018)
    ax.scatter(*com_top, marker="*", s=50, c=RED, edgecolors=INK, linewidths=.5, zorder=6)
    ax.annotate("质心投影 G", xy=com_top, xytext=(-.15, -.075),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=.75),
                 color=RED, fontsize=6.8, ha="left", va="center")
    ax.annotate("",xy=(-WHEEL_X,com_top[1]),xytext=com_top,
                arrowprops=dict(arrowstyle="|-|",color=BLUE,lw=.8))
    ax.text(-.088,com_top[1]+.018,"支撑裕度 dₛ",color=BLUE,fontsize=6.2,
            ha="center",va="bottom")
    ax.add_patch(patches.Arc((0,0),.25,.25,theta1=10,theta2=38,
                             color=BLUE,lw=.8,ls=(0,(2,2)),zorder=5))
    ax.text(.10,.075,"$q_0$",color=BLUE,fontsize=6.5,ha="center")
    ax.annotate("", xy=(.31, -.22), xytext=(.12, -.22),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    ax.annotate("", xy=(.12, -.07), xytext=(.12, -.22),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    ax.text(.180, -.245, "$x_B$", color=INK, fontsize=6.4, ha="center", va="top")
    ax.text(.215, -.245, "（车体前向）", color=INK, fontsize=6.4, ha="left", va="top")
    ax.text(.105, -.065, "$y_B$", color=INK, fontsize=6.4, ha="right", va="bottom")
    ax.annotate("", xy=(WHEEL_X, .225), xytext=(-WHEEL_X, .225),
                arrowprops=dict(arrowstyle="|-|", color=INK, lw=.75))
    ax.text(0, .24, f"轴距 {2 * WHEEL_X:.2f} m", fontsize=6.5, ha="center", color=INK)
    ax.annotate("", xy=(-.245, WHEEL_Y), xytext=(-.245, -WHEEL_Y),
                arrowprops=dict(arrowstyle="|-|", color=INK, lw=.75))
    ax.text(-.265, 0, f"轮距 {2 * WHEEL_Y:.2f} m", fontsize=6.5, ha="right", va="center",
            rotation=90, color=INK)
    ax.text(-.155, .098, "蓝色虚线：四轮支承域", fontsize=6.2,
            color=INK, ha="left", va="center", alpha=.68)
    ax.set(xlim=(-.31, .34), ylim=(-.27, .27))
    panel(ax, "b", "四轮接触与支承域")

    # (c) 项目特有的语言—视觉任务闭环与轮地力学安全闭环。
    # 结构参考网络管线图的紧凑表达，但内容对应本项目的真实算法模块。
    ax = fig.add_subplot(gs[1, :]); ax.axis("off")
    panel(ax, "c", "语言—视觉—力学双闭环具身搬运")

    def band(x, y, w, h, title, fc):
        ax.add_patch(patches.FancyBboxPatch(
            (x,y),w,h,boxstyle="round,pad=.008",fc=fc,ec="none",alpha=.72,zorder=0))
        ax.text(x+w/2,y+h+.018,title,ha="center",va="bottom",fontsize=7.0,
                color=BLUE)

    def pictogram(kind, cx, cy, s):
        """Small vector cues that keep the pipeline readable at journal scale."""
        z = 4.2
        if kind == "speech":
            ax.add_patch(patches.FancyBboxPatch(
                (cx-1.05*s,cy-.48*s),2.10*s,.96*s,boxstyle=f"round,pad={.10*s}",
                fc="white",ec=INK,lw=.65,zorder=z))
            ax.add_patch(patches.Polygon(
                [[cx-.42*s,cy-.48*s],[cx-.72*s,cy-.82*s],[cx-.12*s,cy-.48*s]],
                closed=True,fc="white",ec=INK,lw=.65,zorder=z))
            for yy,ww in ((cy+.18*s,1.18),(cy-.10*s,.82)):
                ax.plot([cx-.59*s,cx+(-.59+ww)*s],[yy,yy],color=BLUE,lw=.75,zorder=z+.1)
        elif kind == "rgb":
            ax.add_patch(patches.Rectangle((cx-1.05*s,cy-.62*s),2.10*s,1.24*s,
                                           fc="white",ec=INK,lw=.65,zorder=z))
            ax.plot([cx-.90*s,cx-.22*s,cx+.18*s,cx+.88*s],
                    [cy-.42*s,cy+.18*s,cy-.10*s,cy+.38*s],color=BLUE,lw=.65,zorder=z+.1)
            ax.add_patch(patches.Rectangle((cx-.70*s,cy-.30*s),.32*s,.32*s,
                                           fc="#F6C744",ec=INK,lw=.35,zorder=z+.2))
            ax.add_patch(patches.Circle((cx+.45*s,cy-.24*s),.18*s,
                                        fc=RED,ec=INK,lw=.35,zorder=z+.2))
            ax.add_patch(patches.Circle((cx+.70*s,cy+.30*s),.20*s,
                                        fc="none",ec=BLUE,lw=.75,zorder=z+.2))
        elif kind == "semantic":
            ax.add_patch(patches.Circle((cx,cy),.72*s,fc="none",ec=BLUE,lw=.70,zorder=z))
            ax.plot([cx-1.02*s,cx+1.02*s],[cy,cy],color=BLUE,lw=.55,zorder=z)
            ax.plot([cx,cx],[cy-.90*s,cy+.90*s],color=BLUE,lw=.55,zorder=z)
            ax.add_patch(patches.Rectangle((cx-.47*s,cy-.30*s),.42*s,.42*s,
                                           fc="#F6C744",ec=INK,lw=.35,zorder=z+.1))
            ax.add_patch(patches.Rectangle((cx+.18*s,cy+.08*s),.38*s,.38*s,
                                           fc=RED,ec=INK,lw=.35,zorder=z+.1))
        elif kind == "scene":
            ax.add_patch(patches.Rectangle((cx-1.06*s,cy-.66*s),2.12*s,1.32*s,
                                           fc="white",ec=INK,lw=.65,zorder=z))
            ax.add_patch(patches.Rectangle((cx-.13*s,cy-.58*s),.36*s,.88*s,
                                           fc="#D8D8D8",ec=INK,lw=.40,zorder=z+.1))
            for xx,yy,cc in ((-.72,.28,"#F6C744"),(-.72,-.28,RED),(.55,-.25,BLUE)):
                ax.add_patch(patches.Rectangle((cx+(xx-.13)*s,cy+(yy-.13)*s),.26*s,.26*s,
                                               fc=cc,ec=INK,lw=.30,zorder=z+.2))
            ax.add_patch(patches.Circle((cx+.70*s,cy+.32*s),.22*s,
                                        fc="none",ec=BLUE,lw=.70,zorder=z+.2))
        elif kind == "sequence":
            pts=[(cx-.72*s,"#F6C744"),(cx,RED),(cx+.72*s,BLUE)]
            for xx,cc in pts:
                ax.add_patch(patches.Rectangle((xx-.18*s,cy-.18*s),.36*s,.36*s,
                                               fc=cc,ec=INK,lw=.35,zorder=z+.1))
            flow(cx-.47*s,cy,cx-.24*s,cy,lw=.60)
            flow(cx+.25*s,cy,cx+.48*s,cy,lw=.60)
        elif kind == "route":
            # (c) 轴横向单位约为纵向单位的 3 倍；单独压缩 x 尺度，
            # 使图标在最终画布上保持正常长宽比。
            sx=.34*s
            ax.add_patch(patches.Rectangle((cx-1.05*sx,cy-.63*s),2.10*sx,1.26*s,
                                           fc="white",ec=INK,lw=.60,zorder=z))
            ax.add_patch(patches.Rectangle((cx-.20*sx,cy-.14*s),.50*sx,.56*s,
                                           fc="#D8D8D8",ec=INK,lw=.35,zorder=z+.1))
            ax.plot([cx-.85*sx,cx-.45*sx,cx-.36*sx,cx+.02*sx,cx+.70*sx],
                    [cy-.36*s,cy-.36*s,cy+.42*s,cy+.52*s,cy+.38*s],
                    color=BLUE,lw=.95,zorder=z+.2)
            ax.annotate("",xy=(cx+.83*sx,cy+.36*s),xytext=(cx+.63*sx,cy+.39*s),
                        arrowprops=dict(arrowstyle="-|>",color=BLUE,lw=.75),zorder=z+.3)
            ax.add_patch(patches.Ellipse((cx+.66*sx,cy-.32*s),.46*sx,.46*s,
                                         fc="white",ec=RED,lw=.65,zorder=z+.2))
            ax.plot([cx+.54*sx,cx+.64*sx,cx+.80*sx],[cy-.32*s,cy-.43*s,cy-.19*s],
                    color=RED,lw=.75,zorder=z+.3)
        elif kind == "robot":
            sx=.34*s
            ax.add_patch(patches.Rectangle((cx-.84*sx,cy-.34*s),1.38*sx,.42*s,
                                           fc="#E9EDF2",ec=INK,lw=.60,zorder=z))
            for xx in (cx-.58*sx,cx+.30*sx):
                ax.add_patch(patches.Ellipse((xx,cy-.40*s),.44*sx,.44*s,
                                             fc="white",ec=INK,lw=.65,zorder=z+.1))
            ax.plot([cx-.05*sx,cx+.10*sx,cx+.54*sx],[cy+.08*s,cy+.72*s,cy+.34*s],
                    color=INK,lw=1.15,zorder=z+.2)
            ax.add_patch(patches.Ellipse((cx+.54*sx,cy+.34*s),.20*sx,.20*s,
                                         fc=RED,ec=INK,lw=.35,zorder=z+.3))
            ax.add_patch(patches.Rectangle((cx+.73*sx,cy+.13*s),.30*sx,.30*s,
                                           fc="#F6C744",ec=INK,lw=.35,zorder=z+.2))
        elif kind == "sensors":
            ax.add_patch(patches.Rectangle((cx-.68*s,cy-.48*s),1.36*s,.96*s,
                                           fc="#E9EDF2",ec=INK,lw=.55,zorder=z))
            for xx in (-.82,.82):
                for yy in (-.35,.35):
                    ax.add_patch(patches.Rectangle((cx+(xx-.14)*s,cy+(yy-.18)*s),.28*s,.36*s,
                                                   fc=INK,ec=INK,lw=.3,zorder=z+.1))
                    ax.add_patch(patches.Circle((cx+xx*s,cy+yy*s),.09*s,
                                                fc=BLUE,ec="white",lw=.25,zorder=z+.2))
        elif kind == "estimate":
            heights=(.52,.92,.68,.40)
            colors=(INK,BLUE,RED,INK)
            ax.plot([cx-1.0*s,cx+1.0*s],[cy-.52*s,cy-.52*s],color=INK,lw=.55,zorder=z)
            for i,(hh,cc) in enumerate(zip(heights,colors)):
                xx=cx+(-.72+i*.48)*s
                ax.add_patch(patches.Rectangle((xx-.12*s,cy-.52*s),.24*s,hh*s,
                                               fc="white",ec=cc,lw=.75,zorder=z+.1))
        elif kind == "bounds":
            ax.plot([cx-.88*s,cx+.88*s],[cy,cy],color=INK,lw=.75,zorder=z)
            ax.plot([cx-.88*s,cx-.88*s],[cy-.30*s,cy+.30*s],color=BLUE,lw=1.0,zorder=z+.1)
            ax.plot([cx+.88*s,cx+.88*s],[cy-.30*s,cy+.30*s],color=RED,lw=1.0,zorder=z+.1)
            ax.add_patch(patches.Circle((cx-.18*s,cy),.16*s,fc=INK,ec="white",lw=.3,zorder=z+.2))
            ax.add_patch(patches.Arc((cx,cy),1.25*s,1.0*s,theta1=15,theta2=165,
                                     ec=BLUE,lw=.65,ls=(0,(2,1)),zorder=z+.1))
        elif kind == "speed":
            ax.add_patch(patches.Arc((cx,cy-.20*s),1.72*s,1.45*s,theta1=10,theta2=170,
                                     ec=INK,lw=.70,zorder=z))
            ax.plot([cx,cx+.48*s],[cy-.20*s,cy+.25*s],color=BLUE,lw=1.0,zorder=z+.1)
            ax.add_patch(patches.Circle((cx,cy-.20*s),.12*s,fc=INK,zorder=z+.2))
            ax.plot([cx+.70*s,cx+.88*s],[cy+.18*s,cy+.30*s],color=RED,lw=1.1,zorder=z+.1)
        elif kind == "result":
            ax.add_patch(patches.Rectangle((cx-1.02*s,cy-.62*s),2.04*s,1.24*s,
                                           fc="white",ec=INK,lw=.60,zorder=z))
            for xx,cc in ((-.60,"#F6C744"),(-.18,RED),(.24,BLUE)):
                ax.add_patch(patches.Rectangle((cx+(xx-.13)*s,cy-.35*s),.26*s,.26*s,
                                               fc=cc,ec=INK,lw=.28,zorder=z+.1))
            ax.plot([cx+.40*s,cx+.58*s,cx+.88*s],[cy+.10*s,cy-.06*s,cy+.35*s],
                    color=BLUE,lw=.95,zorder=z+.2)

    def node(x, y, w, h, text, hot=False, fontsize=6.5, icon=None,
             icon_scale=.20):
        fc,ec=(PALE_ORANGE,RED) if hot else ("white",BLUE)
        ax.add_patch(patches.FancyBboxPatch(
            (x,y),w,h,boxstyle="round,pad=.008",fc=fc,ec=ec,lw=.85,zorder=3))
        if icon:
            pictogram(icon,x+w/2,y+h*.70,min(w,h)*icon_scale)
            ty=y+h*(.22 if "\n" not in text else .24)
        else:
            ty=y+h/2
        ax.text(x+w/2,ty,text,ha="center",va="center",fontsize=fontsize,
                color=INK,linespacing=1.08,zorder=4)

    def frame_node(x, y, w, h, text, image_path, fontsize=5.6):
        """在流程节点中嵌入可复现的 MuJoCo 实际运行帧。"""
        ax.add_patch(patches.FancyBboxPatch(
            (x,y),w,h,boxstyle="round,pad=.008",fc="white",ec=BLUE,lw=.85,zorder=3))
        if image_path.exists():
            image_ax = ax.inset_axes(
                [x+.006,y+.040,w-.012,h-.050],transform=ax.transAxes,zorder=4)
            image_ax.imshow(plt.imread(image_path),interpolation="antialiased")
            image_ax.set_aspect("equal",adjustable="box")
            image_ax.set_axis_off()
        ax.text(x+w/2,y+.019,text,ha="center",va="center",fontsize=fontsize,
                color=INK,zorder=4)

    def flow(x0, y0, x1, y1, color=INK, ls="-", lw=.9):
        ax.annotate("",xy=(x1,y1),xytext=(x0,y0),
                    arrowprops=dict(arrowstyle="-|>",color=color,lw=lw,ls=ls,
                                    shrinkA=1,shrinkB=1),zorder=5)

    band(.125,.49,.305,.285,"语义感知与场景编码",PALE_BLUE)
    band(.445,.49,.325,.285,"滚动决策与风险约束",PALE_ORANGE)
    band(.865,.49,.125,.285,"具身执行",PALE_BLUE)
    band(.125,.145,.645,.245,"轮地力学观测与安全边界","#F2F6F8")

    # 两类外部输入共同形成语义场景状态。
    node(.012,.685,.085,.105,"语言指令",fontsize=6.1)
    frame_node(.012,.490,.090,.170,"RGBₜ",ASSET/"fig01_rgb_t.png",fontsize=5.8)
    node(.145,.555,.115,.145,"语义编码\n颜色／区域定位",fontsize=6.0)
    frame_node(.300,.515,.110,.220,"场景状态 zₜ₊₁",ASSET/"fig01_scene_t1.png",fontsize=5.6)
    node(.465,.555,.115,.145,"滚动任务规划\n选择下一物块",fontsize=6.0)
    node(.620,.545,.130,.165,"U-B4\n路径—速度搜索",hot=True,fontsize=5.8,
         icon="route",icon_scale=.30)
    ax.add_patch(patches.Circle((.815,.627),.035,fc="white",ec=INK,lw=.85,zorder=3))
    ax.text(.815,.627,"πₜ",ha="center",va="center",fontsize=7.2,color=INK,zorder=4)
    node(.882,.545,.095,.165,"先转后行\n基座转动抓放",fontsize=5.4,
         icon="robot",icon_scale=.36)

    flow(.097,.737,.145,.660,color=BLUE)
    flow(.102,.575,.145,.605,color=BLUE)
    flow(.260,.627,.300,.627)
    flow(.410,.627,.465,.627)
    flow(.580,.627,.620,.627)
    flow(.750,.627,.780,.627)
    flow(.850,.627,.882,.627)

    # 下支路把四轮接触、滑移和载荷不确定性送入U-B4，并以降速恢复可行性。
    node(.145,.205,.115,.125,"轮速·姿态\n四轮接触",fontsize=5.9)
    node(.300,.205,.110,.125,"力学状态估计\n轮载·侧滑",fontsize=5.9)
    node(.465,.195,.115,.145,"不确定性边界\n轮载下界·滑移上界",fontsize=5.7)
    node(.620,.195,.130,.145,"自适应速度恢复\n安全约束不变",hot=True,fontsize=5.8)
    node(.815,.195,.165,.145,"下一帧与抓放结果\n接触损失·侧滑",fontsize=6.0)
    flow(.260,.267,.300,.267)
    flow(.410,.267,.465,.267)
    flow(.580,.267,.620,.267,color=RED)
    flow(.685,.340,.685,.545,color=RED)
    flow(.930,.545,.930,.340)

    # 蓝色虚线更新语义任务状态；红色虚线更新轮地风险与模型误差。
    # 从结果节点右侧绕回，避开“具身执行”分区标题。
    ax.plot([.980,.985,.985,.355],[.267,.267,.855,.855],color=BLUE,lw=.85,
            ls=(0,(3,2)),zorder=1)
    flow(.355,.855,.355,.705,color=BLUE,ls=(0,(3,2)),lw=.85)
    ax.text(.635,.866,"语义状态更新：已抓取／已放置／下一目标",ha="center",
            va="bottom",fontsize=6.1,color=BLUE)
    ax.plot([.865,.865,.355],[.195,.085,.085],color=RED,lw=.85,ls=(0,(3,2)),zorder=1)
    flow(.355,.085,.355,.200,color=RED,ls=(0,(3,2)),lw=.85)
    ax.text(.610,.035,"力学反馈：轮载—滑移偏差用于下一轮风险边界更新",ha="center",
            va="bottom",fontsize=6.1,color=RED)
    ax.text(.800,.665,"策略",ha="right",va="bottom",fontsize=5.8,color=INK)
    ax.set(xlim=(0,1),ylim=(0,1))
    return save(fig,"fig01_system_and_pipeline")


def figure02():
    d=load(DATA/"payload_stability_sweep.json")
    masses=np.asarray(d["payload_masses_kg"]); ext=np.asarray(d["extensions"]); reach=np.asarray(d["tool_reaches_m"])
    predicted=np.asarray(d["analytical_min_wheel_load_fraction"])*100
    measured=np.asarray(d["mujoco_min_wheel_load_p05_fraction"])*100
    error=np.asarray(d["model_signed_error_fraction"])*100
    raw_open=np.asarray(d["raw_contact_open_count"])
    persistent=np.asarray(d["persistent_contact_loss_event_count"])
    arrays=[predicted,measured,error,raw_open]
    labels=["解析最小轮载（%整机重量）",
            "MuJoCo实测最小轮载p05（%整机重量）",
            "误差：实测p05−预测（百分点）",
            "接触打开次数（括号：≥10 ms离地事件）"]
    risk_cmap=mcolors.LinearSegmentedColormap.from_list(
        "risk",[RED,"#F4B7B7","#FAFAFA","#A9CDF3",BLUE])
    fig,axes=plt.subplots(2,2,figsize=(7.25,5.75),constrained_layout=True)
    for k,(ax,val,label) in enumerate(zip(axes.ravel(),arrays,labels)):
        vmin=float(val.min()); vmax=float(val.max())
        if k==2:
            span=max(abs(vmin),abs(vmax),1e-6)
            norm=mcolors.TwoSlopeNorm(vmin=-span,vcenter=0.0,vmax=span)
            cmap="coolwarm"
        else:
            if abs(vmax-vmin)<1e-12:
                vmax=(1.0 if k==3 else vmin+1e-12)
            norm=mcolors.Normalize(vmin=vmin,vmax=vmax)
            cmap=(risk_cmap if k<2 else "Reds")
        im=ax.imshow(val,origin="lower",aspect="auto",cmap=cmap,norm=norm)
        panel(ax,chr(97+k),label)
        ax.set_xlabel("机械臂姿态系数 α（末端伸距）"); ax.set_ylabel("载荷（kg）")
        ax.set_xticks(range(len(ext)),[f"{a:.1f}\n{r:.2f} m" for a,r in zip(ext,reach)])
        ax.set_yticks(range(len(masses)),[f"{m:.2f}" for m in masses])
        for i in range(len(masses)):
            for j in range(len(ext)):
                rgba=im.cmap(norm(val[i,j])); lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                value_label=(f"{int(val[i,j])}\n({int(persistent[i,j])})"
                             if k==3 else f"{val[i,j]:.1f}")
                ax.text(j,i,value_label,ha="center",va="center",fontsize=6.7,
                        color="white" if lum<.48 else INK)
        cb=fig.colorbar(im,ax=ax,fraction=.047,pad=.025); cb.ax.tick_params(labelsize=7); cb.outline.set_linewidth(.5)
    return save(fig,"fig02_payload_stability_heatmap")


def figure03():
    d=load(DATA/"turning_dynamics.json")
    trials=d["trials"]
    fig,axes=plt.subplots(3,2,figsize=(7.25,7.25),constrained_layout=True)
    wheel_style={"fl":(RED,"-"),"fr":(BLUE,"--"),
                 "rl":(INK,(0,(4,2))),"rr":(BLUE,(0,(1,1)))}
    spans={}
    for ax,key in ((axes[0,0],"standard_2ms"),(axes[0,1],"tight_2ms")):
        trial=trials[key]; s=trial["samples"]
        t=np.asarray([x["time_s"] for x in s]); t-=t[0]
        phase=trial["phases_s"]; span=(phase["turn_start"],phase["turn_end"]); spans[key]=span
        for w in WHEELS:
            c,ls=wheel_style[w]
            ax.plot(t,[x["wheel_load_n"][w] for x in s],color=c,ls=ls,
                    label=w.upper(),lw=.85)
        predicted=trial["analytical_prediction"]["minimum_wheel_load_n"]
        measured=trial["mujoco_measurement"]["minimum_wheel_load_p05_n"]
        ax.hlines(predicted,*span,color=INK,ls=(0,(3,2)),lw=1.2,
                  label="解析最小轮载")
        ax.text(.98,.04,f"预测 {predicted:.1f} N\n实测p05 {measured:.1f} N",
                transform=ax.transAxes,ha="right",va="bottom",fontsize=6.4,
                bbox=dict(fc="white",ec="none",alpha=.78,pad=1.5))
    for key,c,ls,label in (("standard_2ms",INK,(0,(4,2)),"R=0.40 m"),
                           ("tight_2ms",BLUE,"-","R=0.20 m"),
                           ("pivot_2ms",RED,(0,(1,1)),"原地旋转")):
        trial=trials[key]; s=trial["samples"]
        t=np.asarray([x["time_s"] for x in s]); t-=t[0]
        slip=np.asarray([max(abs(v) for v in x["lateral_slip_proxy_mps"].values()) for x in s])
        axes[1,0].plot(t,slip,color=c,ls=ls,label=f"{label} 实测",lw=1.0)
        phase=trial["phases_s"]; span=(phase["turn_start"],phase["turn_end"])
        axes[1,0].hlines(trial["analytical_prediction"]["lateral_slip_mps"],
                         *span,color=c,ls=(0,(2,2)),lw=.8)
    convergence=[]
    for key in ("tight_ref_0p5ms","tight_ref_1ms","tight_2ms"):
        trial=trials[key]; summary=trial["summary"]
        convergence.append((1000*trial["timestep_s"],
                            sum(summary["raw_zero_contact_s"].values()),
                            1000*max(summary["max_wheel_clearance_m"].values())))
    convergence.sort()
    step_ms=np.asarray([row[0] for row in convergence])
    raw_loss=np.asarray([row[1] for row in convergence])
    clearance_mm=np.asarray([row[2] for row in convergence])
    axes[1,1].plot(step_ms,raw_loss,color=BLUE,marker="o",ms=3.5,
                   label="原始零接触时长")
    clearance_axis=axes[1,1].twinx()
    clearance_axis.plot(step_ms,clearance_mm,color=RED,marker="s",ms=3.5,
                        label="最大轮地间隙")
    clearance_axis.set_ylabel("最大间隙（mm）",color=RED)
    clearance_axis.tick_params(axis="y",colors=RED)
    clearance_axis.spines["top"].set_visible(False)
    nominal_keys=("standard_2ms","tight_2ms","pivot_2ms")
    names=("标准","紧转弯","原地")
    x=np.arange(len(nominal_keys)); width=.36
    load_pred=np.asarray([trials[k]["analytical_prediction"]["minimum_wheel_load_fraction"]
                          for k in nominal_keys])*100
    load_meas=np.asarray([trials[k]["mujoco_measurement"]["minimum_wheel_load_p05_fraction"]
                          for k in nominal_keys])*100
    axes[2,0].bar(x-width/2,load_pred,width,color=INK,label="解析预测")
    axes[2,0].bar(x+width/2,load_meas,width,color=BLUE,label="MuJoCo p05")
    slip_pred=np.asarray([trials[k]["analytical_prediction"]["lateral_slip_mps"]
                          for k in nominal_keys])
    slip_meas=np.asarray([trials[k]["mujoco_measurement"]["lateral_slip_p95_mps"]
                          for k in nominal_keys])
    axes[2,1].bar(x-width/2,slip_pred,width,color=INK,label="解析预测")
    axes[2,1].bar(x+width/2,slip_meas,width,color=BLUE,label="MuJoCo p95")
    for ax in (axes[2,0],axes[2,1]):
        ax.set_xticks(x,names)
        ax.legend(frameon=False,fontsize=6.5)
    specs=[("a","标准转弯四轮载荷（R=0.40 m）","法向力（N）"),
           ("b","紧转弯四轮载荷（R=0.20 m）","法向力（N）"),
           ("c","横向滑移：实测与解析稳态值","速度（m/s）"),
           ("d","紧转弯接触指标步长收敛","原始零接触（轮·s）"),
           ("e","最小轮载预测—实测对照","整机重量占比（%）"),
           ("f","侧滑预测—实测对照","速度（m/s）")]
    for ax,(tag,title,ylabel) in zip(axes.ravel(),specs):
        panel(ax,tag,title); ax.set_ylabel(ylabel); clean_axis(ax,"both")
    for ax,key in ((axes[0,0],"standard_2ms"),(axes[0,1],"tight_2ms")):
        ax.axvspan(*spans[key],color=INK,alpha=.05,zorder=-2)
        ax.set_xlabel("时间（s）")
    slip_phase=trials["standard_2ms"]["phases_s"]
    axes[1,0].axvspan(slip_phase["turn_start"],slip_phase["turn_end"],
                      color=INK,alpha=.05,zorder=-2)
    axes[1,0].set_xlabel("时间（s）")
    axes[1,1].set_xlabel("物理步长（ms）")
    wheel_handles,wheel_labels=axes[0,0].get_legend_handles_labels()
    fig.legend(wheel_handles,wheel_labels,loc="outside upper center",ncol=5,frameon=False)
    axes[1,0].legend(frameon=False,loc="upper left",fontsize=6.8)
    handles1,labels1=axes[1,1].get_legend_handles_labels()
    handles2,labels2=clearance_axis.get_legend_handles_labels()
    axes[1,1].legend(handles1+handles2,labels1+labels2,frameon=False,
                     loc="upper left",fontsize=6.2)
    return save(fig,"fig03_turning_dynamics")


def figure04():
    d=load(DATA/"planner_routes_seed42.json"); blocks={k:np.asarray(v) for k,v in d["blocks"].items()}; start=np.asarray(d["start"])
    fig,axes=plt.subplots(1,2,figsize=(7.25,3.45),sharex=True,sharey=True,constrained_layout=True)
    for ax,key,tag,title,color,ls in zip(
            axes,("astar","lattice"),("a","b"),("二维A*","SE(2)状态格"),
            (INK,BLUE),((0,(4,2)),"-")):
        map_base(ax,blocks); r=d["routes"][key]; p=np.asarray(r["path"]); goal=np.asarray(r["parking_xy"])
        ax.plot(p[:,0],p[:,1],color=color,ls=ls,lw=1.8,zorder=4)
        ax.scatter(*start,marker="*",s=75,fc=RED,ec=INK,lw=.5,zorder=6)
        ax.scatter(*goal,marker="X",s=42,fc=INK,ec=INK,lw=.5,zorder=6)
        panel(ax,tag,title)
        ax.text(.03,.965,f"路程 {r['path_length_m']:.2f} m\n代价 {r['route_cost']:.2f}",transform=ax.transAxes,
                ha="left",va="top",fontsize=7.5,bbox=dict(fc="white",ec="none",alpha=.82,pad=2))
    handles=[Line2D([0],[0],marker="*",ls="",mfc=RED,mec=INK,ms=9,label="起点"),
             Line2D([0],[0],marker="X",ls="",mfc=INK,mec=INK,ms=7,label="抓取停车点")]
    axes[1].legend(handles=handles,frameon=False,loc="lower right")
    return save(fig,"fig04_planner_routes")


def figure05():
    d=load(DATA/"benchmark_summary.json"); modes=list(METHOD_CODES)
    # 成功率在五种方法中均为100%，单列坐标轴无法形成有效比较，因此集中放入摘要区。
    # 其余指标使用均值—区间森林图：保留原始量纲，同时去掉重复的单布局散点。
    metrics=[("simulated_task_s","模拟任务时间","s",0),
             ("chassis_path_m","底盘路程","m",2),
             ("chassis_abs_turn_rad","累计转向","rad",2),
             ("contact_loss_s","累计接触损失","wheel·s",2),
             ("max_lateral_slip_mps","峰值横向滑移","m/s",3)]
    fig,axes=plt.subplots(2,3,figsize=(7.25,4.75),constrained_layout=True)
    for pi,(ax,(key,title,unit,digits)) in enumerate(zip(axes.ravel(),metrics)):
        estimates=[]
        for yi,mode in enumerate(modes):
            agg=d["aggregates"][mode][key]
            mean=float(agg["mean"]); ci=np.asarray(agg["bootstrap_mean_95ci"],float)
            estimates.append((yi,mode,mean,ci))
        left=min(float(ci[0]) for _,_,_,ci in estimates)
        right=max(float(ci[1]) for _,_,_,ci in estimates)
        span=max(right-left,abs(right)*.08,1e-9)
        ax.set_xlim(left-.08*span,right+.28*span)
        # B3是滚动任务规划的二维A*基准；竖线让读者直接读取各方法相对变化。
        reference=float(d["aggregates"]["b3_astar_rolling"][key]["mean"])
        ax.axvline(reference,color=INK,ls=(0,(3,2)),lw=.8,alpha=.65,zorder=1)
        for yi,mode,mean,ci in estimates:
            color=METHOD_COLORS[mode]; marker=METHOD_MARKERS[mode]
            ax.hlines(yi,ci[0],ci[1],color=color,lw=1.55,zorder=3)
            ax.plot([ci[0],ci[0]],[yi-.075,yi+.075],color=color,lw=.9,zorder=3)
            ax.plot([ci[1],ci[1]],[yi-.075,yi+.075],color=color,lw=.9,zorder=3)
            ax.plot(mean,yi,marker=marker,ls="",mfc=color,mec=INK,mew=.45,ms=5.1,zorder=5)
            dy=7 if yi==len(modes)-1 else -7
            va="bottom" if yi==len(modes)-1 else "top"
            ax.annotate(f"{mean:.{digits}f}",(mean,yi),xytext=(5,dy),textcoords="offset points",
                        ha="left",va=va,fontsize=6.6,color=INK)
        ax.set_yticks(range(len(modes)),[METHOD_CODES[m] for m in modes]); ax.invert_yaxis()
        ax.set_xlabel(f"{title}（{unit}）"); panel(ax,chr(97+pi),title); clean_axis(ax,"x")
        ax.text(.98,.05,"虚线：B3均值",transform=ax.transAxes,ha="right",va="bottom",fontsize=6.5,color=INK)

    # 第六个子图用来解释共同的成功率结果和最关键的成对比较，避免重复图例。
    ax=axes.ravel()[-1]; ax.axis("off"); panel(ax,"f","结果摘要")
    paired=d["paired_vs_astar_rolling"]["b4_stable_rolling"]
    b3=d["aggregates"]["b3_astar_rolling"]
    contact_delta=float(paired["contact_loss_s"]["mean_difference"])
    time_delta=float(paired["simulated_task_s"]["mean_difference"])
    contact_base=float(b3["contact_loss_s"]["mean"])
    time_base=float(b3["simulated_task_s"]["mean"])
    contact_pct=(100*contact_delta/contact_base) if abs(contact_base)>1e-12 else None
    time_pct=(100*time_delta/time_base) if abs(time_base)>1e-12 else None
    completion=[]
    for mode in modes:
        subset=[row for row in d["rows"] if row["mode"]==mode]
        completion.append((sum(int(row["successes"]) for row in subset),
                           sum(int(row["trials"]) for row in subset)))
    completion_text="；".join(
        f"{METHOD_CODES[mode]} {done}/{total}"
        for mode,(done,total) in zip(modes,completion))
    ax.text(.02,.91,"共同结果",fontsize=8.5,color=INK,weight="bold",va="top")
    ax.text(.02,.82,completion_text,
            fontsize=7.0,color=INK,va="top",linespacing=1.40,wrap=True)
    ax.text(.02,.58,"B4相对B3（同布局成对比较）",fontsize=8.5,color=INK,weight="bold",va="top")
    b4_done,b4_total=completion[-1]
    if b4_done==b4_total:
        contact_note=(f"接触损失 {contact_delta:+.3f} wheel·s"
                      + ("" if contact_pct is None else f"（{contact_pct:+.1f}%）"))
        time_note=(f"任务时间 {time_delta:+.1f} s"
                   + ("" if time_pct is None else f"（{time_pct:+.1f}%）"))
        comparison_note=contact_note+"\n"+time_note
    else:
        comparison_note=(f"当前固定速度B4仅完成 {b4_done}/{b4_total} 次。\n"
                         "其时间与稳定性来自中止轨迹，不作优劣结论。")
    ax.text(.02,.49,comparison_note,fontsize=7.25,color=INK,va="top",linespacing=1.48)
    ax.text(.02,.24,"读图规则",fontsize=8.5,color=INK,weight="bold",va="top")
    ax.text(.02,.15,"点＝5个随机布局的均值\n横线＝Bootstrap均值95%区间；须结合完成率解读",
            fontsize=7.3,color=INK,va="top",linespacing=1.45)
    return save(fig,"fig05_benchmark_metrics")


def figure06():
    d=load(DATA/"benchmark_summary.json"); rows=d["rows"]; fig,ax=plt.subplots(figsize=(5.05,3.85),constrained_layout=True)
    for mode in METHOD_CODES:
        sub=[r for r in rows if r["mode"]==mode]
        x=np.asarray([r["simulated_task_s"] for r in sub])
        y=100*np.asarray([r["success_rate"] for r in sub])
        c=METHOD_COLORS[mode]; marker=METHOD_MARKERS[mode]
        ax.scatter(x,y,s=20,marker=marker,facecolors="white",edgecolors=c,lw=.85,alpha=.9)
        ax.errorbar(x.mean(),y.mean(),xerr=x.std(ddof=1),yerr=y.std(ddof=1),fmt=marker,ms=5,
                    color=c,mfc=c,mec=INK,mew=.5,ecolor=c,elinewidth=1,capsize=2.5,zorder=4)
        ax.annotate(METHOD_CODES[mode],(x.mean(),y.mean()),xytext=(4,4),textcoords="offset points",fontsize=7.5,color=c)
    ax.set(xlabel="模拟任务时间（s）",ylabel="任务完成率（%）",ylim=(-5,105)); clean_axis(ax,"both")
    ax.text(.98,.05,"空心点：单个布局\n实心符号：均值；误差棒：样本标准差\n时间含失败运行至安全终止的仿真时长",
            transform=ax.transAxes,ha="right",va="bottom",fontsize=7.0,color=INK,linespacing=1.35,
            bbox=dict(facecolor="white",edgecolor="none",alpha=.88,pad=1.5))
    ax.annotate("更优方向",xy=(.07,.92),xytext=(.22,.72),xycoords="axes fraction",textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->",color=BLUE,lw=1),color=BLUE,fontsize=7.5)
    return save(fig,"fig06_ablation_tradeoff")


def figure07():
    d=load(DATA/"random_layouts.json"); fig,ax=plt.subplots(figsize=(5.35,4.75),constrained_layout=True); map_base(ax)
    marker={"red":"o","blue":"s","yellow":"^"}; zh={"red":"红色","blue":"蓝色","yellow":"黄色"}
    outline={"red":RED,"blue":BLUE,"yellow":INK}
    for color in ("red","blue","yellow"):
        pts=np.asarray([r[color] for r in d["layouts"]]); ax.scatter(pts[:,0],pts[:,1],s=21,marker=marker[color],
            facecolors="white",edgecolors=outline[color],lw=.9,alpha=.85,label=f"{zh[color]}物块（30个种子）",zorder=4)
    ax.scatter(-.9,-.8,marker="*",s=70,fc=RED,ec=INK,lw=.5,label="小车起点",zorder=5)
    ax.legend(frameon=False,ncol=2,loc="upper left"); ax.text(.98,.02,"30组布局叠加显示，并非同一场景",transform=ax.transAxes,ha="right",fontsize=7.3,color=INK)
    return save(fig,"fig07_random_layouts")


def figure08():
    d=load(ROOT/"output"/"mechanics_acceptance.json"); cases=d["static_cases"]
    fig,axes=plt.subplots(1,2,figsize=(7.25,3.35),constrained_layout=True)
    poses={"tucked":("收拢",INK,"o"),"middle":("中间",BLUE,"s"),"extended":("前伸",RED,"^")}
    allp=[]; allm=[]
    for pose,(zh,c,mk) in poses.items():
        p=[];m=[]
        for case in cases:
            if case["pose"]==pose:
                for w in WHEELS: p.append(case["predicted_wheel_load_n"][w]);m.append(case["actual_wheel_load_n"][w])
        axes[0].scatter(p,m,s=19,marker=mk,facecolors="white",edgecolors=c,lw=.9,label=zh);allp+=p;allm+=m
    lim=max(allp+allm)*1.05; axes[0].plot([0,lim],[0,lim],ls=(0,(4,2)),color=GRAY,lw=1)
    axes[0].set(xlim=(0,lim),ylim=(0,lim),xlabel="模型预测轮载（N）",ylabel="MuJoCo轮载（N）"); axes[0].set_aspect("equal",adjustable="box");clean_axis(axes[0],"both");panel(axes[0],"a","静态轮载一致性");axes[0].legend(frameon=False)
    labels=[]; vals=[]; cs=[]
    short={"tucked":"收拢","middle":"中间","extended":"前伸"}
    for case in cases: labels.append(f"{short[case['pose']]}  {case['payload_kg']:.2f} kg");vals.append(case["wheel_load_nrmse"]*100);cs.append(poses[case["pose"]][1])
    y=np.arange(len(vals)); axes[1].hlines(y,0,vals,color=INK,lw=1,alpha=.35);axes[1].scatter(vals,y,c=cs,s=24,zorder=3)
    axes[1].axvline(5,color=RED,ls=(0,(4,2)),lw=1,label="5%验收线");axes[1].set_yticks(y,labels);axes[1].invert_yaxis();axes[1].set(xlabel="轮载NRMSE（%）",xlim=(0,5.35));clean_axis(axes[1],"x");panel(axes[1],"b","姿态—载荷误差");axes[1].legend(frameon=False,loc="upper right",bbox_to_anchor=(.88,.86))
    axes[1].text(.76,.98,f"最大误差 {max(vals):.2f}%",transform=axes[1].transAxes,ha="right",va="top",fontsize=7.5)
    return save(fig,"fig08_static_model_validation")


def figure09():
    d=load(ROOT/"output"/"dynamic_mechanics_validation.json"); rec=d["records"]; cal=d["calibration"]
    fig,axes=plt.subplots(1,2,figsize=(7.25,3.35),constrained_layout=True)
    spec={"low":("低速",INK,"o"),"nominal":("额定",BLUE,"s"),"high":("高速",RED,"^")}
    for speed,(zh,c,mk) in spec.items():
        sub=[r for r in rec if r["speed_group"]==speed]
        axes[0].scatter([r["pivot"]["predicted_lateral_slip_mps"] for r in sub],[r["pivot"]["measured_peak_lateral_slip_mps"] for r in sub],s=22,marker=mk,facecolors="white",edgecolors=c,lw=.9,label=zh)
        axes[1].scatter([r["pivot"]["predicted_min_wheel_load_fraction"] for r in sub],[r["pivot"]["measured_p05_min_wheel_load_fraction"] for r in sub],s=22,marker=mk,facecolors="white",edgecolors=c,lw=.9)
    for ax,lim in zip(axes,(.145,.255)): ax.plot([0,lim],[0,lim],ls=(0,(4,2)),color=GRAY,lw=1);ax.set(xlim=(-.005,lim),ylim=(-.005,lim));ax.set_aspect("equal",adjustable="box");clean_axis(ax,"both")
    axes[0].set(xlabel="预测转向滑移（m/s）",ylabel="MuJoCo峰值滑移（m/s）");panel(axes[0],"a","原地转向滑移预测");axes[0].legend(frameon=False)
    axes[1].set(xlabel="预测最小轮载比例",ylabel="MuJoCo第5百分位轮载比例");panel(axes[1],"b","动态轮载边界预测")
    axes[0].text(.98,.03,f"RMSE={cal['pivot_slip_rmse_after_mps']:.3f} m/s",transform=axes[0].transAxes,ha="right",fontsize=7.5)
    axes[1].text(.98,.03,f"RMSE={cal['pivot_p05_load_fraction_rmse']:.3f}",transform=axes[1].transAxes,ha="right",fontsize=7.5)
    return save(fig,"fig09_dynamic_model_validation")


def figure10():
    path=DATA/"formal_ablation_summary.json"
    if not path.exists(): return []
    d=load(path)
    if not d.get("complete"): return []
    paired=d["paired_comparisons"]["full_joint_minus_b3_astar_rolling"]["metrics"]
    specs=[("total_wheel_contact_loss_s","接触损失差（wheel·s）"),("simulated_task_s","任务时间差（s）"),
           ("chassis_path_m","路径长度差（m）"),("chassis_abs_turn_rad","累计转向差（rad）")]
    fig,axes=plt.subplots(2,2,figsize=(7.25,5.15)); rng=np.random.default_rng(90210)
    fig.subplots_adjust(left=.085,right=.985,top=.96,bottom=.17,hspace=.32,wspace=.22)
    for i,(ax,(key,label)) in enumerate(zip(axes.ravel(),specs)):
        vals=np.asarray(paired[key]["differences"],float)
        mean=paired[key]["mean_difference"];ci=paired[key]["bootstrap_mean_difference_95ci"]
        if len(vals)==0 or mean is None or ci[0] is None:
            ax.axis("off"); panel(ax,chr(97+i),label.replace("差", ""))
            ax.text(.5,.5,"无双方均完成的共同布局",transform=ax.transAxes,
                    ha="center",va="center",fontsize=8,color=INK)
            continue
        jitter=rng.uniform(-.13,.13,len(vals)); cols=np.where(vals<=0,BLUE,RED)
        bp=ax.boxplot(vals,positions=[0],widths=.28,patch_artist=True,showfliers=False,
                      medianprops=dict(color=INK,lw=1),boxprops=dict(fc=PALE_BLUE,ec=INK,lw=.8),
                      whiskerprops=dict(color=INK,lw=.8),capprops=dict(color=INK,lw=.8))
        ax.scatter(jitter,vals,c=cols,s=17,alpha=.82,edgecolors=INK,linewidths=.35,zorder=3)
        ax.errorbar(.31,mean,yerr=[[mean-ci[0]],[ci[1]-mean]],fmt="D",ms=5,
                    color=INK,mfc=INK,mec=INK,mew=.5,ecolor=INK,capsize=3,zorder=5)
        ax.axhline(0,color=INK,lw=.9,ls=(0,(4,2)));ax.set_xlim(-.25,.46);ax.set_xticks([]);ax.set_ylabel(label);clean_axis(ax,"y");panel(ax,chr(97+i),label.replace("差", ""))
        state="95%区间不跨0" if ci[0]*ci[1]>0 else "95%区间跨0"
        ax.text(.98,.97,f"均值 {mean:+.3f}\n{state}",transform=ax.transAxes,ha="right",va="top",fontsize=7.4)
    handles=[Line2D([0],[0],marker="o",ls="",mfc=BLUE,mec=INK,label="指标下降"),Line2D([0],[0],marker="o",ls="",mfc=RED,mec=INK,label="指标上升"),Line2D([0],[0],marker="D",ls="",mfc=INK,mec=INK,label="均值与95%区间")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
    n=paired["simulated_task_s"]["n"]
    fig.text(.5,.018,f"差值＝完整U-B4方法－二维A*滚动规划；仅纳入双方均完成的同一布局；n={n}",
             ha="center",fontsize=7,color=INK)
    return save(fig,"fig10_paired_planner_effects")


def generate_all():
    setup_style(); exports=[]
    for fn in (figure01,figure02,figure03,figure04,figure05,figure06,figure07,figure08,figure09,figure10): exports.extend(fn())
    manifest=[str(p.relative_to(ROOT)) for p in exports if p.suffix==".png"]
    (DATA/"figure_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    (DATA/"figure_exports.json").write_text(json.dumps([str(p.relative_to(ROOT)) for p in exports],ensure_ascii=False,indent=2),encoding="utf-8")
    return exports


if __name__ == "__main__":
    generated=generate_all(); print(f"[done] {len(generated)//3} figures, {len(generated)} files",flush=True)
