const path = require("path");

let PptxGenJS;
try {
  PptxGenJS = require("pptxgenjs");
} catch (error) {
  throw new Error(
    "Missing dependency 'pptxgenjs'. Install it with: npm install pptxgenjs",
    { cause: error }
  );
}

const pptx = new PptxGenJS();
pptx.layout = "LAYOUT_WIDE";
pptx.author = "Embodied Intelligence and Engineering Mechanics Project";
pptx.subject = "Proposed U-B4 method evolution and closed-loop workflow";
pptx.title = "Proposed U-B4：从力学边界到可复跑闭环系统";
pptx.company = "Research project";
pptx.lang = "zh-CN";
pptx.theme = {
  headFontFace: "Microsoft YaHei",
  bodyFontFace: "Microsoft YaHei",
  lang: "zh-CN",
};

const C = {
  bg: "F6F7F4",
  navy: "17324D",
  blue: "1F5A91",
  blueSoft: "DCEAF5",
  cyan: "0B7A8F",
  teal: "23877B",
  tealSoft: "DDEFEA",
  gold: "D69E2E",
  goldSoft: "F7EBCB",
  coral: "C65E55",
  coralSoft: "F5E2DF",
  ink: "24323E",
  muted: "667684",
  line: "405564",
  white: "FFFFFF",
  panel: "FBFCFA",
  pale: "EEF2F3",
  green: "26734D",
  red: "B84D4D",
};

const slide = pptx.addSlide();
slide.background = { color: C.bg };

function addText(text, x, y, w, h, options = {}) {
  slide.addText(text, {
    x, y, w, h,
    fontFace: options.fontFace || "Microsoft YaHei",
    fontSize: options.fontSize || 15,
    color: options.color || C.ink,
    bold: options.bold || false,
    align: options.align || "left",
    valign: options.valign || "mid",
    margin: options.margin === undefined ? 0.05 : options.margin,
    breakLine: false,
    fit: "shrink",
    ...options,
  });
}

function addRoundRect(x, y, w, h, fill, line = C.line, radius = 0.08) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x, y, w, h,
    rectRadius: radius,
    fill: { color: fill },
    line: { color: line, width: 1.2 },
  });
}

function addArrow(x, y, w, h, color = C.line, width = 1.7) {
  slide.addShape(pptx.ShapeType.line, {
    x, y, w, h,
    line: { color, width, endArrowType: "triangle" },
  });
}

function addVersionCard({ x, accent, soft, version, role, lines, tag }) {
  const y = 1.17;
  const w = 3.60;
  const h = 2.24;
  slide.addShape(pptx.ShapeType.rect, {
    x, y, w, h,
    fill: { color: C.white },
    line: { color: accent, width: 1.6 },
    shadow: {
      type: "outer", color: "000000", blur: 2.5,
      offset: 1.2, angle: 45, opacity: 0.10,
    },
  });
  slide.addShape(pptx.ShapeType.rect, {
    x, y, w: 0.11, h,
    fill: { color: accent },
    line: { color: accent, transparency: 100 },
  });
  slide.addShape(pptx.ShapeType.roundRect, {
    x: x + 0.25, y: y + 0.18, w: 1.35, h: 0.40,
    rectRadius: 0.05,
    fill: { color: accent },
    line: { color: accent },
  });
  addText(version, x + 0.25, y + 0.18, 1.35, 0.40, {
    color: C.white, bold: true,
    fontSize: version.length > 7 ? 13.2 : 16.2,
    align: "center", margin: 0,
  });
  addText(role, x + 1.70, y + 0.15, 1.60, 0.46, {
    color: accent, bold: true, fontSize: 14.5, align: "right", margin: 0,
  });

  lines.forEach((line, i) => {
    slide.addShape(pptx.ShapeType.ellipse, {
      x: x + 0.28, y: y + 0.79 + i * 0.39, w: 0.13, h: 0.13,
      fill: { color: accent }, line: { color: accent },
    });
    addText(line, x + 0.50, y + 0.69 + i * 0.39, 2.78, 0.32, {
      fontSize: 11.8, color: C.ink, margin: 0,
    });
  });

  slide.addShape(pptx.ShapeType.roundRect, {
    x: x + 0.25, y: y + 1.84, w: 3.04, h: 0.27,
    rectRadius: 0.04,
    fill: { color: soft },
    line: { color: accent, transparency: 72, width: 0.8 },
  });
  addText(tag, x + 0.31, y + 1.85, 2.92, 0.24, {
    fontSize: 11.2, color: accent, bold: true, align: "center", margin: 0,
  });
}

// Title and public-facing method label.
addText("Proposed U-B4：从力学边界到可复跑闭环系统", 0.55, 0.27, 9.7, 0.50, {
  fontSize: 28, bold: true, color: C.navy, margin: 0,
});
addText("正文方法名", 10.65, 0.27, 1.05, 0.28, {
  fontSize: 11, color: C.muted, align: "center", margin: 0,
});
slide.addShape(pptx.ShapeType.roundRect, {
  x: 10.35, y: 0.58, w: 2.35, h: 0.42,
  rectRadius: 0.06,
  fill: { color: C.navy }, line: { color: C.navy },
});
addText("PROPOSED U-B4", 10.35, 0.58, 2.35, 0.42, {
  fontFace: "Aptos Display", fontSize: 16, bold: true,
  color: C.white, align: "center", margin: 0,
});

// Version evolution cards.
addVersionCard({
  x: 0.55,
  accent: C.blue,
  soft: C.blueSoft,
  version: "U-B4.4",
  role: "冻结力学核心",
  lines: [
    "输入：载荷、臂姿、曲率、候选速度",
    "预测：轮载、侧滑、摩擦利用率",
    "输出：风险利用率与推荐速度档",
  ],
  tag: "贡献：标定后的力学安全边界",
});

addVersionCard({
  x: 4.86,
  accent: C.teal,
  soft: C.tealSoft,
  version: "U-B4.9",
  role: "完整科学实现",
  lines: [
    "接入顺序、停车位、路线与速度",
    "执行反馈驱动减速、停止与换路",
    "量化鲁棒连接修复粗网格假无路",
  ],
  tag: "贡献：形成可解释的任务执行闭环",
});

addVersionCard({
  x: 9.17,
  accent: C.gold,
  soft: C.goldSoft,
  version: "U-B4.9-R1",
  role: "正式软件发布",
  lines: [
    "兼容父类接口，保持 80 000 搜索预算",
    "非法输入、低净空采用 fail-closed",
    "冻结依赖、协议、结果与复现入口",
  ],
  tag: "范围：仅硬化发布，不改科学方法",
});

// Evolution arrows and labels.
addArrow(4.18, 2.05, 0.52, 0, C.cyan, 2.2);
addText("接入任务闭环", 3.93, 0.89, 1.28, 0.24, {
  fontSize: 12.2, color: C.cyan, bold: true, align: "center", margin: 0,
});
addArrow(8.49, 2.05, 0.52, 0, C.gold, 2.2);
addText("接口与复现硬化", 8.31, 0.89, 1.42, 0.24, {
  fontSize: 12.2, color: "A66B08", bold: true, align: "center", margin: 0,
});

// Dashed closed-loop region, inspired by the user's reference figure.
slide.addShape(pptx.ShapeType.roundRect, {
  x: 0.45, y: 3.67, w: 12.43, h: 3.30,
  rectRadius: 0.10,
  fill: { color: C.panel, transparency: 4 },
  line: { color: C.cyan, width: 2.1, dash: "dash" },
});
slide.addShape(pptx.ShapeType.roundRect, {
  x: 0.72, y: 3.52, w: 4.25, h: 0.36,
  rectRadius: 0.05,
  fill: { color: C.cyan }, line: { color: C.cyan },
});
addText("U-B4.9 系统闭环：力学信息驱动的搬运决策", 0.72, 3.52, 4.25, 0.36, {
  fontSize: 14, color: C.white, bold: true, align: "center", margin: 0,
});

// Inputs.
addText("任务与状态输入", 0.78, 4.02, 1.62, 0.28, {
  fontSize: 13, bold: true, color: C.navy, align: "center", margin: 0,
});
[
  ["受限语言 / RGB", C.coralSoft, C.coral],
  ["载荷 / 臂姿 / 轮地", C.blueSoft, C.blue],
  ["地图 / 目标 / 执行历史", C.tealSoft, C.teal],
].forEach((item, i) => {
  slide.addShape(pptx.ShapeType.roundRect, {
    x: 0.76, y: 4.38 + i * 0.60, w: 1.74, h: 0.40,
    rectRadius: 0.06,
    fill: { color: item[1] }, line: { color: item[2], width: 1.0 },
  });
  addText(item[0], 0.80, 4.39 + i * 0.60, 1.66, 0.37, {
    fontSize: 11.5, color: C.ink, bold: true, align: "center", margin: 0,
  });
});

// Three observation groups converge before task-level candidate generation.
[4.58, 5.18, 5.78].forEach((cy) => {
  slide.addShape(pptx.ShapeType.line, {
    x: 2.50, y: cy, w: 0.20, h: 0,
    line: { color: C.line, width: 1.25 },
  });
});
slide.addShape(pptx.ShapeType.line, {
  x: 2.70, y: 4.58, w: 0, h: 1.20,
  line: { color: C.line, width: 1.25 },
});
addArrow(2.70, 5.18, 0.27, 0, C.line, 1.7);

// Main closed-loop nodes.
addRoundRect(3.02, 4.53, 2.05, 1.30, C.white, C.teal);
addText("任务级候选生成", 3.18, 4.66, 1.73, 0.30, {
  fontSize: 15, bold: true, color: C.teal, align: "center", margin: 0,
});
addText("搬运顺序 · 停车位\n路线 · 速度档", 3.20, 5.02, 1.68, 0.60, {
  fontSize: 12.3, color: C.ink, align: "center", margin: 0,
});

addArrow(5.08, 5.18, 0.42, 0, C.line, 1.7);
slide.addShape(pptx.ShapeType.diamond, {
  x: 5.55, y: 4.45, w: 1.78, h: 1.46,
  fill: { color: C.blueSoft }, line: { color: C.blue, width: 1.7 },
});
addText("U-B4.4\n力学安全门", 5.84, 4.78, 1.20, 0.68, {
  fontSize: 14.2, bold: true, color: C.blue, align: "center", margin: 0,
});

addText("通过", 7.26, 4.79, 0.44, 0.22, {
  fontSize: 10.8, color: C.green, bold: true, align: "center", margin: 0,
});
addArrow(7.28, 5.18, 0.52, 0, C.green, 1.9);
addRoundRect(7.85, 4.53, 1.72, 1.30, C.white, C.gold);
addText("闭环执行", 8.06, 4.67, 1.30, 0.28, {
  fontSize: 15, bold: true, color: "9A6700", align: "center", margin: 0,
});
addText("导航 · 抓取 · 运输\n停车复验 · 放置", 8.01, 5.03, 1.40, 0.56, {
  fontSize: 11.8, color: C.ink, align: "center", margin: 0,
});

addArrow(9.60, 5.18, 0.42, 0, C.line, 1.7);
addRoundRect(10.07, 4.40, 2.12, 1.56, C.white, C.coral);
addText("执行反馈与后置验证", 10.22, 4.58, 1.82, 0.31, {
  fontSize: 14.2, bold: true, color: C.coral, align: "center", margin: 0,
});
addText("轮载 / 侧滑 / 接触 / 掉落\n预测失配 / 观测置信度", 10.23, 4.98, 1.80, 0.62, {
  fontSize: 11.5, color: C.ink, align: "center", margin: 0,
});

// Rejection and recovery branch.
addText("拒绝", 5.91, 5.88, 0.48, 0.18, {
  fontSize: 10.8, color: C.red, bold: true, align: "center", margin: 0,
});
addArrow(6.44, 5.84, 0, 0.24, C.red, 1.6);
slide.addShape(pptx.ShapeType.roundRect, {
  x: 4.58, y: 6.08, w: 3.02, h: 0.36,
  rectRadius: 0.05,
  fill: { color: C.coralSoft }, line: { color: C.coral, width: 1.0 },
});
addText("减速 → 换路线/停车位 → 有界重试", 4.67, 6.09, 2.84, 0.32, {
  fontSize: 10.1, color: C.red, bold: true, align: "center", margin: 0,
});
addArrow(7.62, 6.26, 0.28, 0, C.red, 1.4);
slide.addShape(pptx.ShapeType.roundRect, {
  x: 7.94, y: 6.08, w: 1.52, h: 0.36,
  rectRadius: 0.05,
  fill: { color: "F8ECEA" }, line: { color: C.red, width: 1.0 },
});
addText("候选耗尽 → 安全停止", 8.00, 6.09, 1.40, 0.32, {
  fontSize: 9.7, color: C.red, bold: true, align: "center", margin: 0,
});
slide.addShape(pptx.ShapeType.line, {
  x: 6.05, y: 6.44, w: 0, h: 0.18,
  line: { color: C.cyan, width: 1.4 },
});

// Feedback loop from execution outcome back to candidate generation.
slide.addShape(pptx.ShapeType.line, {
  x: 11.14, y: 5.96, w: 0, h: 0.66,
  line: { color: C.cyan, width: 1.6 },
});
slide.addShape(pptx.ShapeType.line, {
  x: 4.08, y: 6.62, w: 7.06, h: 0,
  line: { color: C.cyan, width: 1.6 },
});
slide.addShape(pptx.ShapeType.line, {
  x: 4.08, y: 5.87, w: 0, h: 0.75,
  line: { color: C.cyan, width: 1.6, beginArrowType: "triangle" },
});
slide.addShape(pptx.ShapeType.rect, {
  x: 9.62, y: 6.37, w: 1.72, h: 0.22,
  fill: { color: C.panel }, line: { color: C.panel, transparency: 100 },
});
addText("状态更新与重规划", 9.62, 6.37, 1.72, 0.22, {
  fontSize: 10.7, color: C.cyan, bold: true, align: "center", margin: 0,
});

// Release evidence is explicitly scoped to the validation sample.
slide.addShape(pptx.ShapeType.roundRect, {
  x: 9.67, y: 6.08, w: 2.88, h: 0.27,
  rectRadius: 0.05,
  fill: { color: C.pale }, line: { color: C.muted, transparency: 30 },
});
addText("发布验收（6×2任务）：机制12/12｜异常0", 9.72, 6.09, 2.78, 0.24, {
  fontSize: 8.7, color: C.navy, bold: true, align: "center", margin: 0,
});

addText(
  "版本关系：U-B4.4 力学核心 → U-B4.9 科学闭环 → U-B4.9-R1 软件发布；正文统一称 Proposed U-B4。",
  0.72, 7.12, 11.95, 0.22,
  { fontSize: 12.0, color: "455A6A", align: "center", margin: 0 }
);

const output = path.join(
  __dirname,
  "output",
  "research",
  "figures",
  "proposed_ub4_version_evolution_flowchart.pptx"
);

pptx.writeFile({ fileName: output }).catch((error) => {
  console.error(error);
  process.exitCode = 1;
});

