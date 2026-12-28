"""Write navigation for the reorganized local repository."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
layout = json.loads((ROOT / 'code/maintenance/layout_manifest.json').read_text(encoding='utf-8-sig'))

guide = '''# 移动机械臂项目导航

当前核心工程版本是 U-B4.9-R6，直接对照为 R5；力学模型沿用 U-B4.4。本次只整理目录和增加统一启动器，没有调整机器人算法、安全门或已有实验结论。

## 从哪里开始

- **看代码**：[code](code/README.md)。入口、导航、抓放、感知、力学规划、实验、验证和绘图分别归类。
- **看论文图片**：[figures/paper](figures/paper)。同名 PNG、PDF、SVG，以及现有 Visio、PPT 源文件均在这里。素材在 [figures/assets](figures/assets)。
- **看项目说明**：[docs](docs/README.md)。包括项目介绍、复现说明、进度和研究报告索引。
- **看当前实验**：[results/current_r6](results/current_r6)，R5 对照在 [results/comparison_r5](results/comparison_r5)，原始数据在 [results/datasets](results/datasets)。
- **看模型与环境**：[models/scene.xml](models/scene.xml)、[environment](environment/README.md)。
- **看历史资料**：[archive](archive/README.md)，其他建模资料在 [resources](resources)。

## 日常运行

在项目目录打开 PowerShell。统一入口会使用本机已经验证的 Python 环境；也可通过 `-PythonExe` 指定自己的解释器。

```powershell
# 查看参数，不启动仿真
.\\运行项目.ps1 run --help

# 当前 R6：已观察布局的三目标演示
.\\运行项目.ps1 run --auto --seed 102679 --no-render --carry-mode assisted --planner ustable --tracking stopgo --operation-hold brake --task-planner full --report results/manual/truth_102679.json

# 查看 R5 对照版本的参数
.\\运行项目.ps1 run --method r5 --help

# 只重绘图01或图03
.\\运行项目.ps1 figure 01
.\\运行项目.ps1 figure 03

# 检查目录、冻结源码、历史证据、入口和短时物理步进
.\\运行项目.ps1 check

# 调用已归类的其他原始脚本
.\\运行项目.ps1 script turning_response_calibration.py --figure-only
```

已经激活正确环境时，可将 `.\\运行项目.ps1` 替换成 `python project.py`。`run` 默认 R6，可用 `--method r5`、`ub4.7`、`ub4.1` 切换；`python project.py list` 列出入口位置。不要直接执行 `code` 子目录中的旧脚本，它们原本依赖统一根目录。

## 文件组织约定

`code/` 中的文件是唯一编辑来源。启动器在运行期间把必要的兼容副本放回原根路径，保留原来的导入、子进程命令和冻结校验语义；结束后自动清理。当前导航 README 会在运行后恢复。异常中断留下的副本由下次启动检查处理，内容冲突会报错保留，不会静默丢弃。

`figures`、`results` 和部分 `archive` 子目录使用 Windows 目录联接，指向原始结果的同一份文件，不是重复拷贝。旧 `output/` 路径仍然有效，作为隐藏的兼容数据目录保存。不要把联接入口及旧 `output` 当作两份可分别删除的数据。

现有冻结说明保持原文，里面的旧命令请通过 `project.py script 原文件名` 调用。新增实验输出使用新的 `results/manual/` 子目录；不要覆盖正式封存报告。

目录整理结果见 [验收记录](archive/workspace_layout_20261027/verification.json)。本次检查是目录兼容性验收，不是新增封存实验或外部独立复现。
'''
(ROOT / 'README.md').write_text(guide, encoding='utf-8')

groups = defaultdict(list)
for item in layout['entries']:
    if item['organized'].startswith('code/'):
        groups[item['organized'].split('/')[1]].append(item)
descriptions = {
    'entrypoints':'各版本运行入口', 'core':'仿真、配置和失败分类',
    'navigation':'导航、停车与移动恢复', 'manipulation':'机械臂、夹持与放置',
    'perception':'RGB、观测和状态估计', 'planning':'力学约束、任务搜索与策略',
    'experiments':'实验调度、诊断和标定', 'validation':'自动验证与回归检查',
    'audits':'冻结审计与证据核验', 'reproduction':'打包、复现与结果汇总',
    'figures':'论文绘图及 Visio/PPT 生成', 'scripts':'保留的 PowerShell 工具',
}
lines = ['# 代码目录', '', '通过根目录 `project.py` 或 `运行项目.ps1` 调用；在本目录编辑源文件。', '',
         '新目录仅改变分类，原始文件内容和版本关系保持不变。分类映射见 `maintenance/layout_manifest.json`。', '']
for category, entries in sorted(groups.items()):
    lines += [f'## {category}：{descriptions.get(category, category)}', '']
    for item in entries:
        path = item['organized'].removeprefix('code/')
        lines.append(f'- [{item["original"]}](<{path}>)')
    lines.append('')
lines += ['## maintenance：目录管理', '',
          '- `layout_manifest.json`：原路径、分类路径、迁移前哈希。',
          '- `verify_workspace_layout.py`：内容和冻结链校验、入口及物理步进验收。',
          '- `organize_workspace.ps1`：本次迁移操作记录，正常使用无需再次执行。',
          '- `.runtime/`：启动锁与中断恢复状态，请交给统一启动器管理。', '']
(ROOT / 'code/README.md').write_text('\n'.join(lines), encoding='utf-8')

docs = '''# 文档导航

- [项目介绍](<project/具身智能小项目_语言指令机械臂抓取.md>)
- [进度记录](project/进度记录.md)
- [论文范围](project/paper_scope_v2.md)
- [R6复现说明](reproduction/REPRODUCIBILITY_UB4_R6.md)
- [R5对照复现说明](reproduction/REPRODUCIBILITY_UB4_R5.md)
- [整理前的冻结README](overview/README.md)
- [研究报告索引](研究报告索引.md)
- [台架验证方案](../results/current_r6/bench_validation_plan_r6.md)

当前目录、运行方式和图片入口以[根目录导航](../README.md)为准。冻结说明保留原始字节，因此其中的旧运行命令需要交给统一启动器调用；保留它们是为了保证原实验和发布校验可追溯。
'''
(ROOT / 'docs/README.md').write_text(docs, encoding='utf-8')
reports = ['# 研究报告索引', '', '链接直接打开原始报告，保持报告内的相对路径有效。', '']
for path in sorted((ROOT / 'output/research').glob('*.md')):
    reports.append(f'- [{path.stem}](<../{path.relative_to(ROOT).as_posix()}>)')
(ROOT / 'docs/研究报告索引.md').write_text('\n'.join(reports) + '\n', encoding='utf-8')

notes = {
 'figures/README.md': '# 图片目录\n\n- `paper/`：全部论文主图，PNG/PDF/SVG及现有Visio、PPT文件。\n- `assets/`：绘图使用的原始帧和素材。\n\n通过根目录 `运行项目.ps1 figure 01` 重画图01。两个目录指向原始图片的同一份文件，不占用重复数据空间。实验中的临时观测帧仍跟随各自实验记录保存在 results 中，避免混入论文主图。\n',
 'models/README.md': '# 仿真模型\n\n`scene.xml` 是当前 MuJoCo 场景；本次目录整理没有改变模型内容。启动器运行时会临时提供旧根目录模型路径。历史模型证据见 `../results/model_validation/`。\n',
 'environment/README.md': '# 环境说明\n\nR6使用 `requirements-reproduction-v3.txt` 中的固定依赖。其他依赖文件为历史记录。已安装虚拟环境保留原路径，避免移动环境造成解释器失效；根目录 `运行项目.ps1` 会自动找到现有环境。独立复现流程见 `../docs/reproduction/REPRODUCIBILITY_UB4_R6.md`。\n',
 'results/README.md': '# 实验结果\n\n- `current_r6/`：当前R6的开发、正式配对、组件验证和台架方案。\n- `comparison_r5/`：R5直接对照。\n- `datasets/`：布局、标定、原始统计和协议数据。\n- `history/`：既有版本与历史实验。\n- `model_validation/`：模型及结构验证。\n- `hardware_plan_records/`：硬件验收方案记录。\n- `maintenance/`：本次目录整理的核验记录。\n- `manual/`：今后的手动演示输出。\n\n联接目录与原output是同一份数据；不要重复删除或把两条路径计作两组实验。\n',
 'archive/README.md': '# 归档目录\n\n- `releases/`：原冻结发布材料。\n- `development_workspaces/`：审计仍需读取的历史开发工作区。\n- `previous_cleanup/`：既有清理清单、回读证明及可恢复归档。\n- `workspace_layout_20261027/`：本次分类映射、272个原根文件的ZIP备份、迁移收据与验收结果。\n\n本次没有删除冻结版本、对照代码或原始实验记录。\n',
}
for name, text in notes.items():
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
(ROOT / 'results/manual').mkdir(exist_ok=True)
print('Directory guides written')
