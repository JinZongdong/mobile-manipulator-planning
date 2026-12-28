# 面向轮地约束的移动机械臂任务规划

一台滑移转向移动机械臂要依次搬运红、黄、蓝三个物块。抓起物块后，轮载和转向条件发生变化，空车能走的路线，载物时还能走吗？

本项目在 MuJoCo 中标定转向、起停等底盘动作的可行范围，再把这些约束用于多物体任务规划。规划器联合选择搬运顺序、抓放停车位、路线和速度档，执行模块负责 RGB 定位、导航、抓放和失败恢复。

![MuJoCo 三物块抓放过程](figures/paper/fig17_mujoco_task_progression.png)

## 方法与对照

- **U-B4.4** 表示方法版本。默认入口 **R6** 是软件修订版。P1 与 P1SP3 用于探索缓存和计算加速。
- **D** 在搜索中启用不确定性力学约束和风险代价。**N** 关闭这一机制，用于对照。几何规划 **G** 是参考基线，多项设置可能不同。
- 以下演示采用 assisted 搬运，物理试抬后启用辅助约束。所有结果均来自仿真，尚未验证实机表现。

## 四个布局的运行记录

下表来自[图 19 配套数据](figures/paper/fig19_packaged_method_vs_geometry.json)的四个种子。每格为首轮规划耗时（秒）及完成物块数（共 3 个）。耗时不含完整搬运过程。

| 随机种子 | P1 | P1SP3 | 几何参考 G |
| --- | --- | --- | --- |
| 988807711 | 45.2 / 3 | 55.6 / 3 | 31.7 / 3 |
| 483900983 | 31.2 / 3 | 23.3 / 3 | 28.6 / 2 |
| 234145118 | 27.5 / 3 | 19.6 / 3 | 62.5 / 3 |
| 36301117 | 37.2 / 3 | 28.7 / 3 | 35.8 / 3 |

P1SP3 在其中三个布局上比 P1 更快，在第一个布局上更慢。样本量有限，结果仅用于展示这组运行。图 19 另含一组八布局汇总，绘图脚本直接写入了该组计数，公开包未提供其逐次日志。

## 在 Windows 上运行

使用安装了 Python 的 PowerShell，在仓库根目录执行。建议使用英文路径。本地验证使用 CPython 3.14.7 和原项目环境。若系统仅提供 py 命令，可将第一行的 python 换成 py。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_project.cmd run --help
.\run_project.cmd run --calib-check --seed 102679
~~~

自检需要图形环境，会打印 RGB 定位误差。启动完整任务可执行以下命令。

~~~powershell
.\run_project.cmd run --auto --seed 102679 --no-render --carry-mode assisted --planner ustable --tracking stopgo --operation-hold brake --task-planner full
~~~

观看仿真时将 `--no-render` 换成 `--viewer`。联合搜索可能需要较长时间。按 Ctrl+C 停止。启动器临时在根目录生成兼容文件，请等运行退出后再提交代码。

## 文件说明

- [代码目录](code/README.md)包含主程序、规划模块和历史实验脚本。
- [场景](models/scene.xml)和[标定模型](output/research/data/)是运行输入，请保留。
- [展示图](figures/paper/)和[参考文献](references/核心文献.bib)提供方法背景。
- 本仓库为精选作品集，省略了部分实验分支、报告、原始日志及本机环境。部分审计和重绘脚本需要额外数据。

[MIT License](LICENSE)
