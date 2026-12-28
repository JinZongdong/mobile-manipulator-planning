"""方向六实物验收工具：生成采集模板，并检查真实试验数据是否可用于对照。"""
import argparse
import csv
import json
import pathlib
from collections import defaultdict
from datetime import datetime

import numpy as np

from config import WHEEL_RADIUS, WHEEL_X, WHEEL_Y


ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "output" / "hardware_acceptance"
WHEELS = ("fl", "fr", "rl", "rr")
TELEMETRY_COLUMNS = [
    "timestamp_s", "trial_id", "level", "phase",
    "x_m", "y_m", "yaw_rad", "vx_mps", "vy_mps", "yaw_rate_rps",
    *[f"wheel_{w}_rps" for w in WHEELS],
    *[f"wheel_load_{w}_n" for w in WHEELS],
    *[f"suspension_{w}_m" for w in WHEELS],
    "imu_ax_mps2", "imu_ay_mps2", "imu_az_mps2",
    "imu_gx_rps", "imu_gy_rps", "imu_gz_rps",
    "arm_j0_rad", "arm_j1_rad", "arm_j2_rad", "arm_j3_rad",
    "payload_mass_kg", "command_v_mps", "command_yaw_rate_rps", "event",
]
TRIAL_COLUMNS = [
    "trial_id", "level", "layout_id", "payload_mass_kg", "surface_id",
    "speed_group", "success", "failure_stage", "operator_notes",
]


def _write_csv(path, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle).writerow(columns)


def initialize(directory: pathlib.Path):
    directory.mkdir(parents=True, exist_ok=True)
    parameters = {
        "schema_version": 1,
        "platform_id": "FILL_ME",
        "total_mass_without_payload_kg": None,
        # 先写入当前仿真平台的名义几何，实物验收时须用卡尺实测值覆盖。
        "wheel_radius_m": WHEEL_RADIUS,
        "wheel_track_m": 2.0 * WHEEL_Y,
        "wheelbase_m": 2.0 * WHEEL_X,
        "center_of_mass_chassis_m": [None, None, None],
        "motor": {"gear_ratio": None, "max_continuous_torque_nm": None,
                  "encoder_counts_per_revolution": None},
        "sensors": {
            "encoder": {"sample_rate_hz": None, "resolution_rps": None},
            "imu": {"sample_rate_hz": None, "accel_std_mps2": None,
                    "gyro_std_rps": None},
            "wheel_load": {"sample_rate_hz": None, "range_n": None,
                           "calibration_uncertainty_n": None},
            "camera": {"sample_rate_hz": None, "resolution_px": [None, None],
                       "position_rmse_m": None},
        },
        "clock": {"source": "FILL_ME", "sync_method": "shared_monotonic_clock",
                  "maximum_allowed_skew_ms": 5.0},
    }
    (directory / "hardware_parameters_template.json").write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(directory / "telemetry_template.csv", TELEMETRY_COLUMNS)
    _write_csv(directory / "trials_template.csv", TRIAL_COLUMNS)
    protocol = """# 实物验收流程

## 1. 试验前冻结参数

复制`hardware_parameters_template.json`为`hardware_parameters.json`，填写质量、轮径、轮距、电机、编码器、IMU、轮载和相机参数。所有传感器数据使用同一个单调时钟；无法硬件同步时，在每轮开始和结束记录共同触发脉冲，校正后最大时间偏差不得超过5 ms。

## 2. 零点与不确定度

轮载传感器空载采集30 s求零点，再放置不少于3个已知砝码做线性标定；记录回程数据检查迟滞。IMU静止采集60 s计算零偏和标准差。编码器架空正反转各3档，校验方向、每转计数和左右轮比例。相机使用已知平面标记测量位置误差，报告中位数、95%分位值和最大值。

## 3. 三级验收

- 级别A：空车直行、原地转向、90°转弯和定半径圆周，每项至少10次。
- 级别B：收拢、中间、前伸三种臂姿与至少三种载荷，分别执行静止、直行和转弯，每个组合至少5次。
- 级别C：使用封存布局完成红黄蓝识别、抓取、运输、放置和滚动重规划，至少30个布局。

## 4. 文件与事件

复制两个CSV模板并命名为`telemetry.csv`与`trials.csv`。`event`至少记录`trial_start`、`motion_start`、`pick`、`carry_start`、`place`、`trial_end`。失败样本不得删除，在`failure_stage`中填写感知、规划、导航、抓取、运输、放置或安全停止。

## 5. 对照指标

理论、MuJoCo和实物使用相同轮子编号、坐标系、单位和阶段定义。比较四轮载荷、载荷增量、横摆速度、轨迹误差、侧向滑移、接触丢失、任务时间和成功率；连续指标按布局配对并报告95%区间。

## 6. 安全边界

首次试验采用最低速度和最小载荷。急停、遥控接管和机械限位检查通过后才增加速度或载荷。任何轮载低于整机重量的2.5%、悬架接近限位、姿态异常或通信超时均立即停止本轮并保留日志。
"""
    (directory / "实物验收流程.md").write_text(protocol, encoding="utf-8")
    return [directory / "hardware_parameters_template.json",
            directory / "telemetry_template.csv", directory / "trials_template.csv",
            directory / "实物验收流程.md"]


def _read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def validate(directory: pathlib.Path):
    parameter_path = directory / "hardware_parameters.json"
    telemetry_path = directory / "telemetry.csv"
    trial_path = directory / "trials.csv"
    missing_files = [str(path.name) for path in (parameter_path, telemetry_path, trial_path)
                     if not path.exists()]
    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "directory": str(directory), "missing_files": missing_files,
        "checks": {}, "statistics": {}, "errors": [],
    }
    if missing_files:
        report["valid"] = False
        return report
    parameters = json.loads(parameter_path.read_text(encoding="utf-8"))
    telemetry = _read_csv(telemetry_path)
    trials = _read_csv(trial_path)
    telemetry_fields = set(telemetry[0]) if telemetry else set()
    trial_fields = set(trials[0]) if trials else set()
    report["checks"]["telemetry_columns_complete"] = set(TELEMETRY_COLUMNS) <= telemetry_fields
    report["checks"]["trial_columns_complete"] = set(TRIAL_COLUMNS) <= trial_fields
    report["checks"]["nonempty_telemetry"] = bool(telemetry)
    report["checks"]["nonempty_trials"] = bool(trials)

    grouped = defaultdict(list)
    parse_failures = 0
    for row in telemetry:
        try:
            grouped[row["trial_id"]].append(float(row["timestamp_s"]))
        except (KeyError, TypeError, ValueError):
            parse_failures += 1
    monotonic = all(all(b > a for a, b in zip(times, times[1:]))
                    for times in grouped.values())
    report["checks"]["timestamps_strictly_increasing_per_trial"] = monotonic
    report["checks"]["timestamps_parseable"] = parse_failures == 0
    sample_rates = []
    for times in grouped.values():
        delta = np.diff(times)
        if len(delta) and np.all(delta > 0):
            sample_rates.append(float(1.0 / np.median(delta)))
    report["statistics"]["median_sample_rate_hz"] = (
        None if not sample_rates else float(np.median(sample_rates)))
    report["statistics"]["telemetry_rows"] = len(telemetry)
    report["statistics"]["trials"] = len(trials)

    trial_ids = {row.get("trial_id") for row in trials}
    report["checks"]["all_telemetry_trials_declared"] = set(grouped) <= trial_ids
    required_events = {"trial_start", "trial_end"}
    events = defaultdict(set)
    for row in telemetry:
        events[row.get("trial_id")].add(row.get("event"))
    report["checks"]["start_and_end_events_present"] = all(
        required_events <= events[trial_id] for trial_id in grouped)

    mass = parameters.get("total_mass_without_payload_kg")
    report["checks"]["platform_mass_filled"] = isinstance(mass, (int, float)) and mass > 0
    sensor_values = parameters.get("sensors", {})
    report["checks"]["sensor_rates_filled"] = all(
        isinstance(sensor_values.get(name, {}).get("sample_rate_hz"), (int, float)) and
        sensor_values[name]["sample_rate_hz"] > 0
        for name in ("encoder", "imu", "wheel_load", "camera"))
    report["valid"] = all(report["checks"].values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=pathlib.Path, default=DEFAULT_DIR)
    parser.add_argument("--init", action="store_true", help="生成实物验收模板与流程")
    parser.add_argument("--validate", action="store_true", help="检查填写后的实物数据")
    args = parser.parse_args()
    if not args.init and not args.validate:
        args.init = True
    if args.init:
        paths = initialize(args.directory)
        print(json.dumps({"created": [str(path) for path in paths]}, ensure_ascii=False, indent=2))
    if args.validate:
        report = validate(args.directory)
        output = args.directory / "validation_report.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(0 if report["valid"] else 2)


if __name__ == "__main__":
    main()
