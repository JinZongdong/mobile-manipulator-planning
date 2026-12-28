"""Read-only, standard-library geometry diagnosis of observed formal case 04.

No robot module is imported, no planner/model/physics is executed, and no new
seed is sampled. Outputs are development attribution of an already-open test;
they never replace the original registered outcome or qualify a revision.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FORMAL = ROOT / "output/research/ub4_r4/paired_holdout"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def constants():
    wanted = {"OBS", "ROBOT_RADIUS", "OBS_INFLATE", "MAP_RES", "MAP_XYMIN",
              "MAP_XYMAX", "BLOCK_HALF"}
    result = {}
    for node in ast.parse((ROOT / "config.py").read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in wanted:
                result[name] = ast.literal_eval(node.value)
    if set(result) != wanted:
        raise ValueError("Unknown geometry configuration schema")
    nav_tree = ast.parse((ROOT / "nav.py").read_text(encoding="utf-8-sig"))
    helper = next(node for node in ast.walk(nav_tree) if
                  isinstance(node, ast.FunctionDef) and node.name == "_escape_blocked_start")
    for node in ast.walk(helper):
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name):
            if node.left.id == "start_clearance":
                result["ESCAPE_ABSOLUTE_MIN"] = ast.literal_eval(node.comparators[0])
            if node.left.id == "clearance":
                for right in node.comparators:
                    if isinstance(right, ast.BinOp) and isinstance(right.op, ast.Sub) and isinstance(right.left, ast.Name) and right.left.id == "previous_clearance":
                        result["ESCAPE_MAX_DRAWDOWN"] = ast.literal_eval(right.right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "arange":
            arguments = [ast.literal_eval(value) for value in node.args]
            if len(arguments) == 1:
                result["ESCAPE_RAYS"] = arguments[0]
            elif len(arguments) == 3:
                result["ESCAPE_DISTANCE_ARANGE"] = arguments
    physical = next(node for node in ast.walk(nav_tree) if
                    isinstance(node, ast.FunctionDef) and node.name == "physical_clearance")
    result["PHYSICAL_BLOCK_RADIUS_CAP"] = next(ast.literal_eval(node.args[1])
        for node in ast.walk(physical) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "min" and len(node.args) == 2 and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "radius")
    main_tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8-sig"))
    radius_fn = next(node for node in main_tree.body if
                     isinstance(node, ast.FunctionDef) and node.name == "_block_obstacle_radius")
    expression = next(node.value for node in radius_fn.body if isinstance(node, ast.Return))
    if not (isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Add) and
            isinstance(expression.left, ast.Name) and expression.left.id == "BLOCK_HALF"):
        raise ValueError("Unknown frozen dynamic protection-radius formula")
    result["BLOCK_PLANNING_RADIUS"] = result["BLOCK_HALF"] + ast.literal_eval(expression.right)
    expected = {"ESCAPE_RAYS": 8, "ESCAPE_ABSOLUTE_MIN": -.005,
                "ESCAPE_MAX_DRAWDOWN": .002, "ESCAPE_DISTANCE_ARANGE": [.01, .401, .01]}
    if any(result.get(name) != value for name, value in expected.items()):
        raise ValueError("This explanation is specific to the unchanged frozen eight-ray helper")
    return result


class Geometry:
    def __init__(self, config, positions):
        self.c, self.positions = config, positions
        self.xmin, self.ymin = config["MAP_XYMIN"]
        self.xmax, self.ymax = config["MAP_XYMAX"]
        self.res = config["MAP_RES"]
        self.nx = int((self.xmax - self.xmin) / self.res) + 1
        self.ny = int((self.ymax - self.ymin) / self.res) + 1

    def grid_point(self, point, resolution=None):
        resolution = self.res if resolution is None else resolution
        return (self.xmin + round((point[0] - self.xmin) / resolution) * resolution,
                self.ymin + round((point[1] - self.ymin) / resolution) * resolution)

    def occupied_by(self, point):
        x, y = point
        if not (self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax):
            return ["out_of_bounds"]
        i = max(0, min(self.nx - 1, round((x - self.xmin) / self.res)))
        j = max(0, min(self.ny - 1, round((y - self.ymin) / self.res)))
        radius = self.c["ROBOT_RADIUS"] + self.c["OBS_INFLATE"]
        hits = []
        # Evaluate membership of just this cell with the frozen _build and
        # add_obstacles arithmetic, without constructing/searching any grid.
        for index, (ox, oy, hw, hh) in enumerate(self.c["OBS"]):
            i0 = max(0, int((ox - hw - radius - self.xmin) / self.res))
            i1 = min(self.nx - 1, int((ox + hw + radius - self.xmin) / self.res))
            j0 = max(0, int((oy - hh - radius - self.ymin) / self.res))
            j1 = min(self.ny - 1, int((oy + hh + radius - self.ymin) / self.res))
            if (i0 <= i <= i1 and j0 <= j <= j1 and
                    abs(i - (ox - self.xmin) / self.res) <= hw / self.res + radius / self.res and
                    abs(j - (oy - self.ymin) / self.res) <= hh / self.res + radius / self.res):
                hits.append(f"static_{index}")
        for color, (ox, oy) in self.positions.items():
            rr = self.c["BLOCK_PLANNING_RADIUS"] + radius
            if ((i - (ox - self.xmin) / self.res) ** 2 +
                    (j - (oy - self.ymin) / self.res) ** 2 <= (rr / self.res) ** 2):
                hits.append("block_" + color)
        return hits

    def clearances(self, point):
        x, y = point
        radius = self.c["ROBOT_RADIUS"]
        values = {}
        for index, (ox, oy, hw, hh) in enumerate(self.c["OBS"]):
            values[f"static_{index}"] = math.hypot(max(abs(x - ox) - hw, 0.),
                max(abs(y - oy) - hh, 0.)) - radius
        block_radius = min(self.c["BLOCK_PLANNING_RADIUS"], self.c["PHYSICAL_BLOCK_RADIUS_CAP"])
        for color, position in self.positions.items():
            values["block_" + color] = math.dist(point, position) - block_radius - radius
        return values

    def clearance(self, point):
        return min(self.clearances(point).values())

    def old_ray(self, start, angle):
        direction = math.cos(angle), math.sin(angle)
        previous = self.clearance(start)
        first, end, step = self.c["ESCAPE_DISTANCE_ARANGE"]
        samples = []
        for index in range(math.ceil((end - first) / step)):
            distance = first + index * step
            point = tuple(start[k] + distance * direction[k] for k in (0, 1))
            clearance = self.clearance(point)
            sample = {"distance_m": distance, "xy_m": point, "clearance_m": clearance,
                      "previous_max_clearance_m": previous, "occupied_by": self.occupied_by(point)}
            samples.append(sample)
            if clearance < self.c["ESCAPE_ABSOLUTE_MIN"] or clearance < previous - self.c["ESCAPE_MAX_DRAWDOWN"]:
                return {"angle_deg": math.degrees(angle), "result": "original_clearance_guard_rejects_before_exit",
                        "samples": samples}
            previous = max(previous, clearance)
            if not sample["occupied_by"]:
                return {"angle_deg": math.degrees(angle), "result": "geometric_exit_before_any_rest_search",
                        "samples": samples}
        return {"angle_deg": math.degrees(angle), "result": "no_exit_in_original_distance_bound", "samples": samples}

    @staticmethod
    def circle_segment_minimum(start, finish, center):
        delta = tuple(finish[k] - start[k] for k in (0, 1))
        length_sq = sum(value * value for value in delta)
        fraction = (sum((center[k] - start[k]) * delta[k] for k in (0, 1)) / length_sq
                    if length_sq else 0.)
        fraction = max(0., min(1., fraction))
        point = tuple(start[k] + fraction * delta[k] for k in (0, 1))
        return math.dist(point, center)

    @staticmethod
    def rectangle_segment_minimum(start, finish, rectangle):
        """Exact piecewise-quadratic minimum distance to an axis-aligned box."""
        ox, oy, hw, hh = rectangle
        low, high = (ox - hw, oy - hh), (ox + hw, oy + hh)
        delta = tuple(finish[k] - start[k] for k in (0, 1))
        boundaries = {0., 1.}
        for axis in (0, 1):
            if delta[axis]:
                for edge in (low[axis], high[axis]):
                    fraction = (edge - start[axis]) / delta[axis]
                    if 0. < fraction < 1.:
                        boundaries.add(fraction)
        boundaries = sorted(boundaries)
        candidates = list(boundaries)
        for left, right in zip(boundaries, boundaries[1:]):
            mid = (left + right) / 2.
            constant, slope = [], []
            for axis in (0, 1):
                value = start[axis] + mid * delta[axis]
                if value < low[axis]:
                    constant.append(low[axis] - start[axis]); slope.append(-delta[axis])
                elif value > high[axis]:
                    constant.append(start[axis] - high[axis]); slope.append(delta[axis])
                else:
                    constant.append(0.); slope.append(0.)
            denominator = sum(value * value for value in slope)
            if denominator:
                optimum = -sum(a * b for a, b in zip(constant, slope)) / denominator
                candidates.append(max(left, min(right, optimum)))
        return min(math.hypot(*(max(low[k] - (start[k] + t * delta[k]),
            (start[k] + t * delta[k]) - high[k], 0.) for k in (0, 1))) for t in candidates)

    def segment(self, start, finish):
        radius = self.c["ROBOT_RADIUS"]
        minima = {f"static_{index}": self.rectangle_segment_minimum(start, finish, rectangle) - radius
                  for index, rectangle in enumerate(self.c["OBS"])}
        physical = min(self.c["BLOCK_PLANNING_RADIUS"], self.c["PHYSICAL_BLOCK_RADIUS_CAP"])
        planning = self.c["BLOCK_PLANNING_RADIUS"] + self.c["OBS_INFLATE"]
        planning_minima = {}
        for color, center in self.positions.items():
            distance = self.circle_segment_minimum(start, finish, center) - radius
            minima["block_" + color] = distance - physical
            planning_minima["block_" + color] = distance - planning
        return {"start_xy_m": start, "finish_xy_m": finish, "length_m": math.dist(start, finish),
                "per_body_analytic_minimum_clearance_m": minima,
                "analytic_minimum_clearance_m": min(minima.values()),
                "dynamic_planning_protection_residual_m": planning_minima}

    def drawdown(self, points, spacing):
        """For 1-Lipschitz clearance, continuous drawdown <= sampled + 2h."""
        peak = self.clearance(points[0])
        drawdown, maximum_spacing, count = 0., 0., 0
        for start, finish in zip(points, points[1:]):
            length = math.dist(start, finish)
            divisions = max(1, math.ceil(length / spacing))
            maximum_spacing = max(maximum_spacing, length / divisions)
            for index in range(divisions + 1):
                point = tuple(start[k] + (finish[k] - start[k]) * index / divisions for k in (0, 1))
                value = self.clearance(point)
                peak = max(peak, value)
                drawdown = max(drawdown, peak - value)
                count += 1
        upper = drawdown + 2. * maximum_spacing
        threshold = self.c["ESCAPE_MAX_DRAWDOWN"]
        return {"points_xy_m": points, "sample_count": count, "maximum_mesh_spacing_m": maximum_spacing,
                "clearance_Lipschitz_constant": 1., "sampled_drawdown_lower_bound_m": drawdown,
                "continuous_drawdown_upper_bound_m": upper, "unchanged_drawdown_limit_m": threshold,
                "satisfies_continuous_unchanged_gate": upper <= threshold,
                "violates_unchanged_gate_already_at_samples": drawdown > threshold,
                "proof": "Every earlier/later continuous point has an ordered floor/ceil mesh pair; each clearance error <= h, so drawdown <= sampled prefix drawdown + 2h. This is geometry, not a simulated controller trace."}


def run(output_root, spacing):
    json_path, md_path = output_root / "navigation_corner_diagnosis.json", output_root / "navigation_corner_diagnosis.md"
    if any(path.exists() for path in (json_path, md_path)):
        raise FileExistsError("Keep earlier diagnoses; choose a fresh output root")
    if not 0. < spacing <= .00001:
        raise ValueError("Use a positive certificate mesh no coarser than 10 micrometres")
    sources = [ROOT / name for name in (Path(__file__).name, "config.py", "main.py", "nav.py",
        "nav_ub4_9.py", "nav_ub4_9_release.py", "nav_ub4_9_r3.py", "task_search_ub4_9_r2.py")]
    inputs = [FORMAL / "protocol.json"] + [FORMAL / "cases" / f"truth_assisted_04_{version}{suffix}"
        for version in ("r2", "r4") for suffix in (".json", ".log", ".result.json")]
    source_sha = {path.relative_to(ROOT).as_posix(): sha(path) for path in sources}
    data_sha = {path.relative_to(ROOT).as_posix(): sha(path) for path in inputs}
    protocol = read(FORMAL / "protocol.json")
    reports = {version: read(FORMAL / "cases" / f"truth_assisted_04_{version}.json") for version in ("r2", "r4")}
    records = {version: read(FORMAL / "cases" / f"truth_assisted_04_{version}.result.json") for version in reports}
    sessions = {version: next(session for session in report["ub4_r2_task_search"]["sessions"]
                 if session["selected_color"] == "red") for version, report in reports.items()}
    red = {version: next(trial for trial in report["trials"] if trial["target_color"] == "red")
           for version, report in reports.items()}
    goal = tuple(red["r4"]["mission_plan"]["pick_spot"])
    execution = {version: next(row for row in report["planning"]["records"]
        if tuple(row["goal_xy"]) == goal and row["path_found"]) for version, report in reports.items()}
    failures = {version: [row for row in report["planning"]["records"]
        if tuple(row["goal_xy"]) == goal and not row["path_found"]] for version, report in reports.items()}
    start = tuple(failures["r4"][0]["start_xy"])
    config = constants()
    geometry = Geometry(config, sessions["r4"]["observed_positions_xy_m"])
    rays = [geometry.old_ray(start, index * math.pi / 4.) for index in range(config["ESCAPE_RAYS"])]
    angle = 7. * math.pi / 8.  # Fixed 157.5-degree member of a 16-direction lattice; not a fitted new method.
    witnesses = {}
    for name, distance in (("first_2cm_exit", .02), ("later_5cm_sample", .05)):
        endpoint = tuple(start[k] + distance * (math.cos(angle), math.sin(angle))[k] for k in (0, 1))
        quantized = geometry.grid_point(endpoint)
        witnesses[name] = {"generating_angle_deg": math.degrees(angle), "distance_m": distance,
            "continuous_sample_xy_m": endpoint, "quantized_rest_first_point_xy_m": quantized,
            "continuous_sample_occupied_by": geometry.occupied_by(endpoint),
            "quantized_rest_point_occupied_by": geometry.occupied_by(quantized),
            "generating_ray_certificate": geometry.drawdown([start, endpoint], spacing),
            "actual_returned_direct_bridge": geometry.segment(start, quantized),
            "actual_returned_direct_bridge_certificate": geometry.drawdown([start, quantized], spacing),
            "continuous_ray_then_quantized_connector": [geometry.segment(start, endpoint), geometry.segment(endpoint, quantized)],
            "continuous_ray_then_quantized_connector_certificate": geometry.drawdown([start, endpoint, quantized], spacing)}
    q = witnesses["later_5cm_sample"]["quantized_rest_first_point_xy_m"]
    # A constructed geometry-only connection. Insert the orthogonal waypoint
    # (-.54,-.04): the tempting diagonal to (-.54,-.06) would cut a blocked
    # adjacent cell (-.56,-.06). These are not returned/executed A* waypoints.
    rest = [q, (-.58, -.02), (-.56, -.04), (-.54, -.04), (-.54, -.06), goal]
    rest_segments = [geometry.segment(a, b) for a, b in zip(rest, rest[1:])]
    summaries = {}
    for version, report in reports.items():
        summaries[version] = {"seed": report["seed"], "formal_passed": records[version]["passed"],
            "task_complete": records[version]["task_complete"], "successes": report["summary"]["successes"],
            "trials": report["summary"]["trials"], "red_attempt_count": red[version]["attempt_count"],
            "red_failure_code": red[version]["failure_code"],
            "selected_parking_xy_m": goal, "initial_execution_start_xy_m": execution[version]["start_xy"],
            "initial_execution_route_mechanics_rejections": execution[version].get("mechanics_rejections"),
            "initial_execution_route_mechanics_feasible": execution[version]["route_mechanics"]["feasible"],
            "initial_execution_route_max_safety_utilization": execution[version]["route_mechanics"]["max_safety_utilization"],
            "failed_replanning_starts_xy_m": [row["start_xy"] for row in failures[version]],
            "initial_task_search_work": sessions[version]["work"],
            "original_final_failure_recovery": red[version].get("final_failure_recovery")}
    first = witnesses["first_2cm_exit"]
    later = witnesses["later_5cm_sample"]
    checks = {
        "both_registered_methods_really_completed_2_of_3": all(row["successes"] == 2 and row["trials"] == 3 and not row["formal_passed"] for row in summaries.values()),
        "both_red_targets_used_two_attempts_with_navigation_failure": all(row["red_attempt_count"] == 2 and row["red_failure_code"] == "navigation.pick.no_reachable_parking" for row in summaries.values()),
        "same_full_pre_red_physical_snapshot": sessions["r2"]["initial_state"] == sessions["r4"]["initial_state"],
        "same_observation_and_selected_action": sessions["r2"]["observed_positions_xy_m"] == sessions["r4"]["observed_positions_xy_m"] and sessions["r2"]["selected_action"] == sessions["r4"]["selected_action"],
        "task_and_initial_execution_start_match_exactly": all(tuple(sessions[version]["initial_state"]["chassis_xyz_m"][:2]) == tuple(execution[version]["start_xy"]) for version in reports),
        "same_actual_failure_continuous_start": tuple(failures["r2"][0]["start_xy"]) == start,
        "first_execution_route_accepted_without_mechanics_rejections": all(row["initial_execution_route_mechanics_rejections"] == 0 and row["initial_execution_route_mechanics_feasible"] for row in summaries.values()),
        "both_fine_and_coarse_start_are_occupied_not_fine_free_coarse_alias": bool(geometry.occupied_by(start)) and bool(geometry.occupied_by(geometry.grid_point(start, .04))),
        "start_entity_proxy_clearance_exceeds_12mm": geometry.clearance(start) >= .012,
        "all_original_eight_rays_reject_before_any_exit_or_rest_planning": all(row["result"] == "original_clearance_guard_rejects_before_exit" for row in rays),
        "2cm_actual_quantized_bridge_must_be_rejected": first["actual_returned_direct_bridge_certificate"]["violates_unchanged_gate_already_at_samples"],
        "5cm_generating_ray_satisfies_original_continuous_2mm_gate": later["generating_ray_certificate"]["satisfies_continuous_unchanged_gate"],
        "5cm_actual_direct_quantized_bridge_satisfies_original_continuous_2mm_gate": later["actual_returned_direct_bridge_certificate"]["satisfies_continuous_unchanged_gate"],
        "5cm_direct_bridge_absolute_minimum_exceeds_12mm_and_original_minus5mm": later["actual_returned_direct_bridge"]["analytic_minimum_clearance_m"] >= max(.012, config["ESCAPE_ABSOLUTE_MIN"]),
        "5cm_ray_then_connector_is_different_and_must_not_be_substituted": later["continuous_ray_then_quantized_connector_certificate"]["violates_unchanged_gate_already_at_samples"],
        "constructed_rest_waypoints_free_in_frozen_map_arithmetic": all(not geometry.occupied_by(point) for point in rest),
        "constructed_rest_segments_keep_40mm_entity_proxy_margin": all(row["analytic_minimum_clearance_m"] >= config["OBS_INFLATE"] for row in rest_segments),
        "relevant_frozen_source_hashes_match_original_protocol": all(name not in protocol["source_sha256"] or protocol["source_sha256"][name] == digest for name, digest in source_sha.items()),
        "all_original_sources_and_data_unchanged_by_analysis": all(sha(ROOT / name) == digest for name, digest in {**source_sha, **data_sha}.items()),
    }
    result = {"role": "post_opening_observed_formal_failure_attribution_development_not_new_holdout",
        "analysis_checks_passed": all(checks.values()), "checks": checks,
        "original_R4_protocol_sha256": sha(FORMAL / "protocol.json"), "original_R4_protocol_role": protocol["role"],
        "original_formal_outcomes_preserved": True, "source_sha256": source_sha, "data_sha256": data_sha,
        "registered_case_results": summaries, "geometry_config_and_extracted_original_gates": config,
        "stopped_start": {"continuous_xy_m": start, "fine_20mm_xy_m": geometry.grid_point(start),
            "coarse_40mm_xy_m": geometry.grid_point(start, .04), "occupied_by": geometry.occupied_by(start),
            "per_obstacle_entity_proxy_clearance_m": geometry.clearances(start),
            "distance_to_selected_parking_m": math.dist(start, goal),
            "quantization_is_not_primary_cause": "The continuous point itself lies in static_1's axis-aligned conservative padding; both fine and coarse representations are occupied."},
        "original_eight_ray_formula_replay": rays, "algebraic_witnesses_not_new_candidate": witnesses,
        "constructed_connection_not_executed_Astar": {"waypoints_xy_m": rest, "segments": rest_segments,
            "extra_orthogonal_waypoint_avoids_diagonal_corner_cut": [-.54, -.04],
            "forbidden_adjacent_cell_for_shortcut": {"xy_m": [-.56, -.06], "occupied_by": geometry.occupied_by((-.56, -.06))},
            "no_Astar_or_route_mechanics_evaluated": True},
        "collision_boundaries": {"actual_block_circumradius_m": math.sqrt(2.) * config["BLOCK_HALF"],
            "physical_block_proxy_radius_m": min(config["BLOCK_PLANNING_RADIUS"], config["PHYSICAL_BLOCK_RADIUS_CAP"]),
            "planning_block_protection_radius_m": config["BLOCK_PLANNING_RADIUS"],
            "additional_planning_margin_m": config["OBS_INFLATE"],
            "robot_bound_radius_m": config["ROBOT_RADIUS"], "static_rectangles_all_included": True},
        "attribution": "Tracking ended in conservative rectangular corner padding; the old eight-direction monotone-clearance escape sampler misses a geometry-only exit. No evidence of a new R4 cache/RGB defect or initial planning/execution pose mismatch.",
        "diagnostic_caveat": "Failed early-return plans retain old last_plan_info fields: path_found=false and new start do not turn inherited accepted/route_mechanics fields into fresh successful assessments. First successful-route metrics above are scoped accordingly.",
        "remaining_gaps": ["No complete executed path/waypoint/yaw/qpos trajectory at the stop is stored, so no exact control-error attribution or complete physical checkpoint is claimed.",
            "A future fixed finer-direction and bridge-certified escape would require a new development implementation, complete original mechanics/response/speed gates and physical regressions.",
            "Merely adding 157.5 degrees and accepting the first free cell is insufficient: its actual quantized bridge fails the original 2mm gate.",
            "Do not execute the continuous generating sample then quantized point as though it were the certified direct bridge.",
            "No current formal seed, outcome, safety threshold, work budget or frozen core is changed; no current formal pass or future physical success is promised."],
        "simulation_or_mechanics_executed": False, "planner_executed": False,
        "new_candidate_created": False, "new_seed_sampled": False, "physics_certificate": False}
    markdown = render_markdown(result, json_path)
    output_root.mkdir(parents=True, exist_ok=True)
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    with md_path.open("x", encoding="utf-8") as stream:
        stream.write(markdown)
    return result, json_path, md_path


def render_markdown(result, json_path):
    first = result["algebraic_witnesses_not_new_candidate"]["first_2cm_exit"]
    later = result["algebraic_witnesses_not_new_candidate"]["later_5cm_sample"]
    stop = result["stopped_start"]
    bridge = later["actual_returned_direct_bridge_certificate"]
    return f"""# 已观察正式案例04：导航角区失败归因（只读开发分析）

本文件不是新增测试或候选验收。原R4封存协议与两版原始2/3结果保持不变；本次只读取已有数据和冻结源码，以标准库进行几何代数计算，没有运行A*、力学评估或物理仿真，没有抽取新种子。机器可读数值、检查、源码及数据SHA见[JSON]({json_path.as_posix()})。

## 1. 原始结果与直接事实

seed 1952525032：R2与R4均2/3，红色均两次navigation.pick.no_reachable_parking。红色选择前完整qpos/qvel/ctrl/time快照、观测、选择动作相同；任务选择起点与首次执行规划起点完全一致。首条执行路线已通过，力学拒绝数0，最大安全利用率约0.60665；不能据此把后续导航失败解释为力学越界。

实际停止点为{tuple(stop['continuous_xy_m'])}，距离停车点{stop['distance_to_selected_parking_m'] * 1000:.6f} mm。20 mm格中心为{tuple(stop['fine_20mm_xy_m'])}，40 mm中心为{tuple(stop['coarse_40mm_xy_m'])}，均被static_1占用。实际连续点本身也处在该矩形的保守角区，所以不是“fine自由、coarse占用”的原别名条件。

static_1中心(-0.15,0.45)、半宽(0.07,0.12)，加机器人界圆0.30 m及额外0.04 m后的轴对齐规划保护范围约[-0.56,0.26]×[-0.01,0.91]。停止点实体代理净空最小值{min(stop['per_obstacle_entity_proxy_clearance_m'].values()) * 1000:.6f} mm（红块），对该静态障碍的净空{stop['per_obstacle_entity_proxy_clearance_m']['static_1'] * 1000:.6f} mm；不是实体碰撞证据。

## 2. 旧恢复为何没找到出口

fine被占用仍会进入父规划器已有_escape_blocked_start，并非alias前置条件完全挡住恢复。按原8个45°方向、1 cm采样、40 cm最大范围及“历史最大净空最多回撤2 mm”的公式复核，8个方向全部在出圈前被原净空门截断。最近障碍在红/蓝物块之间切换，因此有足够绝对净空不等于8条离散射线中必有单调出口。

这明确指向导航恢复方向离散和桥接完备性，而不是新R4的缓存或RGB恢复差异。完整中间轨迹未保存，仍不能断言某个精确控制误差是唯一成因。

## 3. 不能将2 cm样点直接当作修复

固定16方向格中的157.5°方向，2 cm连续样点映射至(-0.56,0.02)。生成射线本身合格，但旧helper实际返回的是起点到量化rest首点的直接bridge；该bridge离散样点已显示历史净空回撤{first['actual_returned_direct_bridge_certificate']['sampled_drawdown_lower_bound_m'] * 1000:.6f} mm，超过原2 mm门，必须拒绝。只增加方向而忽略实际桥接不够。

## 4. 严格保留原门的几何候选存在性

同一157.5°方向继续至5 cm，量化rest首点Q=(-0.58,0.02)。生成射线的连续回撤上界{later['generating_ray_certificate']['continuous_drawdown_upper_bound_m'] * 1000:.6f} mm；实际返回的直接A→Q桥接解析最小实体代理净空{later['actual_returned_direct_bridge']['analytic_minimum_clearance_m'] * 1000:.6f} mm，连续历史回撤保守上界{bridge['continuous_drawdown_upper_bound_m'] * 1000:.6f} mm，保持原2 mm门，也远高原−5 mm及现有执行12 mm绝对净空门。

每个静态矩形使用线段到AABB距离的分段二次函数精确最小值；每个动态物块使用中心到线段投影精确最小值，再扣除原机器人/物块保护半径。全部6个碰撞体分别列在JSON，未删额外40 mm规划距或保护圈。

回撤证明不是只看两个端点：净空是若干1-Lipschitz距离函数的最小值，仍为1-Lipschitz；采用不大于10微米的弧长网格。任意前后连续点对应有序floor/ceil网格点，两项误差各不超过h，所以连续回撤≤采样前缀回撤+2h。该上界是几何证明，不是物理跟踪证书。

若改走“起点→连续5 cm样点E→Q”，全前缀回撤采样下界为{later['continuous_ray_then_quantized_connector_certificate']['sampled_drawdown_lower_bound_m'] * 1000:.6f} mm，仍超过2 mm，不能与已认证的直接A→Q混用。

## 5. 构造连接与剩余验证

纯几何构造Q→(-0.58,-0.02)→(-0.56,-0.04)→(-0.54,-0.04)→(-0.54,-0.06)→原停车点，各段解析最小实体代理净空均不少于{min(row['analytic_minimum_clearance_m'] for row in result['constructed_connection_not_executed_Astar']['segments']) * 1000:.6f} mm，保留40 mm额外规划距。中间正交点不可省成直接对角线：邻格(-0.56,-0.06)受红块保护圈占用，原A*禁止对角擦角。

这些点不是运行得到的A*路径，也未通过实际姿态下完整力学/速度搜索，更未执行。后续若授权新导航候选，应采用固定方向细化、检验真正返回的bridge、首自由格桥接不合格时在原距离界内继续采样，并逐项保留原净空、全碰撞体、力学、响应、速度档和物理步保护；不能为这个已观察种子放宽门。当前候选与正式协议不作任何修改，不承诺原封存变成通过。

另一个诊断缺口是blocked-start早返回时last_plan_info可能保留上一成功规划的accepted/route_mechanics字段。失败必须结合path_found=false及新起点解读，不能把旧字段当新失败动作也通过力学。后续可单独补诊断初始化，原始记录仍应保留。

分析检查通过：{result['analysis_checks_passed']}；这不改变原正式任务失败。完整来源/数据SHA与逐段数值保存在JSON。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path,
        default=ROOT / "output/research/ub4_r4/development")
    parser.add_argument("--mesh-spacing-m", type=float, default=.00001)
    args = parser.parse_args()
    output = args.output_root.resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        parser.error("Output root must be a new diagnosis location inside the workspace")
    result, json_path, md_path = run(output, args.mesh_spacing_m)
    print(json.dumps({"analysis_checks_passed": result["analysis_checks_passed"],
        "checks": result["checks"], "json": str(json_path), "markdown": str(md_path),
        "physics_executed": False, "original_formal_results_changed": False}, ensure_ascii=True))
    if not result["analysis_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
