"""移动机械臂的简化轮载与运动原语力学模型。

该模块只做可解释的低阶预测：静态部分由悬架变形兼容关系和整车平衡
共同求解；动态部分使用等效ZMP、摩擦需求和悬架行程筛选运动原语。
模型参数必须用MuJoCo或实物标定，不能替代高保真接触仿真。
"""
from dataclasses import dataclass, replace
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np


WHEEL_ORDER = ("fl", "fr", "rl", "rr")

# 2 ms当前模型、0.15--0.55 rad/s指令区间的死区—线性拟合。相比单一
# 过原点增益，该模型把约0.10 rad/s的静摩擦死区显式分离，三组标定的
# RMSE由约0.02 rad/s降到0.0014 rad/s以内。
TURN_RESPONSE_CALIBRATION = {
    "empty_tucked": {"slope": 0.545356122185965,
                     "deadzone_rps": 0.110774659457888},
    "empty_extended": {"slope": 0.614877874498200,
                       "deadzone_rps": 0.099822133456186},
    "loaded_extended": {"slope": 0.631227458668736,
                        "deadzone_rps": 0.100862733081363},
}


def calibrated_turn_response(payload_mass_kg: float,
                             arm_extension_ratio: float):
    """按载荷和臂伸距插值返回``(斜率, 指令死区)``。

    三条冻结曲线分别对应空载收拢、空载前伸和0.05 kg带载前伸。
    尚无独立“带载收拢”标定，因此载荷修正随伸距逐渐启用；这避免把
    前伸工况的响应系数无条件套到空载或收拢路线。
    """
    extension = float(np.clip(arm_extension_ratio, 0.0, 1.0))
    payload = float(np.clip(payload_mass_kg / 0.05, 0.0, 1.0))
    tucked = TURN_RESPONSE_CALIBRATION["empty_tucked"]
    empty_extended = TURN_RESPONSE_CALIBRATION["empty_extended"]
    loaded_extended = TURN_RESPONSE_CALIBRATION["loaded_extended"]
    slope = (tucked["slope"] + extension *
             (empty_extended["slope"] - tucked["slope"]) +
             payload * extension *
             (loaded_extended["slope"] - empty_extended["slope"]))
    deadzone = (tucked["deadzone_rps"] + extension *
                (empty_extended["deadzone_rps"] - tucked["deadzone_rps"]) +
                payload * extension *
                (loaded_extended["deadzone_rps"] -
                 empty_extended["deadzone_rps"]))
    return float(slope), float(deadzone)


def _array_by_wheel(values, default=0.0):
    if isinstance(values, Mapping):
        return np.asarray([values.get(w, default) for w in WHEEL_ORDER], dtype=float)
    data = np.asarray(values, dtype=float)
    if data.ndim == 0:
        data = np.full(4, float(data))
    if data.shape != (4,):
        raise ValueError("四轮参数必须是标量、四元素序列或按轮名给出的字典")
    return data


def _wheel_dict(values):
    return {wheel: float(value) for wheel, value in zip(WHEEL_ORDER, values)}


@dataclass(frozen=True)
class StaticLoadResult:
    wheel_load_n: Dict[str, float]
    suspension_deflection_m: Dict[str, float]
    active_contacts: Tuple[str, ...]
    total_force_residual: float
    normalized_moment_residual: float
    min_load_fraction: float
    support_margin_m: float
    feasible: bool

    def as_dict(self):
        return {
            "wheel_load_n": dict(self.wheel_load_n),
            "suspension_deflection_m": dict(self.suspension_deflection_m),
            "active_contacts": list(self.active_contacts),
            "total_force_residual": float(self.total_force_residual),
            "normalized_moment_residual": float(self.normalized_moment_residual),
            "min_load_fraction": float(self.min_load_fraction),
            "support_margin_m": float(self.support_margin_m),
            "feasible": bool(self.feasible),
        }


def solve_static_wheel_loads(total_mass_kg: float, com_xy_m: Sequence[float],
                             wheel_xy_m: Sequence[Sequence[float]],
                             stiffness_npm=4000.0, unsprung_mass_kg=0.0,
                             preload_n=0.0, ground_height_m=0.0,
                             gravity_mps2: float = 9.81,
                             negative_tolerance_n: float = 1e-7) -> StaticLoadResult:
    """由悬架兼容和平衡方程求四轮法向载荷。

    兼容关系为 ``delta_i = delta0 + cx*x_i + cy*y_i - h_i``。
    若某轮得到负载，则把该轮移出有效接触集合并重新求解；剩余接触少于
    三个或平衡残差过大时判为不可行，而不是把负载直接截为零。
    """
    mass = float(total_mass_kg)
    if mass <= 0.0:
        raise ValueError("整车质量必须大于0")
    com = np.asarray(com_xy_m, dtype=float)
    wheel_xy = np.asarray(wheel_xy_m, dtype=float)
    if com.shape != (2,) or wheel_xy.shape != (4, 2):
        raise ValueError("com_xy_m应为2元素，wheel_xy_m应为4×2")
    stiffness = _array_by_wheel(stiffness_npm)
    unsprung = _array_by_wheel(unsprung_mass_kg)
    preload = _array_by_wheel(preload_n)
    ground = _array_by_wheel(ground_height_m)
    if np.any(stiffness <= 0.0):
        raise ValueError("悬架刚度必须大于0")

    weight = mass * float(gravity_mps2)
    target = np.asarray([weight, weight * com[0], weight * com[1]], dtype=float)
    active = list(range(4))
    forces = np.zeros(4, dtype=float)
    deflection = np.zeros(4, dtype=float)
    solved = False

    while len(active) >= 3:
        xy = wheel_xy[active]
        k = stiffness[active]
        base = preload[active] + unsprung[active] * gravity_mps2
        heights = ground[active]
        compatibility = np.column_stack((np.ones(len(active)), xy[:, 0], xy[:, 1]))
        equilibrium = np.vstack((np.ones(len(active)), xy[:, 0], xy[:, 1]))
        response = k[:, None] * compatibility
        constant = base - k * heights
        matrix = equilibrium @ response
        rhs = target - equilibrium @ constant
        try:
            generalized = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            generalized = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        active_forces = response @ generalized + constant
        worst = int(np.argmin(active_forces))
        if active_forces[worst] < -negative_tolerance_n:
            del active[worst]
            continue
        active_forces = np.maximum(active_forces, 0.0)
        forces[active] = active_forces
        deflection[active] = (active_forces - base) / k
        solved = True
        break

    residual = np.asarray([
        forces.sum() - target[0],
        np.dot(forces, wheel_xy[:, 0]) - target[1],
        np.dot(forces, wheel_xy[:, 1]) - target[2],
    ])
    force_residual = abs(float(residual[0])) / max(weight, 1e-12)
    moment_scale = weight * max(float(np.max(np.abs(wheel_xy))), 1e-6)
    moment_residual = float(np.linalg.norm(residual[1:]) / moment_scale)
    active_loads = forces[np.asarray(active, dtype=int)] if active else np.asarray([])
    min_fraction = (float(np.min(active_loads) / weight)
                    if len(active_loads) else 0.0)
    half_x = float(np.max(np.abs(wheel_xy[:, 0])))
    half_y = float(np.max(np.abs(wheel_xy[:, 1])))
    support_margin = min(half_x - abs(float(com[0])),
                         half_y - abs(float(com[1])))
    feasible = bool(solved and force_residual < 1e-6 and
                    moment_residual < 1e-6 and support_margin >= 0.0)
    return StaticLoadResult(
        wheel_load_n=_wheel_dict(forces),
        suspension_deflection_m=_wheel_dict(deflection),
        active_contacts=tuple(WHEEL_ORDER[i] for i in active) if solved else tuple(),
        total_force_residual=force_residual,
        normalized_moment_residual=moment_residual,
        min_load_fraction=min_fraction,
        support_margin_m=support_margin,
        feasible=feasible,
    )


@dataclass(frozen=True)
class PrimitiveAssessment:
    feasible: bool
    min_load_fraction: float
    conservative_min_load_fraction: float
    friction_utilization: float
    conservative_friction_utilization: float
    predicted_slip_mps: float
    conservative_predicted_slip_mps: float
    min_suspension_margin_m: float
    mechanical_work_proxy_j: float
    risk_cost: float
    duration_s: float
    commanded_turn_rate_rps: float
    achieved_turn_rate_rps: float
    safety_utilization: float
    safety_headroom: float
    active_constraint: str
    utilization_components: Dict[str, float]
    safety_exposure_s: float
    uncertainty_enabled: bool
    uncertainty_confidence: float
    uncertainty_margins: Dict[str, float]
    static: StaticLoadResult


@dataclass(frozen=True)
class MechanicsProfile:
    """给规划器使用的整车力学快照。"""

    total_mass_kg: float
    com_xyz_m: Tuple[float, float, float]
    wheel_xy_m: Tuple[Tuple[float, float], ...]
    stiffness_npm: Tuple[float, float, float, float]
    unsprung_mass_kg: Tuple[float, float, float, float]
    suspension_range_m: Tuple[Tuple[float, float], ...]
    friction_coefficient: float = 1.05
    min_load_fraction_limit: float = 0.025
    friction_utilization_limit: float = 0.90
    travel_margin_m: float = 0.001
    nominal_speed_mps: float = 0.18
    nominal_turn_rate_rps: float = 0.65
    # 旧版过原点增益仅保留用于复现已有结果；新预测使用下方死区—线性
    # 模型。默认值对应0.05 kg带载前伸，SimEnv会按实时状态覆盖。
    turn_response_gain: float = 0.4823947469554924
    turn_response_slope: float = 0.631227458668736
    turn_response_deadzone_rps: float = 0.100862733081363
    # 27工况在死区—线性横摆响应下重新最小二乘标定；旧常增益模型下的
    # 4.0717会因低估指令死区而系统性低估实际侧滑。
    slip_scale: float = 8.74572012355728
    slip_limit_mps: float = 0.10
    slip_uncertainty_mps: float = 0.020
    # U-B4使用27个冻结标定工况的单侧有限样本90%分位残差。正轮载残差
    # 定义为“预测值-实测值”，正滑移残差定义为“实测值-预测值”。直行与
    # 原地转向分别标定，避免把原地转向的模型误差错误施加到直行原语。
    uncertainty_enabled: bool = False
    uncertainty_confidence: float = 0.90
    # 2026-10-08：按死区—线性横摆响应和重标定侧滑尺度重新计算
    # （单侧有限样本分位界）。
    forward_load_margin_fraction: float = 0.0
    pivot_load_margin_fraction: float = 0.04805269998924902
    forward_slip_margin_mps: float = 3.915093113933777e-06
    pivot_slip_margin_mps: float = 0.02957073117823185
    # 压力开发集只用于拟合“离开平地mu=1.05标定域后”的余量增长率；
    # 独立边界测试不参与下列系数选择。域内shift=0，因而不牺牲正常任务速度。
    forward_domain_shift_slip_gain_mps: float = 0.003388871306284504
    pivot_domain_shift_slip_gain_mps: float = 0.0
    forward_domain_shift_load_gain_fraction: float = 0.0
    pivot_domain_shift_load_gain_fraction: float = 0.3381154076691593
    # 当前MJCF轮胎横向有效摩擦系数为0.55；域偏移必须相对同一标定地面定义。
    calibration_friction_reference: float = 0.55
    friction_shift_scale: float = 0.50
    slope_shift_scale_rad: float = 0.15009831567151233  # 8.6 deg
    friction_coefficient_margin: float = 0.05
    yaw_load_drop_per_rps2: float = 0.18585134266538747
    forward_load_drop_per_mps: float = 0.5274129459461514
    gravity_mps2: float = 9.81
    terrain_slope_xy_rad: Tuple[float, float] = (0.0, 0.0)

    @property
    def signature(self):
        return tuple(round(v, 5) for v in (
            self.total_mass_kg, *self.com_xyz_m, self.friction_coefficient,
            self.min_load_fraction_limit, self.nominal_speed_mps,
            self.nominal_turn_rate_rps, self.turn_response_gain,
            self.turn_response_slope, self.turn_response_deadzone_rps,
            self.slip_scale, self.slip_limit_mps,
            self.slip_uncertainty_mps, self.yaw_load_drop_per_rps2,
            self.forward_load_drop_per_mps,
            float(self.uncertainty_enabled), self.uncertainty_confidence,
            self.forward_load_margin_fraction, self.pivot_load_margin_fraction,
            self.forward_slip_margin_mps, self.pivot_slip_margin_mps,
            self.forward_domain_shift_slip_gain_mps,
            self.pivot_domain_shift_slip_gain_mps,
            self.forward_domain_shift_load_gain_fraction,
            self.pivot_domain_shift_load_gain_fraction,
            self.calibration_friction_reference, self.friction_shift_scale,
            self.slope_shift_scale_rad,
            self.friction_coefficient_margin,
            *self.terrain_slope_xy_rad))

    def static_loads(self, com_xy_m: Optional[Sequence[float]] = None):
        xy = self.com_xyz_m[:2] if com_xy_m is None else com_xy_m
        slope = np.asarray(self.terrain_slope_xy_rad, dtype=float)
        slope_magnitude = float(np.linalg.norm(slope))
        # 在与坡面固连的坐标系中，重力切向分量使法向合力作用点向下坡
        # 偏移 h*tan(theta)，法向总载荷为 mg*cos(theta)。
        effective_xy = np.asarray(xy, dtype=float) + float(self.com_xyz_m[2]) * np.tan(slope)
        return solve_static_wheel_loads(
            self.total_mass_kg, effective_xy, self.wheel_xy_m,
            stiffness_npm=self.stiffness_npm,
            unsprung_mass_kg=self.unsprung_mass_kg,
            gravity_mps2=self.gravity_mps2 * np.cos(slope_magnitude))

    def achieved_turn_rate(self, command_rps: Optional[float] = None) -> float:
        """由标定曲线预测稳态实际横摆角速度的绝对值。"""
        command = (self.nominal_turn_rate_rps if command_rps is None else
                   abs(float(command_rps)))
        return float(self.turn_response_slope * max(
            0.0, command - self.turn_response_deadzone_rps))

    def assess_primitive(self, distance_m: float, delta_yaw_rad: float,
                         pivot: bool = False) -> PrimitiveAssessment:
        distance = max(0.0, float(distance_m))
        delta_yaw = float(delta_yaw_rad)
        speed = 0.0 if pivot else self.nominal_speed_mps
        if pivot:
            commanded_turn_rate = abs(self.nominal_turn_rate_rps)
            achieved_turn_rate = max(self.achieved_turn_rate(commanded_turn_rate),
                                     1e-6)
            duration = abs(delta_yaw) / achieved_turn_rate
            yaw_rate = np.sign(delta_yaw) * achieved_turn_rate
            yaw_accel = abs(yaw_rate) / 0.35
            longitudinal_accel = 0.0
            lateral_accel = 0.0
        else:
            commanded_turn_rate = 0.0
            duration = distance / max(speed, 1e-6)
            curvature = delta_yaw / max(distance, 0.05)
            yaw_rate = speed * curvature
            yaw_accel = abs(yaw_rate) / 0.35
            longitudinal_accel = min(0.35, speed / 0.55)
            lateral_accel = speed * yaw_rate
        # 定半径曲线虽不是原地旋转，仍受与转向标定相同的轮载/侧滑模型
        # 残差支配；仅在delta_yaw=0时使用直行余量。此前把所有非pivot
        # 原语都套用直行余量，会在独立曲线工况中系统性漏算转向不确定性。
        turning_motion = bool(pivot or abs(yaw_rate) > 1e-9)

        height = max(0.02, float(self.com_xyz_m[2]))
        effective_com = (
            self.com_xyz_m[0] - height * longitudinal_accel / self.gravity_mps2,
            self.com_xyz_m[1] - height * lateral_accel / self.gravity_mps2,
        )
        slope = np.asarray(self.terrain_slope_xy_rad, dtype=float)
        static = self.static_loads(effective_com)
        dynamic_min_load_fraction = max(
            0.0, static.min_load_fraction -
            self.yaw_load_drop_per_rps2 * yaw_rate * yaw_rate -
            (0.0 if pivot else self.forward_load_drop_per_mps * speed))
        if self.uncertainty_enabled:
            friction_shift = (
                abs(self.friction_coefficient - self.calibration_friction_reference) /
                max(self.friction_shift_scale, 1e-9))
            slope_shift = (float(np.linalg.norm(slope)) /
                           max(self.slope_shift_scale_rad, 1e-9))
            domain_shift = max(friction_shift, slope_shift)
            base_load_margin = (self.pivot_load_margin_fraction if turning_motion else
                                self.forward_load_margin_fraction)
            load_shift_gain = (self.pivot_domain_shift_load_gain_fraction
                               if turning_motion else
                               self.forward_domain_shift_load_gain_fraction)
            # 摩擦系数影响牵引/滑移；轮载外推误差只随坡度域偏移增长。
            load_margin = base_load_margin + load_shift_gain * slope_shift
        else:
            domain_shift = 0.0
            slope_shift = 0.0
            load_margin = 0.0
        conservative_min_load_fraction = max(
            0.0, dynamic_min_load_fraction - load_margin)
        loads = np.asarray([static.wheel_load_n[w] for w in WHEEL_ORDER])
        weight = self.total_mass_kg * self.gravity_mps2

        wheel_xy = np.asarray(self.wheel_xy_m)
        radius = max(float(np.mean(np.linalg.norm(wheel_xy, axis=1))), 0.05)
        half_x = float(np.max(np.abs(wheel_xy[:, 0])))
        half_y = float(np.max(np.abs(wheel_xy[:, 1])))
        inertia_z = self.total_mass_kg * (half_x ** 2 + half_y ** 2) / 3.0
        gravity_tangent = self.gravity_mps2 * np.sin(slope)
        translational = self.total_mass_kg * np.hypot(
            longitudinal_accel - gravity_tangent[0],
            lateral_accel - gravity_tangent[1])
        rotational = inertia_z * yaw_accel / radius
        friction_capacity = max(
            self.friction_coefficient * weight * np.cos(float(np.linalg.norm(slope))),
            1e-9)
        friction_utilization = float((translational + rotational) / friction_capacity)
        conservative_mu = max(
            0.05, self.friction_coefficient -
            (self.friction_coefficient_margin if self.uncertainty_enabled else 0.0))
        conservative_friction_capacity = max(
            conservative_mu * weight * np.cos(float(np.linalg.norm(slope))), 1e-9)
        conservative_friction_utilization = float(
            (translational + rotational) / conservative_friction_capacity)
        scrub_speed = abs(yaw_rate) * half_y
        predicted_slip = float(self.slip_scale * scrub_speed *
                               (0.15 + 0.85 * friction_utilization))
        if self.uncertainty_enabled:
            base_slip_margin = (self.pivot_slip_margin_mps if turning_motion else
                                self.forward_slip_margin_mps)
            shift_gain = (self.pivot_domain_shift_slip_gain_mps
                          if turning_motion else
                          self.forward_domain_shift_slip_gain_mps)
            slip_margin = base_slip_margin + shift_gain * domain_shift
        else:
            # 保留旧B4的固定余量，使既有180次实验能够严格复现。
            slip_margin = self.slip_uncertainty_mps
        conservative_slip = float(predicted_slip + slip_margin)

        ranges = np.asarray(self.suspension_range_m, dtype=float)
        deflections = np.asarray([static.suspension_deflection_m[w]
                                  for w in WHEEL_ORDER])
        lower_margin = deflections - ranges[:, 0]
        upper_margin = ranges[:, 1] - deflections
        suspension_margin = float(np.min(np.minimum(lower_margin, upper_margin)))

        # 约束利用率 rho_j 统一采用“达到限制时等于1”的无量纲定义。
        # rho=max(rho_j) 是可直接解释的安全指标：rho<=1 可行，1-rho 为
        # 归一化安全余量；active_constraint 指明是哪条约束最接近失效。
        center = 0.5 * (ranges[:, 0] + ranges[:, 1])
        usable_down = np.maximum(center - ranges[:, 0] - self.travel_margin_m, 1e-9)
        usable_up = np.maximum(ranges[:, 1] - center - self.travel_margin_m, 1e-9)
        travel_util_each = np.where(
            deflections >= center,
            (deflections - center) / usable_up,
            (center - deflections) / usable_down,
        )
        components = {
            "wheel_load": float(self.min_load_fraction_limit /
                                 max(conservative_min_load_fraction, 1e-9)),
            "friction": float(conservative_friction_utilization /
                               max(self.friction_utilization_limit, 1e-9)),
            "slip": float(conservative_slip / max(self.slip_limit_mps, 1e-9)),
            "suspension_travel": float(max(0.0, np.max(travel_util_each))),
        }
        active_constraint = max(components, key=components.get)
        safety_utilization = float(components[active_constraint])
        safety_headroom = float(1.0 - safety_utilization)
        safety_exposure = float(duration * safety_utilization ** 2)
        feasible = bool(static.feasible and safety_utilization <= 1.0 + 1e-12)

        traction_force = translational + 0.015 * weight
        work_proxy = float(traction_force * distance + inertia_z * abs(yaw_rate * delta_yaw))
        # 把安全暴露时间换算成等效行驶距离，再加入机械功代理。这里不再把
        # 四种风险用任意权重相加；硬约束和主导失效模式均由rho直接给出。
        risk_cost = float(self.nominal_speed_mps * safety_exposure +
                          0.002 * work_proxy)
        return PrimitiveAssessment(
            feasible=feasible,
            min_load_fraction=dynamic_min_load_fraction,
            conservative_min_load_fraction=conservative_min_load_fraction,
            friction_utilization=friction_utilization,
            conservative_friction_utilization=conservative_friction_utilization,
            predicted_slip_mps=predicted_slip,
            conservative_predicted_slip_mps=conservative_slip,
            min_suspension_margin_m=suspension_margin,
            mechanical_work_proxy_j=work_proxy,
            risk_cost=risk_cost,
            duration_s=float(duration),
            commanded_turn_rate_rps=float(commanded_turn_rate),
            achieved_turn_rate_rps=float(abs(yaw_rate)),
            safety_utilization=safety_utilization,
            safety_headroom=safety_headroom,
            active_constraint=active_constraint,
            utilization_components=components,
            safety_exposure_s=safety_exposure,
            uncertainty_enabled=bool(self.uncertainty_enabled),
            uncertainty_confidence=float(self.uncertainty_confidence),
            uncertainty_margins={
                "load_fraction": float(load_margin),
                "slip_mps": float(slip_margin),
                "domain_shift": float(domain_shift if self.uncertainty_enabled else 0.0),
                "load_domain_shift": float(
                    slope_shift if self.uncertainty_enabled else 0.0),
                "friction_coefficient": float(
                    self.friction_coefficient_margin if self.uncertainty_enabled else 0.0),
            },
            static=static,
        )

    def fastest_feasible_primitive(self, distance_m: float, delta_yaw_rad: float,
                                   pivot: bool = False,
                                   speed_scales=(1.0, 0.85, 0.70, 0.55, 0.40)):
        """返回满足当前约束的最快速度档及其原语评估。

        减速同时作用于直行速度和转向角速度，保证规划预测与执行器限速使用
        同一比例。若所有档位均不可行，返回最低速档的评估供诊断。
        """
        last = None
        for scale in speed_scales:
            scaled = replace(
                self,
                nominal_speed_mps=self.nominal_speed_mps * float(scale),
                nominal_turn_rate_rps=self.nominal_turn_rate_rps * float(scale),
            )
            last = scaled.assess_primitive(distance_m, delta_yaw_rad, pivot=pivot)
            if last.feasible:
                return float(scale), last
        return float(speed_scales[-1]), last

    def assess_route(self, path: Iterable[Sequence[float]], start_yaw: float):
        points = np.asarray(list(path), dtype=float)
        if len(points) < 2:
            return {"feasible": True, "risk_cost": 0.0,
                    "mechanical_work_proxy_j": 0.0,
                    "safety_exposure_s": 0.0,
                    "max_safety_utilization": 0.0,
                    "min_safety_headroom": 1.0,
                    "active_constraint": None,
                    "max_utilization_components": {
                        "wheel_load": 0.0, "friction": 0.0,
                        "slip": 0.0, "suspension_travel": 0.0},
                    "min_load_fraction": self.static_loads().min_load_fraction,
                    "min_conservative_load_fraction": self.static_loads().min_load_fraction,
                    "max_friction_utilization": 0.0,
                    "max_predicted_slip_mps": 0.0,
                    "max_conservative_predicted_slip_mps": 0.0,
                    "min_suspension_margin_m": float("inf")}
        heading = float(start_yaw)
        results = []
        for a, b in zip(points, points[1:]):
            delta = b - a
            distance = float(np.linalg.norm(delta))
            if distance < 1e-9:
                continue
            next_heading = float(np.arctan2(delta[1], delta[0]))
            turn = float((next_heading - heading + np.pi) % (2.0 * np.pi) - np.pi)
            if abs(turn) > 1e-3:
                results.append(self.assess_primitive(0.0, turn, pivot=True))
            results.append(self.assess_primitive(distance, 0.0, pivot=False))
            heading = next_heading
        component_names = ("wheel_load", "friction", "slip", "suspension_travel")
        max_components = {
            name: float(max(r.utilization_components[name] for r in results))
            for name in component_names
        }
        worst = max(results, key=lambda r: r.safety_utilization)
        return {
            "feasible": all(r.feasible for r in results),
            "risk_cost": float(sum(r.risk_cost for r in results)),
            "mechanical_work_proxy_j": float(sum(r.mechanical_work_proxy_j for r in results)),
            "safety_exposure_s": float(sum(r.safety_exposure_s for r in results)),
            "max_safety_utilization": float(worst.safety_utilization),
            "min_safety_headroom": float(1.0 - worst.safety_utilization),
            "active_constraint": worst.active_constraint,
            "max_utilization_components": max_components,
            "min_load_fraction": float(min(r.min_load_fraction for r in results)),
            "min_conservative_load_fraction": float(
                min(r.conservative_min_load_fraction for r in results)),
            "max_friction_utilization": float(max(r.friction_utilization for r in results)),
            "max_conservative_friction_utilization": float(
                max(r.conservative_friction_utilization for r in results)),
            "max_predicted_slip_mps": float(max(r.predicted_slip_mps for r in results)),
            "max_conservative_predicted_slip_mps": float(max(
                r.conservative_predicted_slip_mps for r in results)),
            "min_suspension_margin_m": float(min(r.min_suspension_margin_m for r in results)),
        }
