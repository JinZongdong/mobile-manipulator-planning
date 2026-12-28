"""Observation and payload-event adapters for the post-freeze U-B4.7 entry.

The mixins are deliberately independent of the frozen class hierarchy.  The
entry point combines them with the exact U-B4.6 environment, perception and
controller classes that are active after importing the frozen stack.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from config import BLOCK_HALF, BLOCK_TOP, MIN_BLOB_AREA


class ObservationUnavailable(RuntimeError):
    """A control-critical observation was missing or below confidence."""


@dataclass(frozen=True)
class BlockObservation:
    color: str
    purpose: str
    source: str
    timestamp_s: float
    xy_m: tuple[float, float] | None
    confidence: float
    valid: bool
    detail: str


class ObservationPerceptionMixin:
    """Expose a timestamped observation API shared by planning and control."""

    latest_instance = None
    minimum_control_confidence = 0.35
    maximum_cached_control_age_s = 20.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.control_observations = []
        self.env.execution_observer = self
        type(self).latest_instance = self

    def observe_block(self, color: str, purpose: str) -> BlockObservation:
        now = float(self.env.data.time)
        if self.env.renderer is None:
            truth = np.asarray(self.env.block_pos(color), dtype=float)
            observation = BlockObservation(
                color=color,
                purpose=purpose,
                source="sim_truth_degraded_no_render",
                timestamp_s=now,
                xy_m=(float(truth[0]), float(truth[1])),
                confidence=1.0,
                valid=True,
                detail="no-render experiments explicitly use simulator truth",
            )
        else:
            located = self.locate(
                self.env.render(), color, plane_z=BLOCK_TOP)
            if located is None:
                observation = BlockObservation(
                    color=color,
                    purpose=purpose,
                    source="fixed_rgb",
                    timestamp_s=now,
                    xy_m=None,
                    confidence=0.0,
                    valid=False,
                    detail="target not detected after built-in reobservation",
                )
            else:
                x, y, area = located
                confidence = float(np.clip(
                    area / max(4.0 * MIN_BLOB_AREA, 1.0), 0.0, 1.0))
                observation = BlockObservation(
                    color=color,
                    purpose=purpose,
                    source="fixed_rgb",
                    timestamp_s=now,
                    xy_m=(float(x), float(y)),
                    confidence=confidence,
                    valid=bool(confidence >= self.minimum_control_confidence),
                    detail=f"segmented_area_px={float(area):.1f}",
                )
        self.control_observations.append(asdict(observation))
        return observation

    def reuse_observation(self, observation: BlockObservation,
                          purpose: str) -> BlockObservation:
        """Reuse a recent RGB observation only while the arm occludes the view."""
        now = float(self.env.data.time)
        age = max(0.0, now - float(observation.timestamp_s))
        confidence = float(observation.confidence * np.exp(
            -age / max(self.maximum_cached_control_age_s, 1e-9)))
        valid = bool(
            observation.valid and observation.xy_m is not None and
            age <= self.maximum_cached_control_age_s and
            confidence >= self.minimum_control_confidence)
        cached = BlockObservation(
            color=observation.color,
            purpose=purpose,
            source=f"{observation.source}_cached_after_active_reobserve",
            timestamp_s=now,
            xy_m=observation.xy_m if valid else None,
            confidence=confidence,
            valid=valid,
            detail=f"source_age_s={age:.3f}",
        )
        self.control_observations.append(asdict(cached))
        return cached

    def control_observation_summary(self) -> dict:
        rows = list(self.control_observations)
        by_source = {}
        for row in rows:
            by_source[row["source"]] = by_source.get(row["source"], 0) + 1
        valid = [row for row in rows if row["valid"]]
        return {
            "interface": "timestamped_block_observation_v1",
            "control_observation_count": len(rows),
            "valid_control_observation_count": len(valid),
            "invalid_control_observation_count": len(rows) - len(valid),
            "source_counts": dict(sorted(by_source.items())),
            "minimum_valid_confidence": min(
                (float(row["confidence"]) for row in valid), default=None),
            "truth_xy_used_in_rgb_control": any(
                row["source"] == "sim_truth_degraded_no_render"
                for row in rows) and self.env.renderer is not None,
            "records": rows,
        }


class _ObservedBlockEnvProxy:
    """Delegate simulation access but source block positions from observation."""

    def __init__(self, env, observer, purpose, fallback_observation=None):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_observer", observer)
        object.__setattr__(self, "_purpose", purpose)
        object.__setattr__(self, "_fallback_observation", fallback_observation)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        if name in {"_env", "_observer", "_purpose",
                    "_fallback_observation"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._env, name, value)

    def block_pos(self, color: str):
        observation = self._observer.observe_block(color, self._purpose)
        if (not observation.valid and self._fallback_observation is not None and
                self._fallback_observation.color == color):
            observation = self._observer.reuse_observation(
                self._fallback_observation, self._purpose)
        if not observation.valid or observation.xy_m is None:
            raise ObservationUnavailable(
                f"{color} observation invalid: {observation.detail}")
        # The coloured top face is projected onto the calibrated BLOCK_TOP
        # plane.  The controller needs the centre z only for log/sanity checks
        # before lift, so use the known block geometry instead of live truth.
        return np.asarray([
            observation.xy_m[0], observation.xy_m[1], BLOCK_HALF],
            dtype=float)


class ObservationControllerMixin:
    """Use the observation interface for near-grasp correction and aborts."""

    def move_tool(self, *args, **kwargs):
        result = super().move_tool(*args, **kwargs)
        request = getattr(self.env, "payload_abort_request", None)
        if request is not None:
            logger = kwargs.get("log")
            if logger is not None:
                logger("[payload-feedback] 检测到载荷失效，终止当前机械臂动作")
            return False
        return result

    def pick(self, target_xy, target_color, block_top_z, lift_z=None):
        observer = getattr(self.env, "execution_observer", None)
        if observer is None:
            return super().pick(
                target_xy, target_color, block_top_z, lift_z=lift_z)
        start_index = len(observer.control_observations)
        physical_env = self.env
        fallback_observation = None
        active_target = tuple(float(value) for value in target_xy[:2])
        active_lines = []
        held = False
        lines = []
        for active_reobserve_index in range(2):
            self.env = _ObservedBlockEnvProxy(
                physical_env, observer, "near_grasp_realign",
                fallback_observation=fallback_observation)
            try:
                held, lines = super().pick(
                    active_target, target_color, block_top_z, lift_z=lift_z)
            except ObservationUnavailable as exc:
                self.env = physical_env
                active_lines.append(f"[observation] {exc}")
                if active_reobserve_index >= 1:
                    lines = [
                        "[result] 主动复观后仍无可靠目标观测，停止抓取",
                    ]
                    break
                current = physical_env.tool_pos()
                reveal_z = max(float(current[2]), 0.34)
                raised = self.move_tool(
                    [float(current[0]), float(current[1]), reveal_z],
                    n_seg=6, log=lambda message: active_lines.append(message))
                if not raised:
                    lines = ["[result] 遮挡恢复抬臂失败，停止抓取"]
                    break
                fallback_observation = observer.observe_block(
                    target_color, "active_reobserve_after_occlusion")
                if (not fallback_observation.valid or
                        fallback_observation.xy_m is None):
                    lines = ["[result] 抬臂后仍未获得可靠 RGB 观测，停止抓取"]
                    break
                active_target = tuple(fallback_observation.xy_m)
                active_lines.append(
                    "[observation] 遮挡触发抬臂复观；更新抓取目标 "
                    f"({active_target[0]:.3f}, {active_target[1]:.3f})")
                continue
            finally:
                self.env = physical_env
            break
        lines = active_lines + lines
        records = observer.control_observations[start_index:]
        if records:
            sources = sorted({row["source"] for row in records})
            valid_confidence = [
                float(row["confidence"]) for row in records if row["valid"]]
            lines.append(
                "[observation] near_grasp_realign source=" +
                ",".join(sources) + f" samples={len(records)} " +
                "min_confidence=" +
                (f"{min(valid_confidence):.3f}"
                 if valid_confidence else "unavailable"))
        return held, lines

    def recover_for_retry(self, target_color, block_top_z):
        lines = super().recover_for_retry(target_color, block_top_z)
        clear = getattr(self.env, "clear_payload_abort", None)
        if clear is not None and clear():
            lines.append(
                "[payload-feedback] 已解除失效携带状态，允许重新观察和规划")
        return lines


class PayloadSafetyEnvMixin:
    """Turn measured payload loss into a latched control event."""

    latest_instance = None

    def _reset_dynamics_summary(self):
        super()._reset_dynamics_summary()
        self.payload_abort_request = None
        self._payload_abort_events = []
        type(self).latest_instance = self

    def _sample_payload_transport(self):
        super()._sample_payload_transport()
        active = getattr(self, "_active_payload_transport", None)
        if (active is None or not active.get("drop_event") or
                self.payload_abort_request is not None):
            return
        request = {
            "event": "payload_loss_abort",
            "time_s": float(self.data.time),
            "color": active.get("color"),
            "state_source": "gripper_contact_and_floor_contact_monitor",
            "reason": "floor_contact_while_tool_high",
            "action": "stop_current_action_then_safe_reset_reobserve_replan",
            "cleared_for_retry": False,
        }
        self.payload_abort_request = request
        self._payload_abort_events.append(request)

    def clear_payload_abort(self) -> bool:
        request = self.payload_abort_request
        if request is None:
            return False
        request["cleared_for_retry"] = True
        request["cleared_time_s"] = float(self.data.time)
        self.payload_abort_request = None
        return True

    def payload_feedback_summary(self) -> dict:
        return {
            "payload_abort_count": len(self._payload_abort_events),
            "active_abort": self.payload_abort_request is not None,
            "events": [dict(event) for event in self._payload_abort_events],
        }
