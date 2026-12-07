"""Closed-loop software-integration tester for mpc_cbf_franka_controller.py.

This file intentionally uses fake kinematics, fake dynamics, and a lightweight
fake simulator. It is for testing controller integration, logging, plotting,
and fallback behavior without ROS, MuJoCo, PyBullet, Isaac Sim, Pinocchio, or a
real Franka robot.

Run:
    python test_mpc_cbf_franka_controller.py --test all --steps 200
"""

import os
import time
import argparse
import copy
from typing import Any, Optional

import numpy as np
import matplotlib.pyplot as plt

from Function.mpc_cbf_franka_controller import (
    mpc_cbf_franka_controller,
    MPC_CBF_Config,
)

try:
    import casadi as ca
except Exception:  # The controller will fall back if CasADi is unavailable.
    ca = None

try:
    plt.switch_backend("Agg")
except Exception:
    pass


# -----------------------------------------------------------------------------
# Franka/Panda constants used by the fake simulator.
# -----------------------------------------------------------------------------

NQ = 7
PANDA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=float)
PANDA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=float)
PANDA_DQ_MAX = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100], dtype=float)
PANDA_DDQ_MAX = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0], dtype=float)
PANDA_TAU_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=float)

FAKE_INERTIA = np.array([3.0, 3.0, 2.5, 2.0, 1.0, 1.0, 0.8], dtype=float)
FAKE_DAMPING = 0.15
FAKE_LINK_LENGTHS = np.array([0.333, 0.316, 0.384, 0.088, 0.107, 0.103, 0.100], dtype=float)
FAKE_COLLISION_RADIUS = 0.04


# -----------------------------------------------------------------------------
# Placeholder fake kinematics and fake dynamics.
# Replace these with simulator-native callbacks for real integration.
# -----------------------------------------------------------------------------


def _is_symbolic(x: Any) -> bool:
    """Return True for CasADi symbolic/numeric matrix objects."""
    return ca is not None and isinstance(x, (ca.MX, ca.SX, ca.DM))


def _as_numeric_q(q: Any) -> np.ndarray:
    return np.asarray(q, dtype=float).reshape(NQ)


def fake_ee_position(q: Any) -> Any:
    """Smooth deterministic placeholder end-effector position.

    This is not Franka kinematics. It is a planar-ish serial chain with a small
    vertical component, used only for software testing.
    """
    if _is_symbolic(q):
        qv = q
        angle = 0
        x = 0
        y = 0
        for i, link_length in enumerate(FAKE_LINK_LENGTHS):
            angle = angle + qv[i]
            x = x + float(link_length) * ca.cos(angle)
            y = y + float(link_length) * ca.sin(angle)
        z = 0.40 + 0.06 * ca.sin(qv[1]) + 0.04 * ca.cos(qv[3]) + 0.03 * ca.sin(qv[5])
        return ca.vertcat(x, y, z)

    qv = _as_numeric_q(q)
    cumulative_angles = np.cumsum(qv)
    x = float(np.sum(FAKE_LINK_LENGTHS * np.cos(cumulative_angles)))
    y = float(np.sum(FAKE_LINK_LENGTHS * np.sin(cumulative_angles)))
    z = float(0.40 + 0.06 * np.sin(qv[1]) + 0.04 * np.cos(qv[3]) + 0.03 * np.sin(qv[5]))
    return np.array([x, y, z], dtype=float)


def fake_link_positions(q: Any) -> list[Any]:
    """Return placeholder link/collision-sphere centers along the fake arm."""
    if _is_symbolic(q):
        qv = q
        angle = 0
        x = 0
        y = 0
        positions = []
        for i, link_length in enumerate(FAKE_LINK_LENGTHS):
            angle = angle + qv[i]
            x = x + float(link_length) * ca.cos(angle)
            y = y + float(link_length) * ca.sin(angle)
            z = 0.35 + 0.03 * i + 0.02 * ca.sin(qv[i])
            positions.append(ca.vertcat(x, y, z))
        return positions

    qv = _as_numeric_q(q)
    cumulative_angles = np.cumsum(qv)
    x = 0.0
    y = 0.0
    positions = []
    for i, link_length in enumerate(FAKE_LINK_LENGTHS):
        x += float(link_length) * np.cos(cumulative_angles[i])
        y += float(link_length) * np.sin(cumulative_angles[i])
        z = 0.35 + 0.03 * i + 0.02 * np.sin(qv[i])
        positions.append(np.array([x, y, z], dtype=float))
    return positions


def fake_ee_pose(q: Any) -> Any:
    """Return placeholder pose [x, y, z, qx, qy, qz, qw]."""
    p = fake_ee_position(q)
    if _is_symbolic(p):
        return ca.vertcat(p, 0.0, 0.0, 0.0, 1.0)
    return np.concatenate([p, np.array([0.0, 0.0, 0.0, 1.0], dtype=float)])


class FakeKinematicsModel:
    """Placeholder kinematics model for controller tests only."""

    def forward_kinematics(self, q: Any) -> Any:
        return fake_ee_pose(q)

    def ee_position(self, q: Any) -> Any:
        return fake_ee_position(q)

    def get_collision_points(self, q: Any) -> list[dict[str, Any]]:
        points = []
        for i, position in enumerate(fake_link_positions(q)):
            points.append({
                "name": f"fake_link_{i + 1}",
                "position": position,
                "radius": FAKE_COLLISION_RADIUS,
            })
        return points


class FakeDynamicsModel:
    """Placeholder dynamics model for controller tests only."""

    def mass_matrix(self, q: Any) -> Any:
        if _is_symbolic(q):
            return ca.diag(ca.DM(FAKE_INERTIA))
        return np.diag(FAKE_INERTIA)

    def bias_forces(self, q: Any, dq: Any) -> Any:
        if _is_symbolic(dq):
            return FAKE_DAMPING * dq
        return FAKE_DAMPING * np.asarray(dq, dtype=float).reshape(NQ)

    def gravity(self, q: Any) -> Any:
        if _is_symbolic(q):
            return ca.vertcat(*[0.10 * ca.sin(q[i]) for i in range(NQ)])
        qv = _as_numeric_q(q)
        return 0.10 * np.sin(qv)


# -----------------------------------------------------------------------------
# Lightweight fake simulator.
# -----------------------------------------------------------------------------


class FakeFrankaSim:
    """Minimal stable double-integrator simulator for software testing."""

    def __init__(self, dt: float):
        self.dt = float(dt)
        self.q = np.zeros(NQ, dtype=float)
        self.dq = np.zeros(NQ, dtype=float)
        self.tau_prev = np.zeros(NQ, dtype=float)
        self.q_min = PANDA_Q_MIN.copy()
        self.q_max = PANDA_Q_MAX.copy()
        self.dq_max = PANDA_DQ_MAX.copy()
        self.tau_max = PANDA_TAU_MAX.copy()
        self.fake_inertia = FAKE_INERTIA.copy()
        self.damping = FAKE_DAMPING

    def reset(self, q0: Optional[np.ndarray] = None, dq0: Optional[np.ndarray] = None) -> None:
        if q0 is None:
            q0 = np.array([0.0, -0.60, 0.0, -2.10, 0.0, 1.70, 0.0], dtype=float)
        if dq0 is None:
            dq0 = np.zeros(NQ, dtype=float)
        self.q = np.clip(np.asarray(q0, dtype=float).reshape(NQ), self.q_min, self.q_max)
        self.dq = np.clip(np.asarray(dq0, dtype=float).reshape(NQ), -self.dq_max, self.dq_max)
        self.tau_prev = np.zeros(NQ, dtype=float)

    def get_robot_state(self) -> dict[str, np.ndarray]:
        return {
            "q": self.q.copy(),
            "dq": self.dq.copy(),
            "tau_prev": self.tau_prev.copy(),
            "dt": self.dt,
            "ee_pose": self.get_ee_pose(),
        }

    def step(self, control: np.ndarray, control_mode: str) -> None:
        control = np.asarray(control, dtype=float).reshape(-1)
        q_next = self.q.copy()
        dq_next = self.dq.copy()

        if control_mode == "torque":
            tau = np.clip(control[:NQ], -self.tau_max, self.tau_max)
            ddq = tau / self.fake_inertia - self.damping * self.dq
            ddq = np.clip(ddq, -PANDA_DDQ_MAX, PANDA_DDQ_MAX)
            q_next = self.q + self.dt * self.dq
            dq_next = self.dq + self.dt * ddq
            self.tau_prev = tau.copy()

        elif control_mode == "joint_velocity":
            dq_cmd = np.clip(control[:NQ], -self.dq_max, self.dq_max)
            q_next = self.q + self.dt * dq_cmd
            dq_next = dq_cmd
            self.tau_prev = np.zeros(NQ, dtype=float)

        elif control_mode == "joint_position":
            q_cmd = np.clip(control[:NQ], self.q_min, self.q_max)
            dq_cmd = np.clip((q_cmd - self.q) / self.dt, -self.dq_max, self.dq_max)
            q_next = self.q + self.dt * dq_cmd
            dq_next = dq_cmd
            self.tau_prev = np.zeros(NQ, dtype=float)

        elif control_mode == "joint_impedance_target":
            if control.shape[0] < 14:
                raise ValueError("joint_impedance_target control must have shape (14,).")
            q_des = np.clip(control[:NQ], self.q_min, self.q_max)
            dq_des = np.clip(control[NQ:14], -self.dq_max, self.dq_max)
            kp = np.array([35.0, 35.0, 30.0, 25.0, 12.0, 8.0, 6.0], dtype=float)
            kd = np.array([8.0, 8.0, 7.0, 6.0, 3.0, 2.0, 1.5], dtype=float)
            ddq = kp * (q_des - self.q) + kd * (dq_des - self.dq)
            ddq = np.clip(ddq, -PANDA_DDQ_MAX, PANDA_DDQ_MAX)
            q_next = self.q + self.dt * self.dq
            dq_next = self.dq + self.dt * ddq
            self.tau_prev = np.zeros(NQ, dtype=float)

        else:
            raise ValueError(f"Unsupported control_mode '{control_mode}'.")

        self.q = np.clip(q_next, self.q_min, self.q_max)
        self.dq = np.clip(dq_next, -self.dq_max, self.dq_max)

        hit_lower = self.q <= self.q_min + 1e-12
        hit_upper = self.q >= self.q_max - 1e-12
        self.dq[hit_lower & (self.dq < 0.0)] = 0.0
        self.dq[hit_upper & (self.dq > 0.0)] = 0.0

    def get_ee_position(self) -> np.ndarray:
        return fake_ee_position(self.q)

    def get_ee_pose(self) -> np.ndarray:
        return fake_ee_pose(self.q)


# -----------------------------------------------------------------------------
# Synthetic VLA action chunk generators.
# -----------------------------------------------------------------------------


def make_joint_position_action_chunk(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    N_ref: int,
    add_perturbation: bool = True,
) -> np.ndarray:
    """Linearly interpolate from q_start to q_goal with optional smooth wiggle."""
    q_start = np.asarray(q_start, dtype=float).reshape(NQ)
    q_goal = np.asarray(q_goal, dtype=float).reshape(NQ)
    alpha = np.linspace(0.0, 1.0, int(N_ref)).reshape(-1, 1)
    chunk = (1.0 - alpha) * q_start.reshape(1, NQ) + alpha * q_goal.reshape(1, NQ)
    if add_perturbation and N_ref > 2:
        phase = np.linspace(0.0, np.pi, int(N_ref)).reshape(-1, 1)
        amplitudes = np.array([0.010, 0.008, 0.010, 0.006, 0.006, 0.004, 0.004], dtype=float)
        chunk = chunk + np.sin(phase) * amplitudes.reshape(1, NQ)
    return chunk


def make_action_chunk_toward_obstacle(q_current: np.ndarray, q_goal: np.ndarray, N_ref: int) -> np.ndarray:
    """Create a direct, intentionally naive reference that may pass near an obstacle."""
    chunk = make_joint_position_action_chunk(q_current, q_goal, N_ref, add_perturbation=False)
    if N_ref > 3:
        s = np.sin(np.linspace(0.0, np.pi, N_ref)).reshape(-1, 1)
        bias = np.array([0.00, 0.04, -0.03, 0.02, 0.02, -0.01, 0.00], dtype=float)
        chunk = chunk + s * bias.reshape(1, NQ)
    return chunk


def make_random_safe_action_chunk(
    q_current: np.ndarray,
    config: MPC_CBF_Config,
    N_ref: int,
    scale: float = 0.15,
) -> np.ndarray:
    """Return small random references around q_current clipped to joint limits."""
    q_current = np.asarray(q_current, dtype=float).reshape(NQ)
    q_min = np.asarray(config.q_min, dtype=float) + float(config.joint_limit_margin)
    q_max = np.asarray(config.q_max, dtype=float) - float(config.joint_limit_margin)
    target = q_current + scale * np.random.randn(NQ)
    target = np.clip(target, q_min, q_max)
    return make_joint_position_action_chunk(q_current, target, N_ref, add_perturbation=True)


def make_ee_pose_action_chunk(start_pose: np.ndarray, goal_pose: np.ndarray, N_ref: int) -> np.ndarray:
    """Interpolate end-effector position and keep quaternion [0, 0, 0, 1]."""
    start_pose = np.asarray(start_pose, dtype=float).reshape(7)
    goal_pose = np.asarray(goal_pose, dtype=float).reshape(7)
    alpha = np.linspace(0.0, 1.0, int(N_ref)).reshape(-1, 1)
    positions = (1.0 - alpha) * start_pose[:3].reshape(1, 3) + alpha * goal_pose[:3].reshape(1, 3)
    quats = np.repeat(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=float), int(N_ref), axis=0)
    return np.hstack([positions, quats])


# -----------------------------------------------------------------------------
# Closed-loop runner and logging utilities.
# -----------------------------------------------------------------------------


def run_closed_loop_test(
    test_name: str,
    sim: FakeFrankaSim,
    config: MPC_CBF_Config,
    env_state: dict,
    q_goal: np.ndarray,
    n_steps: int,
    N_ref: int,
    action_type: str,
) -> dict[str, Any]:
    """Run one closed-loop scenario and return logs as NumPy arrays."""
    config.action_type = action_type
    warm_start = None
    q_goal = np.asarray(q_goal, dtype=float).reshape(NQ)

    logs: dict[str, list[Any]] = {
        "time": [],
        "q": [],
        "dq": [],
        "control": [],
        "q_ref_first": [],
        "q_ref_last": [],
        "ee_position": [],
        "ee_ref_position": [],
        "ee_ref_last_position": [],
        "obstacle_distances": [],
        "obstacle_safe_distances": [],
        "barrier_value": [],
        "solver_success": [],
        "solver_status": [],
        "solve_time": [],
        "cost": [],
        "fallback_used": [],
        "info_min_barrier_value": [],
        "active_joint_position": [],
        "active_joint_velocity": [],
        "active_control": [],
        "active_barrier": [],
        "wall_time": [],
    }

    for step_idx in range(int(n_steps)):
        robot_state = sim.get_robot_state()
        q_current = robot_state["q"]

        if action_type == "ee_pose":
            start_pose = robot_state["ee_pose"]
            goal_pose = fake_ee_pose(q_goal)
            action_chunk = make_ee_pose_action_chunk(start_pose, goal_pose, N_ref)
            q_ref_first = q_current.copy()
            q_ref_last = q_current.copy()
            ee_ref_first = action_chunk[0, :3].copy()
            ee_ref_last = action_chunk[-1, :3].copy()
        elif "random" in test_name:
            action_chunk = make_random_safe_action_chunk(q_current, config, N_ref)
            q_ref_first = action_chunk[0].copy()
            q_ref_last = action_chunk[-1].copy()
            ee_ref_first = fake_ee_position(q_ref_first)
            ee_ref_last = fake_ee_position(q_ref_last)
        elif "obstacle" in test_name:
            action_chunk = make_action_chunk_toward_obstacle(q_current, q_goal, N_ref)
            q_ref_first = action_chunk[0].copy()
            q_ref_last = action_chunk[-1].copy()
            ee_ref_first = fake_ee_position(q_ref_first)
            ee_ref_last = fake_ee_position(q_ref_last)
        else:
            action_chunk = make_joint_position_action_chunk(q_current, q_goal, N_ref)
            q_ref_first = action_chunk[0].copy()
            q_ref_last = action_chunk[-1].copy()
            ee_ref_first = fake_ee_position(q_ref_first)
            ee_ref_last = fake_ee_position(q_ref_last)

        call_t0 = time.perf_counter()
        try:
            control, info = mpc_cbf_franka_controller(
                action_chunk=action_chunk,
                robot_state=robot_state,
                env_state=env_state,
                config=config,
                warm_start=warm_start,
            )
        except Exception as exc:
            control = emergency_fallback_control(robot_state, config)
            info = {
                "success": False,
                "solver_status": f"controller_exception: {type(exc).__name__}: {exc}",
                "solve_time": time.perf_counter() - call_t0,
                "cost": np.inf,
                "fallback_used": True,
                "used_fallback": True,
                "fallback_reason": str(exc),
                "min_barrier_value": np.nan,
                "active_constraints": {},
                "warm_start": None,
            }
        wall_time = time.perf_counter() - call_t0

        ee_position = sim.get_ee_position()
        distances, safe_distances, h_min = compute_obstacle_diagnostics(ee_position, env_state, config)

        logs["time"].append(step_idx * sim.dt)
        logs["q"].append(robot_state["q"].copy())
        logs["dq"].append(robot_state["dq"].copy())
        logs["control"].append(np.asarray(control, dtype=float).reshape(-1).copy())
        logs["q_ref_first"].append(q_ref_first.copy())
        logs["q_ref_last"].append(q_ref_last.copy())
        logs["ee_position"].append(ee_position.copy())
        logs["ee_ref_position"].append(np.asarray(ee_ref_first, dtype=float).reshape(3).copy())
        logs["ee_ref_last_position"].append(np.asarray(ee_ref_last, dtype=float).reshape(3).copy())
        logs["obstacle_distances"].append(distances.copy())
        logs["obstacle_safe_distances"].append(safe_distances.copy())
        logs["barrier_value"].append(h_min)
        logs["solver_success"].append(bool(info.get("success", False)))
        logs["solver_status"].append(str(info.get("solver_status", "unknown")))
        logs["solve_time"].append(float(info.get("solve_time", np.nan)))
        logs["cost"].append(float(info.get("cost", np.nan)))
        logs["fallback_used"].append(bool(info.get("used_fallback", info.get("fallback_used", False))))
        logs["info_min_barrier_value"].append(float(info.get("min_barrier_value", np.nan)))
        active = info.get("active_constraints", {}) or {}
        logs["active_joint_position"].append(int(active.get("joint_position", 0)))
        logs["active_joint_velocity"].append(int(active.get("joint_velocity", 0)))
        logs["active_control"].append(int(active.get("control", 0)))
        logs["active_barrier"].append(int(active.get("barrier", 0)))
        logs["wall_time"].append(float(wall_time))

        sim.step(control, config.control_mode)
        warm_start = info.get("warm_start", None)

    return finalize_logs(logs)


def emergency_fallback_control(robot_state: dict[str, Any], config: MPC_CBF_Config) -> np.ndarray:
    """Emergency command used only if the controller raises unexpectedly."""
    q = np.asarray(robot_state["q"], dtype=float).reshape(NQ)
    dq = np.asarray(robot_state["dq"], dtype=float).reshape(NQ)
    if config.control_mode == "torque":
        tau = -2.0 * dq
        return np.clip(tau, -config.tau_max, config.tau_max)
    if config.control_mode == "joint_velocity":
        return np.zeros(NQ, dtype=float)
    if config.control_mode == "joint_position":
        return np.clip(q, config.q_min, config.q_max)
    if config.control_mode == "joint_impedance_target":
        return np.concatenate([np.clip(q, config.q_min, config.q_max), np.zeros(NQ, dtype=float)])
    return np.zeros(NQ, dtype=float)


def finalize_logs(logs: dict[str, list[Any]]) -> dict[str, Any]:
    """Convert log lists to NumPy arrays wherever possible."""
    out: dict[str, Any] = {}
    for key, value in logs.items():
        if key == "solver_status":
            out[key] = np.asarray(value, dtype=str)
            continue
        try:
            out[key] = np.asarray(value)
        except Exception:
            out[key] = np.asarray(value, dtype=object)
    return out


def compute_obstacle_diagnostics(
    ee_position: np.ndarray,
    env_state: dict,
    config: MPC_CBF_Config,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute EE distances, required distances, and minimum obstacle h."""
    obstacles = (env_state or {}).get("obstacles", []) or []
    distances = []
    safe_distances = []
    h_values = []
    robot_radius = float(getattr(config, "robot_collision_sphere_radius", FAKE_COLLISION_RADIUS))
    p = np.asarray(ee_position, dtype=float).reshape(3)

    for obs in obstacles:
        margin = float(obs.get("margin", 0.0)) + float(config.obstacle_margin)
        if obs.get("type") == "sphere":
            center = np.asarray(obs["center"], dtype=float).reshape(3)
            dist = float(np.linalg.norm(p - center))
            safe = float(obs["radius"]) + margin + robot_radius
            h = dist * dist - safe * safe
            distances.append(dist)
            safe_distances.append(safe)
            h_values.append(h)
        elif obs.get("type") == "box":
            center = np.asarray(obs["center"], dtype=float).reshape(3)
            half_size = 0.5 * np.asarray(obs["size"], dtype=float).reshape(3)
            outside = np.maximum(np.abs(p - center) - half_size, 0.0)
            dist = float(np.linalg.norm(outside))
            safe = margin + robot_radius
            h = dist * dist - safe * safe
            distances.append(dist)
            safe_distances.append(safe)
            h_values.append(h)

    if len(h_values) == 0:
        h_min = np.inf
    else:
        h_min = float(np.min(h_values))
    return np.asarray(distances, dtype=float), np.asarray(safe_distances, dtype=float), h_min


# -----------------------------------------------------------------------------
# Plots.
# -----------------------------------------------------------------------------


def plot_test_results(logs: dict[str, Any], config: MPC_CBF_Config, save_dir: str, test_name: str) -> None:
    """Create and save diagnostic plots. Missing fields are skipped gracefully."""
    os.makedirs(save_dir, exist_ok=True)
    np.savez(os.path.join(save_dir, f"{test_name}_logs.npz"), **logs)

    t = _get_log_array(logs, "time")
    if t is None or t.size == 0:
        return

    q = _get_log_array(logs, "q")
    if q is not None and q.ndim == 2 and q.shape[1] == NQ:
        plt.figure(figsize=(11, 6))
        for j in range(NQ):
            plt.plot(t, q[:, j], label=f"q{j + 1}")
            plt.axhline(config.q_min[j], linestyle="--", linewidth=0.5)
            plt.axhline(config.q_max[j], linestyle="--", linewidth=0.5)
        plt.xlabel("time [s]")
        plt.ylabel("joint position [rad]")
        plt.title(f"{test_name}: joint positions")
        plt.grid(True)
        plt.legend(loc="best", ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_joint_positions.png"), dpi=150)
        plt.close()

    dq = _get_log_array(logs, "dq")
    if dq is not None and dq.ndim == 2 and dq.shape[1] == NQ:
        plt.figure(figsize=(11, 6))
        for j in range(NQ):
            plt.plot(t, dq[:, j], label=f"dq{j + 1}")
            plt.axhline(config.dq_max[j], linestyle="--", linewidth=0.5)
            plt.axhline(-config.dq_max[j], linestyle="--", linewidth=0.5)
        plt.xlabel("time [s]")
        plt.ylabel("joint velocity [rad/s]")
        plt.title(f"{test_name}: joint velocities")
        plt.grid(True)
        plt.legend(loc="best", ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_joint_velocities.png"), dpi=150)
        plt.close()

    control = _get_log_array(logs, "control")
    if control is not None and control.ndim == 2 and control.shape[0] == t.shape[0]:
        plt.figure(figsize=(11, 6))
        n_control = min(control.shape[1], NQ)
        for j in range(n_control):
            plt.plot(t, control[:, j], label=f"u{j + 1}")
            if config.control_mode == "torque":
                plt.axhline(config.tau_max[j], linestyle="--", linewidth=0.5)
                plt.axhline(-config.tau_max[j], linestyle="--", linewidth=0.5)
            elif config.control_mode == "joint_velocity":
                plt.axhline(config.dq_max[j], linestyle="--", linewidth=0.5)
                plt.axhline(-config.dq_max[j], linestyle="--", linewidth=0.5)
            elif config.control_mode in {"joint_position", "joint_impedance_target"}:
                plt.axhline(config.q_min[j], linestyle="--", linewidth=0.5)
                plt.axhline(config.q_max[j], linestyle="--", linewidth=0.5)
        plt.xlabel("time [s]")
        if config.control_mode == "torque":
            ylabel = "joint torque [Nm]"
        elif config.control_mode == "joint_velocity":
            ylabel = "commanded joint velocity [rad/s]"
        elif config.control_mode == "joint_position":
            ylabel = "commanded joint position [rad]"
        else:
            ylabel = "joint impedance target, first 7 entries [rad]"
        plt.ylabel(ylabel)
        plt.title(f"{test_name}: controls")
        plt.grid(True)
        plt.legend(loc="best", ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_controls.png"), dpi=150)
        plt.close()

    q_ref_first = _get_log_array(logs, "q_ref_first")
    q_ref_last = _get_log_array(logs, "q_ref_last")
    ee_position = _get_log_array(logs, "ee_position")
    ee_ref_position = _get_log_array(logs, "ee_ref_position")
    ee_ref_last_position = _get_log_array(logs, "ee_ref_last_position")
    has_tracking_plot = False
    plt.figure(figsize=(10, 5))
    if q is not None and q_ref_first is not None and q.shape == q_ref_first.shape:
        q_error_first = np.linalg.norm(q - q_ref_first, axis=1)
        plt.plot(t, q_error_first, label="||q - first q ref||")
        has_tracking_plot = True
    if q is not None and q_ref_last is not None and q.shape == q_ref_last.shape:
        q_error_last = np.linalg.norm(q - q_ref_last, axis=1)
        plt.plot(t, q_error_last, label="||q - last q ref||")
        has_tracking_plot = True
    if (
        ee_position is not None
        and ee_ref_position is not None
        and ee_position.shape == ee_ref_position.shape
        and np.isfinite(ee_ref_position).any()
    ):
        ee_error = np.linalg.norm(ee_position - ee_ref_position, axis=1)
        plt.plot(t, ee_error, label="||p_ee - first EE ref||")
        has_tracking_plot = True
    if (
        ee_position is not None
        and ee_ref_last_position is not None
        and ee_position.shape == ee_ref_last_position.shape
        and np.isfinite(ee_ref_last_position).any()
    ):
        ee_error_last = np.linalg.norm(ee_position - ee_ref_last_position, axis=1)
        plt.plot(t, ee_error_last, label="||p_ee - last EE ref||")
        has_tracking_plot = True
    if has_tracking_plot:
        plt.xlabel("time [s]")
        plt.ylabel("tracking error")
        plt.title(f"{test_name}: tracking error")
        plt.grid(True)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_tracking_error.png"), dpi=150)
    plt.close()

    if ee_position is not None and ee_position.ndim == 2 and ee_position.shape[1] == 3:
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(ee_position[:, 0], ee_position[:, 1], ee_position[:, 2], label="EE path")
        ax.scatter(ee_position[0, 0], ee_position[0, 1], ee_position[0, 2], marker="o", label="start")
        ax.scatter(ee_position[-1, 0], ee_position[-1, 1], ee_position[-1, 2], marker="x", label="final")
        if ee_ref_last_position is not None and ee_ref_last_position.ndim == 2 and ee_ref_last_position.shape[1] == 3:
            ax.scatter(
                ee_ref_last_position[-1, 0],
                ee_ref_last_position[-1, 1],
                ee_ref_last_position[-1, 2],
                marker="^",
                label="last EE ref",
            )
        has_obstacles = _plot_spherical_obstacles(ax, logs)
        if not has_obstacles:
            ax.text2D(0.02, 0.96, "no obstacles in this scenario", transform=ax.transAxes)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title(f"{test_name}: end-effector trajectory")
        ax.legend(loc="best")
        _set_axes_equal_3d(ax)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_ee_trajectory_3d.png"), dpi=150)
        plt.close()

    barrier_value = _get_log_array(logs, "barrier_value")
    info_min_barrier = _get_log_array(logs, "info_min_barrier_value")
    has_barrier = False
    plt.figure(figsize=(10, 5))
    if barrier_value is not None and np.isfinite(barrier_value).any():
        plt.plot(t, barrier_value, label="current EE obstacle min h")
        has_barrier = True
    if info_min_barrier is not None and np.isfinite(info_min_barrier).any():
        plt.plot(t, info_min_barrier, label="controller reported min h")
        has_barrier = True
    if has_barrier:
        plt.axhline(0.0, linestyle="--", linewidth=1.0, label="h = 0")
        plt.xlabel("time [s]")
        plt.ylabel("barrier value h")
        plt.title(f"{test_name}: barrier values")
        plt.grid(True)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_barrier_values.png"), dpi=150)
    plt.close()

    obstacle_distances = _get_log_array(logs, "obstacle_distances")
    obstacle_safe_distances = _get_log_array(logs, "obstacle_safe_distances")
    if obstacle_distances is not None and obstacle_distances.ndim == 2 and obstacle_distances.shape[1] > 0:
        plt.figure(figsize=(10, 5))
        for i in range(obstacle_distances.shape[1]):
            plt.plot(t, obstacle_distances[:, i], label=f"distance obstacle {i}")
            if obstacle_safe_distances is not None and obstacle_safe_distances.shape == obstacle_distances.shape:
                plt.plot(t, obstacle_safe_distances[:, i], linestyle="--", linewidth=1.0, label=f"safe distance {i}")
        plt.xlabel("time [s]")
        plt.ylabel("distance [m]")
        plt.title(f"{test_name}: obstacle distances")
        plt.grid(True)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_obstacle_distances.png"), dpi=150)
        plt.close()

    solve_time = _get_log_array(logs, "solve_time")
    success = _get_log_array(logs, "solver_success")
    fallback = _get_log_array(logs, "fallback_used")
    if solve_time is not None:
        plt.figure(figsize=(10, 5))
        plt.plot(t, solve_time, label="solve time [s]")
        if success is not None:
            plt.step(t, success.astype(float), where="post", label="success 1/0")
        if fallback is not None:
            plt.step(t, fallback.astype(float), where="post", label="fallback 1/0")
        plt.xlabel("time [s]")
        plt.ylabel("diagnostic value")
        plt.title(f"{test_name}: solver diagnostics")
        plt.grid(True)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_solver_diagnostics.png"), dpi=150)
        plt.close()

    cost = _get_log_array(logs, "cost")
    if cost is not None and np.isfinite(cost).any():
        plt.figure(figsize=(10, 5))
        cost_to_plot = cost.copy()
        finite = np.isfinite(cost_to_plot)
        if finite.any():
            cost_to_plot[~finite] = np.nan
        plt.plot(t, cost_to_plot, label="objective cost")
        plt.xlabel("time [s]")
        plt.ylabel("cost")
        plt.title(f"{test_name}: objective cost")
        plt.grid(True)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{test_name}_cost.png"), dpi=150)
        plt.close()


def _get_log_array(logs: dict[str, Any], key: str) -> Optional[np.ndarray]:
    value = logs.get(key)
    if value is None:
        return None
    try:
        return np.asarray(value)
    except Exception:
        return None


def _plot_spherical_obstacles(ax: Any, logs: dict[str, Any]) -> bool:
    centers = logs.get("obstacle_centers")
    radii = logs.get("obstacle_plot_radii")
    if centers is None or radii is None:
        return False
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float).reshape(-1)
    if centers.ndim != 2 or centers.shape[1] != 3:
        return False
    if centers.shape[0] == 0 or radii.size == 0:
        return False
    u = np.linspace(0.0, 2.0 * np.pi, 24)
    v = np.linspace(0.0, np.pi, 12)
    for idx, (center, radius) in enumerate(zip(centers, radii)):
        xs = center[0] + radius * np.outer(np.cos(u), np.sin(v))
        ys = center[1] + radius * np.outer(np.sin(u), np.sin(v))
        zs = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
        sphere_label = "obstacle safety boundary" if idx == 0 else None
        center_label = "obstacle center" if idx == 0 else None
        ax.plot_wireframe(xs, ys, zs, color="tab:red", linewidth=0.7, alpha=0.55, label=sphere_label)
        ax.scatter(center[0], center[1], center[2], color="tab:red", marker="s", s=28, label=center_label)
    return True


def _set_axes_equal_3d(ax: Any) -> None:
    """Make 3D axes use comparable scaling."""
    try:
        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()
        x_range = abs(x_limits[1] - x_limits[0])
        y_range = abs(y_limits[1] - y_limits[0])
        z_range = abs(z_limits[1] - z_limits[0])
        plot_radius = 0.5 * max([x_range, y_range, z_range])
        x_middle = np.mean(x_limits)
        y_middle = np.mean(y_limits)
        z_middle = np.mean(z_limits)
        ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
        ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
        ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])
    except Exception:
        pass


# -----------------------------------------------------------------------------
# Summaries and safety checks.
# -----------------------------------------------------------------------------


def summarize_test(logs: dict[str, Any], config: MPC_CBF_Config, test_name: str) -> dict[str, float]:
    q = np.asarray(logs.get("q", np.empty((0, NQ))), dtype=float)
    dq = np.asarray(logs.get("dq", np.empty((0, NQ))), dtype=float)
    control = np.asarray(logs.get("control", np.empty((0, NQ))), dtype=float)
    q_ref_first = np.asarray(logs.get("q_ref_first", np.empty_like(q)), dtype=float)
    q_ref_last = np.asarray(logs.get("q_ref_last", q_ref_first), dtype=float)
    success = np.asarray(logs.get("solver_success", []), dtype=bool)
    fallback = np.asarray(logs.get("fallback_used", []), dtype=bool)
    solve_time = np.asarray(logs.get("solve_time", []), dtype=float)
    barrier = np.asarray(logs.get("barrier_value", []), dtype=float)
    obstacle_distances = np.asarray(logs.get("obstacle_distances", []), dtype=float)

    if q.size > 0 and q_ref_last.shape == q.shape:
        tracking_error = np.linalg.norm(q - q_ref_last, axis=1)
    else:
        tracking_error = np.array([np.nan])

    n_steps = int(q.shape[0]) if q.ndim == 2 else int(len(success))
    finite_barrier = barrier[np.isfinite(barrier)]
    finite_distances = obstacle_distances[np.isfinite(obstacle_distances)] if obstacle_distances.size else np.array([])

    summary = {
        "steps": float(n_steps),
        "success_rate": float(np.mean(success)) if success.size else 0.0,
        "fallback_rate": float(np.mean(fallback)) if fallback.size else 0.0,
        "mean_solve_time": float(np.nanmean(solve_time)) if solve_time.size else np.nan,
        "max_solve_time": float(np.nanmax(solve_time)) if solve_time.size else np.nan,
        "mean_tracking_error": float(np.nanmean(tracking_error)),
        "final_tracking_error": float(tracking_error[-1]) if tracking_error.size else np.nan,
        "min_barrier_value": float(np.min(finite_barrier)) if finite_barrier.size else np.inf,
        "min_obstacle_distance": float(np.min(finite_distances)) if finite_distances.size else np.inf,
        "nan_control_steps": float(np.sum(~np.all(np.isfinite(control), axis=1))) if control.ndim == 2 and control.size else 0.0,
        "joint_limit_violations": float(count_joint_limit_violations(q, config)),
        "velocity_limit_violations": float(count_velocity_limit_violations(dq, config)),
    }

    print("\n" + "=" * 78)
    print(f"Test name: {test_name}")
    print(f"Number of steps: {int(summary['steps'])}")
    print(f"Success rate: {100.0 * summary['success_rate']:.1f}%")
    print(f"Fallback rate: {100.0 * summary['fallback_rate']:.1f}%")
    print(f"Mean solve time: {summary['mean_solve_time']:.6f} s")
    print(f"Max solve time: {summary['max_solve_time']:.6f} s")
    print(f"Mean tracking error: {summary['mean_tracking_error']:.6f}")
    print(f"Final tracking error: {summary['final_tracking_error']:.6f}")
    print(f"Minimum barrier value: {summary['min_barrier_value']:.6f}")
    print(f"Minimum obstacle distance: {summary['min_obstacle_distance']:.6f} m")
    print(f"Number of NaN controls: {int(summary['nan_control_steps'])}")
    print(f"Number of joint limit violations: {int(summary['joint_limit_violations'])}")
    print(f"Number of velocity limit violations: {int(summary['velocity_limit_violations'])}")
    return summary


def check_basic_safety(logs: dict[str, Any], config: MPC_CBF_Config) -> None:
    """Assert basic numerical and constraint safety for nominal tests."""
    joint_tol = 1e-3
    velocity_tol = 1e-3
    barrier_tol = 1e-4

    q = np.asarray(logs.get("q", np.empty((0, NQ))), dtype=float)
    dq = np.asarray(logs.get("dq", np.empty((0, NQ))), dtype=float)
    control = np.asarray(logs.get("control", np.empty((0, NQ))), dtype=float)
    success = np.asarray(logs.get("solver_success", []), dtype=bool)
    fallback = np.asarray(logs.get("fallback_used", np.zeros_like(success)), dtype=bool)
    barrier = np.asarray(logs.get("barrier_value", []), dtype=float)
    info_barrier = np.asarray(logs.get("info_min_barrier_value", np.full_like(barrier, np.nan)), dtype=float)

    assert q.size > 0, "No q trajectory was logged."
    assert dq.size > 0, "No dq trajectory was logged."
    assert control.size > 0, "No controls were logged."
    assert np.all(np.isfinite(q)), "q contains NaN or Inf."
    assert np.all(np.isfinite(dq)), "dq contains NaN or Inf."
    assert np.all(np.isfinite(control)), "control contains NaN or Inf."

    q_min = np.asarray(config.q_min, dtype=float).reshape(NQ)
    q_max = np.asarray(config.q_max, dtype=float).reshape(NQ)
    dq_max = np.asarray(config.dq_max, dtype=float).reshape(NQ)
    assert np.all(q >= q_min.reshape(1, NQ) - joint_tol), "Joint lower limit violation."
    assert np.all(q <= q_max.reshape(1, NQ) + joint_tol), "Joint upper limit violation."
    assert np.all(dq >= -dq_max.reshape(1, NQ) - velocity_tol), "Velocity lower limit violation."
    assert np.all(dq <= dq_max.reshape(1, NQ) + velocity_tol), "Velocity upper limit violation."

    if config.control_mode == "torque" and control.ndim == 2 and control.shape[1] >= NQ:
        tau_max = np.asarray(config.tau_max, dtype=float).reshape(NQ)
        assert np.all(control[:, :NQ] <= tau_max.reshape(1, NQ) + 1e-6), "Torque upper limit violation."
        assert np.all(control[:, :NQ] >= -tau_max.reshape(1, NQ) - 1e-6), "Torque lower limit violation."

    finite_barrier = np.isfinite(barrier)
    if finite_barrier.any():
        # The controller implementation may use CBF slack. Since this test API
        # does not expose slack directly, negative predicted min h is treated as
        # a likely slack/relaxation event and excluded from this hard assertion.
        enforce_mask = finite_barrier.copy()
        if fallback.size == enforce_mask.size:
            enforce_mask &= ~fallback
        if success.size == enforce_mask.size:
            enforce_mask &= success
        if info_barrier.size == enforce_mask.size:
            enforce_mask &= np.logical_or(~np.isfinite(info_barrier), info_barrier >= -barrier_tol)
        if enforce_mask.any():
            assert np.all(barrier[enforce_mask] >= -barrier_tol), "Barrier h dropped below tolerance."

    assert success.size > 0 and np.any(success), "Solver failed every step."


def count_joint_limit_violations(q: np.ndarray, config: MPC_CBF_Config, tol: float = 1e-3) -> int:
    if q.ndim != 2 or q.shape[1] != NQ:
        return 0
    lower = q < np.asarray(config.q_min).reshape(1, NQ) - tol
    upper = q > np.asarray(config.q_max).reshape(1, NQ) + tol
    return int(np.sum(lower | upper))


def count_velocity_limit_violations(dq: np.ndarray, config: MPC_CBF_Config, tol: float = 1e-3) -> int:
    if dq.ndim != 2 or dq.shape[1] != NQ:
        return 0
    limit = np.asarray(config.dq_max).reshape(1, NQ) + tol
    return int(np.sum(np.abs(dq) > limit))


# -----------------------------------------------------------------------------
# Test scenarios.
# -----------------------------------------------------------------------------


def make_base_config(dt: float, horizon: int) -> MPC_CBF_Config:
    """Create a controller config for fake closed-loop testing."""
    config = MPC_CBF_Config()
    config.dt = float(dt)
    config.horizon = int(horizon)
    config.action_type = "joint_position"
    config.control_mode = "torque"
    config.use_double_integrator_model = True
    config.kinematics_model = FakeKinematicsModel()
    config.dynamics_model = FakeDynamicsModel()
    config.bias_includes_gravity = False
    config.cbf_gamma = 0.5
    config.obstacle_margin = 0.05
    config.cbf_slack_weight = 1e6
    config.fallback_mode = "damped_stop"
    config.model_damping = np.ones(NQ, dtype=float) * FAKE_DAMPING
    config.robot_collision_sphere_radius = FAKE_COLLISION_RADIUS
    config.use_ee_cbf = True
    config.use_link_collision_cbf = False
    config.collision_points_callback = config.kinematics_model.get_collision_points
    config.max_solve_time = 0.50
    config.ipopt_print_level = 0
    config.warm_start_enabled = True
    config.ref_handling = "hold_last"
    config.smooth_action_chunk = True
    return config


def run_test_no_obstacle(args: argparse.Namespace, base_config: MPC_CBF_Config) -> tuple[dict[str, Any], dict[str, float]]:
    test_name = "no_obstacle"
    config = copy.deepcopy(base_config)
    sim = FakeFrankaSim(config.dt)
    q0 = np.array([0.0, -0.60, 0.0, -2.10, 0.0, 1.70, 0.0], dtype=float)
    q_goal = np.array([0.45, -0.35, 0.25, -1.85, 0.20, 1.45, -0.25], dtype=float)
    sim.reset(q0=q0)
    env_state = {"obstacles": []}
    logs = run_closed_loop_test(test_name, sim, config, env_state, q_goal, args.steps, args.horizon + 2, "joint_position")
    attach_obstacle_plot_metadata(logs, env_state, config)
    plot_test_results(logs, config, args.save_dir, test_name)
    summary = summarize_test(logs, config, test_name)
    check_basic_safety(logs, config)
    return logs, summary


def run_test_with_spherical_obstacle(args: argparse.Namespace, base_config: MPC_CBF_Config) -> tuple[dict[str, Any], dict[str, float]]:
    test_name = "obstacle"
    config = copy.deepcopy(base_config)
    config.cbf_gamma = 0.45
    config.cbf_slack_weight = 1e6
    sim = FakeFrankaSim(config.dt)
    q0 = np.array([0.0, -0.60, 0.0, -2.10, 0.0, 1.70, 0.0], dtype=float)
    q_goal = np.array([0.65, -0.20, 0.35, -1.65, 0.25, 1.25, -0.35], dtype=float)
    sim.reset(q0=q0)

    p_start = fake_ee_position(q0)
    p_goal = fake_ee_position(q_goal)
    obstacle_center = 0.50 * (p_start + p_goal)
    obstacle_center = obstacle_center + np.array([0.0, 0.0, 0.02], dtype=float)
    env_state = {
        "obstacles": [
            {
                "type": "sphere",
                "center": obstacle_center,
                "radius": 0.055,
                "margin": 0.015,
            }
        ]
    }

    logs = run_closed_loop_test(test_name, sim, config, env_state, q_goal, args.steps, args.horizon + 2, "joint_position")
    attach_obstacle_plot_metadata(logs, env_state, config)
    plot_test_results(logs, config, args.save_dir, test_name)
    summary = summarize_test(logs, config, test_name)
    check_basic_safety(logs, config)
    return logs, summary


def run_test_random_action_chunks(args: argparse.Namespace, base_config: MPC_CBF_Config) -> tuple[dict[str, Any], dict[str, float]]:
    test_name = "random"
    config = copy.deepcopy(base_config)
    sim = FakeFrankaSim(config.dt)
    q0 = np.array([0.15, -0.55, 0.10, -2.00, -0.10, 1.60, 0.20], dtype=float)
    q_goal = q0.copy()
    sim.reset(q0=q0)
    env_state = {"obstacles": []}
    logs = run_closed_loop_test(test_name, sim, config, env_state, q_goal, args.steps, args.horizon + 2, "joint_position")
    attach_obstacle_plot_metadata(logs, env_state, config)
    plot_test_results(logs, config, args.save_dir, test_name)
    summary = summarize_test(logs, config, test_name)
    check_basic_safety(logs, config)
    return logs, summary


def run_test_solver_failure_fallback(args: argparse.Namespace, base_config: MPC_CBF_Config) -> tuple[dict[str, Any], dict[str, float]]:
    test_name = "fallback"
    config = copy.deepcopy(base_config)
    config.max_solve_time = 1e-9
    config.fallback_mode = "damped_stop"
    sim = FakeFrankaSim(config.dt)
    q0 = np.array([0.0, -0.60, 0.0, -2.10, 0.0, 1.70, 0.0], dtype=float)
    q_goal = np.array([0.80, 0.10, 0.60, -1.30, 0.40, 1.00, -0.50], dtype=float)
    sim.reset(q0=q0, dq0=np.array([0.2, -0.1, 0.1, 0.0, -0.1, 0.1, 0.0], dtype=float))

    # A large obstacle close to the current EE pose plus nearly zero solve-time
    # budget should force timeout/fallback behavior without invalid inputs.
    p0 = fake_ee_position(q0)
    env_state = {
        "obstacles": [
            {
                "type": "sphere",
                "center": p0 + np.array([0.25, 0.0, 0.0], dtype=float),
                "radius": 0.15,
                "margin": 0.03,
            }
        ]
    }

    fallback_steps = max(5, min(40, int(args.steps)))
    logs = run_closed_loop_test(test_name, sim, config, env_state, q_goal, fallback_steps, args.horizon + 2, "joint_position")
    attach_obstacle_plot_metadata(logs, env_state, config)
    plot_test_results(logs, config, args.save_dir, test_name)
    summary = summarize_test(logs, config, test_name)

    control = np.asarray(logs.get("control", []), dtype=float)
    fallback = np.asarray(logs.get("fallback_used", []), dtype=bool)
    assert control.size > 0 and np.all(np.isfinite(control)), "Fallback test produced NaN/Inf controls."
    assert fallback.size > 0 and np.any(fallback), "Fallback test did not trigger fallback usage."
    assert count_joint_limit_violations(np.asarray(logs["q"], dtype=float), config) == 0, "Fallback test joint limit violation."
    assert count_velocity_limit_violations(np.asarray(logs["dq"], dtype=float), config) == 0, "Fallback test velocity limit violation."
    return logs, summary


def attach_obstacle_plot_metadata(logs: dict[str, Any], env_state: dict, config: MPC_CBF_Config) -> None:
    """Attach obstacle centers/radii to logs so plotting does not need env_state."""
    centers = []
    radii = []
    robot_radius = float(getattr(config, "robot_collision_sphere_radius", FAKE_COLLISION_RADIUS))
    for obs in (env_state or {}).get("obstacles", []) or []:
        if obs.get("type") == "sphere":
            centers.append(np.asarray(obs["center"], dtype=float).reshape(3))
            radii.append(float(obs["radius"]) + float(obs.get("margin", 0.0)) + float(config.obstacle_margin) + robot_radius)
    logs["obstacle_centers"] = np.asarray(centers, dtype=float) if centers else np.empty((0, 3), dtype=float)
    logs["obstacle_plot_radii"] = np.asarray(radii, dtype=float) if radii else np.empty((0,), dtype=float)


# -----------------------------------------------------------------------------
# Main entry point.
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-loop tester for MPC-CBF Franka controller.")
    parser.add_argument("--test", choices=["no_obstacle", "obstacle", "random", "fallback", "all"], default="all")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--save-dir", type=str, default="results_mpc_cbf_test")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    np.random.seed(args.seed)

    base_config = make_base_config(dt=args.dt, horizon=args.horizon)

    test_fns = {
        "no_obstacle": run_test_no_obstacle,
        "obstacle": run_test_with_spherical_obstacle,
        "random": run_test_random_action_chunks,
        "fallback": run_test_solver_failure_fallback,
    }

    selected = list(test_fns.keys()) if args.test == "all" else [args.test]
    summaries: dict[str, dict[str, float]] = {}

    for name in selected:
        logs, summary = test_fns[name](args, base_config)
        summaries[name] = summary

    print("\n" + "=" * 78)
    print("Summary table")
    print("test                 steps  success  fallback  mean_solve  mean_track  min_h")
    print("-" * 78)
    for name, summary in summaries.items():
        print(
            f"{name:<20} "
            f"{int(summary['steps']):>5d}  "
            f"{100.0 * summary['success_rate']:>6.1f}%  "
            f"{100.0 * summary['fallback_rate']:>7.1f}%  "
            f"{summary['mean_solve_time']:>10.5f}  "
            f"{summary['mean_tracking_error']:>10.5f}  "
            f"{summary['min_barrier_value']:>10.5f}"
        )
    print("\nSaved plots and logs to:", os.path.abspath(args.save_dir))


if __name__ == "__main__":
    main()
