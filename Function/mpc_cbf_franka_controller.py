from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

try:
    import casadi as ca
except Exception:  # pragma: no cover - handled at runtime
    ca = None


NQ = 7
NX = 14
NU = 7

PANDA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=float)
PANDA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=float)
PANDA_DQ_MAX = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100], dtype=float)
PANDA_DDQ_MAX = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0], dtype=float)
PANDA_DDDQ_MAX = np.array([7500.0, 3750.0, 5000.0, 6250.0, 7500.0, 10000.0, 10000.0], dtype=float)
PANDA_TAU_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=float)


def _array_factory(values: np.ndarray) -> Callable[[], np.ndarray]:
    return lambda: np.array(values, dtype=float).copy()


def _diag_factory(values: list[float]) -> Callable[[], np.ndarray]:
    return lambda: np.diag(np.asarray(values, dtype=float))


@dataclass
class MPC_CBF_Config:
    """Configuration for a Franka/Panda joint-space MPC-CBF controller.

    The default control mode is torque. For torque MPC with accurate dynamics,
    provide ``dynamics_model``. For quick simulator debugging, set
    ``use_double_integrator_model=True``.
    """

    dt: float = 0.02
    horizon: int = 10
    action_type: str = "joint_position"
    control_mode: str = "torque"

    # Model options.
    use_double_integrator_model: bool = False
    dynamics_model: Optional[Any] = None
    kinematics_model: Optional[Any] = None
    model_damping: np.ndarray = field(default_factory=lambda: np.ones(NQ) * 0.1)
    bias_includes_gravity: bool = True
    allow_missing_bias_terms: bool = False
    nominal_inertia_diag: np.ndarray = field(default_factory=lambda: np.ones(NQ))

    # Limits.
    q_min: np.ndarray = field(default_factory=_array_factory(PANDA_Q_MIN))
    q_max: np.ndarray = field(default_factory=_array_factory(PANDA_Q_MAX))
    dq_max: np.ndarray = field(default_factory=_array_factory(PANDA_DQ_MAX))
    ddq_max: np.ndarray = field(default_factory=_array_factory(PANDA_DDQ_MAX))
    dddq_max: np.ndarray = field(default_factory=_array_factory(PANDA_DDDQ_MAX))
    tau_max: np.ndarray = field(default_factory=_array_factory(PANDA_TAU_MAX))
    tau_rate_max: np.ndarray = field(default_factory=lambda: np.ones(NQ) * 1000.0)

    joint_limit_margin: float = 0.02
    enforce_jerk_limits: bool = False

    # Costs. Tune these per simulator and task.
    Qq: np.ndarray = field(default_factory=_diag_factory([40.0, 40.0, 30.0, 25.0, 12.0, 8.0, 5.0]))
    Qdq: np.ndarray = field(default_factory=_diag_factory([1.0, 1.0, 1.0, 1.0, 0.6, 0.6, 0.4]))
    R: np.ndarray = field(default_factory=_diag_factory([1e-3, 1e-3, 1e-3, 1e-3, 2e-3, 2e-3, 2e-3]))
    RdU: np.ndarray = field(default_factory=_diag_factory([5e-4, 5e-4, 5e-4, 5e-4, 1e-3, 1e-3, 1e-3]))
    Qq_terminal: np.ndarray = field(default_factory=_diag_factory([80.0, 80.0, 60.0, 50.0, 24.0, 16.0, 10.0]))
    Qdq_terminal: np.ndarray = field(default_factory=_diag_factory([2.0, 2.0, 2.0, 2.0, 1.2, 1.2, 0.8]))
    Qee_pos: np.ndarray = field(default_factory=_diag_factory([150.0, 150.0, 150.0]))
    Qee_rot: np.ndarray = field(default_factory=_diag_factory([10.0, 10.0, 10.0]))
    track_ee_orientation: bool = True

    # CBF.
    cbf_gamma: float = 0.5
    obstacle_margin: float = 0.05
    cbf_slack_weight: float = 1e6
    use_ee_cbf: bool = True
    use_link_collision_cbf: bool = False
    collision_points_callback: Optional[Callable[[Any], list[dict[str, Any]]]] = None
    self_collision_callback: Optional[Callable[[Any], list[Any]]] = None
    robot_collision_sphere_radius: float = 0.04
    workspace_as_cbf: bool = True

    # Reference handling.
    ref_handling: str = "hold_last"  # hold_last, first, or downsample.
    max_ref_jump: Optional[np.ndarray] = None
    smooth_action_chunk: bool = True

    # Solver.
    solver: str = "casadi_ipopt"
    max_solve_time: float = 0.02
    ipopt_print_level: int = 0
    warm_start_enabled: bool = True
    linearize: bool = False

    # Fallback.
    fallback_mode: str = "damped_stop"  # hold_position, track_clipped_reference, damped_stop.
    Kp: np.ndarray = field(default_factory=_diag_factory([220.0, 220.0, 180.0, 140.0, 60.0, 35.0, 25.0]))
    Kd: np.ndarray = field(default_factory=_diag_factory([30.0, 30.0, 24.0, 20.0, 8.0, 5.0, 4.0]))

    def __post_init__(self) -> None:
        vector_fields = [
            "q_min",
            "q_max",
            "dq_max",
            "ddq_max",
            "dddq_max",
            "tau_max",
            "tau_rate_max",
            "model_damping",
            "nominal_inertia_diag",
        ]
        for name in vector_fields:
            value = np.asarray(getattr(self, name), dtype=float).reshape(-1)
            if value.shape != (NQ,):
                raise ValueError(f"config.{name} must have shape (7,), got {value.shape}.")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"config.{name} contains NaN or Inf.")
            setattr(self, name, value)

        if self.max_ref_jump is not None:
            self.max_ref_jump = np.asarray(self.max_ref_jump, dtype=float).reshape(-1)
            if self.max_ref_jump.shape != (NQ,):
                raise ValueError(f"config.max_ref_jump must have shape (7,), got {self.max_ref_jump.shape}.")

        matrix_shapes = {
            "Qq": (NQ, NQ),
            "Qdq": (NQ, NQ),
            "R": (NU, NU),
            "RdU": (NU, NU),
            "Qq_terminal": (NQ, NQ),
            "Qdq_terminal": (NQ, NQ),
            "Qee_pos": (3, 3),
            "Qee_rot": (3, 3),
            "Kp": (NQ, NQ),
            "Kd": (NQ, NQ),
        }
        for name, shape in matrix_shapes.items():
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != shape:
                raise ValueError(f"config.{name} must have shape {shape}, got {value.shape}.")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"config.{name} contains NaN or Inf.")
            setattr(self, name, value)

        if not (self.dt > 0.0):
            raise ValueError("config.dt must be positive.")
        if self.horizon < 1:
            raise ValueError("config.horizon must be at least 1.")
        if not (0.0 < self.cbf_gamma <= 1.0):
            raise ValueError("config.cbf_gamma must satisfy 0 < gamma <= 1.")
        if self.joint_limit_margin < 0.0:
            raise ValueError("config.joint_limit_margin must be nonnegative.")
        if self.obstacle_margin < 0.0:
            raise ValueError("config.obstacle_margin must be nonnegative.")


@dataclass
class MPCProblem:
    opti: Any
    X: Any
    U: Any
    slacks: list[tuple[str, Any]]
    cost_expr: Any
    ref_traj: dict[str, Any]
    input_type: str
    dt: float
    x0: np.ndarray


class DummyKinematicsModel:
    """Placeholder kinematics model for tests only.

    This is not a Panda model. Replace it with a simulator, Pinocchio, MuJoCo,
    PyBullet, Isaac, or other model-specific forward kinematics callback.
    """

    def forward_kinematics(self, q: Any) -> dict[str, Any]:
        symbolic = _is_symbolic(q)
        if symbolic:
            qv = q
            px = 0.35 + 0.10 * ca.cos(qv[0]) + 0.08 * ca.cos(qv[0] + qv[1])
            py = 0.10 * ca.sin(qv[0]) + 0.08 * ca.sin(qv[0] + qv[1])
            pz = 0.55 + 0.05 * ca.sin(qv[2]) - 0.04 * ca.cos(qv[3])
            return {
                "position": ca.vertcat(px, py, pz),
                "quaternion": ca.DM([0.0, 0.0, 0.0, 1.0]),
            }

        qv = np.asarray(q, dtype=float).reshape(NQ)
        px = 0.35 + 0.10 * np.cos(qv[0]) + 0.08 * np.cos(qv[0] + qv[1])
        py = 0.10 * np.sin(qv[0]) + 0.08 * np.sin(qv[0] + qv[1])
        pz = 0.55 + 0.05 * np.sin(qv[2]) - 0.04 * np.cos(qv[3])
        return {"position": np.array([px, py, pz]), "quaternion": np.array([0.0, 0.0, 0.0, 1.0])}


class DummyDynamicsModel:
    """Placeholder dynamics for tests only.

    This model uses unit inertia and zero bias/gravity. It is not an accurate
    Franka dynamics model. Use it only with ``use_double_integrator_model=True``
    or for smoke tests.
    """

    def mass_matrix(self, q: Any) -> Any:
        if _is_symbolic(q):
            return ca.DM.eye(NQ)
        return np.eye(NQ)

    def bias_forces(self, q: Any, dq: Any) -> Any:
        if _is_symbolic(q) or _is_symbolic(dq):
            return ca.DM.zeros(NQ, 1)
        return np.zeros(NQ)

    def gravity(self, q: Any) -> Any:
        if _is_symbolic(q):
            return ca.DM.zeros(NQ, 1)
        return np.zeros(NQ)


def mpc_cbf_franka_controller(
    action_chunk: np.ndarray,
    robot_state: dict,
    env_state: dict,
    config: MPC_CBF_Config,
    warm_start: Optional[dict] = None,
) -> tuple[np.ndarray, dict]:
    """Run one MPC-CBF solve and return the first low-level command.

    The VLA action chunk is treated as a reference trajectory. The MPC filters
    it through robot limits, dynamics, workspace constraints, and CBF obstacle
    constraints before returning the first control input.
    """

    validate_inputs(action_chunk, robot_state, env_state, config)
    ref_traj = build_reference_trajectory(action_chunk, robot_state, config)
    start_time = time.perf_counter()

    try:
        if config.linearize or config.solver.lower() in {"osqp", "linearized_osqp", "qp_osqp"}:
            raise NotImplementedError(
                "The linearized OSQP path is an extension point. Set "
                "config.linearize=False and config.solver='casadi_ipopt' for the nonlinear MPC implementation."
            )

        problem = build_mpc_problem(robot_state, env_state, ref_traj, config)
        solve_result = solve_mpc(problem, warm_start, config)

        timed_out = solve_result["solve_time"] > config.max_solve_time
        if (not solve_result["success"]) or timed_out:
            reason = solve_result["solver_status"]
            if timed_out:
                reason = f"solve_time_exceeded_{config.max_solve_time:.6f}_s"
            control = fallback_controller(robot_state, config, ref_traj, reason=reason)
            x_seq = solve_result.get("x_sequence")
            u_seq = solve_result.get("u_sequence")
            barrier_values = compute_barrier_values(x_seq, env_state, config) if x_seq is not None else np.array([])
            info = _make_info(
                success=False,
                solver_status=solve_result["solver_status"],
                cost=solve_result.get("cost", np.inf),
                solve_time=time.perf_counter() - start_time,
                x_sequence=x_seq,
                u_sequence=u_seq,
                barrier_values=barrier_values,
                active_constraints=estimate_active_constraints(x_seq, u_seq, env_state, config),
                used_fallback=True,
                fallback_reason=reason,
                warm_start=update_warm_start(x_seq, u_seq, config) if x_seq is not None and u_seq is not None else {},
            )
            return control, info

        control = extract_control(solve_result, robot_state, config, problem.input_type)
        barrier_values = compute_barrier_values(solve_result["x_sequence"], env_state, config)
        info = _make_info(
            success=True,
            solver_status=solve_result["solver_status"],
            cost=solve_result["cost"],
            solve_time=solve_result["solve_time"],
            x_sequence=solve_result["x_sequence"],
            u_sequence=solve_result["u_sequence"],
            barrier_values=barrier_values,
            active_constraints=estimate_active_constraints(solve_result["x_sequence"], solve_result["u_sequence"], env_state, config),
            used_fallback=False,
            fallback_reason=None,
            warm_start=update_warm_start(solve_result["x_sequence"], solve_result["u_sequence"], config),
        )
        return control, info

    except Exception as exc:
        reason = f"exception: {type(exc).__name__}: {exc}"
        control = fallback_controller(robot_state, config, ref_traj, reason=reason)
        x_guess, u_guess = _fallback_sequences(robot_state, ref_traj, config)
        barrier_values = compute_barrier_values(x_guess, env_state, config)
        info = _make_info(
            success=False,
            solver_status=reason,
            cost=np.inf,
            solve_time=time.perf_counter() - start_time,
            x_sequence=x_guess,
            u_sequence=u_guess,
            barrier_values=barrier_values,
            active_constraints=estimate_active_constraints(x_guess, u_guess, env_state, config),
            used_fallback=True,
            fallback_reason=reason,
            warm_start=update_warm_start(x_guess, u_guess, config),
        )
        return control, info


def validate_inputs(action_chunk: np.ndarray, robot_state: dict, env_state: dict, config: MPC_CBF_Config) -> None:
    """Validate array shapes, finite values, action type, and basic config."""

    if config.action_type not in {"joint_position", "joint_delta", "ee_pose", "ee_delta_pose", "ee_velocity"}:
        raise ValueError(f"Unsupported config.action_type '{config.action_type}'.")
    if config.control_mode not in {"torque", "joint_velocity", "joint_position", "joint_impedance_target"}:
        raise ValueError(f"Unsupported config.control_mode '{config.control_mode}'.")

    arr = np.asarray(action_chunk, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"action_chunk must be a 2D array, got shape {arr.shape}.")
    if arr.shape[0] < 1:
        raise ValueError("action_chunk must contain at least one reference row.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("action_chunk contains NaN or Inf.")

    expected_dims: dict[str, Any] = {
        "joint_position": 7,
        "joint_delta": 7,
        "ee_pose": 7,
        "ee_delta_pose": (6, 7),
        "ee_velocity": 6,
    }
    expected = expected_dims[config.action_type]
    if isinstance(expected, tuple):
        if arr.shape[1] not in expected:
            raise ValueError(
                f"For action_type='{config.action_type}', action_chunk shape must be (N_ref, {expected}), "
                f"got {arr.shape}."
            )
    elif arr.shape[1] != expected:
        raise ValueError(
            f"For action_type='{config.action_type}', action_chunk shape must be (N_ref, {expected}), got {arr.shape}."
        )

    q = _get_required_vector(robot_state, "q", NQ)
    dq = _get_required_vector(robot_state, "dq", NQ)
    _assert_finite("robot_state['q']", q)
    _assert_finite("robot_state['dq']", dq)

    if "tau_prev" in robot_state:
        tau_prev = _as_vector(robot_state["tau_prev"], NQ, "robot_state['tau_prev']")
        _assert_finite("robot_state['tau_prev']", tau_prev)
    if "ee_pose" in robot_state:
        ee_pose = _as_vector(robot_state["ee_pose"], 7, "robot_state['ee_pose']")
        _assert_finite("robot_state['ee_pose']", ee_pose)
        _normalize_quaternion(ee_pose[3:7], name="robot_state['ee_pose'][3:7]")
    if "dt" in robot_state:
        dt = float(robot_state["dt"])
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("robot_state['dt'] must be a positive finite float when provided.")

    if np.any(config.q_min >= config.q_max):
        raise ValueError("config.q_min must be strictly less than config.q_max elementwise.")
    if np.any(config.dq_max <= 0.0) or np.any(config.ddq_max <= 0.0) or np.any(config.tau_max <= 0.0):
        raise ValueError("config.dq_max, config.ddq_max, and config.tau_max must be positive.")

    obstacles = env_state.get("obstacles", []) if env_state is not None else []
    if obstacles is None:
        obstacles = []
    if not isinstance(obstacles, list):
        raise ValueError("env_state['obstacles'] must be a list when provided.")
    for idx, obs in enumerate(obstacles):
        _validate_obstacle(obs, idx)

    workspace = env_state.get("workspace_bounds") if env_state is not None else None
    if workspace is not None:
        lower = _as_vector(workspace.get("lower"), 3, "workspace_bounds['lower']")
        upper = _as_vector(workspace.get("upper"), 3, "workspace_bounds['upper']")
        _assert_finite("workspace_bounds['lower']", lower)
        _assert_finite("workspace_bounds['upper']", upper)
        if np.any(lower >= upper):
            raise ValueError("workspace_bounds['lower'] must be less than workspace_bounds['upper'] elementwise.")
        margin = float(workspace.get("margin", 0.0))
        if not np.isfinite(margin) or margin < 0.0:
            raise ValueError("workspace_bounds['margin'] must be finite and nonnegative.")

    if config.action_type.startswith("ee_") and config.kinematics_model is None:
        raise ValueError(
            "End-effector action types require config.kinematics_model with forward_kinematics(q) "
            "for EE tracking cost or inverse_kinematics(...) for converting EE references to joint references."
        )

    if (bool(obstacles) or workspace is not None) and config.kinematics_model is None:
        raise ValueError(
            "Obstacle CBFs and workspace constraints require config.kinematics_model.forward_kinematics(q), "
            "because the optimizer must evaluate EE/collision-point positions along the horizon."
        )

    if config.control_mode == "torque" and (not config.use_double_integrator_model) and config.dynamics_model is None:
        raise ValueError(
            "Torque MPC with full dynamics requires config.dynamics_model. "
            "Set config.use_double_integrator_model=True for simulation/debugging without a dynamics model."
        )


def build_reference_trajectory(action_chunk: np.ndarray, robot_state: dict, config: MPC_CBF_Config) -> dict[str, Any]:
    """Build q, dq, and optional EE reference arrays of length horizon + 1."""

    raw_refs = convert_action_chunk_to_refs(action_chunk, robot_state, config)
    n_nodes = config.horizon + 1

    q_ref = _fit_length(raw_refs["q_ref"], n_nodes, config.ref_handling)
    ee_pos_ref = _fit_length(raw_refs.get("ee_pos_ref"), n_nodes, config.ref_handling)
    ee_quat_ref = _fit_length(raw_refs.get("ee_quat_ref"), n_nodes, config.ref_handling)

    q = _get_required_vector(robot_state, "q", NQ)
    q_ref = _clip_joint_references(q_ref, q, config)
    dq_ref = _finite_difference_dq_ref(q_ref, q, config)

    return {
        "q_ref": q_ref,
        "dq_ref": dq_ref,
        "ee_pos_ref": ee_pos_ref,
        "ee_quat_ref": ee_quat_ref,
    }


def convert_action_chunk_to_refs(action_chunk: np.ndarray, robot_state: dict, config: MPC_CBF_Config) -> dict[str, Any]:
    """Convert VLA actions into raw references before horizon fitting."""

    actions = np.asarray(action_chunk, dtype=float).copy()
    if config.smooth_action_chunk and actions.shape[0] >= 3:
        actions = _smooth_rows(actions)

    q0 = _get_required_vector(robot_state, "q", NQ)
    n = actions.shape[0]
    q_hold = np.repeat(q0.reshape(1, NQ), n, axis=0)
    ee_pos_ref = None
    ee_quat_ref = None

    if config.action_type == "joint_position":
        q_ref = actions[:, :NQ]

    elif config.action_type == "joint_delta":
        deltas = actions[:, :NQ]
        if config.max_ref_jump is not None:
            deltas = np.clip(deltas, -config.max_ref_jump, config.max_ref_jump)
        q_ref = q0.reshape(1, NQ) + np.cumsum(deltas, axis=0)

    elif config.action_type == "ee_pose":
        ee_pos_ref = actions[:, 0:3]
        ee_quat_ref = np.vstack([_normalize_quaternion(row[3:7], name="ee_pose quaternion") for row in actions])
        q_ref = _ik_or_hold_q(ee_pos_ref, ee_quat_ref, q0, config)

    elif config.action_type == "ee_delta_pose":
        current_pose = _current_ee_pose(robot_state, config)
        poses = []
        p = current_pose[0:3].copy()
        quat = current_pose[3:7].copy()
        for row in actions:
            p = p + row[0:3]
            if row.shape[0] == 6:
                dq_quat = _quat_from_euler_xyz(row[3], row[4], row[5])
            else:
                dq_quat = _normalize_quaternion(row[3:7], name="ee_delta_pose quaternion")
            quat = _quat_multiply(quat, dq_quat)
            quat = _normalize_quaternion(quat, name="integrated ee_delta_pose quaternion")
            poses.append(np.concatenate([p.copy(), quat.copy()]))
        poses_arr = np.asarray(poses)
        ee_pos_ref = poses_arr[:, 0:3]
        ee_quat_ref = poses_arr[:, 3:7]
        q_ref = _ik_or_hold_q(ee_pos_ref, ee_quat_ref, q0, config)

    elif config.action_type == "ee_velocity":
        current_pose = _current_ee_pose(robot_state, config)
        poses = []
        p = current_pose[0:3].copy()
        quat = current_pose[3:7].copy()
        dt = _effective_dt(robot_state, config)
        for row in actions:
            p = p + row[0:3] * dt
            dq_quat = _quat_from_rotvec(row[3:6] * dt)
            quat = _quat_multiply(quat, dq_quat)
            quat = _normalize_quaternion(quat, name="integrated ee_velocity quaternion")
            poses.append(np.concatenate([p.copy(), quat.copy()]))
        poses_arr = np.asarray(poses)
        ee_pos_ref = poses_arr[:, 0:3]
        ee_quat_ref = poses_arr[:, 3:7]
        q_ref = _ik_or_hold_q(ee_pos_ref, ee_quat_ref, q0, config)

    else:
        q_ref = q_hold

    if q_ref is None:
        q_ref = q_hold
    return {"q_ref": q_ref, "ee_pos_ref": ee_pos_ref, "ee_quat_ref": ee_quat_ref}


def forward_kinematics(q: Any, config: MPC_CBF_Config, symbolic: bool = False) -> dict[str, Any]:
    """Evaluate end-effector forward kinematics through a replaceable callback.

    Expected model interfaces include one of:
        forward_kinematics(q) -> dict, pose(7,), position(3,), or (position, quaternion)
        fk(q) -> same
        ee_position(q) -> position(3,)

    For CasADi NLP construction, the callback must accept CasADi MX/SX inputs.
    """

    model = config.kinematics_model
    if model is None:
        raise ValueError("config.kinematics_model is required for forward_kinematics(q).")

    result = None
    method_name = None
    for candidate in ("forward_kinematics", "fk", "ee_pose"):
        method = getattr(model, candidate, None)
        if callable(method):
            method_name = candidate
            try:
                result = method(q)
            except Exception as exc:
                mode = "symbolic" if symbolic else "numeric"
                raise ValueError(f"kinematics_model.{candidate} failed for {mode} q: {exc}") from exc
            break

    if result is None:
        method = getattr(model, "ee_position", None)
        if callable(method):
            method_name = "ee_position"
            try:
                result = {"position": method(q)}
            except Exception as exc:
                mode = "symbolic" if symbolic else "numeric"
                raise ValueError(f"kinematics_model.ee_position failed for {mode} q: {exc}") from exc

    if result is None:
        raise ValueError(
            "config.kinematics_model must provide forward_kinematics(q), fk(q), ee_pose(q), or ee_position(q)."
        )

    return _parse_fk_result(result, symbolic=symbolic, source=method_name or "kinematics_model")


def dynamics_step(
    x: Any,
    u: Any,
    dt: float,
    config: MPC_CBF_Config,
    input_type: Optional[str] = None,
    symbolic: bool = False,
) -> Any:
    """One-step discrete dynamics for the MPC prediction model.

    ``input_type`` is one of ``torque``, ``joint_acceleration``, or
    ``joint_velocity``. The double-integrator model is explicitly selected by
    ``config.use_double_integrator_model`` or by non-torque control modes.
    """

    if input_type is None:
        input_type = _mpc_input_type(config)

    if symbolic:
        q = x[0:NQ]
        dq = x[NQ:NX]
        u_col = u[0:NU]
    else:
        x_vec = _as_vector(x, NX, "x")
        u_col = _as_vector(u, NU, "u")
        q = x_vec[0:NQ]
        dq = x_vec[NQ:NX]

    if input_type == "joint_velocity":
        dq_next = u_col
        q_next = q + dt * dq_next

    elif input_type == "joint_acceleration":
        ddq = u_col
        q_next = q + dt * dq
        dq_next = dq + dt * ddq

    elif input_type == "torque":
        if config.dynamics_model is None:
            raise ValueError("Full torque dynamics require config.dynamics_model.")
        mass = _mass_matrix(q, config, symbolic=symbolic)
        bias = _bias_forces(q, dq, config, symbolic=symbolic)
        damping = _elementwise(_col(config.model_damping, symbolic), dq, symbolic)
        rhs = u_col - bias - damping
        if not config.bias_includes_gravity:
            rhs = rhs - _gravity(q, config, symbolic=symbolic)
        ddq = _solve_linear_system(mass, rhs, symbolic=symbolic)
        q_next = q + dt * dq
        dq_next = dq + dt * ddq

    else:
        raise ValueError(f"Unknown MPC input_type '{input_type}'.")

    if symbolic:
        return ca.vertcat(q_next, dq_next)
    return np.concatenate([np.asarray(q_next).reshape(NQ), np.asarray(dq_next).reshape(NQ)])


def build_mpc_problem(robot_state: dict, env_state: dict, ref_traj: dict[str, Any], config: MPC_CBF_Config) -> MPCProblem:
    """Construct a nonlinear MPC-CBF problem using CasADi Opti and IPOPT."""

    if ca is None:
        raise ImportError("CasADi is required for config.solver='casadi_ipopt'. Install casadi to use this solver.")
    if config.solver.lower() != "casadi_ipopt":
        raise NotImplementedError(f"Unsupported solver '{config.solver}'. Use 'casadi_ipopt'.")

    dt = _effective_dt(robot_state, config)
    horizon = config.horizon
    input_type = _mpc_input_type(config)
    q0 = _get_required_vector(robot_state, "q", NQ)
    dq0 = _get_required_vector(robot_state, "dq", NQ)
    x0 = np.concatenate([q0, dq0])

    opti = ca.Opti()
    X = opti.variable(NX, horizon + 1)
    U = opti.variable(NU, horizon)
    slacks: list[tuple[str, Any]] = []

    cost = 0
    opti.subject_to(X[:, 0] == _dm(x0))

    q_min = config.q_min
    q_max = config.q_max
    dq_max = config.dq_max

    for k in range(horizon + 1):
        qk = X[0:NQ, k]
        dqk = X[NQ:NX, k]
        _bounded(opti, q_min, qk, q_max)
        _bounded(opti, -dq_max, dqk, dq_max)

    u_prev_for_cost = _previous_input_for_rate(robot_state, config, input_type)
    ddq_prev_expr = _col(robot_state.get("ddq_prev", np.zeros(NQ)), symbolic=True)

    for k in range(horizon):
        xk = X[:, k]
        uk = U[:, k]
        qk = X[0:NQ, k]
        dqk = X[NQ:NX, k]
        q_next = X[0:NQ, k + 1]
        dq_next = X[NQ:NX, k + 1]

        x_next_expr = dynamics_step(xk, uk, dt, config, input_type=input_type, symbolic=True)
        opti.subject_to(X[:, k + 1] == x_next_expr)

        if input_type == "torque":
            _bounded(opti, -config.tau_max, uk, config.tau_max)
            tau_prev = _col(robot_state.get("tau_prev", np.zeros(NQ)), symbolic=True) if k == 0 else U[:, k - 1]
            tau_rate = (uk - tau_prev) / dt
            _bounded(opti, -config.tau_rate_max, tau_rate, config.tau_rate_max)
            ddq_pred = (dq_next - dqk) / dt
            _bounded(opti, -config.ddq_max, ddq_pred, config.ddq_max)
            if config.enforce_jerk_limits:
                prev_ddq = ddq_prev_expr if k == 0 else (X[NQ:NX, k] - X[NQ:NX, k - 1]) / dt
                jerk = (ddq_pred - prev_ddq) / dt
                _bounded(opti, -config.dddq_max, jerk, config.dddq_max)

        elif input_type == "joint_acceleration":
            _bounded(opti, -config.ddq_max, uk, config.ddq_max)
            if config.control_mode == "torque":
                # Double-integrator torque mode uses acceleration inside the MPC,
                # then maps the first acceleration to a simulator torque command.
                # These constraints keep the mapped torque and torque rate bounded.
                tau_expr = _acceleration_to_torque_expression(qk, dqk, uk, config, symbolic=True)
                _bounded(opti, -config.tau_max, tau_expr, config.tau_max)
                tau_prev_expr = (
                    _col(robot_state.get("tau_prev", np.zeros(NQ)), symbolic=True)
                    if k == 0
                    else _acceleration_to_torque_expression(X[0:NQ, k - 1], X[NQ:NX, k - 1], U[:, k - 1], config, symbolic=True)
                )
                tau_rate = (tau_expr - tau_prev_expr) / dt
                _bounded(opti, -config.tau_rate_max, tau_rate, config.tau_rate_max)
            if config.enforce_jerk_limits:
                prev_ddq = ddq_prev_expr if k == 0 else U[:, k - 1]
                jerk = (uk - prev_ddq) / dt
                _bounded(opti, -config.dddq_max, jerk, config.dddq_max)

        elif input_type == "joint_velocity":
            _bounded(opti, -config.dq_max, uk, config.dq_max)
            ddq_cmd = (uk - dqk) / dt
            _bounded(opti, -config.ddq_max, ddq_cmd, config.ddq_max)
            if config.enforce_jerk_limits:
                prev_ddq = ddq_prev_expr if k == 0 else (U[:, k - 1] - X[NQ:NX, k - 1]) / dt
                jerk = (ddq_cmd - prev_ddq) / dt
                _bounded(opti, -config.dddq_max, jerk, config.dddq_max)

        q_ref_k = _dm(ref_traj["q_ref"][k])
        dq_ref_k = _dm(ref_traj["dq_ref"][k])
        cost += _quad(qk - q_ref_k, config.Qq)
        cost += _quad(dqk - dq_ref_k, config.Qdq)
        cost += _quad(uk, config.R)

        u_prev = _col(u_prev_for_cost, symbolic=True) if k == 0 else U[:, k - 1]
        cost += _quad(uk - u_prev, config.RdU)

        cost += _ee_tracking_cost(qk, ref_traj, k, config)
        cost += _add_cbf_constraints(opti, X[:, k], X[:, k + 1], env_state, config, slacks)

    qH = X[0:NQ, horizon]
    dqH = X[NQ:NX, horizon]
    cost += _quad(qH - _dm(ref_traj["q_ref"][horizon]), config.Qq_terminal)
    cost += _quad(dqH - _dm(ref_traj["dq_ref"][horizon]), config.Qdq_terminal)
    cost += _ee_tracking_cost(qH, ref_traj, horizon, config)

    opti.minimize(cost)
    p_opts = {
        "expand": False,
        "print_time": False,
        "ipopt.print_level": int(config.ipopt_print_level),
        "ipopt.sb": "yes",
    }
    s_opts = {}
    opti.solver("ipopt", p_opts, s_opts)

    return MPCProblem(opti=opti, X=X, U=U, slacks=slacks, cost_expr=cost, ref_traj=ref_traj, input_type=input_type, dt=dt, x0=x0)


def solve_mpc(problem: MPCProblem, warm_start: Optional[dict], config: MPC_CBF_Config) -> dict[str, Any]:
    """Warm-start and solve the CasADi/Ipopt MPC problem."""

    _apply_initial_guess(problem, warm_start, config)
    t0 = time.perf_counter()
    try:
        sol = problem.opti.solve()
        solve_time = time.perf_counter() - t0
        x_sequence = np.asarray(sol.value(problem.X), dtype=float).T
        u_sequence = np.asarray(sol.value(problem.U), dtype=float).T
        cost = float(sol.value(problem.cost_expr))
        status = str(problem.opti.stats().get("return_status", "Solve_Succeeded"))
        return {
            "success": True,
            "solver_status": status,
            "cost": cost,
            "solve_time": solve_time,
            "x_sequence": x_sequence,
            "u_sequence": u_sequence,
        }
    except Exception as exc:
        solve_time = time.perf_counter() - t0
        status = f"{type(exc).__name__}: {exc}"
        try:
            stats = problem.opti.stats()
            status = str(stats.get("return_status", status))
        except Exception:
            pass
        x_sequence = _debug_value(problem.opti, problem.X, transpose=True)
        u_sequence = _debug_value(problem.opti, problem.U, transpose=True)
        return {
            "success": False,
            "solver_status": status,
            "cost": np.inf,
            "solve_time": solve_time,
            "x_sequence": x_sequence,
            "u_sequence": u_sequence,
        }


def extract_control(solve_result: dict[str, Any], robot_state: dict, config: MPC_CBF_Config, input_type: str) -> np.ndarray:
    """Convert the first optimized input/state into the simulator command."""

    u0 = np.asarray(solve_result["u_sequence"][0], dtype=float).reshape(NU)
    x_seq = np.asarray(solve_result["x_sequence"], dtype=float)
    q = _get_required_vector(robot_state, "q", NQ)
    dq = _get_required_vector(robot_state, "dq", NQ)
    dt = _effective_dt(robot_state, config)

    if config.control_mode == "torque":
        if input_type == "torque":
            tau = u0
        else:
            tau = _acceleration_to_torque(q, dq, u0, config)
        return _clip_torque_command(tau, robot_state, config, dt)

    if config.control_mode == "joint_velocity":
        if input_type == "joint_velocity":
            dq_cmd = u0
        else:
            dq_cmd = dq + dt * u0
        return _clip_joint_velocity_command(dq_cmd, dq, config, dt)

    if config.control_mode == "joint_position":
        q_next = x_seq[1, 0:NQ] if x_seq is not None and x_seq.shape[0] > 1 else q + dt * dq
        return _clip_joint_position_command(q_next, q, dq, config, dt)

    if config.control_mode == "joint_impedance_target":
        if x_seq is not None and x_seq.shape[0] > 1:
            q_des = x_seq[1, 0:NQ]
            dq_des = x_seq[1, NQ:NX]
        else:
            q_des = q
            dq_des = np.zeros(NQ)
        q_des = _clip_joint_position_command(q_des, q, dq, config, dt)
        dq_des = _clip_joint_velocity_command(dq_des, dq, config, dt)
        return np.concatenate([q_des, dq_des])

    raise ValueError(f"Unsupported control_mode '{config.control_mode}'.")


def fallback_controller(
    robot_state: dict,
    config: MPC_CBF_Config,
    ref_traj: Optional[dict[str, Any]] = None,
    reason: Optional[str] = None,
) -> np.ndarray:
    """Return a conservative command that respects command limits.

    Fallback modes:
        hold_position: hold current q and damp velocity.
        track_clipped_reference: track the first q reference after clipping.
        damped_stop: reduce joint velocity toward zero.
    """

    del reason
    q = _get_required_vector(robot_state, "q", NQ)
    dq = _get_required_vector(robot_state, "dq", NQ)
    dt = _effective_dt(robot_state, config)

    mode = config.fallback_mode
    if mode not in {"hold_position", "track_clipped_reference", "damped_stop"}:
        mode = "damped_stop"

    if mode == "track_clipped_reference" and ref_traj is not None:
        q_target = np.asarray(ref_traj["q_ref"][0], dtype=float).reshape(NQ)
        dq_target = np.asarray(ref_traj["dq_ref"][0], dtype=float).reshape(NQ)
    elif mode == "hold_position":
        q_target = q.copy()
        dq_target = np.zeros(NQ)
    else:
        q_target = q.copy()
        dq_target = np.zeros(NQ)

    q_target = np.clip(q_target, config.q_min + config.joint_limit_margin, config.q_max - config.joint_limit_margin)
    dq_target = np.clip(dq_target, -config.dq_max, config.dq_max)

    if config.control_mode == "torque":
        tau = _pd_torque(q, dq, q_target, dq_target, config)
        return _clip_torque_command(tau, robot_state, config, dt)

    if config.control_mode == "joint_velocity":
        if mode == "track_clipped_reference":
            dq_cmd = (q_target - q) / dt
        else:
            dq_cmd = dq_target
        return _clip_joint_velocity_command(dq_cmd, dq, config, dt)

    if config.control_mode == "joint_position":
        if mode == "track_clipped_reference":
            q_cmd = q_target
        elif mode == "hold_position":
            q_cmd = q
        else:
            dq_cmd = _clip_joint_velocity_command(np.zeros(NQ), dq, config, dt)
            q_cmd = q + dt * dq_cmd
        return _clip_joint_position_command(q_cmd, q, dq, config, dt)

    if config.control_mode == "joint_impedance_target":
        if mode == "track_clipped_reference":
            q_cmd = q_target
            dq_cmd = dq_target
        elif mode == "hold_position":
            q_cmd = q
            dq_cmd = np.zeros(NQ)
        else:
            dq_cmd = _clip_joint_velocity_command(np.zeros(NQ), dq, config, dt)
            q_cmd = q + dt * dq_cmd
        q_cmd = _clip_joint_position_command(q_cmd, q, dq, config, dt)
        dq_cmd = _clip_joint_velocity_command(dq_cmd, dq, config, dt)
        return np.concatenate([q_cmd, dq_cmd])

    raise ValueError(f"Unsupported control_mode '{config.control_mode}'.")


def compute_barrier_values(x_sequence: Optional[np.ndarray], env_state: dict, config: MPC_CBF_Config) -> np.ndarray:
    """Compute numeric h values for diagnostics over a predicted state sequence."""

    if x_sequence is None:
        return np.array([])
    xs = np.asarray(x_sequence, dtype=float)
    if xs.ndim == 1:
        xs = xs.reshape(1, -1)
    values: list[float] = []
    for row in xs:
        if row.shape[0] < NQ:
            continue
        q = row[0:NQ]
        try:
            for _, h in _barrier_expressions(q, env_state, config, symbolic=False):
                values.append(float(h))
        except Exception:
            continue
    return np.asarray(values, dtype=float)


def update_warm_start(x_sequence: Optional[np.ndarray], u_sequence: Optional[np.ndarray], config: MPC_CBF_Config) -> dict[str, Any]:
    """Shift the solved trajectories by one step for the next MPC call."""

    if x_sequence is None or u_sequence is None:
        return {}
    xs = np.asarray(x_sequence, dtype=float)
    us = np.asarray(u_sequence, dtype=float)
    if xs.shape != (config.horizon + 1, NX) or us.shape != (config.horizon, NU):
        return {}
    x_shift = np.vstack([xs[1:], xs[-1:]])
    u_shift = np.vstack([us[1:], us[-1:]])
    return {"x_sequence": x_shift, "u_sequence": u_shift, "input_type": _mpc_input_type(config)}


# -----------------------------------------------------------------------------
# MPC helper internals
# -----------------------------------------------------------------------------


def _mpc_input_type(config: MPC_CBF_Config) -> str:
    if config.control_mode == "joint_velocity":
        return "joint_velocity"
    if config.control_mode == "torque" and not config.use_double_integrator_model:
        return "torque"
    return "joint_acceleration"


def _effective_dt(robot_state: dict, config: MPC_CBF_Config) -> float:
    return float(robot_state.get("dt", config.dt))


def _add_cbf_constraints(
    opti: Any,
    x_curr: Any,
    x_next: Any,
    env_state: dict,
    config: MPC_CBF_Config,
    slacks: list[tuple[str, Any]],
) -> Any:
    q_curr = x_curr[0:NQ]
    q_next = x_next[0:NQ]
    current_barriers = _barrier_expressions(q_curr, env_state, config, symbolic=True)
    next_barriers = _barrier_expressions(q_next, env_state, config, symbolic=True)
    if len(current_barriers) != len(next_barriers):
        raise ValueError("Barrier callback returned a different number of barriers between two MPC nodes.")

    slack_cost = 0
    for (name_c, h_c), (name_n, h_n) in zip(current_barriers, next_barriers):
        if name_c != name_n:
            raise ValueError("Barrier callback returned barriers in inconsistent order between MPC nodes.")
        slack = opti.variable()
        slacks.append((name_c, slack))
        opti.subject_to(slack >= 0.0)
        opti.subject_to(h_n - (1.0 - config.cbf_gamma) * h_c + slack >= 0.0)
        slack_cost += config.cbf_slack_weight * slack * slack
    return slack_cost


def _barrier_expressions(q: Any, env_state: dict, config: MPC_CBF_Config, symbolic: bool) -> list[tuple[str, Any]]:
    env_state = env_state or {}
    obstacles = env_state.get("obstacles", []) or []
    barriers: list[tuple[str, Any]] = []

    if obstacles:
        points = _collision_points(q, config, symbolic=symbolic)
        for point in points:
            for obs_idx, obs in enumerate(obstacles):
                name = f"{point['name']}_obstacle_{obs_idx}"
                h = _point_obstacle_barrier(point["position"], float(point["radius"]), obs, config, symbolic=symbolic)
                barriers.append((name, h))

    workspace = env_state.get("workspace_bounds")
    if workspace is not None:
        fk = forward_kinematics(q, config, symbolic=symbolic)
        p = fk["position"]
        lower = np.asarray(workspace["lower"], dtype=float).reshape(3)
        upper = np.asarray(workspace["upper"], dtype=float).reshape(3)
        margin = float(workspace.get("margin", 0.0))
        for i, axis in enumerate("xyz"):
            low_i = lower[i] + margin
            high_i = upper[i] - margin
            barriers.append((f"workspace_{axis}_lower", p[i] - low_i))
            barriers.append((f"workspace_{axis}_upper", high_i - p[i]))

    if config.self_collision_callback is not None:
        raw = config.self_collision_callback(q)
        for idx, item in enumerate(raw):
            if isinstance(item, dict):
                name = str(item.get("name", f"self_collision_{idx}"))
                h = _first_present(item, ("h", "barrier", "value"))
                if h is None:
                    raise ValueError("self_collision_callback dict entries must include 'h', 'barrier', or 'value'.")
            else:
                name = f"self_collision_{idx}"
                h = item
            barriers.append((name, h))

    return barriers


def _collision_points(q: Any, config: MPC_CBF_Config, symbolic: bool) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    if config.use_ee_cbf:
        fk = forward_kinematics(q, config, symbolic=symbolic)
        points.append({"name": "ee", "position": fk["position"], "radius": float(config.robot_collision_sphere_radius)})

    if config.use_link_collision_cbf:
        if config.collision_points_callback is None:
            raise ValueError("config.use_link_collision_cbf=True requires config.collision_points_callback(q).")
        raw_points = config.collision_points_callback(q)
        for idx, item in enumerate(raw_points):
            if not isinstance(item, dict):
                raise ValueError("collision_points_callback must return a list of dictionaries.")
            position = _first_present(item, ("position", "pos", "p"))
            if position is None:
                raise ValueError("collision point dictionaries must contain 'position', 'pos', or 'p'.")
            radius = float(item.get("radius", config.robot_collision_sphere_radius))
            name = str(item.get("name", f"link_point_{idx}"))
            points.append({"name": name, "position": _col(position, symbolic), "radius": radius})
    return points


def _point_obstacle_barrier(position: Any, point_radius: float, obs: dict, config: MPC_CBF_Config, symbolic: bool) -> Any:
    obs_type = obs.get("type")
    p = _col(position, symbolic)
    margin = float(obs.get("margin", 0.0)) + config.obstacle_margin

    if obs_type == "sphere":
        center = np.asarray(obs["center"], dtype=float).reshape(3)
        radius = float(obs["radius"]) + margin + point_radius
        diff = p - _col(center, symbolic)
        if symbolic:
            return ca.dot(diff, diff) - radius * radius
        return float(diff.T @ diff - radius * radius)

    if obs_type == "box":
        center = np.asarray(obs["center"], dtype=float).reshape(3)
        half_size = 0.5 * np.asarray(obs["size"], dtype=float).reshape(3)
        clearance = margin + point_radius
        if symbolic:
            d = ca.fabs(p - _col(center, True)) - _col(half_size, True)
            outside = ca.vertcat(*[ca.fmax(d[i], 0.0) for i in range(3)])
            return ca.dot(outside, outside) - clearance * clearance
        d = np.abs(np.asarray(p, dtype=float).reshape(3) - center) - half_size
        outside = np.maximum(d, 0.0)
        return float(outside @ outside - clearance * clearance)

    raise ValueError(f"Unsupported obstacle type '{obs_type}'.")


def _ee_tracking_cost(qk: Any, ref_traj: dict[str, Any], k: int, config: MPC_CBF_Config) -> Any:
    ee_pos_ref = ref_traj.get("ee_pos_ref")
    ee_quat_ref = ref_traj.get("ee_quat_ref")
    if ee_pos_ref is None and ee_quat_ref is None:
        return 0
    if config.kinematics_model is None:
        return 0

    fk = forward_kinematics(qk, config, symbolic=True)
    cost = 0
    if ee_pos_ref is not None:
        p_ref = _dm(ee_pos_ref[k])
        cost += _quad(fk["position"] - p_ref, config.Qee_pos)
    if config.track_ee_orientation and ee_quat_ref is not None and fk.get("quaternion") is not None:
        e_rot = _quat_orientation_error_symbolic(fk["quaternion"], ee_quat_ref[k])
        cost += _quad(e_rot, config.Qee_rot)
    return cost


def _apply_initial_guess(problem: MPCProblem, warm_start: Optional[dict], config: MPC_CBF_Config) -> None:
    if config.warm_start_enabled and warm_start is not None:
        xs = warm_start.get("x_sequence")
        us = warm_start.get("u_sequence")
        if xs is not None and us is not None:
            xs_arr = np.asarray(xs, dtype=float)
            us_arr = np.asarray(us, dtype=float)
            if xs_arr.shape == (config.horizon + 1, NX) and us_arr.shape == (config.horizon, NU):
                problem.opti.set_initial(problem.X, xs_arr.T)
                problem.opti.set_initial(problem.U, us_arr.T)
                for _, slack in problem.slacks:
                    problem.opti.set_initial(slack, 1e-6)
                return

    x_guess, u_guess = _fallback_sequences_from_problem(problem, config)
    problem.opti.set_initial(problem.X, x_guess.T)
    problem.opti.set_initial(problem.U, u_guess.T)
    for _, slack in problem.slacks:
        problem.opti.set_initial(slack, 1e-4)


def _fallback_sequences_from_problem(problem: MPCProblem, config: MPC_CBF_Config) -> tuple[np.ndarray, np.ndarray]:
    q_ref = np.asarray(problem.ref_traj["q_ref"], dtype=float)
    dq_ref = np.asarray(problem.ref_traj["dq_ref"], dtype=float)
    x_guess = np.hstack([q_ref, dq_ref])
    if x_guess.shape != (config.horizon + 1, NX):
        x_guess = np.repeat(problem.x0.reshape(1, NX), config.horizon + 1, axis=0)
    u_guess = np.zeros((config.horizon, NU))
    return x_guess, u_guess


def _fallback_sequences(robot_state: dict, ref_traj: dict[str, Any], config: MPC_CBF_Config) -> tuple[np.ndarray, np.ndarray]:
    q = _get_required_vector(robot_state, "q", NQ)
    dq = _get_required_vector(robot_state, "dq", NQ)
    if ref_traj is not None and "q_ref" in ref_traj and "dq_ref" in ref_traj:
        x_guess = np.hstack([ref_traj["q_ref"], ref_traj["dq_ref"]])
    else:
        x0 = np.concatenate([q, dq])
        x_guess = np.repeat(x0.reshape(1, NX), config.horizon + 1, axis=0)
    if x_guess.shape != (config.horizon + 1, NX):
        x0 = np.concatenate([q, dq])
        x_guess = np.repeat(x0.reshape(1, NX), config.horizon + 1, axis=0)
    return x_guess, np.zeros((config.horizon, NU))


def _make_info(
    success: bool,
    solver_status: str,
    cost: float,
    solve_time: float,
    x_sequence: Optional[np.ndarray],
    u_sequence: Optional[np.ndarray],
    barrier_values: np.ndarray,
    active_constraints: dict[str, int],
    used_fallback: bool,
    fallback_reason: Optional[str],
    warm_start: dict[str, Any],
) -> dict[str, Any]:
    if barrier_values.size == 0:
        min_barrier = np.inf
    else:
        min_barrier = float(np.min(barrier_values))
    return {
        "success": bool(success),
        "solver_status": str(solver_status),
        "cost": float(cost),
        "solve_time": float(solve_time),
        "u_sequence": np.asarray(u_sequence) if u_sequence is not None else np.empty((0, NU)),
        "x_sequence": np.asarray(x_sequence) if x_sequence is not None else np.empty((0, NX)),
        "min_barrier_value": min_barrier,
        "active_constraints": active_constraints,
        "used_fallback": bool(used_fallback),
        "fallback_reason": fallback_reason,
        "warm_start": warm_start,
    }


def estimate_active_constraints(
    x_sequence: Optional[np.ndarray],
    u_sequence: Optional[np.ndarray],
    env_state: dict,
    config: MPC_CBF_Config,
    tol: float = 1e-4,
) -> dict[str, int]:
    counts = {"joint_position": 0, "joint_velocity": 0, "control": 0, "barrier": 0}
    if x_sequence is not None:
        xs = np.asarray(x_sequence, dtype=float)
        if xs.ndim == 2 and xs.shape[1] >= NX:
            q = xs[:, 0:NQ]
            dq = xs[:, NQ:NX]
            counts["joint_position"] = int(np.sum((q <= config.q_min + tol) | (q >= config.q_max - tol)))
            counts["joint_velocity"] = int(np.sum(np.abs(dq) >= config.dq_max - tol))
            barriers = compute_barrier_values(xs, env_state, config)
            counts["barrier"] = int(np.sum(barriers <= tol)) if barriers.size else 0
    if u_sequence is not None:
        us = np.asarray(u_sequence, dtype=float)
        if us.ndim == 2 and us.shape[1] == NU:
            if config.control_mode == "torque" and not config.use_double_integrator_model:
                counts["control"] = int(np.sum(np.abs(us) >= config.tau_max - tol))
            else:
                counts["control"] = int(np.sum(np.abs(us) >= config.ddq_max - tol))
    return counts


# -----------------------------------------------------------------------------
# Dynamics and model callback helpers
# -----------------------------------------------------------------------------


def _mass_matrix(q: Any, config: MPC_CBF_Config, symbolic: bool) -> Any:
    model = config.dynamics_model
    value = _call_model(model, ("mass_matrix", "M", "inertia_matrix"), q, required=True)
    if symbolic:
        return value if _is_symbolic(value) else ca.DM(np.asarray(value, dtype=float))
    arr = np.asarray(value, dtype=float)
    if arr.shape != (NQ, NQ):
        raise ValueError(f"mass_matrix(q) must return shape (7,7), got {arr.shape}.")
    return arr


def _bias_forces(q: Any, dq: Any, config: MPC_CBF_Config, symbolic: bool) -> Any:
    model = config.dynamics_model
    value = _call_model(model, ("bias_forces", "bias", "nonlinear_effects", "coriolis_gravity"), q, dq, required=False)
    if value is None:
        if not config.allow_missing_bias_terms:
            raise ValueError(
                "Full torque dynamics require dynamics_model.bias_forces(q, dq) or equivalent. "
                "Set config.allow_missing_bias_terms=True only if your model intentionally omits these terms."
            )
        return ca.DM.zeros(NQ, 1) if symbolic else np.zeros(NQ)
    return _col(value, symbolic)


def _gravity(q: Any, config: MPC_CBF_Config, symbolic: bool) -> Any:
    model = config.dynamics_model
    value = _call_model(model, ("gravity", "gravity_forces", "g"), q, required=False)
    if value is None:
        return ca.DM.zeros(NQ, 1) if symbolic else np.zeros(NQ)
    return _col(value, symbolic)


def _call_model(model: Any, names: tuple[str, ...], *args: Any, required: bool = False) -> Any:
    if model is None:
        if required:
            raise ValueError("Required model callback is missing because model is None.")
        return None
    for name in names:
        method = getattr(model, name, None)
        if callable(method):
            return method(*args)
    if required:
        raise ValueError(f"Model must provide one of: {', '.join(names)}.")
    return None


def _solve_linear_system(matrix: Any, rhs: Any, symbolic: bool) -> Any:
    if symbolic:
        return ca.solve(matrix, rhs)
    return np.linalg.solve(np.asarray(matrix, dtype=float), np.asarray(rhs, dtype=float).reshape(NQ))


def _acceleration_to_torque(q: np.ndarray, dq: np.ndarray, ddq: np.ndarray, config: MPC_CBF_Config) -> np.ndarray:
    """Convert a double-integrator acceleration command to torque if needed.

    Prefer a simulator/inverse-dynamics callback. Without one, this uses a
    nominal diagonal inertia and is only a simulation/debugging placeholder.
    """

    if config.dynamics_model is not None:
        try:
            mass = _mass_matrix(q, config, symbolic=False)
            bias = _bias_forces(q, dq, config, symbolic=False)
            damping = config.model_damping * dq
            tau = mass @ ddq + bias + damping
            if not config.bias_includes_gravity:
                tau = tau + _gravity(q, config, symbolic=False)
            return np.asarray(tau, dtype=float).reshape(NQ)
        except Exception:
            pass
    return config.nominal_inertia_diag * ddq + config.model_damping * dq


def _acceleration_to_torque_expression(q: Any, dq: Any, ddq: Any, config: MPC_CBF_Config, symbolic: bool) -> Any:
    if symbolic:
        if config.dynamics_model is not None:
            try:
                mass = _mass_matrix(q, config, symbolic=True)
                bias = _bias_forces(q, dq, config, symbolic=True)
                damping = _elementwise(_col(config.model_damping, True), dq, True)
                tau = ca.mtimes(mass, ddq) + bias + damping
                if not config.bias_includes_gravity:
                    tau = tau + _gravity(q, config, symbolic=True)
                return tau
            except Exception:
                pass
        return _elementwise(_col(config.nominal_inertia_diag, True), ddq, True) + _elementwise(
            _col(config.model_damping, True), dq, True
        )
    return _acceleration_to_torque(np.asarray(q, dtype=float), np.asarray(dq, dtype=float), np.asarray(ddq, dtype=float), config)


def _pd_torque(q: np.ndarray, dq: np.ndarray, q_des: np.ndarray, dq_des: np.ndarray, config: MPC_CBF_Config) -> np.ndarray:
    tau = config.Kp @ (q_des - q) + config.Kd @ (dq_des - dq)
    tau += _gravity_compensation(q, config)
    return tau


def _gravity_compensation(q: np.ndarray, config: MPC_CBF_Config) -> np.ndarray:
    if config.dynamics_model is None:
        return np.zeros(NQ)
    try:
        value = _call_model(config.dynamics_model, ("gravity", "gravity_forces", "g"), q, required=False)
        if value is not None:
            return np.asarray(value, dtype=float).reshape(NQ)
        if config.bias_includes_gravity:
            zero = np.zeros(NQ)
            value = _call_model(config.dynamics_model, ("bias_forces", "bias", "nonlinear_effects", "coriolis_gravity"), q, zero, required=False)
            if value is not None:
                return np.asarray(value, dtype=float).reshape(NQ)
    except Exception:
        return np.zeros(NQ)
    return np.zeros(NQ)


# -----------------------------------------------------------------------------
# Reference and quaternion helpers
# -----------------------------------------------------------------------------


def _fit_length(array: Optional[np.ndarray], n: int, handling: str) -> Optional[np.ndarray]:
    if array is None:
        return None
    arr = np.asarray(array, dtype=float)
    if arr.shape[0] == n:
        return arr.copy()
    if arr.shape[0] < n:
        pad = np.repeat(arr[-1:].copy(), n - arr.shape[0], axis=0)
        return np.vstack([arr, pad])
    if handling in {"hold_last", "first"}:
        return arr[:n].copy()
    if handling == "downsample":
        indices = np.round(np.linspace(0, arr.shape[0] - 1, n)).astype(int)
        return arr[indices].copy()
    raise ValueError("config.ref_handling must be 'hold_last', 'first', or 'downsample'.")


def _smooth_rows(array: np.ndarray) -> np.ndarray:
    out = array.copy()
    out[1:-1] = 0.25 * array[:-2] + 0.5 * array[1:-1] + 0.25 * array[2:]
    return out


def _clip_joint_references(q_ref: np.ndarray, q_current: np.ndarray, config: MPC_CBF_Config) -> np.ndarray:
    q_safe_min = config.q_min + config.joint_limit_margin
    q_safe_max = config.q_max - config.joint_limit_margin
    clipped = np.clip(q_ref, q_safe_min, q_safe_max)
    if config.max_ref_jump is not None:
        out = np.zeros_like(clipped)
        prev = q_current.copy()
        for k in range(clipped.shape[0]):
            step = np.clip(clipped[k] - prev, -config.max_ref_jump, config.max_ref_jump)
            out[k] = np.clip(prev + step, q_safe_min, q_safe_max)
            prev = out[k]
        clipped = out
    return clipped


def _finite_difference_dq_ref(q_ref: np.ndarray, q_current: np.ndarray, config: MPC_CBF_Config) -> np.ndarray:
    dt = config.dt
    prev = np.vstack([q_current.reshape(1, NQ), q_ref[:-1]])
    dq_ref = (q_ref - prev) / dt
    return np.clip(dq_ref, -config.dq_max, config.dq_max)


def _current_ee_pose(robot_state: dict, config: MPC_CBF_Config) -> np.ndarray:
    if "ee_pose" in robot_state:
        pose = _as_vector(robot_state["ee_pose"], 7, "robot_state['ee_pose']").copy()
        pose[3:7] = _normalize_quaternion(pose[3:7], name="robot_state['ee_pose'][3:7]")
        return pose
    if config.kinematics_model is None:
        raise ValueError("Current EE pose is required for EE delta/velocity actions when no kinematics model is provided.")
    fk = forward_kinematics(_get_required_vector(robot_state, "q", NQ), config, symbolic=False)
    pos = np.asarray(fk["position"], dtype=float).reshape(3)
    quat = np.asarray(fk.get("quaternion", np.array([0.0, 0.0, 0.0, 1.0])), dtype=float).reshape(4)
    quat = _normalize_quaternion(quat, name="forward_kinematics quaternion")
    return np.concatenate([pos, quat])


def _ik_or_hold_q(ee_pos_ref: np.ndarray, ee_quat_ref: np.ndarray, q0: np.ndarray, config: MPC_CBF_Config) -> np.ndarray:
    model = config.kinematics_model
    if model is None:
        return np.repeat(q0.reshape(1, NQ), ee_pos_ref.shape[0], axis=0)
    method = getattr(model, "inverse_kinematics", None)
    if not callable(method):
        method = getattr(model, "ik", None)
    if not callable(method):
        return np.repeat(q0.reshape(1, NQ), ee_pos_ref.shape[0], axis=0)

    q_guess = q0.copy()
    q_refs = []
    for p, quat in zip(ee_pos_ref, ee_quat_ref):
        pose = np.concatenate([p, quat])
        try:
            q_sol = method(pose, q_guess)
        except TypeError:
            q_sol = method(p, quat, q_guess)
        q_sol = np.asarray(q_sol, dtype=float).reshape(NQ)
        q_sol = np.clip(q_sol, config.q_min + config.joint_limit_margin, config.q_max - config.joint_limit_margin)
        q_refs.append(q_sol)
        q_guess = q_sol
    return np.asarray(q_refs, dtype=float)


def _normalize_quaternion(quat: np.ndarray, name: str = "quaternion") -> np.ndarray:
    q = np.asarray(quat, dtype=float).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"{name} has zero, NaN, or Inf norm.")
    return q / norm


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=float,
    )


def _quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return _normalize_quaternion(
        np.array(
            [
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy,
            ]
        ),
        name="euler quaternion",
    )


def _quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    rv = np.asarray(rotvec, dtype=float).reshape(3)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = rv / angle
    s = np.sin(angle * 0.5)
    return np.concatenate([axis * s, [np.cos(angle * 0.5)]])


def _quat_orientation_error_symbolic(q_current: Any, q_ref_np: np.ndarray) -> Any:
    q_cur = _col(q_current, symbolic=True)
    q_ref = _normalize_quaternion(q_ref_np, name="ee_quat_ref")
    # Error quaternion q_err = inv(q_ref) * q_current. The vector part is a
    # small-angle orientation error. This avoids a non-smooth sign flip.
    x1, y1, z1, w1 = -q_ref[0], -q_ref[1], -q_ref[2], q_ref[3]
    x2, y2, z2, w2 = q_cur[0], q_cur[1], q_cur[2], q_cur[3]
    ex = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    ey = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    ez = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return 2.0 * ca.vertcat(ex, ey, ez)


# -----------------------------------------------------------------------------
# Limit clipping helpers
# -----------------------------------------------------------------------------


def _clip_torque_command(tau: np.ndarray, robot_state: dict, config: MPC_CBF_Config, dt: float) -> np.ndarray:
    tau_prev = np.asarray(robot_state.get("tau_prev", np.zeros(NQ)), dtype=float).reshape(NQ)
    lower = np.maximum(-config.tau_max, tau_prev - config.tau_rate_max * dt)
    upper = np.minimum(config.tau_max, tau_prev + config.tau_rate_max * dt)
    return np.clip(np.asarray(tau, dtype=float).reshape(NQ), lower, upper)


def _clip_joint_velocity_command(dq_cmd: np.ndarray, dq_current: np.ndarray, config: MPC_CBF_Config, dt: float) -> np.ndarray:
    lower = np.maximum(-config.dq_max, dq_current - config.ddq_max * dt)
    upper = np.minimum(config.dq_max, dq_current + config.ddq_max * dt)
    return np.clip(np.asarray(dq_cmd, dtype=float).reshape(NQ), lower, upper)


def _clip_joint_position_command(q_cmd: np.ndarray, q_current: np.ndarray, dq_current: np.ndarray, config: MPC_CBF_Config, dt: float) -> np.ndarray:
    q_cmd = np.asarray(q_cmd, dtype=float).reshape(NQ)
    dq_cmd = (q_cmd - q_current) / dt
    dq_cmd = _clip_joint_velocity_command(dq_cmd, dq_current, config, dt)
    q_next = q_current + dt * dq_cmd
    return np.clip(q_next, config.q_min + config.joint_limit_margin, config.q_max - config.joint_limit_margin)


def _previous_input_for_rate(robot_state: dict, config: MPC_CBF_Config, input_type: str) -> np.ndarray:
    if input_type == "torque":
        return np.asarray(robot_state.get("tau_prev", np.zeros(NQ)), dtype=float).reshape(NQ)
    if input_type == "joint_velocity":
        return _get_required_vector(robot_state, "dq", NQ)
    return np.asarray(robot_state.get("ddq_prev", np.zeros(NQ)), dtype=float).reshape(NQ)


# -----------------------------------------------------------------------------
# Generic numeric/CasADi utilities
# -----------------------------------------------------------------------------


def _is_symbolic(value: Any) -> bool:
    if ca is None:
        return False
    return isinstance(value, (ca.MX, ca.SX, ca.DM))


def _col(value: Any, symbolic: bool) -> Any:
    if symbolic:
        if _is_symbolic(value):
            return ca.reshape(value, value.numel(), 1)
        if isinstance(value, (list, tuple)):
            return ca.vertcat(*value)
        return ca.DM(np.asarray(value, dtype=float).reshape(-1, 1))
    return np.asarray(value, dtype=float).reshape(-1)


def _dm(value: Any) -> Any:
    return ca.DM(np.asarray(value, dtype=float).reshape(-1, 1))


def _bounded(opti: Any, lower: np.ndarray, expr: Any, upper: np.ndarray) -> None:
    opti.subject_to(opti.bounded(_dm(lower), expr, _dm(upper)))


def _quad(vector: Any, weight: np.ndarray) -> Any:
    return ca.mtimes([vector.T, ca.DM(weight), vector])


def _elementwise(a: Any, b: Any, symbolic: bool) -> Any:
    if symbolic:
        return ca.times(a, b)
    return np.asarray(a, dtype=float).reshape(-1) * np.asarray(b, dtype=float).reshape(-1)


def _debug_value(opti: Any, var: Any, transpose: bool) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(opti.debug.value(var), dtype=float)
        return arr.T if transpose else arr
    except Exception:
        return None


def _parse_fk_result(result: Any, symbolic: bool, source: str) -> dict[str, Any]:
    if isinstance(result, dict):
        pos = _first_present(result, ("position", "pos", "p", "translation"))
        quat = _first_present(result, ("quaternion", "quat", "orientation", "q"))
        pose = _first_present(result, ("pose", "ee_pose"))
        if pos is None and pose is not None:
            pose_col = _col(pose, symbolic)
            if _length(pose_col) < 3:
                raise ValueError(f"{source} pose must have at least 3 elements.")
            pos = pose_col[0:3]
            if _length(pose_col) >= 7:
                quat = pose_col[3:7]
        if pos is None:
            raise ValueError(f"{source} result must include position/pos/p or pose.")
        parsed = {"position": _col(pos, symbolic)}
        if quat is not None:
            parsed["quaternion"] = _col(quat, symbolic)
        return parsed

    if isinstance(result, tuple) and len(result) >= 1:
        parsed = {"position": _col(result[0], symbolic)}
        if len(result) >= 2 and result[1] is not None:
            parsed["quaternion"] = _col(result[1], symbolic)
        return parsed

    if symbolic:
        if isinstance(result, list):
            result = ca.vertcat(*result)
        vec = _col(result, symbolic=True)
        if _length(vec) == 3:
            return {"position": vec}
        if _length(vec) >= 7:
            return {"position": vec[0:3], "quaternion": vec[3:7]}
    else:
        vec = np.asarray(result, dtype=float).reshape(-1)
        if vec.shape[0] == 3:
            return {"position": vec}
        if vec.shape[0] >= 7:
            return {"position": vec[0:3], "quaternion": vec[3:7]}

    raise ValueError(f"Could not parse {source} result. Expected position(3), pose(7), dict, or tuple.")


def _length(value: Any) -> int:
    if _is_symbolic(value):
        return int(value.numel())
    return int(np.asarray(value).size)


def _first_present(mapping: dict, keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _get_required_vector(mapping: dict, key: str, length: int) -> np.ndarray:
    if key not in mapping:
        raise ValueError(f"robot_state must include '{key}'.")
    return _as_vector(mapping[key], length, f"robot_state['{key}']")


def _as_vector(value: Any, length: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {arr.shape}.")
    return arr


def _assert_finite(name: str, array: np.ndarray) -> None:
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or Inf.")


def _validate_obstacle(obs: dict, idx: int) -> None:
    if not isinstance(obs, dict):
        raise ValueError(f"env_state['obstacles'][{idx}] must be a dictionary.")
    obs_type = obs.get("type")
    if obs_type not in {"sphere", "box"}:
        raise ValueError(f"Obstacle {idx} has unsupported type '{obs_type}'. Expected 'sphere' or 'box'.")
    center = _as_vector(obs.get("center"), 3, f"obstacle {idx} center")
    _assert_finite(f"obstacle {idx} center", center)
    margin = float(obs.get("margin", 0.0))
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError(f"Obstacle {idx} margin must be finite and nonnegative.")
    if obs_type == "sphere":
        radius = float(obs.get("radius", np.nan))
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"Obstacle {idx} sphere radius must be positive and finite.")
    if obs_type == "box":
        size = _as_vector(obs.get("size"), 3, f"obstacle {idx} size")
        _assert_finite(f"obstacle {idx} size", size)
        if np.any(size <= 0.0):
            raise ValueError(f"Obstacle {idx} box size must be positive elementwise.")


# -----------------------------------------------------------------------------
# Minimal smoke test
# -----------------------------------------------------------------------------


def _minimal_test() -> None:
    """Run a deterministic smoke test with random joint references and obstacles."""

    rng = np.random.default_rng(3)
    config = MPC_CBF_Config(
        dt=0.02,
        horizon=5,
        action_type="joint_position",
        control_mode="joint_velocity",
        use_double_integrator_model=True,
        kinematics_model=DummyKinematicsModel(),
        max_solve_time=0.2,
        ipopt_print_level=0,
    )

    q0 = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.0])
    dq0 = np.zeros(NQ)
    action_chunk = q0 + 0.05 * rng.standard_normal((8, NQ))
    action_chunk = np.clip(action_chunk, config.q_min + 0.05, config.q_max - 0.05)

    robot_state = {"q": q0, "dq": dq0, "dt": config.dt, "ee_pose": np.array([0.53, 0.0, 0.51, 0.0, 0.0, 0.0, 1.0])}
    env_state = {
        "obstacles": [
            {"type": "sphere", "center": np.array([0.52, 0.08, 0.55]), "radius": 0.05, "margin": 0.03},
            {"type": "box", "center": np.array([0.45, -0.12, 0.50]), "size": np.array([0.12, 0.08, 0.18]), "margin": 0.02},
        ],
        "workspace_bounds": {
            "lower": np.array([0.20, -0.50, 0.20]),
            "upper": np.array([0.80, 0.50, 0.90]),
            "margin": 0.02,
        },
    }

    control, info = mpc_cbf_franka_controller(action_chunk, robot_state, env_state, config)
    print("control:", control)
    print("success:", info["success"], "status:", info["solver_status"])
    print("min barrier:", info["min_barrier_value"], "fallback:", info["used_fallback"])


if __name__ == "__main__":
    _minimal_test()
