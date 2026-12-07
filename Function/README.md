# MPC-CBF Franka Controller

This directory contains the controller implementation:

```text
mpc_cbf_franka_controller.py
```

The main function is:

```python
mpc_cbf_franka_controller(action_chunk, robot_state, env_state, config, warm_start=None)
```

It takes a VLA action chunk, turns it into a reference trajectory, solves a
model predictive control problem with control barrier function constraints, and
returns the first low-level robot command.

In simpler terms: it filters a desired motion through robot limits, dynamics,
obstacle constraints, and fallback logic before sending one safe command.

## Main Pieces

```text
MPC_CBF_Config                 Configuration dataclass.
mpc_cbf_franka_controller      Main controller entry point.
build_reference_trajectory     Converts action chunks to MPC references.
build_mpc_problem              Builds the CasADi/Ipopt optimization problem.
solve_mpc                      Solves the optimization problem.
extract_control                Converts optimized input to the requested control command.
fallback_controller            Produces a conservative command when solving fails or times out.
```

Most users should only need `MPC_CBF_Config` and
`mpc_cbf_franka_controller`.

## Dependencies

Required:

```text
numpy
casadi
```

Install CasADi in the `lerobot` environment:

```bash
conda install -n lerobot -c conda-forge casadi
```

or:

```bash
/opt/anaconda3/envs/lerobot/bin/python -m pip install casadi
```

## Inputs

### `action_chunk`

A 2D NumPy array with one reference per row.

Supported `config.action_type` values:

```text
joint_position   action_chunk shape: (N_ref, 7)
joint_delta      action_chunk shape: (N_ref, 7)
ee_pose          action_chunk shape: (N_ref, 7), as [x, y, z, qx, qy, qz, qw]
ee_delta_pose    action_chunk shape: (N_ref, 6) or (N_ref, 7)
ee_velocity      action_chunk shape: (N_ref, 6)
```

For the current test harness, `joint_position` is the most direct path.

### `robot_state`

A dictionary describing the current robot state.

Required keys:

```python
robot_state = {
    "q": np.zeros(7),     # joint positions
    "dq": np.zeros(7),    # joint velocities
}
```

Useful optional keys:

```python
robot_state = {
    "tau_prev": np.zeros(7),   # previous torque command
    "ddq_prev": np.zeros(7),   # previous acceleration command
    "dt": 0.02,                # timestep override
    "ee_pose": np.zeros(7),    # current EE pose if already available
}
```

### `env_state`

A dictionary describing obstacles and workspace limits.

No obstacles:

```python
env_state = {"obstacles": []}
```

Sphere obstacle:

```python
env_state = {
    "obstacles": [
        {
            "type": "sphere",
            "center": np.array([0.5, 0.0, 0.5]),
            "radius": 0.08,
            "margin": 0.02,
        }
    ]
}
```

Box obstacle:

```python
env_state = {
    "obstacles": [
        {
            "type": "box",
            "center": np.array([0.5, 0.0, 0.5]),
            "size": np.array([0.2, 0.2, 0.2]),
            "margin": 0.02,
        }
    ]
}
```

Workspace bounds:

```python
env_state = {
    "workspace_bounds": {
        "lower": np.array([0.0, -0.5, 0.1]),
        "upper": np.array([1.0, 0.5, 1.0]),
        "margin": 0.02,
    }
}
```

### `config`

Create a config with:

```python
from Function.mpc_cbf_franka_controller import MPC_CBF_Config

config = MPC_CBF_Config()
```

Important fields:

```text
dt                         Control timestep.
horizon                    MPC prediction horizon.
action_type                How to interpret action_chunk.
control_mode               Output command type.
use_double_integrator_model True for simple simulator testing.
dynamics_model             Required for full torque dynamics.
kinematics_model           Required for EE tracking and obstacle CBFs.
max_solve_time             Wall-time budget before fallback is used.
fallback_mode              Fallback command behavior.
```

Supported `control_mode` values:

```text
torque
joint_velocity
joint_position
joint_impedance_target
```

For quick software testing:

```python
config.control_mode = "torque"
config.use_double_integrator_model = True
config.max_solve_time = 0.50
```

For full torque dynamics:

```python
config.control_mode = "torque"
config.use_double_integrator_model = False
config.dynamics_model = your_dynamics_model
```

## Model Callback Interfaces

The controller is model-agnostic. It expects your model objects to expose simple
methods.

### Kinematics model

Provide one of these:

```python
kinematics_model.forward_kinematics(q)
kinematics_model.fk(q)
kinematics_model.ee_pose(q)
kinematics_model.ee_position(q)
```

Preferred return format for `forward_kinematics(q)`:

```python
{
    "position": np.array([x, y, z]),
    "quaternion": np.array([qx, qy, qz, qw]),
}
```

If link collision CBFs are enabled, also provide:

```python
kinematics_model.get_collision_points(q)
```

with entries like:

```python
[
    {
        "name": "link_1",
        "position": np.array([x, y, z]),
        "radius": 0.04,
    }
]
```

### Dynamics model

For full torque dynamics, provide:

```python
dynamics_model.mass_matrix(q)
dynamics_model.bias_forces(q, dq)
dynamics_model.gravity(q)
```

The symbolic MPC path passes CasADi symbolic variables into these callbacks. If
your model cannot handle symbolic inputs, use:

```python
config.use_double_integrator_model = True
```

for software testing, or add symbolic-compatible model wrappers.

## Return Values

The controller returns:

```python
control, info = mpc_cbf_franka_controller(...)
```

`control` is the first low-level command, shaped according to
`config.control_mode`:

```text
torque                  shape (7,)
joint_velocity          shape (7,)
joint_position          shape (7,)
joint_impedance_target  shape (14,), [q_des, dq_des]
```

`info` is a diagnostics dictionary:

```text
success               True when MPC solve was accepted.
solver_status         Raw solver status or exception message.
cost                  MPC objective value.
solve_time            Solve time in seconds.
u_sequence            Optimized control sequence.
x_sequence            Optimized state sequence.
min_barrier_value     Minimum predicted barrier value.
active_constraints    Counts of near-active constraints.
used_fallback         True when fallback command was returned.
fallback_reason       Reason fallback was used.
warm_start            Data to pass into the next controller call.
```

## Minimal Example

```python
import numpy as np

from Function.mpc_cbf_franka_controller import (
    MPC_CBF_Config,
    DummyDynamicsModel,
    DummyKinematicsModel,
    mpc_cbf_franka_controller,
)

config = MPC_CBF_Config()
config.dt = 0.02
config.horizon = 10
config.action_type = "joint_position"
config.control_mode = "torque"
config.use_double_integrator_model = True
config.dynamics_model = DummyDynamicsModel()
config.kinematics_model = DummyKinematicsModel()
config.max_solve_time = 0.50

robot_state = {
    "q": np.array([0.0, -0.6, 0.0, -2.1, 0.0, 1.7, 0.0]),
    "dq": np.zeros(7),
    "tau_prev": np.zeros(7),
    "dt": config.dt,
}

q_goal = np.array([0.4, -0.4, 0.2, -1.8, 0.2, 1.5, -0.2])
action_chunk = np.linspace(robot_state["q"], q_goal, config.horizon + 1)
env_state = {"obstacles": []}

control, info = mpc_cbf_franka_controller(
    action_chunk=action_chunk,
    robot_state=robot_state,
    env_state=env_state,
    config=config,
)

print(control)
print(info["success"], info["solver_status"])
```

## Closed-Loop Usage

For repeated control calls, pass `info["warm_start"]` into the next call:

```python
warm_start = None

for _ in range(100):
    control, info = mpc_cbf_franka_controller(
        action_chunk=action_chunk,
        robot_state=robot_state,
        env_state=env_state,
        config=config,
        warm_start=warm_start,
    )

    warm_start = info["warm_start"]
    # Send control to simulator or robot, then update robot_state.
```

## Practical Tuning Notes

Start simple:

```text
use_double_integrator_model = True
use_ee_cbf = False
use_link_collision_cbf = False
obstacles = []
```

Then add features one at a time:

```text
1. Joint tracking.
2. End-effector tracking.
3. Sphere or box obstacle CBFs.
4. Link collision points.
5. Full dynamics.
```

If every step falls back, inspect:

```text
info["solver_status"]
info["fallback_reason"]
info["solve_time"]
info["min_barrier_value"]
```

Common causes:

```text
CasADi or IPOPT is unavailable.
max_solve_time is too small for the horizon.
The initial state violates limits.
The obstacle constraints are infeasible.
A kinematics or dynamics callback raised an exception.
The model callbacks do not support CasADi symbolic inputs.
```

## Relationship to the Test File

The repository-level `README.md` explains
`test_mpc_cbf_franka_controller.py`, which is the easiest way to see this
controller run without a real simulator.

Use the test first for a quick sanity check:

```bash
/opt/anaconda3/envs/lerobot/bin/python test_mpc_cbf_franka_controller.py --test all --steps 5
```
