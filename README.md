# Franka Predictive Control

Study predictive manipulator control with control-barrier constraints in a lightweight Python simulation. The repository contains the controller, a simplified plant, obstacle scenarios and result plotting.

## Getting started

Python with NumPy, Matplotlib and CasADi. ROS and a physical Franka robot are not required for the included test harness.

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python test_mpc_cbf_franka_controller.py --test all --steps 5
```

## Project structure

`Function/mpc_cbf_franka_controller.py` implements the controller. `test_mpc_cbf_franka_controller.py` provides fake kinematics/dynamics, scenarios and result plots.

## Configuration

The included simulation uses simplified kinematics and double-integrator dynamics. Controller limits and solver settings are configured in the harness. The fallback path can violate the obstacle constraint, so it must not be treated as a collision guarantee.
