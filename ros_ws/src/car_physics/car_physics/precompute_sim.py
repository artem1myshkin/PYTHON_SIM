"""
precompute_sim.py — запускает DAE-симуляцию и сохраняет результат в NPZ.

Запуск (в WSL, из папки PYTHON_SIM):
    python ros_ws/src/car_physics/car_physics/precompute_sim.py

Или через ROS entry-point после сборки пакета:
    ros2 run car_physics precompute_sim

Выходной файл: PYTHON_SIM/sim_result.npz
    Ключи: t, x_w, y_w, psi, z_body, pitch,
           phi_fw, phi_rw, z_fw, z_rw, v, s, delta
"""

import sys
import os
import time
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Путь к PYTHON_SIM (добавляем в sys.path чтобы импортировать наш solver)
# Скрипт лежит в  ros_ws/src/car_physics/car_physics/precompute_sim.py
# Корень проекта:  ../../../../../../  (4 уровня вверх от car_physics/)
# ──────────────────────────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, '..', '..', '..', '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from solver.initial_conditions import analytic_ic
from solver.combined_solver import run_combined, extract_state
from model.bicycle import bike_ic
from control.trajectory_controller import TrajectoryController
from config import T_END, V_REF


def run_and_save(output_path: str | None = None) -> str:
    """Запускает симуляцию, сохраняет NPZ. Возвращает путь к файлу."""
    if output_path is None:
        output_path = os.path.join(_PROJECT_ROOT, 'sim_result.npz')

    print('=' * 60)
    print('  Precompute DAE car simulation')
    print(f'  T_END  = {T_END} s   V_REF = {V_REF} m/s')
    print(f'  Output -> {output_path}')
    print('=' * 60)

    q0, qdot0 = analytic_ic()
    y0_bike   = bike_ic(x0=0.0, y0=0.0, psi0=0.0)
    ctrl      = TrajectoryController()

    t0  = time.perf_counter()
    res = run_combined(q0, qdot0, y0_bike, ctrl, t_end=T_END)
    dt  = time.perf_counter() - t0
    print(f'  Done: {len(res.t)} steps in {dt:.2f} s real time')
    print(f'  Solver: {res.message}')

    state = extract_state(res)

    # Угол руля: аппроксимируем из ψ̇ и v (точный δ надо логировать в combined_solver)
    v_safe = np.maximum(state['v'], 0.1)
    from config import WHEELBASE
    delta_approx = np.arctan2(
        np.gradient(state['psi'], state['t']) * WHEELBASE,
        v_safe
    )
    delta_approx = np.clip(delta_approx, -0.55, 0.55)

    np.savez_compressed(
        output_path,
        t       = state['t'],
        x_w     = state['x_w'],
        y_w     = state['y_w'],
        psi     = state['psi'],
        z_body  = state['z_body'],
        pitch   = state['pitch'],
        phi_fw  = state['phi_fw'],
        phi_rw  = state['phi_rw'],
        z_fw    = state['z_fw'],
        z_rw    = state['z_rw'],
        v       = state['v'],
        s       = state['s'],
        delta   = delta_approx,
    )
    print(f'  Saved: {output_path}')
    print(f'  v_final  = {state["v"][-1]:.3f} m/s')
    print(f'  psi_final= {np.degrees(state["psi"][-1]):.1f} deg')
    return output_path


def main():
    # Разбираем аргумент --output если передан
    import argparse
    parser = argparse.ArgumentParser(description='Precompute DAE simulation -> NPZ')
    parser.add_argument('--output', default=None,
                        help='Path to output .npz file (default: PYTHON_SIM/sim_result.npz)')
    args = parser.parse_args()
    run_and_save(args.output)


if __name__ == '__main__':
    main()
