"""
main.py — точка входа симуляции.

Режим 2D (--mode 2d):
  Продольная физика (ДАУ), вид сбоку. Быстро, проверка физики.

Режим 3D (--mode 3d, по умолчанию):
  2D DAE (продольная плоскость) + кинематическая велосипедная модель (горизонт).
  Полная 3D-анимация: кузов, 4 колеса, дорога, траектория.

Физика:
  - ДАУ: шарнирные связи + контакт с дорогой + качение, метод Радо
  - Велосипедная модель: кинематика рыскания, валидна при v < 15 м/с
  - Регулятор: П по скорости + Стэнли по траектории
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use('TkAgg')   # интерактивный бэкенд (или 'Qt5Agg')

from solver.initial_conditions import analytic_ic
from solver.dae_solver import run_simulation, compute_energy
from solver.combined_solver import run_combined, extract_state
from model.bicycle import bike_ic
from model.trajectory import reference as traj_ref
from model.constraints import Phi, D_full
from control.pd_controller import SpeedPDController
from control.trajectory_controller import TrajectoryController
from config import N_COORDS, IDX_X0, V_REF, T_END


# ── 2D-режим ──────────────────────────────────────────────────────────────────

def run_2d():
    print("=" * 60)
    print("  Режим 2D: продольная ДАУ-модель")
    print("=" * 60)

    q0, qdot0 = analytic_ic()
    print(f"  |Φ(q₀)| = {np.max(np.abs(Phi(q0))):.2e}  |D·q̇₀| = {np.max(np.abs(D_full(q0) @ qdot0)):.2e}")

    # Проверка энергии
    def zero(t, q, qdot): return 0.0
    res_e = run_simulation(q0, qdot0, zero, t_end=1.0)
    H = [compute_energy(res_e.y[:N_COORDS, k], res_e.y[N_COORDS:, k])
         for k in range(len(res_e.t))]
    print(f"  ΔH_max (без управления) = {max(abs(h - H[0]) for h in H):.2e} Дж")

    # Основная симуляция
    ctrl = SpeedPDController(v_ref=V_REF)
    res = run_simulation(q0, qdot0, ctrl.__call__, t_end=T_END)
    print(f"  {len(res.t)} шагов  |  {res.message}")
    print(f"  v_final = {res.y[N_COORDS + IDX_X0, -1]:.4f} м/с  (цель {V_REF})")

    from visualization.animator import plot_results, animate
    plot_results(res, save_path='results_2d.png')
    animate(res, interval_ms=40)


# ── 3D-режим ──────────────────────────────────────────────────────────────────

def run_3d():
    import time
    print("=" * 60)
    print("  Режим 3D: ДАУ + велосипедная модель + 3D-рендер")
    print("=" * 60)

    # Начальные условия
    q0, qdot0 = analytic_ic()
    y0_bike = bike_ic(x0=0.0, y0=0.0, psi0=0.0)
    print(f"  |Φ(q₀)| = {np.max(np.abs(Phi(q0))):.2e}")

    # Проверка эталонной траектории
    print("\n  Контрольные точки траектории:")
    for s in [0, 5, 15, 25, 35]:
        xr, yr, pr, k = traj_ref(s)
        print(f"    s={s:5.1f}m → x={xr:.2f} y={yr:.2f} ψ={np.degrees(pr):.1f}°")

    # Совместное интегрирование
    ctrl = TrajectoryController()
    print(f"\n  Интегрирование 0..{T_END} с ...")
    t0 = time.perf_counter()
    res = run_combined(q0, qdot0, y0_bike, ctrl, t_end=T_END)
    dt = time.perf_counter() - t0
    print(f"  {len(res.t)} шагов  |  {dt:.1f} с реального времени  |  {res.message}")

    state = extract_state(res)
    print(f"\n  Итог:")
    print(f"    v_final  = {state['v'][-1]:.3f} м/с  (цель {V_REF})")
    print(f"    s_final  = {state['s'][-1]:.1f} м  (пройденный путь)")
    print(f"    x_world  = {state['x_w'][-1]:.1f} м")
    print(f"    y_world  = {state['y_w'][-1]:.1f} м")
    print(f"    ψ_final  = {np.degrees(state['psi'][-1]):.1f}°")
    print(f"    θ_max    = {np.degrees(np.max(np.abs(state['pitch']))):.2f}°  (тангаж при кочке)")
    print(f"    Δz_body  = {(np.max(state['z_body']) - np.min(state['z_body']))*1000:.1f} мм  (вертикальный ход кузова)")

    # Статический 3D-график
    from visualization.renderer_3d import plot_results_3d, animate_3d
    plot_results_3d(state, save_path='results_3d.png')

    # 3D-анимация
    print("\n  Запуск 3D-анимации (закройте окно для завершения)...")
    animate_3d(state, interval_ms=50, save_path=None)


# ── Точка входа ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Симуляция автомобиля')
    parser.add_argument('--mode', choices=['2d', '3d'], default='3d',
                        help='Режим: 2d (только продольная ДАУ) или 3d (полная модель)')
    args = parser.parse_args()

    if args.mode == '2d':
        run_2d()
    else:
        run_3d()
