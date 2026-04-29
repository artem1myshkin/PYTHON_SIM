"""
initial_conditions.py — согласованные начальные условия (версия v2).

Изменения по сравнению с v1:
  - Φ_hy убрана из связей → Phi(q) теперь ∈ ℝ^4 (нет Φ_hy).
  - y0 устанавливается в статическое равновесие подвески:
      y0_eq = R + H_CG − δ_eq,  δ_eq = M_BODY·g / (2·K_SUSP)
  - consistent_ic использует 4 уравнения Phi (вместо 6).
"""
import numpy as np
from scipy.optimize import fsolve
from model.constraints import Phi, D_full
from model.road import h as road_h
from config import (
    R_WHEEL, L_FRONT, L_REAR, H_CG, G,
    M_BODY, K_SUSP,
    N_COORDS,
    IDX_X0, IDX_Y0, IDX_P0,
    IDX_X1, IDX_Y1, IDX_P1,
    IDX_X2, IDX_Y2, IDX_P2,
)

# Статический прогиб подвески в равновесии на плоской дороге:
#   2·K_SUSP·δ_eq = M_BODY·g  (каждый мост несёт половину кузова)
_DELTA_EQ = M_BODY * G / (2.0 * K_SUSP)


def analytic_ic(x0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Аналитически согласованные НУ для плоской дороги h(x0)=0.

    Координаты:
      y₀ = R + H_CG − δ_eq  (кузов в статическом равновесии подвески)
      x₁ = x₀ + L_front,  y₁ = R  (передний мост на дороге)
      x₂ = x₀ − L_rear,   y₂ = R  (задний мост на дороге)
      Все углы φ = 0.

    Проверка: Phi(q₀) == 0  (4 связи: Φ_hx1, Φ_road1, Φ_hx2, Φ_road2).
    """
    R = R_WHEEL
    x1 = x0 + L_FRONT
    x2 = x0 - L_REAR
    q0 = np.zeros(N_COORDS)
    q0[IDX_X0] = x0
    q0[IDX_Y0] = R + H_CG - _DELTA_EQ   # равновесие с подвеской
    q0[IDX_P0] = 0.0
    q0[IDX_X1] = x1
    q0[IDX_Y1] = float(R + road_h(x1))  # Φ_road1 = y1 - R - h(x1) = 0
    q0[IDX_P1] = 0.0
    q0[IDX_X2] = x2
    q0[IDX_Y2] = float(R + road_h(x2))  # Φ_road2 = y2 - R - h(x2) = 0
    q0[IDX_P2] = 0.0

    err = np.max(np.abs(Phi(q0)))
    if err > 1e-8:
        raise RuntimeError(
            f"Аналитические НУ не удовлетворяют связям: |Φ| = {err:.3e}. "
            "Проверьте профиль дороги (h≠0 при x₀)."
        )
    qdot0 = np.zeros(N_COORDS)
    return q0, qdot0


def consistent_ic(q_guess: np.ndarray | None = None,
                  x0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Численно согласованные НУ через fsolve для произвольного h(x).

    С v2: Phi ∈ ℝ^4 → решаем 4 уравнения для 4 неизвестных: y0, x1, y1, x2, y2
    (5 переменных, 4 уравнения — одна степень свободы по y0; y0 берётся из
    аналитического равновесия).
    """
    if q_guess is None:
        try:
            q_guess, _ = analytic_ic(x0)
        except RuntimeError:
            q_guess = np.zeros(N_COORDS)
            R = R_WHEEL
            q_guess[IDX_X0] = x0
            q_guess[IDX_Y0] = R + H_CG - _DELTA_EQ
            q_guess[IDX_X1] = x0 + L_FRONT
            q_guess[IDX_Y1] = R
            q_guess[IDX_X2] = x0 - L_REAR
            q_guess[IDX_Y2] = R

    # Phi имеет 4 уравнения: Φ_hx1, Φ_road1, Φ_hx2, Φ_road2
    # Неизвестные: x1, y1, x2, y2 (4 штуки); x0, y0, φi фиксированы
    free_idx = [IDX_X1, IDX_Y1, IDX_X2, IDX_Y2]
    fixed_q = q_guess.copy()
    fixed_q[IDX_X0] = x0
    fixed_q[IDX_Y0] = q_guess[IDX_Y0]   # равновесное y0
    fixed_q[IDX_P0] = 0.0
    fixed_q[IDX_P1] = 0.0
    fixed_q[IDX_P2] = 0.0

    def residual(free_vals):
        q_try = fixed_q.copy()
        for i, idx in enumerate(free_idx):
            q_try[idx] = free_vals[i]
        return Phi(q_try)   # 4 уравнения = 4 неизвестных → квадратная система

    x_free0 = q_guess[free_idx]
    x_sol, info, ier, msg = fsolve(residual, x_free0, full_output=True)
    q0 = fixed_q.copy()
    for i, idx in enumerate(free_idx):
        q0[idx] = x_sol[i]

    err = np.max(np.abs(Phi(q0)))
    if err > 1e-6:
        import warnings
        warnings.warn(f"НУ согласованы неточно: |Φ| = {err:.3e}. fsolve: {msg}")

    return q0, np.zeros(N_COORDS)
