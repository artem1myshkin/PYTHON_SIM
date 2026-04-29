"""
constraints.py — кинематические связи системы (версия v2 с подвеской).

Голономные связи (N_HOLO = 4):
  Φ₁: шарнир W1, x-компонента  (Φ_hx1)
  Φ₂: контакт W1 с дорогой     (Φ_road1)
  Φ₃: шарнир W2, x-компонента  (Φ_hx2)
  Φ₄: контакт W2 с дорогой     (Φ_road2)

Φ_hy1, Φ_hy2 (шарниры по y) УДАЛЕНЫ — заменены пружиной-демпфером
в model/forces.py::F_suspension(). Это даёт реалистичный ход подвески.

Неголономные связи (N_NONHOLO = 2):
  Ψ₁: качение W1 без проскальзывания
  Ψ₂: качение W2 без проскальзывания

Система: 9 DOF, 6 связей → расширенная матрица 15×15.
"""
import numpy as np
from model.road import h, dh, ddh
from config import (
    ATTACH_FRONT, ATTACH_REAR, R_WHEEL,
    N_COORDS, N_HOLO, N_NONHOLO,
    IDX_X0, IDX_Y0, IDX_P0,
    IDX_X1, IDX_Y1, IDX_P1,
    IDX_X2, IDX_Y2, IDX_P2,
)

# Строки D_holo (4 голономных):
_H1X = 0   # шарнир W1, x
_R1  = 1   # контакт W1 с дорогой
_H2X = 2   # шарнир W2, x
_R2  = 3   # контакт W2 с дорогой
# Строки D_nonholo (2×9):
_ROLL1 = 0
_ROLL2 = 1


def Phi(q: np.ndarray) -> np.ndarray:
    """Вектор голономных связей Φ(q) ∈ ℝ^4.

    Φ_hx: шарнир по x (горизонтальное соединение кузов–мост):
      x_i − x0 − l_ix·cos φ0 + l_iy·sin φ0 = 0

    Φ_road: контакт колеса с дорогой (y_i = R + h(x_i)):
      y_i − R − h(x_i) = 0

    Ограничение по y (Φ_hy) заменено пружиной-демпфером → не включается в Φ.
    """
    x0, y0, p0 = q[IDX_X0], q[IDX_Y0], q[IDX_P0]
    x1, y1     = q[IDX_X1], q[IDX_Y1]
    x2, y2     = q[IDX_X2], q[IDX_Y2]

    cp, sp = np.cos(p0), np.sin(p0)
    l1x, l1y = ATTACH_FRONT
    l2x, l2y = ATTACH_REAR
    R = R_WHEEL

    phi = np.zeros(N_HOLO)
    # Шарнир W1 (только x): Φ_hx1
    phi[_H1X] = x1 - x0 - l1x * cp + l1y * sp
    # Контакт W1 с дорогой
    phi[_R1]  = y1 - R - h(x1)
    # Шарнир W2 (только x): Φ_hx2
    phi[_H2X] = x2 - x0 - l2x * cp + l2y * sp
    # Контакт W2 с дорогой
    phi[_R2]  = y2 - R - h(x2)
    return phi


def D_holo(q: np.ndarray) -> np.ndarray:
    """Якобиан голономных связей D_h = ∂Φ/∂q ∈ ℝ^{4×9}."""
    p0 = q[IDX_P0]
    x1 = q[IDX_X1]
    x2 = q[IDX_X2]

    cp, sp = np.cos(p0), np.sin(p0)
    l1x, l1y = ATTACH_FRONT
    l2x, l2y = ATTACH_REAR

    # α_i = ∂Φ_{hx,i}/∂φ0 = l_ix·sin φ0 + l_iy·cos φ0
    a1 = l1x * sp + l1y * cp
    a2 = l2x * sp + l2y * cp

    dh1 = float(dh(x1))
    dh2 = float(dh(x2))

    D = np.zeros((N_HOLO, N_COORDS))
    # Строки: [x0, y0, p0,  x1, y1, p1,  x2, y2, p2]
    #          0    1   2    3   4   5    6   7   8
    # Φ₁ = x1 − x0 − l1x·cp + l1y·sp
    D[_H1X, IDX_X0] = -1.0;  D[_H1X, IDX_P0] = a1;  D[_H1X, IDX_X1] = 1.0
    # Φ₂ = y1 − R − h(x1)
    D[_R1,  IDX_X1] = -dh1;  D[_R1,  IDX_Y1] = 1.0
    # Φ₃ = x2 − x0 − l2x·cp + l2y·sp
    D[_H2X, IDX_X0] = -1.0;  D[_H2X, IDX_P0] = a2;  D[_H2X, IDX_X2] = 1.0
    # Φ₄ = y2 − R − h(x2)
    D[_R2,  IDX_X2] = -dh2;  D[_R2,  IDX_Y2] = 1.0
    return D


def D_nonholo(q: np.ndarray) -> np.ndarray:
    """Якобиан неголономных связей качения D_nh ∈ ℝ^{2×9}."""
    x1 = q[IDX_X1]
    x2 = q[IDX_X2]
    R = R_WHEEL

    h1p = float(dh(x1))
    h2p = float(dh(x2))
    theta1 = np.arctan(h1p)
    theta2 = np.arctan(h2p)
    c1, s1 = np.cos(theta1), np.sin(theta1)
    c2, s2 = np.cos(theta2), np.sin(theta2)

    Dnh = np.zeros((N_NONHOLO, N_COORDS))
    Dnh[_ROLL1, IDX_X1] = -c1;  Dnh[_ROLL1, IDX_Y1] = -s1;  Dnh[_ROLL1, IDX_P1] = R
    Dnh[_ROLL2, IDX_X2] = -c2;  Dnh[_ROLL2, IDX_Y2] = -s2;  Dnh[_ROLL2, IDX_P2] = R
    return Dnh


def D_full(q: np.ndarray) -> np.ndarray:
    """Полная матрица Якоби D = [D_holo; D_nonholo] ∈ ℝ^{6×9}."""
    return np.vstack([D_holo(q), D_nonholo(q)])


def Gamma_holo(q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
    """Квадратично-скоростной вектор Γ_h ∈ ℝ^4.

    Из Φ̈ = D_h·q̈ + Γ_h = 0 (Баумгарте: −Γ − 2α·Φ̇ − β²·Φ).
    """
    p0 = q[IDX_P0]
    x1 = q[IDX_X1];  xd1 = qdot[IDX_X1]
    x2 = q[IDX_X2];  xd2 = qdot[IDX_X2]
    pd0 = qdot[IDX_P0]

    cp, sp = np.cos(p0), np.sin(p0)
    l1x, l1y = ATTACH_FRONT
    l2x, l2y = ATTACH_REAR

    Gamma = np.zeros(N_HOLO)
    # Γ_{hx1}: (l1x·cos φ0 − l1y·sin φ0)·φ̇₀²
    Gamma[_H1X] = (l1x * cp - l1y * sp) * pd0**2
    # Γ_{road1}: −h''(x1)·ẋ₁²
    Gamma[_R1]  = -float(ddh(x1)) * xd1**2
    # Γ_{hx2}
    Gamma[_H2X] = (l2x * cp - l2y * sp) * pd0**2
    # Γ_{road2}
    Gamma[_R2]  = -float(ddh(x2)) * xd2**2
    return Gamma


def Gamma_nonholo(q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
    """Квадратично-скоростной вектор γ_nh ∈ ℝ^2 для связей качения."""
    x1 = q[IDX_X1];  xd1 = qdot[IDX_X1];  yd1 = qdot[IDX_Y1]
    x2 = q[IDX_X2];  xd2 = qdot[IDX_X2];  yd2 = qdot[IDX_Y2]

    gamma = np.zeros(N_NONHOLO)
    for k, (x, xd, yd) in enumerate([(x1, xd1, yd1), (x2, xd2, yd2)]):
        hp  = float(dh(x))
        hpp = float(ddh(x))
        theta   = np.arctan(hp)
        theta_d = hpp * xd / (1.0 + hp**2)
        c, s    = np.cos(theta), np.sin(theta)
        gamma[k] = theta_d * (s * xd - c * yd)
    return gamma


def Gamma_full(q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
    """Полный вектор Γ = [Γ_holo; γ_nonholo] ∈ ℝ^6."""
    return np.concatenate([Gamma_holo(q, qdot), Gamma_nonholo(q, qdot)])
