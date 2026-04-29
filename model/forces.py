"""
forces.py — вектор внешних обобщённых сил F_ext(q, qdot, M_d).

Силы (версия v2 с подвеской):
  1. Тяжесть на все тела.
  2. Тяговый момент M_d на заднее колесо.
  3. Подвеска: пружина-демпфер между кузовом и каждым мостом.

Подвеска (пружина-демпфер по вертикали):
  Замещает жёсткое шарнирное ограничение Φ_hy.
  Сила: F_susp,i = k_s·δ_i + c_s·δ̇_i
  где:
    δ_i  = y_i − y_attach,i  (вертикальный зазор мост–кузов)
    δ̇_i = ẏ_i − ẏ_attach,i  (относительная скорость)
    y_attach,i = y0 + l_ix·sin φ0 + l_iy·cos φ0

  Обобщённые силы от подвески i на всю систему:
    Q_y0  += f_i                (сила на кузов, вверх при δ<0)
    Q_φ0  += f_i·(l_ix·cos φ0 − l_iy·sin φ0)  (момент на кузов)
    Q_yi  -= f_i                (реакция на мост, вниз)

  Статическое равновесие (v=0, h=0):
    δ_eq = M_BODY·g / (2·K_SUSP) — статический ход подвески
"""
import numpy as np
from config import (
    G, M_BODY, M_WHEEL, K_SUSP, C_SUSP,
    ATTACH_FRONT, ATTACH_REAR,
    IDX_X0, IDX_Y0, IDX_P0,
    IDX_X1, IDX_Y1, IDX_P1,
    IDX_X2, IDX_Y2, IDX_P2,
    N_COORDS, M_DRIVE_MAX,
)


def F_gravity() -> np.ndarray:
    """Сила тяжести [0, −m·g, 0, ...] ∈ ℝ^9."""
    F = np.zeros(N_COORDS)
    F[IDX_Y0] = -M_BODY  * G
    F[IDX_Y1] = -M_WHEEL * G
    F[IDX_Y2] = -M_WHEEL * G
    return F


def F_suspension(q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
    """Обобщённые силы подвески (пружина + демпфер) ∈ ℝ^9.

    Физика:
      Подвеска моделирует вертикальную пружину-демпфер между кузовом
      и мостом. Когда колесо наезжает на кочку, мост поднимается, но
      кузов остаётся почти неподвижным — подвеска поглощает энергию.

    Замещает Φ_hy (жёсткий шарнир по y).
    """
    x0, y0, p0 = q[IDX_X0], q[IDX_Y0], q[IDX_P0]
    x1, y1     = q[IDX_X1], q[IDX_Y1]
    x2, y2     = q[IDX_X2], q[IDX_Y2]

    xd0, yd0, pd0 = qdot[IDX_X0], qdot[IDX_Y0], qdot[IDX_P0]
    xd1, yd1      = qdot[IDX_X1], qdot[IDX_Y1]
    xd2, yd2      = qdot[IDX_X2], qdot[IDX_Y2]

    cp, sp = np.cos(p0), np.sin(p0)
    l1x, l1y = ATTACH_FRONT   # (L_FRONT, -H_CG)
    l2x, l2y = ATTACH_REAR    # (-L_REAR, -H_CG)

    # Позиции точек крепления на кузове (в мировой СК):
    #   y_attach = y0 + l_ix·sin φ0 + l_iy·cos φ0
    y_att1 = y0 + l1x * sp + l1y * cp
    y_att2 = y0 + l2x * sp + l2y * cp

    # Скорости точек крепления:
    #   ẏ_attach = ẏ0 + (l_ix·cos φ0 − l_iy·sin φ0)·φ̇0
    ya_dot1 = yd0 + (l1x * cp - l1y * sp) * pd0
    ya_dot2 = yd0 + (l2x * cp - l2y * sp) * pd0

    # Упругое смещение (δ > 0 → мост ВЫШЕ точки крепления → пружина сжата)
    delta1 = y1 - y_att1
    delta2 = y2 - y_att2

    # Скорость смещения
    ddot1  = yd1 - ya_dot1
    ddot2  = yd2 - ya_dot2

    # Суммарная сила подвески (f > 0 → пружина толкает кузов вверх и мост вниз)
    f1 = K_SUSP * delta1 + C_SUSP * ddot1
    f2 = K_SUSP * delta2 + C_SUSP * ddot2

    # Момент подвески на кузов (плечо силы ∂y_att/∂φ0 = l_ix·cos φ0 − l_iy·sin φ0):
    arm1 = l1x * cp - l1y * sp
    arm2 = l2x * cp - l2y * sp

    F = np.zeros(N_COORDS)
    # Кузов: реакция подвески (сила + момент)
    F[IDX_Y0] += f1 + f2
    F[IDX_P0] += f1 * arm1 + f2 * arm2
    # Мосты: сила обратного знака
    F[IDX_Y1] -= f1
    F[IDX_Y2] -= f2
    return F


def F_drive(M_d: float) -> np.ndarray:
    """Тяговый момент M_d [Н·м] на заднее колесо."""
    M_d = float(np.clip(M_d, -M_DRIVE_MAX, M_DRIVE_MAX))
    F = np.zeros(N_COORDS)
    F[IDX_P2] = M_d
    return F


def F_ext(q: np.ndarray, qdot: np.ndarray, M_d: float) -> np.ndarray:
    """Полный вектор обобщённых сил (тяжесть + подвеска + тяга)."""
    return F_gravity() + F_suspension(q, qdot) + F_drive(M_d)
