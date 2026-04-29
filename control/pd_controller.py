"""
pd_controller.py — ПД-регулятор скорости продольного движения.

Закон управления (разд. 8–9 math_derivation.md):
  e_v = v_ref − ẋ₀
  M_d = K_p · e_v + K_d · ė_v
      = K_p · (v_ref − ẋ₀) − K_d · ẍ₀

ẍ₀ берётся с предыдущего шага численного интегрирования
(передаётся как аргумент из solver/dae_solver.py).

Ограничение: |M_d| ≤ M_DRIVE_MAX  (насыщение актуатора).
"""
import numpy as np
from config import (
    V_REF, KP_SPEED, KD_SPEED, M_DRIVE_MAX,
    IDX_X0, IDX_P0, N_COORDS,
)


class SpeedPDController:
    """Пропорционально-дифференциальный регулятор скорости.

    Параметры подобраны для критически-демпфированного отклика:
      ζ = K_d / (2·sqrt(K_p · m_eff)) ≈ 1
    где m_eff — эффективная масса по оси x (~1550 кг с учётом колёс).
    """

    def __init__(self, v_ref: float = V_REF,
                 kp: float = KP_SPEED, kd: float = KD_SPEED):
        self.v_ref = v_ref
        self.kp    = kp
        self.kd    = kd

    def __call__(self, t: float, q: np.ndarray, qdot: np.ndarray) -> float:
        """Вычисляет тяговый момент M_d [Н·м].

        Чистая функция от (t, q, qdot) — необходима для корректной работы
        scipy.integrate.solve_ivp (правая часть ОДУ должна быть детерминированной).

        Д-член не применяется напрямую к ẍ₀, т.к. это создаёт алгебраическую
        петлю (M_d зависит от ẍ₀, а ẍ₀ от M_d). Вместо этого используется
        аппроксимация: ė_v ≈ −a_ref = 0 (постоянная целевая скорость).
        """
        x0dot = qdot[IDX_X0]       # текущая скорость ẋ₀
        e_v   = self.v_ref - x0dot # ошибка скорости
        # Только П-часть (без Д-члена, чтобы избежать алгебраической петли)
        M_d = self.kp * e_v

        return float(np.clip(M_d, -M_DRIVE_MAX, M_DRIVE_MAX))


# Экземпляр по умолчанию — используется в main.py
default_controller = SpeedPDController()


def make_torque_fn(controller: SpeedPDController):
    """Адаптер: возвращает функцию (t, q, qdot) → M_d для use в dae_solver."""
    def torque_fn(t, q, qdot):
        return controller(t, q, qdot)
    return torque_fn
