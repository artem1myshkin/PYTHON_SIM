"""
trajectory_controller.py — ПД-регулятор следования по траектории.

Управляет:
  δ — углом поворота передних колёс (боковое управление)
  M_d — моментом тяги (продольное управление, из SpeedPDController)

Закон управления для бокового/курсового канала:
  e_ψ   = ψ_ref(s) − ψ           [ошибка курсового угла]
  e_lat = lateral_error(x_w, y_w, s)  [боковое отклонение, м]

  δ = K_ψ · e_ψ + K_lat · e_lat   [рад]
  |δ| ≤ δ_max

Физика: при ψ_ref > ψ (машина повёрнута правее пути) δ > 0 (поворот влево),
что восстанавливает курс. Аналогично для бокового отклонения.
"""
import numpy as np
from model.trajectory import lateral_error, heading_error, reference
from config import K_PSI, K_LAT, DELTA_MAX, V_REF, KP_SPEED, M_DRIVE_MAX
from config import IDX_X0 as _IX0


class TrajectoryController:
    """Объединённый регулятор скорости и следования по траектории."""

    def __init__(self,
                 v_ref: float = V_REF,
                 kp_speed: float = KP_SPEED,
                 k_psi: float = K_PSI,
                 k_lat: float = K_LAT,
                 delta_max: float = DELTA_MAX):
        self.v_ref     = v_ref
        self.kp_speed  = kp_speed
        self.k_psi     = k_psi
        self.k_lat     = k_lat
        self.delta_max = delta_max

    def drive_torque(self, v: float) -> float:
        """П-регулятор скорости → момент тяги M_d [Н·м]."""
        M_d = self.kp_speed * (self.v_ref - v)
        return float(np.clip(M_d, -M_DRIVE_MAX, M_DRIVE_MAX))

    def steer_angle(self, x_w: float, y_w: float,
                    psi: float, s: float, v: float) -> float:
        """ПД-регулятор курса + Стэнли-член по боковой ошибке → δ [рад].

        При малых скоростях Stanley-терм стабилизирует управление делением на v.
        Добавляем защиту v_min чтобы избежать деления на ноль.
        """
        e_psi = heading_error(psi, s)   # ошибка курса [рад]
        e_lat = lateral_error(x_w, y_w, s)  # боковое отклонение [м]

        v_eff = max(v, 0.5)  # защита от деления на ноль при v→0

        # Stanley controller: δ = e_ψ + arctan(k_lat * e_lat / v)
        delta = self.k_psi * e_psi + np.arctan(self.k_lat * e_lat / v_eff)
        return float(np.clip(delta, -self.delta_max, self.delta_max))

    def __call__(self, t: float,
                 q_dae: np.ndarray, qdot_dae: np.ndarray,
                 x_w: float, y_w: float, psi: float) -> tuple[float, float]:
        """Вычисляет (M_d, δ).

        Возвращает:
          M_d — тяговый момент [Н·м]
          delta — угол поворота колёс [рад]
        """
        s   = q_dae[_IX0]        # дуговая длина = x₀ из DAE
        v   = qdot_dae[_IX0]     # продольная скорость

        M_d   = self.drive_torque(v)
        delta = self.steer_angle(x_w, y_w, psi, s, v)
        return M_d, delta


default_controller = TrajectoryController()
