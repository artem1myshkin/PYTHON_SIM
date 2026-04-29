"""
combined_solver.py — совместное интегрирование 2D DAE и велосипедной модели.

Объединённый вектор состояния (21 компонента):
  y = [q_dae (9), qdot_dae (9), x_w, y_w, psi]

  q_dae, qdot_dae — из 2D DAE (продольная плоскость: x=дуговая длина, y=высота)
  x_w, y_w        — мировые координаты проекции ЦМ (горизонтальная плоскость)
  psi             — курсовой угол [рад]

Правая часть ОДУ:
  [0:9]   = qdot_dae                          (скорости → координаты)
  [9:18]  = qddot_dae(q, qdot, M_d)           (из расширенной системы ДАУ 17×17)
  [18]    = v · cos ψ                          (велосипедная модель)
  [19]    = v · sin ψ
  [20]    = v · tan(δ) / L

Связь 2D DAE ↔ велосипедная модель:
  v (продольная скорость) = qdot_dae[IDX_X0] → входит в bicycle_rhs
  M_d (момент тяги)       = controller.drive_torque(v) → входит в DAE
  δ (руль)                = controller.steer_angle(...) → входит в bicycle_rhs

Физическая обоснованность декаплинга:
  2D DAE работает в криволинейной СК пути (Frenet: s=дуговая длина, n=высота).
  Велосипедная модель даёт мировые координаты при условии малой кривизны пути.
  Ошибка аппроксимации: O(κ²) ≈ (1/R)² → пренебрежимо мала при R=15м, v=5м/с.
"""
import numpy as np
from scipy.integrate import solve_ivp

from solver.dae_solver import compute_accelerations
from model.bicycle import bicycle_rhs, N_BIKE, IDX_XW, IDX_YW, IDX_PSI
from config import (
    N_COORDS, IDX_X0, IDX_Y0, IDX_P0,
    T_START, T_END, DT_MAX, RTOL, ATOL,
)

# Размеры блоков в объединённом векторе состояния
_N_DAE  = 2 * N_COORDS   # 18: q и qdot
_N_TOT  = _N_DAE + N_BIKE  # 21: + велосипед


def make_combined_rhs(controller):
    """Фабрика правой части совместного ОДУ.

    controller(t, q_dae, qdot_dae, x_w, y_w, psi) → (M_d, delta)
    """
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        q_dae    = y[:N_COORDS]
        qdot_dae = y[N_COORDS:_N_DAE]
        x_w  = y[_N_DAE + IDX_XW]
        y_w  = y[_N_DAE + IDX_YW]
        psi  = y[_N_DAE + IDX_PSI]

        # Управление: момент тяги + угол руля
        M_d, delta = controller(t, q_dae, qdot_dae, x_w, y_w, psi)

        # 2D DAE: ускорения q̈
        qddot, _ = compute_accelerations(q_dae, qdot_dae, M_d)

        # Велосипедная модель: v = ẋ₀ из DAE
        v = qdot_dae[IDX_X0]
        y_bike  = np.array([x_w, y_w, psi])
        dy_bike = bicycle_rhs(y_bike, v, delta)

        return np.concatenate([qdot_dae, qddot, dy_bike])

    return rhs


def run_combined(q0_dae, qdot0_dae, y0_bike, controller,
                 t_start=T_START, t_end=T_END, dt_max=DT_MAX):
    """Запускает совместную симуляцию.

    Возвращает объект OdeResult (res.t, res.y с 21 строкой).
    """
    y0 = np.concatenate([q0_dae, qdot0_dae, y0_bike])
    rhs = make_combined_rhs(controller)

    res = solve_ivp(
        rhs,
        [t_start, t_end],
        y0,
        method='Radau',
        max_step=dt_max,
        rtol=RTOL,
        atol=ATOL,
        dense_output=False,
    )
    if not res.success:
        import warnings
        warnings.warn(f"Совместный решатель: {res.message}")
    return res


def extract_state(res):
    """Разбивает res.y на именованные массивы для удобства.

    Возвращает dict:
      't'       — time array
      'q'       — q_dae  (9, N)
      'qdot'    — qdot_dae (9, N)
      'x_w'     — мировая X (N,)
      'y_w'     — мировая Y (N,)
      'psi'     — рыскание (N,)
      'v'       — продольная скорость (N,)
      'z_body'  — высота ЦМ кузова = q[IDX_Y0] (N,)
      'pitch'   — тангаж кузова = q[IDX_P0] (N,)
      'z_fw'    — высота центра переднего колеса = q[IDX_Y1] (N,)
      'z_rw'    — высота центра заднего колеса = q[IDX_Y2] (N,)
      'phi_fw'  — угол вращения переднего колеса (N,)
      'phi_rw'  — угол вращения заднего колеса (N,)
      's'       — дуговая длина = q[IDX_X0] (N,)
    """
    from config import IDX_X0, IDX_Y0, IDX_P0, IDX_X1, IDX_Y1, IDX_P1, IDX_X2, IDX_Y2, IDX_P2
    y = res.y
    q    = y[:N_COORDS]
    qdot = y[N_COORDS:_N_DAE]
    return {
        't':      res.t,
        'q':      q,
        'qdot':   qdot,
        'x_w':    y[_N_DAE + IDX_XW],
        'y_w':    y[_N_DAE + IDX_YW],
        'psi':    y[_N_DAE + IDX_PSI],
        'v':      qdot[IDX_X0],
        's':      q[IDX_X0],
        'z_body': q[IDX_Y0],
        'pitch':  q[IDX_P0],
        'z_fw':   q[IDX_Y1],
        'z_rw':   q[IDX_Y2],
        'phi_fw': q[IDX_P1],
        'phi_rw': q[IDX_P2],
    }
