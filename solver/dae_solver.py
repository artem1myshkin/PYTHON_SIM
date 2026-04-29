"""
dae_solver.py — решатель ДАУ методом понижения индекса + стабилизация Баумгарте.

Алгоритм (разд. 6 math_derivation.md):
  1. Дважды дифференцируем голономные связи → Φ̈ = D_h·q̈ + Γ_h = 0.
  2. Один раз дифференцируем неголономные → D_nh·q̈ + γ_nh = 0.
  3. Добавляем стабилизацию Баумгарте (коррекция дрейфа).
  4. Составляем расширенную линейную систему 17×17 и решаем её на каждом шаге.
  5. Интегрируем вектор состояния y = [q, qdot] методом Radau (scipy.integrate.solve_ivp).

Расширенная система (разд. 6.3):
  [M    -D^T] [q̈ ]   [F_ext                                     ]
  [D     0  ] [λ  ] = [-Γ − 2α·D_h·qdot − β²·Φ  (голономные)    ]
                       [-γ_nh − α_nh·D_nh·qdot   (неголономные)  ]
"""
import numpy as np
from scipy.integrate import solve_ivp
from model.constraints import Phi, D_holo, D_nonholo, D_full, Gamma_holo, Gamma_nonholo
from model.forces import F_ext as compute_Fext
from config import (
    M_BODY, J_BODY, M_WHEEL, J_WHEEL,
    BAUMGARTE_ALPHA, BAUMGARTE_BETA, BAUMGARTE_ALPHA_NH,
    N_COORDS, N_HOLO, N_NONHOLO, N_LAMBDA,
    T_START, T_END, DT_MAX, RTOL, ATOL,
)

# ─── Матрица масс (диагональная, постоянная) ──────────────────────────────────
_M_DIAG = np.array([
    M_BODY, M_BODY, J_BODY,      # кузов B0
    M_WHEEL, M_WHEEL, J_WHEEL,   # передний мост W1
    M_WHEEL, M_WHEEL, J_WHEEL,   # задний мост W2
])
M_MAT = np.diag(_M_DIAG)          # 9×9


def _build_augmented_system(q, qdot, M_d):
    """Строит расширенную матрицу A_aug (15×15) и вектор b (15,).

    С версии v2 подвеска вошла в F_ext(q, qdot, M_d) → система 15×15.
    Возвращает (A_aug, b) для решения [q̈, λ] = A_aug⁻¹ b.
    """
    Dh  = D_holo(q)       # 4×9
    Dnh = D_nonholo(q)    # 2×9
    D   = np.vstack([Dh, Dnh])  # 6×9

    F = compute_Fext(q, qdot, M_d)  # 9,  (теперь включает подвеску)

    Gh  = Gamma_holo(q, qdot)     # 4,
    Gnh = Gamma_nonholo(q, qdot)  # 2,

    phi_h = Phi(q)               # 4, — ошибка голономных связей
    phidot_h = Dh @ qdot         # 4, — скоростная ошибка
    psi_nh   = Dnh @ qdot        # 2, — ошибка скоростных связей

    # Правая часть для ускорений (разд. 6.2 math_derivation.md):
    # Голономные: −Γ_h − 2α·Φ̇_h − β²·Φ_h
    rhs_holo  = -Gh  - 2.0*BAUMGARTE_ALPHA*phidot_h - BAUMGARTE_BETA**2*phi_h
    # Неголономные: −γ_nh − α_nh·Ψ_nh
    rhs_nholo = -Gnh - BAUMGARTE_ALPHA_NH * psi_nh

    # Блочная матрица 15×15:
    #  [M     -D^T ] [q̈] = [F    ]
    #  [D      0   ] [λ]   [rhs  ]
    n, m = N_COORDS, N_LAMBDA          # 9, 6
    A_aug = np.zeros((n + m, n + m))
    A_aug[:n, :n] = M_MAT
    A_aug[:n, n:] = -D.T
    A_aug[n:, :n] = D

    b = np.zeros(n + m)
    b[:n] = F
    b[n : n + N_HOLO] = rhs_holo
    b[n + N_HOLO :]   = rhs_nholo

    return A_aug, b


def compute_accelerations(q, qdot, M_d):
    """Решает расширенную систему; возвращает (q̈, λ).

    Если матрица плохо обусловлена — предупреждает, но продолжает.
    """
    A_aug, b = _build_augmented_system(q, qdot, M_d)
    try:
        sol = np.linalg.solve(A_aug, b)
    except np.linalg.LinAlgError:
        # Сингулярность матрицы — вырожденная конфигурация
        import warnings
        warnings.warn("Матрица ДАУ сингулярна! Проверьте конфигурацию.")
        sol = np.linalg.lstsq(A_aug, b, rcond=None)[0]

    qddot  = sol[:N_COORDS]
    lam    = sol[N_COORDS:]
    return qddot, lam


def make_rhs(controller_fn):
    """Фабрика правой части ОДУ для scipy.integrate.solve_ivp.

    controller_fn(t, q, qdot) → M_d [Н·м].

    ВАЖНО: rhs(t, y) должна быть детерминированной (чистая функция от t и y).
    Никакого глобального состояния — иначе неявные методы (Radau) дадут неверный
    результат из-за многократных вычислений одной точки с разными предположениями.
    """
    def rhs(t, y):
        q    = y[:N_COORDS]
        qdot = y[N_COORDS:]

        M_d = controller_fn(t, q, qdot)          # чистый вызов: f(t, q, qdot)
        qddot, _ = compute_accelerations(q, qdot, M_d)

        return np.concatenate([qdot, qddot])

    return rhs


def run_simulation(q0, qdot0, controller_fn,
                   t_start=T_START, t_end=T_END, dt_max=DT_MAX):
    """Запускает интегрирование ДАУ.

    Возвращает объект OdeResult от scipy (res.t, res.y).
    res.y[i] — i-я координата/скорость по времени.
    """
    y0 = np.concatenate([q0, qdot0])
    rhs = make_rhs(controller_fn)

    res = solve_ivp(
        rhs,
        [t_start, t_end],
        y0,
        method='Radau',          # неявный метод Рунге-Кутты 5-го порядка
        max_step=dt_max,
        rtol=RTOL,
        atol=ATOL,
        dense_output=False,
    )
    if not res.success:
        import warnings
        warnings.warn(f"Интегрирование завершено с ошибкой: {res.message}")
    return res


def compute_energy(q, qdot):
    """Полная механическая энергия H = T + Π для проверки модели.

    Критерий (разд. 11 math_derivation.md): H(t) = const в отсутствие управления.
    """
    from config import G, IDX_Y0, IDX_Y1, IDX_Y2
    T = 0.5 * _M_DIAG @ (qdot**2)   # кинетическая энергия
    Pi = (
        M_BODY  * G * q[IDX_Y0] +
        M_WHEEL * G * q[IDX_Y1] +
        M_WHEEL * G * q[IDX_Y2]
    )
    return T + Pi
