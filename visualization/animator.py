"""
animator.py — 2D анимация и графики результатов моделирования.

Вид сбоку: кузов (прямоугольник), колёса (окружности со спицей),
профиль дороги, траектория ЦМ кузова.

Графики: скорость, угол тангажа, энергия (проверка модели), реакции связей.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch
from model.road import h as road_h
from solver.dae_solver import compute_energy
from config import (
    R_WHEEL, L_FRONT, L_REAR, H_CG, V_REF,
    N_COORDS,
    IDX_X0, IDX_Y0, IDX_P0,
    IDX_X1, IDX_Y1, IDX_P1,
    IDX_X2, IDX_Y2, IDX_P2,
)

# ── Геометрия кузова для рисования ───────────────────────────────────────────
BODY_WIDTH  = L_FRONT + L_REAR   # 2.7 м
BODY_HEIGHT = 1.2                # м

# Углы прямоугольника кузова в системе кузова (от ЦМ)
_BODY_CORNERS = np.array([
    [ L_FRONT,  0.6],   # перед-верх
    [-L_REAR,   0.6],   # зад-верх
    [-L_REAR,  -0.6],   # зад-низ
    [ L_FRONT, -0.6],   # перед-низ
])


def _rotation_2d(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _wheel_patch(ax, cx, cy, angle, radius, color='k'):
    """Нарисовать колесо: окружность + спица."""
    circle = plt.Circle((cx, cy), radius, fill=False, color=color, lw=1.5)
    ax.add_patch(circle)
    # Спица показывает угол вращения
    ex = cx + radius * np.sin(angle)
    ey = cy - radius * np.cos(angle)
    line, = ax.plot([cx, ex], [cy, ey], color=color, lw=1.5)
    return circle, line


def plot_results(res, save_path: str | None = None):
    """Строит сводный график результатов: кинематика + энергия.

    res — объект OdeResult от scipy.integrate.solve_ivp.
    """
    t  = res.t
    y  = res.y   # shape (18, N_steps)
    q     = y[:N_COORDS, :]
    qdot  = y[N_COORDS:, :]

    x0   = q[IDX_X0];  y0  = q[IDX_Y0]
    p0   = q[IDX_P0]
    x0d  = qdot[IDX_X0]

    # Полная энергия на каждом шаге
    H = np.array([compute_energy(q[:, k], qdot[:, k]) for k in range(len(t))])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Результаты моделирования автомобиля', fontsize=14)

    # ── Скорость ──────────────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(t, x0d, label='ẋ₀ (факт)', color='tab:blue')
    ax.axhline(V_REF, ls='--', color='tab:red', label=f'v_ref = {V_REF} м/с')
    ax.set_xlabel('Время, с'); ax.set_ylabel('Скорость, м/с')
    ax.set_title('Скорость ЦМ кузова')
    ax.legend(); ax.grid(True)

    # ── Угол тангажа ──────────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(t, np.degrees(p0), color='tab:orange')
    ax.set_xlabel('Время, с'); ax.set_ylabel('φ₀, градусы')
    ax.set_title('Угол тангажа кузова')
    ax.grid(True)

    # ── Траектория ЦМ ─────────────────────────────────────────────────────────
    ax = axes[1, 0]
    x_road = np.linspace(np.min(x0) - 1, np.max(x0) + 1, 400)
    ax.fill_between(x_road, road_h(x_road) - 0.3, road_h(x_road),
                    color='sienna', alpha=0.4, label='Дорога')
    ax.plot(x0, y0, color='tab:blue', label='ЦМ кузова')
    ax.set_xlabel('x, м'); ax.set_ylabel('y, м')
    ax.set_title('Траектория ЦМ кузова')
    ax.set_aspect('equal'); ax.legend(); ax.grid(True)

    # ── Интеграл энергии (проверка) ───────────────────────────────────────────
    ax = axes[1, 1]
    dH = H - H[0]
    ax.plot(t, dH, color='tab:green')
    ax.set_xlabel('Время, с'); ax.set_ylabel('ΔH, Дж')
    ax.set_title('Дрейф полной энергии (проверка модели)')
    ax.grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()


def animate(res, interval_ms: int = 30, save_gif: str | None = None):
    """2D-анимация вид сбоку."""
    t  = res.t
    y  = res.y
    q  = y[:N_COORDS, :]

    x0_arr = q[IDX_X0]; y0_arr = q[IDX_Y0]; p0_arr = q[IDX_P0]
    x1_arr = q[IDX_X1]; y1_arr = q[IDX_Y1]; p1_arr = q[IDX_P1]
    x2_arr = q[IDX_X2]; y2_arr = q[IDX_Y2]; p2_arr = q[IDX_P2]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_aspect('equal')

    # Профиль дороги (статика)
    x_min = x0_arr[0] - 2.0
    x_max = x0_arr[-1] + 2.0
    x_road = np.linspace(x_min, x_max, 600)
    y_road = road_h(x_road)
    road_poly = ax.fill_between(x_road, y_road - 0.4, y_road,
                                color='sienna', alpha=0.5)
    road_line, = ax.plot(x_road, y_road, 'k-', lw=1.5)

    # Кузов — прямоугольник (будет обновляться как Polygon)
    body_patch = plt.Polygon(
        np.zeros((4, 2)), closed=True,
        fc='steelblue', ec='navy', lw=2, alpha=0.85
    )
    ax.add_patch(body_patch)

    # Колёса — окружности
    R = R_WHEEL
    circ1 = plt.Circle((0, 0), R, fill=False, color='k', lw=2)
    circ2 = plt.Circle((0, 0), R, fill=False, color='k', lw=2)
    ax.add_patch(circ1); ax.add_patch(circ2)
    spoke1, = ax.plot([], [], 'k-', lw=2)
    spoke2, = ax.plot([], [], 'k-', lw=2)

    # Метка времени
    time_text = ax.text(0.02, 0.93, '', transform=ax.transAxes, fontsize=11)

    ax.set_title('Автомобиль: плоская модель (вид сбоку)')
    ax.set_xlabel('x, м'); ax.set_ylabel('y, м')
    ax.grid(True, alpha=0.3)

    def _body_corners_world(x0, y0, p0):
        R_mat = _rotation_2d(p0)
        return (R_mat @ _BODY_CORNERS.T).T + np.array([x0, y0])

    def _init():
        ax.set_xlim(x_min, x_min + 14)
        ax.set_ylim(-0.6, 3.5)
        return body_patch, circ1, circ2, spoke1, spoke2, time_text

    def _update(frame):
        x0 = x0_arr[frame]; y0 = y0_arr[frame]; p0 = p0_arr[frame]
        x1 = x1_arr[frame]; y1 = y1_arr[frame]; ph1 = p1_arr[frame]
        x2 = x2_arr[frame]; y2 = y2_arr[frame]; ph2 = p2_arr[frame]

        # Сдвигаем камеру вслед за машиной
        ax.set_xlim(x0 - 3.5, x0 + 8.0)

        # Кузов
        corners = _body_corners_world(x0, y0, p0)
        body_patch.set_xy(corners)

        # Колёса
        circ1.set_center((x1, y1))
        circ2.set_center((x2, y2))
        # Спицы (индикатор вращения колеса)
        spoke1.set_data([x1, x1 + R * np.sin(ph1)], [y1, y1 - R * np.cos(ph1)])
        spoke2.set_data([x2, x2 + R * np.sin(ph2)], [y2, y2 - R * np.cos(ph2)])

        time_text.set_text(f't = {t[frame]:.2f} с    v = {y[N_COORDS + IDX_X0, frame]:.2f} м/с')
        return body_patch, circ1, circ2, spoke1, spoke2, time_text

    # Прореживаем кадры (целевые ~25 fps)
    n_frames = len(t)
    fps_target = 1000 / interval_ms
    step = max(1, int(n_frames / (t[-1] * fps_target)))
    frames = range(0, n_frames, step)

    anim = FuncAnimation(fig, _update, frames=frames,
                         init_func=_init, blit=True, interval=interval_ms)

    if save_gif:
        anim.save(save_gif, writer=PillowWriter(fps=int(1000 / interval_ms)))
        print(f'Анимация сохранена: {save_gif}')
    else:
        plt.show()

    return anim
