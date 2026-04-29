"""
renderer_3d.py — 3D-визуализация автомобиля (matplotlib + mpl_toolkits.mplot3d).

Что рисуется:
  - Поверхность дороги с кочкой (3D mesh)
  - Кузов: параллелепипед с учётом тангажа и рыскания
  - 4 колеса: диски с правильной ориентацией + угол поворота рулевых
  - Линии подвески: кузов ↔ центр колеса (вертикальные)
  - Эталонная траектория (пунктир)
  - Реальная траектория (сплошная)
  - Анимация + возможность сохранить GIF/MP4

Трансформации (разд. геометрия 3D):
  Вектор P в системе кузова → мировые координаты:
    P_world = P_cg + R_yaw(ψ) @ R_pitch(θ) @ P_body
  где R_yaw = Rz(ψ), R_pitch = Ry(θ).
  Угол крена не моделируется (φ_roll = 0).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

from model.road import h as road_h
from model.trajectory import reference as traj_ref
from config import (
    R_WHEEL, L_FRONT, L_REAR, H_CG, TRACK_WIDTH,
    BODY_FRONT_OVERHANG, BODY_REAR_OVERHANG,
    BODY_Z_BOTTOM, BODY_Z_TOP,
    TRAJ_TOTAL_ARC, TRAJ_STRAIGHT_LEN, TRAJ_TURN_RADIUS, TRAJ_TURN_ANGLE,
    N_COORDS, IDX_X0, IDX_Y0, IDX_P0, IDX_P1, IDX_P2,
)

# ── Вспомогательные функции поворота ────────────────────────────────────────

def _Ry(theta: float) -> np.ndarray:
    """Матрица поворота вокруг оси Y на угол theta (тангаж)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _Rz(psi: float) -> np.ndarray:
    """Матрица поворота вокруг оси Z на угол psi (рыскание)."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _body_transform(psi: float, pitch: float) -> np.ndarray:
    """Матрица поворота кузова: R_world_body = Rz(ψ) @ Ry(θ)."""
    return _Rz(psi) @ _Ry(pitch)


def _disk_pts(center: np.ndarray, normal: np.ndarray,
              radius: float, n: int = 24) -> np.ndarray:
    """Создаёт N точек на окружности (диск колеса) в 3D.

    center : (3,) — центр диска
    normal : (3,) — нормаль к плоскости диска (направление оси колеса)
    radius : радиус
    n      : число точек
    """
    normal = normal / np.linalg.norm(normal)
    # Выбираем вектор, не параллельный normal
    ref = np.array([1., 0., 0.]) if abs(normal[0]) < 0.9 else np.array([0., 1., 0.])
    u = np.cross(normal, ref); u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=True)
    pts = center + radius * (np.outer(np.cos(angles), u) +
                             np.outer(np.sin(angles), v))
    return pts   # (n, 3)


def _box_faces(corners: np.ndarray) -> list[np.ndarray]:
    """6 граней параллелепипеда из 8 вершин.

    Порядок вершин (в системе кузова):
      0: (+a, +w, z_low)   1: (+a, -w, z_low)
      2: (-b, -w, z_low)   3: (-b, +w, z_low)
      4: (+a, +w, z_hi)    5: (+a, -w, z_hi)
      6: (-b, -w, z_hi)    7: (-b, +w, z_hi)
    """
    idx = [
        [0, 1, 2, 3],   # нижняя грань
        [4, 5, 6, 7],   # верхняя грань
        [0, 1, 5, 4],   # передняя грань
        [3, 2, 6, 7],   # задняя грань
        [0, 3, 7, 4],   # левая грань
        [1, 2, 6, 5],   # правая грань
    ]
    return [corners[f] for f in idx]


def _car_corners_body() -> np.ndarray:
    """8 вершин кузова в системе кузова (x=вперёд, y=влево, z=вверх от ЦМ)."""
    a =  L_FRONT + BODY_FRONT_OVERHANG   # x передней грани
    b = -L_REAR  - BODY_REAR_OVERHANG    # x задней грани (отрицательный)
    w =  TRACK_WIDTH / 2 + 0.05          # y полуширины кузова
    zl = BODY_Z_BOTTOM
    zh = BODY_Z_TOP
    return np.array([
        [a,  w, zl], [a, -w, zl], [b, -w, zl], [b,  w, zl],
        [a,  w, zh], [a, -w, zh], [b, -w, zh], [b,  w, zh],
    ])


_BODY_CORNERS_BODY = _car_corners_body()

# Позиции 4 колёс в системе кузова [x, y, z_относительно_ЦМ]
# Из геометрии 2D DAE: колёса на высоте -H_CG от ЦМ по оси z (в СК кузова)
_WHEEL_POS_BODY = np.array([
    [ L_FRONT,  TRACK_WIDTH / 2, -H_CG],   # 0: передне-левое
    [ L_FRONT, -TRACK_WIDTH / 2, -H_CG],   # 1: передне-правое
    [-L_REAR,   TRACK_WIDTH / 2, -H_CG],   # 2: задне-левое
    [-L_REAR,  -TRACK_WIDTH / 2, -H_CG],   # 3: задне-правое
])
# Оси вращения рулевых колёс (в системе кузова, до руления):
# Ось колеса = вдоль y-тела (влево) = (0, 1, 0) для левого, (0,-1,0) для правого
# После угла руля δ (поворот вокруг вертикали z кузова):
#   ось_L_front = (-sin δ, cos δ, 0)  — левое переднее
#   ось_R_front = (-sin δ,-cos δ, 0)  — правое переднее (зеркально)


# ── Дорога ───────────────────────────────────────────────────────────────────

def _build_road_surface(s_vals: np.ndarray, width: float = 6.0, n_lat: int = 6):
    """Строит 3D-поверхность дороги вдоль эталонной траектории.

    s_vals — массив дуговых длин (вдоль пути)
    width  — ширина дорожного полотна
    n_lat  — число точек поперёк дороги

    Возвращает (X, Y, Z) — массивы для plot_surface.
    """
    n_s = len(s_vals)
    lat = np.linspace(-width / 2, width / 2, n_lat)  # поперечные смещения

    X = np.zeros((n_s, n_lat))
    Y = np.zeros((n_s, n_lat))
    Z = np.zeros((n_s, n_lat))

    for i, s in enumerate(s_vals):
        xr, yr, psi_r, _ = traj_ref(s)
        hz = road_h(s)  # высота дороги в точке s (из 2D DAE)
        # Нормаль к пути в горизонтальной плоскости: (-sin ψ, cos ψ, 0)
        n_lat_vec = np.array([-np.sin(psi_r), np.cos(psi_r)])
        for j, dl in enumerate(lat):
            X[i, j] = xr + dl * n_lat_vec[0]
            Y[i, j] = yr + dl * n_lat_vec[1]
            Z[i, j] = hz   # высота по дуге s

    return X, Y, Z


# ── Главные функции ───────────────────────────────────────────────────────────

def plot_results_3d(state: dict, save_path: str | None = None):
    """Статический сводный 3D-график результатов симуляции."""
    t   = state['t']
    x_w = state['x_w']
    y_w = state['y_w']
    psi = state['psi']
    v   = state['v']
    z_b = state['z_body']
    pitch = state['pitch']

    # --- Эталонная траектория ---
    s_arr = np.linspace(0, state['s'][-1] + 5, 300)
    ref_pts = np.array([traj_ref(s)[:2] for s in s_arr])  # (N, 2)

    fig = plt.figure(figsize=(14, 10))

    # ── 3D траектория ─────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(2, 2, (1, 3), projection='3d')
    s_road = np.linspace(0, state['s'][-1] + 8, 80)
    Xr, Yr, Zr = _build_road_surface(s_road, width=6.0, n_lat=8)
    ax3.plot_surface(Xr, Yr, Zr, color='lightgray', alpha=0.5, linewidth=0, zorder=0)
    ax3.plot(ref_pts[:, 0], ref_pts[:, 1],
             [road_h(s) for s in s_arr], 'r--', lw=1.5, label='Эталон', zorder=1)
    ax3.plot(x_w, y_w, z_b, 'b-', lw=2, label='ЦМ кузова', zorder=2)
    ax3.set_xlabel('X, м'); ax3.set_ylabel('Y, м'); ax3.set_zlabel('Z, м')
    ax3.set_title('Траектория 3D')
    ax3.legend(loc='upper left')

    # ── Скорость ──────────────────────────────────────────────────────────────
    ax_v = fig.add_subplot(2, 2, 2)
    ax_v.plot(t, v); ax_v.axhline(state['v'][-1], ls='--', color='r')
    ax_v.set_xlabel('t, с'); ax_v.set_ylabel('v, м/с')
    ax_v.set_title('Скорость'); ax_v.grid(True)

    # ── Угол рыскания + тангажа ───────────────────────────────────────────────
    ax_ang = fig.add_subplot(2, 2, 4)
    ax_ang.plot(t, np.degrees(psi), label='ψ (рыскание)')
    ax_ang.plot(t, np.degrees(pitch), label='θ (тангаж)')
    ax_ang.set_xlabel('t, с'); ax_ang.set_ylabel('угол, °')
    ax_ang.set_title('Углы кузова'); ax_ang.legend(); ax_ang.grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f'График сохранён: {save_path}')
    plt.show()


def animate_3d(state: dict, interval_ms: int = 50,
               save_path: str | None = None):
    """3D-анимация автомобиля.

    state — словарь из combined_solver.extract_state()
    save_path — путь для сохранения (.gif или .mp4)
    """
    t     = state['t']
    x_w   = state['x_w']
    y_w   = state['y_w']
    psi   = state['psi']
    z_b   = state['z_body']
    pitch = state['pitch']
    z_fw  = state['z_fw']
    z_rw  = state['z_rw']
    phi_fw = state['phi_fw']
    phi_rw = state['phi_rw']
    v_arr = state['v']

    # Эталонная траектория (для отображения)
    s_max = state['s'][-1] + 8
    s_road = np.linspace(0, s_max, 100)
    Xr, Yr, Zr = _build_road_surface(s_road, width=6.5, n_lat=10)
    ref_pts = np.array([traj_ref(s)[:2] for s in np.linspace(0, s_max, 200)])

    fig = plt.figure(figsize=(13, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel('X, м'); ax.set_ylabel('Y, м'); ax.set_zlabel('Z, м')
    ax.set_title('3D-анимация автомобиля')

    # Дорога (статика)
    ax.plot_surface(Xr, Yr, Zr, color='#888888', alpha=0.4,
                    linewidth=0.2, zorder=0, label='_nolegend_')
    # Разметка (средняя линия = эталонная траектория)
    ax.plot(ref_pts[:, 0], ref_pts[:, 1],
            [road_h(s) for s in np.linspace(0, s_max, 200)],
            'w--', lw=1, zorder=1)

    # Реальная траектория (накапливается)
    traj_line, = ax.plot([], [], [], 'b-', lw=1.5, zorder=2)

    # ── Автомобиль ────────────────────────────────────────────────────────────
    # Кузов (Poly3DCollection — обновляем через set_verts)
    body_col = Poly3DCollection(
        [np.zeros((4, 3))] * 6,
        facecolors=['steelblue', 'steelblue', '#3070B0', '#3070B0', '#2060A0', '#2060A0'],
        edgecolors='navy', linewidths=0.6, alpha=0.85, zorder=3
    )
    ax.add_collection3d(body_col)

    # Колёса (4 диска + спица)
    wheel_cols = []
    spoke_lines = []
    for _ in range(4):
        wc = Poly3DCollection([np.zeros((25, 3))],
                              facecolors='#222222', edgecolors='k',
                              linewidths=0.5, alpha=0.95, zorder=4)
        ax.add_collection3d(wc)
        wheel_cols.append(wc)
        sl, = ax.plot([], [], [], 'w-', lw=1.5, zorder=5)
        spoke_lines.append(sl)

    # Линии подвески (кузов ↔ колесо)
    susp_lines = []
    for _ in range(4):
        sl, = ax.plot([], [], [], 'y-', lw=1, alpha=0.8, zorder=4)
        susp_lines.append(sl)

    time_text = ax.text2D(0.02, 0.96, '', transform=ax.transAxes, fontsize=10)

    def _frame_state(k: int):
        """Возвращает полное 3D-состояние кузова и колёс для кадра k."""
        xc, yc, zc = x_w[k], y_w[k], z_b[k]
        ps, pt = psi[k], pitch[k]
        R = _body_transform(ps, pt)   # 3×3

        # Вершины кузова в мировых координатах
        c_world = (R @ _BODY_CORNERS_BODY.T).T + np.array([xc, yc, zc])
        faces = _box_faces(c_world)

        # Высоты центров колёс из 2D DAE
        z_axle = [z_fw[k], z_fw[k], z_rw[k], z_rw[k]]
        # Угол руля: зададим пропорционально ψ̇ или через delta (нет в state)
        # Для визуализации используем текущий угол рыскания как прокси угла руля
        # (грубое приближение для анимации — истинный delta не сохранён)
        dpsi = (psi[min(k+1, len(psi)-1)] - psi[max(k-1, 0)]) / \
               max(t[min(k+1, len(t)-1)] - t[max(k-1, 0)], 1e-6)
        v_now = v_arr[k]
        from config import WHEELBASE
        # δ_approx = ψ̇ * L / v  (из кинематической модели: ψ̇ = v·tan δ/L)
        delta_approx = dpsi * WHEELBASE / max(v_now, 0.1)
        delta_approx = float(np.clip(delta_approx, -0.52, 0.52))

        wheel_data = []
        for wi in range(4):
            # Позиция центра колеса в СК кузова
            pb = _WHEEL_POS_BODY[wi].copy()
            # В мировой СК: горизонт из R, вертикаль из z_axle
            p_horiz = (R @ pb)[:2]   # x,y из поворота
            pw = np.array([
                xc + p_horiz[0],
                yc + p_horiz[1],
                z_axle[wi],          # вертикаль из DAE (корректная высота)
            ])

            # Направление оси колеса в системе кузова
            is_front = wi < 2
            side_sign = 1.0 if (wi % 2 == 0) else -1.0   # +1 лево, -1 право
            if is_front:
                # Ось колеса после поворота на δ вокруг вертикали z тела
                axle_body = np.array([-np.sin(delta_approx),
                                       side_sign * np.cos(delta_approx), 0.0])
                phi = phi_fw[k]
            else:
                axle_body = np.array([0.0, side_sign, 0.0])
                phi = phi_rw[k]

            # Ось колеса в мировых координатах
            axle_world = R @ axle_body

            # Диск колеса (24 точки)
            disk = _disk_pts(pw, axle_world, R_WHEEL, n=25)

            # Спица (визуализация угла вращения)
            # Радиальный вектор в плоскости колеса при угле phi:
            # u и v — базис плоскости колеса
            n_norm = axle_world / np.linalg.norm(axle_world)
            ref_v = np.array([0., 0., 1.]) if abs(n_norm[2]) < 0.9 else np.array([1., 0., 0.])
            u_vec = np.cross(n_norm, ref_v); u_vec /= np.linalg.norm(u_vec)
            v_vec = np.cross(n_norm, u_vec)
            spoke_end = pw + R_WHEEL * (np.cos(phi) * u_vec + np.sin(phi) * v_vec)

            wheel_data.append((disk, pw, spoke_end))

        return faces, wheel_data, c_world

    def _update(frame):
        k = frame

        faces, wheel_data, c_world = _frame_state(k)

        # Кузов
        body_col.set_verts(faces)

        # Колёса
        for wi, (disk, pw, spoke_end) in enumerate(wheel_data):
            wheel_cols[wi].set_verts([disk])
            spoke_lines[wi].set_data_3d([pw[0], spoke_end[0]],
                                         [pw[1], spoke_end[1]],
                                         [pw[2], spoke_end[2]])
            # Линии подвески: нижняя точка кузова над осью ↔ центр колеса
            attach_world = c_world[0 if wi < 2 else 3]   # приближение
            susp_lines[wi].set_data_3d(
                [attach_world[0], pw[0]],
                [attach_world[1], pw[1]],
                [attach_world[2], pw[2]],
            )

        # Накопленная траектория
        traj_line.set_data_3d(x_w[:k+1], y_w[:k+1], z_b[:k+1])

        # Камера следит за машиной
        xc, yc, zc = x_w[k], y_w[k], z_b[k]
        margin = 12
        ax.set_xlim(xc - margin, xc + margin)
        ax.set_ylim(yc - margin, yc + margin)
        ax.set_zlim(-0.2, 3.5)

        time_text.set_text(f't={t[k]:.2f}s   v={v_arr[k]:.2f} м/с')
        return (body_col, traj_line, time_text,
                *wheel_cols, *spoke_lines, *susp_lines)

    # Прореживание кадров
    n_frames = len(t)
    fps_target = max(1, 1000 // interval_ms)
    step = max(1, n_frames // (int(t[-1]) * fps_target))
    frames = list(range(0, n_frames, step))

    # Начальное состояние камеры
    ax.view_init(elev=25, azim=-60)
    ax.set_zlim(-0.2, 3.5)

    anim = animation.FuncAnimation(
        fig, _update, frames=frames,
        interval=interval_ms, blit=False
    )

    if save_path:
        if save_path.endswith('.gif'):
            writer = animation.PillowWriter(fps=fps_target)
        else:
            writer = animation.FFMpegWriter(fps=fps_target)
        anim.save(save_path, writer=writer)
        print(f'Анимация сохранена: {save_path}')
    else:
        plt.show()

    return anim
