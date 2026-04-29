"""
physics_node.py — ROS 2 узел воспроизведения DAE-симуляции автомобиля.

Публикует:
  /joint_states      — sensor_msgs/JointState  (4 spin + 2 steer)
  /odom              — nav_msgs/Odometry        (поза кузова)
  /tf                — TF2 odom -> base_link
  /track/path        — nav_msgs/Path            (центральная линия трассы, 1 раз)
  /track/markers     — visualization_msgs/MarkerArray (кочки, зоны, старт/финиш)

Параметры ROS:
  npz_path : путь к sim_result.npz
  loop     : bool — зациклить воспроизведение
  speed    : float — множитель скорости (1.0 = реальное время)
"""

import os
import sys
import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy

from std_msgs.msg import Header, ColorRGBA
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import (
    TransformStamped, Quaternion,
    PoseStamped, Point, Vector3
)
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

# ── Путь к PYTHON_SIM ─────────────────────────────────────────────────────────
_THIS_DIR     = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, '..', '..', '..', '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# ── Вспомогательные функции ───────────────────────────────────────────────────

def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> Quaternion:
    """ZYX Euler → ROS quaternion."""
    cr, sr = math.cos(roll  * 0.5), math.sin(roll  * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw   * 0.5), math.sin(yaw   * 0.5)
    q = Quaternion()
    q.w = cr * cp * cy + sr * sp * sy
    q.x = sr * cp * cy - cr * sp * sy
    q.y = cr * sp * cy + sr * cp * sy
    q.z = cr * cp * sy - sr * sp * cy
    return q


def _rgba(r, g, b, a=1.0) -> ColorRGBA:
    c = ColorRGBA()
    c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
    return c


def _point(x, y, z=0.0) -> Point:
    p = Point()
    p.x, p.y, p.z = float(x), float(y), float(z)
    return p


# ── Генерация маркеров трассы ─────────────────────────────────────────────────

def _build_track_path(step: float = 1.0) -> Path:
    """Центральная линия трассы как nav_msgs/Path (публикуется 1 раз)."""
    from model.trajectory import reference, total_length
    path = Path()
    path.header.frame_id = 'odom'
    s = 0.0
    total = total_length()
    while s <= total + step:
        x, y, psi, _ = reference(s)
        ps = PoseStamped()
        ps.header.frame_id = 'odom'
        ps.pose.position.x = x
        ps.pose.position.y = y
        ps.pose.position.z = 0.0
        ps.pose.orientation = euler_to_quaternion(0.0, 0.0, psi)
        path.poses.append(ps)
        s += step
    return path


def _build_track_markers() -> MarkerArray:
    """Маркеры: кочки, обочины, старт, финиш, повороты."""
    from model.trajectory import reference, total_length, _S1, _S2, _S3, _S4, _S5
    from model.road import _BUMPS

    arr = MarkerArray()
    mid = 0  # marker id counter

    # ── 1. Центральная линия (LINE_STRIP) по сегментам ───────────────────────
    # Прямые — зелёные, повороты — синие
    segments = [
        (0.0,  _S1, _rgba(0.2, 0.9, 0.2),    'straight_0'),
        (_S1,  _S2, _rgba(0.2, 0.5, 1.0),    'turn_1'),
        (_S2,  _S3, _rgba(0.2, 0.9, 0.2),    'straight_1'),
        (_S3,  _S4, _rgba(0.5, 0.2, 1.0),    'turn_2'),
        (_S4,  _S5, _rgba(0.2, 0.9, 0.2),    'straight_2'),
    ]
    for (s_start, s_end, color, ns) in segments:
        m = Marker()
        m.header.frame_id = 'odom'
        m.ns = ns; m.id = mid; mid += 1
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.12          # ширина линии
        m.color = color
        s = s_start
        while s <= s_end:
            x, y, _, _ = reference(s)
            m.points.append(_point(x, y, 0.02))
            s += 0.5
        arr.markers.append(m)

    # ── 2. Обочины: смещённые линии (±3 м от центра) ─────────────────────────
    for side, sign in [('left', 1), ('right', -1)]:
        m = Marker()
        m.header.frame_id = 'odom'
        m.ns = f'boundary_{side}'; m.id = mid; mid += 1
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.06
        m.color = _rgba(0.9, 0.9, 0.2, 0.7)   # жёлтая разметка
        s = 0.0
        while s <= total_length():
            x, y, psi, _ = reference(s)
            # Нормаль: (-sin ψ, cos ψ) — влево
            nx, ny = -math.sin(psi), math.cos(psi)
            m.points.append(_point(x + sign * nx * 3.0,
                                   y + sign * ny * 3.0, 0.01))
            s += 1.0
        arr.markers.append(m)

    # ── 3. Кочки: цилиндры (высота ×8 для видимости) ────────────────────────
    VIS_SCALE = 8.0   # масштаб высоты для визуализации
    bump_colors = [
        _rgba(1.0, 0.85, 0.0),   # жёлтый
        _rgba(1.0, 0.55, 0.0),   # оранжевый
        _rgba(1.0, 0.30, 0.0),   # красно-оранжевый
    ]
    for i, (s0, H, sigma) in enumerate(_BUMPS):
        x, y, _, _ = reference(s0)
        vis_h = H * VIS_SCALE
        m = Marker()
        m.header.frame_id = 'odom'
        m.ns = 'bumps'; m.id = mid; mid += 1
        m.type = Marker.CYLINDER
        m.action = Marker.ADD
        m.pose.position = _point(x, y, vis_h / 2)
        m.pose.orientation = euler_to_quaternion(0, 0, 0)
        m.scale = Vector3()
        m.scale.x = sigma * 3.0    # диаметр
        m.scale.y = sigma * 3.0
        m.scale.z = float(vis_h)
        m.color = bump_colors[i % len(bump_colors)]
        arr.markers.append(m)

        # Текстовая метка кочки
        mt = Marker()
        mt.header.frame_id = 'odom'
        mt.ns = 'bump_labels'; mt.id = mid; mid += 1
        mt.type = Marker.TEXT_VIEW_FACING
        mt.action = Marker.ADD
        mt.pose.position = _point(x, y, vis_h + 0.8)
        mt.scale.z = 0.6
        mt.color = _rgba(1.0, 1.0, 1.0)
        mt.text = f'H={H*1000:.0f}mm'
        arr.markers.append(mt)

    # ── 4. Стартовый маркер ───────────────────────────────────────────────────
    for mid_off, (tx, ty, label, color) in enumerate([
        (0.0, 0.0, 'START', _rgba(0.1, 0.9, 0.1)),
    ]):
        m = Marker()
        m.header.frame_id = 'odom'
        m.ns = 'waypoints'; m.id = mid; mid += 1
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose.position = _point(tx, ty, 0.5)
        m.pose.orientation = euler_to_quaternion(0, -math.pi/2, 0)
        m.scale.x = 1.0; m.scale.y = 0.25; m.scale.z = 0.25
        m.color = color
        arr.markers.append(m)

        mt = Marker()
        mt.header.frame_id = 'odom'
        mt.ns = 'waypoint_labels'; mt.id = mid; mid += 1
        mt.type = Marker.TEXT_VIEW_FACING
        mt.action = Marker.ADD
        mt.pose.position = _point(tx, ty + 2.0, 1.5)
        mt.scale.z = 1.2
        mt.color = color
        mt.text = label
        arr.markers.append(mt)

    # ── 5. Финишный маркер ────────────────────────────────────────────────────
    x_fin, y_fin, _, _ = reference(total_length())
    m = Marker()
    m.header.frame_id = 'odom'
    m.ns = 'waypoints'; m.id = mid; mid += 1
    m.type = Marker.ARROW
    m.action = Marker.ADD
    m.pose.position = _point(x_fin, y_fin, 0.5)
    m.pose.orientation = euler_to_quaternion(0, -math.pi/2, 0)
    m.scale.x = 1.0; m.scale.y = 0.25; m.scale.z = 0.25
    m.color = _rgba(1.0, 0.2, 0.2)
    arr.markers.append(m)

    mt = Marker()
    mt.header.frame_id = 'odom'
    mt.ns = 'waypoint_labels'; mt.id = mid; mid += 1
    mt.type = Marker.TEXT_VIEW_FACING
    mt.action = Marker.ADD
    mt.pose.position = _point(x_fin, y_fin + 2.0, 1.5)
    mt.scale.z = 1.2
    mt.color = _rgba(1.0, 0.2, 0.2)
    mt.text = 'FINISH'
    arr.markers.append(mt)

    # ── 6. Подписи поворотов ─────────────────────────────────────────────────
    for (s_mid, label, color) in [
        ((_S1 + _S2) / 2, 'Turn 1\nR=20m  Right 90', _rgba(0.4, 0.7, 1.0)),
        ((_S3 + _S4) / 2, 'Turn 2\nR=15m  Left 90',  _rgba(0.8, 0.4, 1.0)),
    ]:
        x, y, _, _ = reference(s_mid)
        mt = Marker()
        mt.header.frame_id = 'odom'
        mt.ns = 'turn_labels'; mt.id = mid; mid += 1
        mt.type = Marker.TEXT_VIEW_FACING
        mt.action = Marker.ADD
        mt.pose.position = _point(x + 4.0, y, 2.0)
        mt.scale.z = 0.8
        mt.color = color
        mt.text = label
        arr.markers.append(mt)

    return arr


def _build_road_surface_mesh() -> Marker:
    """
    TRIANGLE_LIST — сплошная 3D сетка дорожного полотна.

    Ширина: 6 м (±3 м от осевой).
    Высота по оси Z: road_height(s) * VIS_SCALE (масштаб ×8 для видимости).
    Цвет: серый (ровный участок) → жёлтый → оранжевый → красный (пик кочки).
    """
    from model.trajectory import reference, total_length
    from model.road import road_height

    HALF_W   = 3.0    # полуширина дороги, м
    VIS_SCALE = 8.0   # масштаб высоты
    STEP     = 0.4    # шаг вдоль дуги, м

    m = Marker()
    m.header.frame_id = 'odom'
    m.ns  = 'road_surface'
    m.id  = 9999
    m.type   = Marker.TRIANGLE_LIST
    m.action = Marker.ADD
    m.scale.x = 1.0
    m.scale.y = 1.0
    m.scale.z = 1.0
    m.pose.orientation.w = 1.0

    total = total_length()
    s_vals = list(np.arange(0.0, total + STEP, STEP))
    if s_vals[-1] < total:
        s_vals.append(total)

    def strip_pts(s: float):
        """Возвращает (лев, прав) точки на краях дорожки."""
        x, y, psi, _ = reference(float(s))
        h = road_height(float(s)) * VIS_SCALE
        # нормаль (влево): (-sin ψ, cos ψ)
        nx, ny = -math.sin(psi), math.cos(psi)
        pL = _point(x + nx * HALF_W, y + ny * HALF_W, h)
        pR = _point(x - nx * HALF_W, y - ny * HALF_W, h)
        return pL, pR

    def elev_color(h_raw: float) -> ColorRGBA:
        """Цвет по реальной высоте: серый→жёлтый→оранжевый→красный."""
        t = min(max(h_raw / 0.080, 0.0), 1.0)   # 0.08 м — макс кочка
        if t < 0.35:
            # серый → жёлто-серый
            u = t / 0.35
            return _rgba(0.30 + 0.50 * u, 0.30 + 0.45 * u, 0.30 - 0.25 * u, 0.92)
        elif t < 0.70:
            # жёлтый → оранжевый
            u = (t - 0.35) / 0.35
            return _rgba(0.90, 0.75 - 0.45 * u, 0.05, 0.92)
        else:
            # оранжевый → ярко-красный
            u = (t - 0.70) / 0.30
            return _rgba(1.0, 0.30 - 0.25 * u, 0.0, 0.95)

    for i in range(len(s_vals) - 1):
        s0, s1 = s_vals[i], s_vals[i + 1]
        pL0, pR0 = strip_pts(s0)
        pL1, pR1 = strip_pts(s1)
        c0 = elev_color(road_height(float(s0)))
        c1 = elev_color(road_height(float(s1)))

        # Квад → 2 треугольника (CCW сверху)
        # tri1: L0-R0-L1
        m.points.extend([pL0, pR0, pL1])
        m.colors.extend([c0,  c0,  c1])
        # tri2: R0-R1-L1
        m.points.extend([pR0, pR1, pL1])
        m.colors.extend([c0,  c1,  c1])

    return m


# ── Главный узел ──────────────────────────────────────────────────────────────

class PhysicsNode(Node):
    JOINT_NAMES = [
        'front_left_wheel_spin', 'front_right_wheel_spin',
        'rear_left_wheel_spin',  'rear_right_wheel_spin',
        'front_left_steer',      'front_right_steer',
    ]

    def __init__(self):
        super().__init__('car_physics_node')

        self.declare_parameter('npz_path', '')
        self.declare_parameter('loop', True)
        self.declare_parameter('speed', 1.0)

        npz_path    = self.get_parameter('npz_path').get_parameter_value().string_value
        self._loop  = self.get_parameter('loop').get_parameter_value().bool_value
        self._speed = self.get_parameter('speed').get_parameter_value().double_value

        if not npz_path:
            npz_path = os.path.join(_PROJECT_ROOT, 'sim_result.npz')

        self.get_logger().info(f'Loading: {npz_path}')
        if not os.path.exists(npz_path):
            self.get_logger().fatal(
                f'NPZ not found: {npz_path}\n'
                'Run: ros2 run car_physics precompute_sim'
            )
            raise SystemExit(1)

        data = np.load(npz_path)
        self._t      = data['t']
        self._x_w    = data['x_w']
        self._y_w    = data['y_w']
        self._psi    = data['psi']
        self._z_body = data['z_body']
        self._pitch  = data['pitch']
        self._phi_fw = data['phi_fw']
        self._phi_rw = data['phi_rw']
        self._delta  = data['delta']
        self._N      = len(self._t)
        self._idx    = 0

        self.get_logger().info(
            f'Loaded {self._N} frames, {self._t[-1]:.1f}s, '
            f'loop={self._loop}, speed={self._speed}x'
        )

        # ── QoS ──────────────────────────────────────────────────────────────
        qos = QoSProfile(depth=10)
        qos_latch = QoSProfile(depth=1,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL)

        # ── Publishers ────────────────────────────────────────────────────────
        self._pub_js      = self.create_publisher(JointState,    '/joint_states',   qos)
        self._pub_odom    = self.create_publisher(Odometry,      '/odom',           qos)
        self._pub_path    = self.create_publisher(Path,          '/track/path',     qos_latch)
        self._pub_markers = self.create_publisher(MarkerArray,   '/track/markers',  qos_latch)
        self._tf_bcast    = TransformBroadcaster(self)

        # ── Публикуем трассу один раз при старте ─────────────────────────────
        try:
            self.get_logger().info('Building track visualization...')
            path = _build_track_path(step=0.5)
            path.header.stamp = self.get_clock().now().to_msg()
            self._pub_path.publish(path)

            markers = _build_track_markers()

            # Добавляем 3D сетку дорожного полотна
            road_mesh = _build_road_surface_mesh()
            markers.markers.append(road_mesh)

            stamp = self.get_clock().now().to_msg()
            for mk in markers.markers:
                mk.header.stamp = stamp
            self._pub_markers.publish(markers)
            self.get_logger().info(
                f'Track published: {len(path.poses)} path pts, '
                f'{len(markers.markers)} markers '
                f'(road mesh: {len(road_mesh.points)//3} triangles)'
            )
        except Exception as e:
            self.get_logger().warn(f'Track viz failed: {e}')

        # ── Таймер воспроизведения ────────────────────────────────────────────
        dt_mean = float(np.mean(np.diff(self._t)))
        timer_period = dt_mean / max(self._speed, 0.01)
        self._timer = self.create_timer(timer_period, self._on_timer)
        self.get_logger().info(f'Timer: {timer_period*1000:.1f} ms')

    def _on_timer(self):
        if self._idx >= self._N:
            if self._loop:
                self.get_logger().info('Loop: restart')
                self._idx = 0
            else:
                self.get_logger().info('Playback done')
                self._timer.cancel()
                return

        i = self._idx
        self._idx += 1
        stamp = self.get_clock().now().to_msg()

        # ── /joint_states ─────────────────────────────────────────────────────
        js = JointState()
        js.header.stamp = stamp
        js.name     = self.JOINT_NAMES
        phi_f = float(self._phi_fw[i])
        phi_r = float(self._phi_rw[i])
        delta  = float(self._delta[i])
        js.position = [phi_f, phi_f, phi_r, phi_r, delta, delta]
        self._pub_js.publish(js)

        # ── /odom ─────────────────────────────────────────────────────────────
        x_w    = float(self._x_w[i])
        y_w    = float(self._y_w[i])
        z_body = float(self._z_body[i])
        yaw    = float(self._psi[i])
        pitch  = float(self._pitch[i])
        q = euler_to_quaternion(0.0, pitch, yaw)

        odom = Odometry()
        odom.header.stamp    = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id  = 'base_link'
        odom.pose.pose.position.x  = x_w
        odom.pose.pose.position.y  = y_w
        odom.pose.pose.position.z  = z_body
        odom.pose.pose.orientation = q
        if i + 1 < self._N:
            dt = float(self._t[i+1] - self._t[i]) + 1e-9
            odom.twist.twist.linear.x = (float(self._x_w[i+1]) - x_w) / dt
            odom.twist.twist.linear.y = (float(self._y_w[i+1]) - y_w) / dt
        self._pub_odom.publish(odom)

        # ── TF: odom -> base_link ─────────────────────────────────────────────
        tf = TransformStamped()
        tf.header.stamp    = stamp
        tf.header.frame_id = 'odom'
        tf.child_frame_id  = 'base_link'
        tf.transform.translation.x = x_w
        tf.transform.translation.y = y_w
        tf.transform.translation.z = z_body
        tf.transform.rotation      = q
        self._tf_bcast.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = PhysicsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
