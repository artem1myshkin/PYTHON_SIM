"""
generate_road_heightmap.py — генерирует PNG-карту высот для Gazebo/Heightmap.

Использует ту же road.py, что и DAE-симуляция, чтобы кочка в Gazebo
точно совпадала с кочкой в физической модели.

Выходной файл: PYTHON_SIM/ros_ws/src/car_physics/worlds/road_heightmap.png

Запуск (из WSL, в папке PYTHON_SIM):
    python ros_ws/src/car_physics/scripts/generate_road_heightmap.py

Примечание:
    Gazebo Heightmap ожидает квадратное PNG (размер = 2^n + 1 = 129, 257, …).
    Белый (255) = максимальная высота, чёрный (0) = минимальная.
"""

import os
import sys
import numpy as np

# ── Путь к PYTHON_SIM ──────────────────────────────────────────────────────────
_THIS_DIR     = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, '..', '..', '..', '..', '..'))
sys.path.insert(0, _PROJECT_ROOT)

from model.road import road_height  # h(x) — формула кочки


def generate_heightmap(
    output_path: str,
    x_range: tuple = (-5.0, 50.0),   # продольный диапазон (м)
    y_range: tuple = (-10.0, 10.0),  # поперечный диапазон (м)
    size: int = 257,                  # 2^8 + 1 = 257 пикселей
    h_max_scale: float = 0.5,        # масштаб: белый пиксель = 0.5 м
):
    """
    Создаёт квадратный PNG-heightmap для использования в Gazebo Heightmap.

    Кочка задана h(x) по оси X; по оси Y дорога плоская.
    """
    x_vals = np.linspace(x_range[0], x_range[1], size)
    y_vals = np.linspace(y_range[0], y_range[1], size)

    # h(x) — высота кочки от road.py; по Y = const
    h_x = np.array([road_height(x) for x in x_vals])  # (size,)

    # Создаём 2D-матрицу: каждый столбец = h(x), каждая строка = y-позиция
    H = np.tile(h_x, (size, 1))   # shape: (size, size), строка = y, столбец = x

    # Нормируем в [0, 255]
    H_norm = np.clip(H / h_max_scale, 0.0, 1.0)
    img_arr = (H_norm * 255).astype(np.uint8)

    try:
        from PIL import Image
        img = Image.fromarray(img_arr, mode='L')
        img.save(output_path)
        print(f'Saved heightmap → {output_path}')
        print(f'  Size: {size}×{size} px')
        print(f'  X range: {x_range} m, Y range: {y_range} m')
        print(f'  Max height in heightmap: {h_max_scale} m (= white pixel)')
        print(f'  Actual bump max: {max(h_x):.4f} m')
    except ImportError:
        # Fallback: pgm (grayscale, нет PIL)
        pgm_path = output_path.replace('.png', '.pgm')
        with open(pgm_path, 'wb') as f:
            f.write(f'P5\n{size} {size}\n255\n'.encode())
            f.write(img_arr.tobytes())
        print(f'PIL не установлен. Сохранено как PGM → {pgm_path}')


def main():
    out_dir   = os.path.join(_THIS_DIR, '..', 'worlds')
    out_path  = os.path.normpath(os.path.join(out_dir, 'road_heightmap.png'))
    generate_heightmap(output_path=out_path)


if __name__ == '__main__':
    main()
