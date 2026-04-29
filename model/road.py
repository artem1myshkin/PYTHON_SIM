"""
road.py — профиль дороги и его производные (версия v2).

Комплексная трасса с несколькими кочками разной высоты и плавными
дорожными неровностями (длинноволновые синусы, C²-гладкие).

h(x)   — высота [м] как функция дуговой длины s = x₀
h'(x)  — уклон (используется в D_nonholo и начальных условиях)
h''(x) — кривизна профиля (входит в Γ_road = −h''·ẋ²)

Кочки (Gaussian bumps) — C∞, так же как синусы → h ∈ C∞.
"""
import numpy as np
from config import ROAD_SLOPE

# ──────────────────────────────────────────────────────────────────────────────
# Кочки: (позиция s_0, высота H, ширина σ)
#
# Сегмент 0 (прямая, s ∈ [0..20]):
#   s=5  — малая кочка (имитация стыка дороги)
#   s=13 — основная кочка (порог скорости)
#
# Сегмент 2 (прямая между поворотами, s ≈ [51..71]):
#   s=57 — плавное «волнение»
#   s=64 — кочка
#
# Сегмент 4 (финальная прямая, s ≈ [95..125]):
#   s=100 — кочка средняя
#   s=110 — ещё одна
# ──────────────────────────────────────────────────────────────────────────────
_BUMPS: list[tuple[float, float, float]] = [
    (5.0,   0.040,  0.50),   # маленькая кочка на подъезде
    (13.0,  0.080,  0.80),   # основная кочка (как раньше)
    (57.0,  0.055,  0.70),   # первая в средней прямой
    (64.0,  0.045,  0.55),   # вторая в средней прямой
    (100.0, 0.060,  0.65),   # финальная прямая 1
    (110.0, 0.035,  0.45),   # финальная прямая 2
]

# ──────────────────────────────────────────────────────────────────────────────
# Фоновые неровности дорожного покрытия:
# Сумма длинноволновых синусов (λ ≥ 5 м → h'' мало, решатель устойчив).
# Амплитуда ≤ 8 мм — «разбитый асфальт».
# ──────────────────────────────────────────────────────────────────────────────
_ROUGHNESS: list[tuple[float, float, float]] = [
    # (амплитуда, период, фаза)
    (0.008, 7.3, 0.0),
    (0.006, 5.1, 1.2),
    (0.005, 9.7, 3.1),
    (0.004, 4.5, 0.7),
]


def _bump_h(x: np.ndarray) -> np.ndarray:
    """Сумма Гауссовых кочек."""
    result = np.zeros_like(x)
    for s0, H, sigma in _BUMPS:
        z = (x - s0) / sigma
        result += H * np.exp(-0.5 * z**2)
    return result


def _bump_dh(x: np.ndarray) -> np.ndarray:
    """Первая производная суммы кочек."""
    result = np.zeros_like(x)
    for s0, H, sigma in _BUMPS:
        z = (x - s0) / sigma
        result += -H * (z / sigma) * np.exp(-0.5 * z**2)
    return result


def _bump_ddh(x: np.ndarray) -> np.ndarray:
    """Вторая производная суммы кочек."""
    result = np.zeros_like(x)
    for s0, H, sigma in _BUMPS:
        z = (x - s0) / sigma
        result += (H / sigma**2) * (z**2 - 1.0) * np.exp(-0.5 * z**2)
    return result


def _rough_h(x: np.ndarray) -> np.ndarray:
    result = np.zeros_like(x)
    for A, T, phase in _ROUGHNESS:
        result += A * np.sin(2 * np.pi * x / T + phase)
    return result


def _rough_dh(x: np.ndarray) -> np.ndarray:
    result = np.zeros_like(x)
    for A, T, phase in _ROUGHNESS:
        result += A * (2 * np.pi / T) * np.cos(2 * np.pi * x / T + phase)
    return result


def _rough_ddh(x: np.ndarray) -> np.ndarray:
    result = np.zeros_like(x)
    for A, T, phase in _ROUGHNESS:
        result += -A * (2 * np.pi / T)**2 * np.sin(2 * np.pi * x / T + phase)
    return result


# ── Публичный API ─────────────────────────────────────────────────────────────

def h(x: float | np.ndarray) -> np.ndarray:
    """Высота дороги h(x) = кочки + неровности + уклон  [м]."""
    x = np.asarray(x, dtype=float)
    return _bump_h(x) + _rough_h(x) + ROAD_SLOPE * x


def dh(x: float | np.ndarray) -> np.ndarray:
    """Первая производная h'(x) — уклон поверхности."""
    x = np.asarray(x, dtype=float)
    return _bump_dh(x) + _rough_dh(x) + ROAD_SLOPE


def ddh(x: float | np.ndarray) -> np.ndarray:
    """Вторая производная h''(x) — кривизна профиля.

    Используется в Γ_road = −h''(x_i)·ẋ_i² (math_derivation.md, п. 4).
    """
    x = np.asarray(x, dtype=float)
    return _bump_ddh(x) + _rough_ddh(x)


# Псевдоним для generate_road_heightmap.py
road_height = h
