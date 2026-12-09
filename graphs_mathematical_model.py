"""Локальные расчётные участки Munalyot и четыре основных графика модели.

Параметры и численные методы сохранены из предоставленной версии отчёта.
Все вычисления выполняются в СИ. Телеметрия при запуске не читается.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

BASE = Path(__file__).resolve().parent
OUTPUT_DIR = BASE / "results" / "model"

# Кербин и приближённая атмосфера.
KERBIN_RADIUS = 600_000.0       # м
KERBIN_MU = 3.5316e12           # м³/с²
KERBIN_ATMOSPHERE = 70_000.0    # м
RHO_0 = 1.225                  # кг/м³, принято в модели
SCALE_HEIGHT = 5_600.0         # м, принято в модели
CD_AREA = 10.0                 # м², эффективная площадь C_D * A (оценка)

# Суммарные параметры 6 ускорителей первой ступени при принятом режиме.
STAGE1_THRUST_SEA = 2_494_228.8  # Н
STAGE1_THRUST_VAC = 2_814_000.0  # Н
STAGE1_MASS_FLOW = 1_304.31      # кг/с
STAGE_MASSES = ((145350.0, 28350.0), (6340.0, 2340.0),
                (3540.0, 1540.0), (4273.0, 3793.0))  # полная / сухая, кг
INITIAL_WET_MASS = sum(wet for wet, _ in STAGE_MASSES)
STAGE1_EMPTY_STACK_MASS = INITIAL_WET_MASS - (STAGE_MASSES[0][0] - STAGE_MASSES[0][1])

# Локальное решение: первое зарегистрированное состояние (t = 1 с).
# Surface Speed используется как приближение вертикальной скорости.
ASCENT_T0 = 1.0
ASCENT_T_END = 20.0
ASCENT_H0 = 92.37               # м над уровнем моря
ASCENT_V0 = 6.13                # м/с
ASCENT_M0 = 158_020.0           # кг
ASCENT_DT = 0.1                 # с

# Отдельная пассивная дуга, состояние из расчётной таблицы проекта.
TRANSFER_START = 725.44         # с, время в журнале
TRANSFER_H0 = 106_397.54        # м над Кербином
TRANSFER_VR0 = 32.209           # м/с
TRANSFER_VT0 = 3_054.832        # м/с
TRANSFER_DURATION = 21_320.09   # с


def gravity_acceleration(height):
    """Модуль g(h) = mu / (R + h)^2, м/с²; h — высота в метрах."""
    return KERBIN_MU / (KERBIN_RADIUS + np.maximum(height, 0.0)) ** 2


def relative_atmospheric_pressure(height):
    """Экспоненциальная аппроксимация p/p0, равная нулю от 70 км."""
    h = np.asarray(height, dtype=float)
    return np.where(h < KERBIN_ATMOSPHERE,
                    np.exp(-np.maximum(h, 0.0) / SCALE_HEIGHT), 0.0)


def atmosphere_density(height):
    """Плотность rho = rho0 * exp(-h/H), кг/м³; в вакууме rho = 0."""
    return RHO_0 * relative_atmospheric_pressure(height)


def stage1_thrust(height):
    """Тяга T_vac - (T_vac - T_sea) * p/p0, Н, при заданном режиме."""
    return STAGE1_THRUST_VAC - (STAGE1_THRUST_VAC - STAGE1_THRUST_SEA) * relative_atmospheric_pressure(height)


def aerodynamic_drag(height, velocity):
    """Знаковая величина D = rho*C_D*A*v*|v|/2, Н; сила равна -D."""
    return 0.5 * atmosphere_density(height) * CD_AREA * velocity * np.abs(velocity)


def simulate_vertical_ascent(dt: float = ASCENT_DT) -> dict[str, np.ndarray]:
    """Явный пошаговый метод с постоянным ускорением внутри шага.

    h' = v; v' = (T-D)/m-g; m' = -q.
    Схема и шаг 0.1 с сохранены для воспроизводимости RMSE из отчёта.
    Это не RK45. Расчёт ограничен локальным вертикальным участком 1–20 с.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Шаг dt должен быть конечным положительным числом.")
    if dt < (ASCENT_T_END - ASCENT_T0) / 1_000_000:
        raise ValueError("Шаг dt слишком мал: более миллиона итераций.")
    time, height, velocity, mass = ASCENT_T0, ASCENT_H0, ASCENT_V0, ASCENT_M0
    times, heights, velocities, masses = [time], [height], [velocity], [mass]
    thrusts, drags, gravities, accelerations = [], [], [], []
    while time < ASCENT_T_END - 1e-12:
        step = min(dt, ASCENT_T_END - time)
        thrust = stage1_thrust(height)
        drag = aerodynamic_drag(height, velocity)
        gravity = gravity_acceleration(height)
        acceleration = (thrust - drag) / mass - gravity
        thrusts.append(thrust)
        drags.append(drag)
        gravities.append(gravity)
        accelerations.append(acceleration)
        height_new = height + velocity * step + 0.5 * acceleration * step**2
        velocity_new = velocity + acceleration * step
        mass_new = mass - STAGE1_MASS_FLOW * step
        if not np.isfinite([height_new, velocity_new, mass_new]).all():
            raise RuntimeError("Получено неконечное состояние взлёта.")
        if mass_new < STAGE1_EMPTY_STACK_MASS:
            raise RuntimeError("Исчерпан расчётный запас топлива первой ступени.")
        if not 0.0 <= height_new < KERBIN_ATMOSPHERE or velocity_new < 0.0:
            raise RuntimeError("Ракета вышла за область применимости вертикальной модели.")
        time += step
        height, velocity, mass = height_new, velocity_new, mass_new
        times.append(time)
        heights.append(height)
        velocities.append(velocity)
        masses.append(mass)
    # Устраняем только погрешность представления конечного времени.
    times[-1] = ASCENT_T_END
    thrusts.append(stage1_thrust(height))
    drags.append(aerodynamic_drag(height, velocity))
    gravities.append(gravity_acceleration(height))
    accelerations.append((thrusts[-1] - drags[-1]) / mass - gravities[-1])
    return {key: np.asarray(value, dtype=float) for key, value in {
        "time": times, "height": heights, "velocity": velocities,
        "speed": np.abs(velocities), "mass": masses, "thrust": thrusts,
        "drag": drags, "gravity": gravities, "acceleration": accelerations,
    }.items()}


def two_body_equations(time, state):
    """Плоская двухтельная задача в инерциальной системе Кербина."""
    x, y, vx, vy = state
    radius = np.hypot(x, y)
    if not np.isfinite(radius) or radius <= 0:
        raise RuntimeError("Недопустимый радиус в двухтельной задаче.")
    return [vx, vy, -KERBIN_MU * x / radius**3, -KERBIN_MU * y / radius**3]


def simulate_passive_transfer() -> dict[str, np.ndarray]:
    """DOP853, начальное состояние и допуски исходного расчёта.

    Дуга в поле Кербина, без тяги и сопротивления; не модель входа в сферу
    влияния Муны. Начальные условия заданы отдельно от взлёта.
    """
    initial_radius = KERBIN_RADIUS + TRANSFER_H0
    if TRANSFER_H0 <= KERBIN_ATMOSPHERE:
        raise ValueError("Начало пассивной дуги должно быть вне атмосферы.")

    def atmosphere_entry(time, state):
        return np.hypot(state[0], state[1]) - KERBIN_RADIUS - KERBIN_ATMOSPHERE

    atmosphere_entry.terminal = True
    atmosphere_entry.direction = -1
    solution = solve_ivp(
        two_body_equations, (0.0, TRANSFER_DURATION),
        [initial_radius, 0.0, TRANSFER_VR0, TRANSFER_VT0],
        method="DOP853", rtol=1e-10, atol=1e-8, max_step=2.0,
        events=atmosphere_entry,
    )
    if not solution.success:
        raise RuntimeError(f"Не удалось рассчитать пассивную дугу: {solution.message}")
    if solution.status == 1 or not math.isclose(solution.t[-1], TRANSFER_DURATION, abs_tol=1e-7):
        raise RuntimeError("Пассивная модель завершилась до заданного конца дуги.")
    x, y, vx, vy = solution.y
    radius, speed = np.hypot(x, y), np.hypot(vx, vy)
    energy = speed**2 / 2 - KERBIN_MU / radius
    momentum = x * vy - y * vx
    for name, values in (("энергия", energy), ("момент импульса", momentum)):
        if not np.isfinite(values).all():
            raise RuntimeError(f"Неконечная величина: {name}.")
        scale = max(abs(values[0]), 1.0)
        if np.max(np.abs(values - values[0])) / scale > 1e-6:
            raise RuntimeError(f"Нарушена проверка сохранения: {name}.")
    return {"time": solution.t, "x": x, "y": y, "vx": vx, "vy": vy,
            "radius": radius, "height": radius - KERBIN_RADIUS, "speed": speed}


def make_graphs(out: Path = OUTPUT_DIR) -> None:
    """Строит четыре графика высоты и скорости; сохраняет полные расчётные ряды в CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    ascent, transfer = simulate_vertical_ascent(), simulate_passive_transfer()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Четыре величины совпадают по смыслу и единицам с graphs_comparison.py.
    # Дополнительные величины (масса, силы, координаты) остаются в CSV.
    specs = (
        ("01_height_ascent.png", ascent["time"], ascent["height"],
         "Вертикальный взлёт: высота", "Время по журналу, с", "Высота над уровнем моря, м"),
        ("02_speed_ascent.png", ascent["time"], ascent["speed"],
         "Вертикальный взлёт: скорость", "Время по журналу, с", "Скорость, м/с"),
        ("03_height_transfer.png", transfer["time"] / 3600, transfer["height"] / 1000,
         "Пассивный перелёт: высота", "Время от начала дуги, ч", "Высота над Кербином, км"),
        ("04_speed_transfer.png", transfer["time"] / 3600, transfer["speed"],
         "Пассивный перелёт: орбитальная скорость", "Время от начала дуги, ч",
         "Скорость относительно Кербина, м/с"),
    )
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        for filename, x, y, title, xlabel, ylabel in specs:
            fig, ax = plt.subplots(figsize=(11, 5.5))
            try:
                ax.plot(x, y, color="#d62728", ls="--", lw=1.8, label="Математическая модель")
                ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
                ax.grid(alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig(out / filename, dpi=200, bbox_inches="tight")
            finally:
                plt.close(fig)

    for name, series in (("ascent", ascent), ("transfer", transfer)):
        # Имена столбцов соответствуют переменным функций; единицы — СИ (README).
        pd.DataFrame(series).to_csv(out / f"{name}.csv", index=False)
    print(f"Взлёт: h={ascent['height'][-1]:.3f} м, v={ascent['speed'][-1]:.3f} м/с, m={ascent['mass'][-1]:.2f} кг")
    print(f"Перелёт: h={transfer['height'][-1]:.3f} м, v={transfer['speed'][-1]:.3f} м/с")
    print(f"4 графика и CSV сохранены: {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="Каталог результатов")
    args = parser.parse_args()
    try:
        make_graphs(args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
