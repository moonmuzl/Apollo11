"""Четыре сравнения модели Munalyot с настоящей телеметрией KSP.

Участки и начальные условия относятся к конкретному полёту проекта.
Математические ряды получаются из graphs_mathematical_model, без подгонки.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import graphs_mathematical_model as model
from graphs_flight_ksp import (
    BASE, LOG_FILE, TIME, HEIGHT, MASS, TWR, SURFACE_SPEED, ORBITAL_SPEED,
    body_column, parse_sheet, read_log,
)

OUT = BASE / "results" / "comparison"
BLUE, RED = "#1769aa", "#d62728"
TIME_TOL = 1e-7  # Только допуск представления вещественного времени, с.


def compare_series(t_ksp, y_ksp, t_model, y_model) -> pd.DataFrame:
    """Сравнивает ряды на общих временных точках, без экстраполяции."""
    tk, yk, tm, ym = (np.asarray(a, dtype=float) for a in (t_ksp, y_ksp, t_model, y_model))
    for t, y in ((tk, yk), (tm, ym)):
        if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or len(t) < 2:
            raise ValueError("Ряд должен содержать минимум две пары (время, величина).")
        if not np.isfinite(t).all() or not np.isfinite(y).all() or np.any(np.diff(t) <= 0):
            raise ValueError("Ряды должны быть конечными, с возрастающим временем.")
    valid = (tk >= tm[0] - TIME_TOL) & (tk <= tm[-1] + TIME_TOL)
    tk, yk = tk[valid], yk[valid]
    if len(tk) < 2:
        raise ValueError("Недостаточно точек на общем временном интервале.")
    # Clip исправляет только машинное округление на границе интервала.
    estimated = np.interp(np.clip(tk, tm[0], tm[-1]), tm, ym)
    return pd.DataFrame({"time_s": tk, "ksp": yk, "model": estimated, "error": estimated - yk})


def metrics(points: pd.DataFrame) -> dict:
    """Невзвешенные ошибки по зарегистрированным отсчётам, в единицах СИ."""
    error = points["error"].to_numpy(float)
    if len(error) < 2 or not np.isfinite(error).all():
        raise ValueError("Для метрик нужны конечные отклонения минимум в двух точках.")
    return {"n": len(error), "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))), "max_abs_error": float(np.max(np.abs(error))),
            "bias": float(np.mean(error))}


def select_segments(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Выделяет фиксированные участки и проверяет совместимость с моделью."""
    start = model.TRANSFER_START
    end = start + model.TRANSFER_DURATION
    ascent = frame.loc[frame[TIME].between(model.ASCENT_T0 - TIME_TOL, model.ASCENT_T_END + TIME_TOL)].copy()
    coast = frame.loc[frame[TIME].between(start - TIME_TOL, end + TIME_TOL)].copy()
    for segment, lo, hi, label in ((ascent, model.ASCENT_T0, model.ASCENT_T_END, "взлёт"),
                                    (coast, start, end, "перелёт")):
        if len(segment) < 2:
            raise ValueError(f"Нет данных на участке: {label}.")
        if not (np.isclose(segment[TIME].iloc[0], lo, atol=TIME_TOL, rtol=0) and
                np.isclose(segment[TIME].iloc[-1], hi, atol=TIME_TOL, rtol=0)):
            raise ValueError(f"Журнал не покрывает границы участка: {label}.")
    # Параметры модели соответствуют конкретному полёту; не переписываем их из Excel.
    for actual, expected, tolerance, label in (
        (ascent[HEIGHT].iloc[0], model.ASCENT_H0, .02, "высота начала взлёта"),
        (ascent[SURFACE_SPEED].iloc[0], model.ASCENT_V0, .02, "скорость начала взлёта"),
        (ascent[MASS].iloc[0], model.ASCENT_M0, 10., "масса начала взлёта"),
        (coast[HEIGHT].iloc[0], model.TRANSFER_H0, .02, "высота начала перелёта"),
        (coast[ORBITAL_SPEED].iloc[0], np.hypot(model.TRANSFER_VR0, model.TRANSFER_VT0), .02,
         "скорость начала перелёта"),
    ):
        if abs(actual - expected) > tolerance:
            raise ValueError(f"Другие начальные условия ({label}); проверьте журнал и параметры модели.")
    if (coast[TWR].abs() > 1e-9).any() or np.ptp(coast[MASS].to_numpy(float)) > 1e-9:
        raise ValueError("На выбранной пассивной дуге зарегистрирована тяга или изменение массы.")
    if (coast[HEIGHT] < model.KERBIN_ATMOSPHERE).any():
        raise ValueError("На пассивной дуге обнаружена высота ниже границы атмосферы Кербина.")
    column = body_column(frame)
    if column:
        for segment in (ascent, coast):
            if not segment[column].astype("string").str.strip().str.casefold().isin({"kerbin", "кербин"}).all():
                raise ValueError("На участке сравнения центральное тело не Кербин или не указано.")
    else:
        warnings.warn("В журнале нет названия центрального тела. Границы дуги приняты по исходному "
                      "журналу проекта; нулевая TWR и постоянная масса не доказывают отсутствие перехода.", stacklevel=2)
    return ascent, coast


def make_graphs(frame: pd.DataFrame, out: Path = OUT) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ascent, coast = select_segments(frame)
    a, c = model.simulate_vertical_ascent(), model.simulate_passive_transfer()
    specs = (
        ("ascent_height", "01_height_ascent.png", "Вертикальный взлёт: высота", ascent, a, HEIGHT, "height", 0., 1., 1., "м", "Высота над уровнем моря, м"),
        ("ascent_speed", "02_speed_ascent.png", "Вертикальный взлёт: скорость", ascent, a, SURFACE_SPEED, "speed", 0., 1., 1., "м/с", "Скорость, м/с"),
        ("transfer_height", "03_height_transfer.png", "Пассивный перелёт: высота", coast, c, HEIGHT, "height", model.TRANSFER_START, 3600., 1000., "м", "Высота над Кербином, км"),
        ("transfer_speed", "04_speed_transfer.png", "Пассивный перелёт: орбитальная скорость", coast, c, ORBITAL_SPEED, "speed", model.TRANSFER_START, 3600., 1., "м/с", "Скорость относительно Кербина, м/с"),
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, all_points = [], []
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        for key, filename, title, observed, calculated, col, value, offset, xs, ys, unit, ylabel in specs:
            tm, ym = calculated["time"], calculated[value]
            points = compare_series(observed[TIME].to_numpy(float) - offset, observed[col].to_numpy(float), tm, ym)
            summaries.append({"series": key, "unit": unit, **metrics(points)})
            points.insert(0, "series", key)
            points.insert(1, "unit", unit)
            points.insert(3, "journal_time_s", points["time_s"] + offset)
            all_points.append(points)
            fig, ax = plt.subplots(figsize=(11, 5.5))
            ax.plot(points["time_s"] / xs, points["ksp"] / ys, color=BLUE, lw=1.8,
                    label="KSP — фактическая телеметрия")
            lo, hi = max(tm[0], points["time_s"].iloc[0]), min(tm[-1], points["time_s"].iloc[-1])
            tplot = np.unique(np.r_[lo, tm[(tm >= lo) & (tm <= hi)], hi])
            ax.plot(tplot / xs, np.interp(tplot, tm, ym) / ys, color=RED, ls="--", lw=1.8,
                    label="Математическая модель")
            ax.set(title=title, xlabel="Время по журналу, с" if offset == 0 else "Время от начала дуги, ч", ylabel=ylabel)
            ax.grid(alpha=.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / filename, dpi=200, bbox_inches="tight")
            plt.close(fig)
    result = pd.DataFrame(summaries)
    result.to_csv(out / "comparison_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_points, ignore_index=True).to_csv(out / "comparison_points.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))
    print(f"4 графика и таблицы сравнения сохранены: {out.resolve()}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=LOG_FILE, help="Путь к Excel-журналу")
    parser.add_argument("--sheet", type=parse_sheet, default=0, help="Имя или индекс листа")
    parser.add_argument("--out", type=Path, default=OUT, help="Каталог результатов")
    args = parser.parse_args()
    try:
        required = (TIME, HEIGHT, SURFACE_SPEED, ORBITAL_SPEED, MASS, TWR)
        make_graphs(read_log(args.log, args.sheet, required=required), args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
