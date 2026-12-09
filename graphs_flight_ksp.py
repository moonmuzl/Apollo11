"""Семь графиков фактического полёта Munalyot по Excel-журналу KSP.

Скрипт не изменяет исходный Excel, не подмешивает модель и не сглаживает ряды.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import warnings
from zipfile import BadZipFile

from openpyxl.utils.exceptions import InvalidFileException

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
LOG_FILE = BASE / "logs.xlsx"
OUT = BASE / "results" / "ksp"
TIME = "Time"
HEIGHT = "Altitude from the Sea (m)"
SURFACE_SPEED = "Surface Speed (m/s)"
ORBITAL_SPEED = "Orbital Velocity (m/s)"
MASS = "Mass (kg)"
TWR = "TWR"
REQUIRED_COLUMNS = (TIME, HEIGHT, SURFACE_SPEED, ORBITAL_SPEED,
                    "Acceleration (m/s^2)", "GForce (g)", TWR, MASS,
                    "Pitch (deg)", "Inclination (deg)", "Apoapsis (m)", "Periapsis (m)")
BODY_COLUMNS = ("Central Body", "Celestial Body", "Body", "Reference Body", "Body Name", "Main Body")


def parse_sheet(value: str):
    """Число — индекс листа с нуля, иначе имя листа."""
    return int(value) if value.isdecimal() else value


def read_log(path: Path, sheet=0, *, required=REQUIRED_COLUMNS) -> pd.DataFrame:
    """Проверяет входные данные; конфликтующие дубликаты не скрываются."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Журнал {path} не найден. Укажите --log путь_к_файлу.xlsx.")
    try:
        with pd.ExcelFile(path, engine="openpyxl") as workbook:
            header = workbook.parse(sheet_name=sheet, header=None, nrows=1)
            names = [str(value).strip() for value in header.iloc[0].dropna()]
            if len(names) != len(set(names)):
                raise ValueError("В журнале есть повторяющиеся имена столбцов.")
            frame = workbook.parse(sheet_name=sheet)
    except (BadZipFile, InvalidFileException, IndexError) as exc:
        raise ValueError(f"Не удалось прочитать журнал Excel: {path}.") from exc
    frame.columns = frame.columns.map(lambda name: str(name).strip())
    if not frame.columns.is_unique:
        raise ValueError("В журнале есть повторяющиеся имена столбцов.")
    required = tuple(dict.fromkeys((TIME, *required)))
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))
    if len(frame) < 2:
        raise ValueError("Для графиков нужны минимум две строки телеметрии.")
    for column in required:
        numbers = pd.to_numeric(frame[column], errors="coerce")
        bad = ~np.isfinite(numbers.to_numpy(dtype=float, na_value=np.nan))
        if bad.any():
            row = int(np.flatnonzero(bad)[0]) + 2
            raise ValueError(f"Некорректное числовое значение: {column}, строка Excel {row}.")
        frame[column] = numbers
    if (frame[TIME] < 0).any():
        raise ValueError("Обнаружено отрицательное время.")
    for column in (SURFACE_SPEED, ORBITAL_SPEED, TWR, "GForce (g)"):
        if column in required and (frame[column] < 0).any():
            raise ValueError(f"Отрицательное значение в столбце {column}.")
    if MASS in required and (frame[MASS] <= 0).any():
        raise ValueError("Масса должна быть положительной (кг).")
    before = len(frame)
    frame = frame.drop_duplicates()  # Только целиком совпадающие строки.
    if len(frame) != before:
        warnings.warn(f"Удалено точных дубликатов строк: {before - len(frame)}", stacklevel=2)
    if frame[TIME].duplicated().any():
        raise ValueError("Разные строки имеют одинаковое время; требуется проверить журнал.")
    if not frame[TIME].is_monotonic_increasing:
        warnings.warn("Строки отсортированы по Time.", stacklevel=2)
    frame = frame.sort_values(TIME, kind="stable").reset_index(drop=True)
    if len(frame) < 2:
        raise ValueError("Недостаточно уникальных отсчётов.")
    return frame


def body_column(frame: pd.DataFrame):
    """Ищет необязательный столбец с названием центрального тела."""
    names = {name.casefold() for name in BODY_COLUMNS}
    return next((name for name in frame.columns if name.casefold() in names), None)


def reference_changes(frame: pd.DataFrame, explicit=()) -> list[float]:
    """Времена первого отсчёта в новой системе отсчёта, без угадывания тела."""
    times = frame[TIME].to_numpy(dtype=float)
    changes = []
    column = body_column(frame)
    if column:
        body = frame[column].astype("string").str.strip().str.casefold()
        if body.isna().any() or body.eq("").any():
            raise ValueError(f"Пропущено название центрального тела: {column}.")
        change = body.ne(body.shift()).fillna(False).to_numpy(dtype=bool)
        changes.extend(times[1:][change[1:]].tolist())
    for value in explicit:
        if not math.isfinite(value) or not times[0] < value <= times[-1]:
            raise ValueError("Граница системы отсчёта вне диапазона журнала.")
        changes.append(float(times[np.searchsorted(times, value)]))
    return sorted(set(changes))


def split_line(x, y, changes):
    """Добавляет NaN только между точками для разрыва линии, не меняя отсчёты."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    indices = sorted({int(np.searchsorted(x, c)) for c in changes if x[0] < c <= x[-1]})
    return np.insert(x, indices, np.nan), np.insert(y, indices, np.nan)


def make_graphs(frame: pd.DataFrame, out: Path = OUT, changes=()) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    changes = reference_changes(frame, changes)
    if body_column(frame) is None and not changes:
        warnings.warn("В журнале нет центрального тела; возможные переходы отображаются как записано. "
                      "Для разрыва кривых укажите --reference-change.", stacklevel=2)
    out.mkdir(parents=True, exist_ok=True)
    t = frame[TIME].to_numpy(dtype=float)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        def plot(ax, column, *, scale=1., label=None, color=None, break_reference=True):
            y = frame[column].to_numpy(float) / scale
            x, y = split_line(t, y, changes) if break_reference else (t, y)
            ax.plot(x / 3600, y, label=label, color=color, linewidth=1.3)

        def finish(fig, ax, title, ylabel, filename, *, mark=True):
            ax.set(title=title, xlabel="Время по журналу, ч", ylabel=ylabel)
            ax.grid(alpha=.3)
            if mark:
                for i, change in enumerate(changes):
                    ax.axvline(change/3600, color="0.45", ls=":", lw=1,
                               label="Граница системы отсчёта" if i == 0 else "_nolegend_")
            handles, labels = ax.get_legend_handles_labels()
            if len(fig.axes) > 1:
                h, l = fig.axes[1].get_legend_handles_labels()
                handles += h
                labels += l
            if handles:
                ax.legend(handles, labels, fontsize=9)
            fig.tight_layout()
            fig.savefig(out / filename, dpi=200, bbox_inches="tight")
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 5.5))
        plot(ax, HEIGHT, scale=1000)
        finish(fig, ax, "Фактический полёт Munalyot: высота по журналу", "Высота относительно текущего тела, км", "01_altitude.png")
        fig, ax = plt.subplots(figsize=(11, 5.5))
        plot(ax, SURFACE_SPEED, label="Поверхностная скорость")
        plot(ax, ORBITAL_SPEED, label="Орбитальная скорость")
        finish(fig, ax, "Фактический полёт Munalyot: скорости", "Скорость, м/с", "02_speeds.png")
        fig, ax = plt.subplots(figsize=(11, 5.5))
        plot(ax, "Acceleration (m/s^2)", label="Ускорение по журналу", color="#1769aa")
        ax2 = ax.twinx()
        plot(ax2, "GForce (g)", label="Перегрузка по журналу", color="#d97706")
        ax2.set_ylabel("Перегрузка, g")
        finish(fig, ax, "Фактический полёт Munalyot: ускорение и перегрузка", "Ускорение, м/с²", "03_acceleration_gforce.png")
        fig, ax = plt.subplots(figsize=(11, 5.5))
        plot(ax, TWR)
        finish(fig, ax, "Фактический полёт Munalyot: тяговооружённость", "TWR", "04_twr.png")
        fig, ax = plt.subplots(figsize=(11, 5.5))
        plot(ax, MASS, scale=1000, break_reference=False)
        finish(fig, ax, "Фактический полёт Munalyot: изменение массы", "Масса, т", "05_mass.png", mark=False)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        plot(ax, "Pitch (deg)", label="Тангаж")
        plot(ax, "Inclination (deg)", label="Наклонение орбиты")
        finish(fig, ax, "Фактический полёт Munalyot: угловые параметры", "Угол, градусы", "06_angles.png")
        fig, ax = plt.subplots(figsize=(11, 5.5))
        plot(ax, "Apoapsis (m)", scale=1000, label="Apoapsis")
        plot(ax, "Periapsis (m)", scale=1000, label="Periapsis")
        finish(fig, ax, "Орбитальные параметры, записанные в журнале KSP", "Значение, км", "07_apsis.png")
    print(f"Записей: {len(frame)}; время: {t[0]:.2f}–{t[-1]:.2f} с.")
    print(f"7 графиков сохранены: {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=LOG_FILE, help="Путь к Excel-журналу")
    parser.add_argument("--sheet", type=parse_sheet, default=0, help="Имя или индекс листа")
    parser.add_argument("--out", type=Path, default=OUT, help="Каталог результатов")
    parser.add_argument("--reference-change", type=float, action="append", default=[],
                        help="Время первого отсчёта в новой системе (можно повторять)")
    args = parser.parse_args()
    try:
        frame = read_log(args.log, args.sheet)
        make_graphs(frame, args.out, args.reference_change)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
