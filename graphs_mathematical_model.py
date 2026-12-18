"""Две независимые расчётные задачи Munalyot. Величины в СИ.
Excel не читается: начальные данные перенесены из первого отсчёта
каждого участка, апсиды — из первого отсчёта пассивной дуги.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
R = 600_000.0  # Радиус Кербина, м.
MU = 3.5316e12  # Гравитационный параметр Кербина, м³/с².
G0 = 9.80665  # Стандартное ускорение свободного падения.
RHO0 = 1.225  # Плотность атмосферы у поверхности.
H = 5600.0  # Характерная высота атмосферы.
CD_A = 10.0  # Оценочный параметр сопротивления.
T_SEA = 6 * 0.70 * 593_864
T_VAC = 6 * 0.70 * 670_000
Q = T_VAC / (G0 * 220)
START, END, DT = 1.0, 20.0, 0.01  # Границы локального участка и временной шаг модели.
H0, V0, M0 = 92.37, 6.13, 158020.0  # Начальные значения из первого отсчёта KSP.
COAST_START, COAST_END = 725.44, 22045.53  # Границы пассивного участка в журнале.
R0 = R + 106397.54
RP = R + 106312.99
RA = R + 9301255.10
COAST_MASS = 7030.0
A = (RP + RA) / 2  # Большая полуось эллипса.
ECC = (RA - RP) / (RA + RP)  # Эксцентриситет эллипса.
N = np.sqrt(MU / A**3)  # Среднее движение в уравнении Кеплера.
# Начало дуги не точно в перицентре. Высота растёт по соседним отсчётам.
E0 = np.arccos((1 - R0 / A) / ECC)  # Начальная эксцентрическая аномалия.
B0 = E0 - ECC * np.sin(E0)  # Начальная средняя аномалия.
PERIOD = 2*np.pi/N  # Период эллиптической орбиты.
TIME_APO = (np.pi-B0)/N  # Время до апоцентра от начала пассивного участка.

def acceleration(h, v, m):  # Функция локальной модели вертикального движения.
    """Проекции сил на вертикаль вверх; сопротивление против v."""
    p = np.exp(-h/H)  # относительное давление в локальной модели
    rho = RHO0 * p
    thrust = T_VAC - (T_VAC - T_SEA) * p
    drag = rho * CD_A * v * abs(v) / 2
    gravity = MU / (R+h)**2
    return (thrust - drag)/m - gravity

def ascent(dt=DT):  # Функция возвращает таблицу расчётного участка.
    count = int(round((END-START)/dt))  # Количество временных интервалов.
    t = np.linspace(START, END, count+1)  # Массив моментов времени, включая обе границы.
    h, v, m = (np.empty_like(t) for _ in range(3))  # Создаём три массива той же формы, что и время.
    h[0], v[0], m[0] = H0, V0, M0  # Записываем начальное состояние.
    for i, step in enumerate(np.diff(t)):  # Перебираем интервалы между соседними моментами времени.
        acc = acceleration(h[i], v[i], m[i])
        h[i+1] = h[i] + v[i]*step + acc*step**2/2
        v[i+1] = v[i] + acc*step
        m[i+1] = m[i] - Q*step
    return pd.DataFrame({'time_s': t, 'height_m': h, 'speed_m_s': v,  # Собираем результаты в таблицу.
                         'mass_kg': m})

def transfer(tau):  # Расчёт пассивного участка игровой модели.
    """Уравнение Кеплера: E_anom - e sin(E_anom) = B0 + N*tau.
    Метод бисекции (60 делений); функция строго возрастает при e < 1.
    Величины вычисляются в переданных моментах, без подстановки
    измеренных высот/скоростей после начального состояния.
    """
    tau = np.asarray(tau, dtype=float)  # Преобразуем переданные моменты времени в числовой массив.
    b = B0 + N*tau  # Средняя аномалия для каждого момента времени.
    lo, hi = b-ECC, b+ECC  # Начальные границы поиска корня уравнения Кеплера.
    for _ in range(60):  # Повторяем деление интервала 60 раз; счётчик не используется.
        mid = (lo+hi)/2  # Находим середину текущего интервала.
        left = mid-ECC*np.sin(mid) < b  # Проверяем, с какой стороны от корня находится середина.
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)  # Сужаем интервал поиска для каждого момента времени.
    anomaly = (lo+hi)/2  # Принимаем середину итогового интервала за корень.
    r = A*(1-ECC*np.cos(anomaly))  # Расстояние до центра Кербина по геометрии эллипса.
    speed = np.sqrt(MU*(2/r-1/A))  # Модуль скорости из закона сохранения энергии.
    return pd.DataFrame({'time_s': tau, 'height_m': r-R,  # Высота над номинальным радиусом и скорость в таблице.
                         'speed_m_s': speed})

def main():
    out = BASE/'results'/'model'
    out.mkdir(parents=True, exist_ok=True)  # Создаём каталог результатов.
    for name, result, div, xlabel in (
        ('ascent', ascent(), 1, 'Время миссии, с'),
        ('transfer', transfer(np.linspace(0, COAST_END-COAST_START, 2001)),
         3600, 'Время от конца разгона, ч')):
        result.to_csv(out/f'{name}.csv', index=False)  # Сохраняем расчётную таблицу в CSV.
        for key, label, yscale in [('height_m','Высота, '+('м' if div==1 else 'км'), 1 if div==1 else 1000),
                                  ('speed_m_s','Скорость, м/с',1)]:
            fig, ax = plt.subplots(figsize=(8,4))  # Создаём отдельный график.
            ax.plot(result.time_s/div,result[key]/yscale,'--',color='#c62828',label='Модель')  # Рисуем расчётную кривую; масштабируем оси.
            ax.set(xlabel=xlabel,ylabel=label)
            ax.grid(alpha=.25);ax.legend();fig.tight_layout()
            fig.savefig(out/f'{name}_{key}.png',dpi=180);plt.close(fig)  # Сохраняем изображение и освобождаем ресурсы.

if __name__ == '__main__':
    main()
