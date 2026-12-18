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
R = 600_000.0
MU = 3.5316e12
G0 = 9.80665
RHO0 = 1.225
H = 5600.0
CD_A = 10.0
T_SEA = 6 * 0.70 * 593_864
T_VAC = 6 * 0.70 * 670_000
Q = T_VAC / (G0 * 220)
START, END, DT = 1.0, 20.0, 0.01
H0, V0, M0 = 92.37, 6.13, 158020.0
COAST_START, COAST_END = 725.44, 22045.53
R0 = R + 106397.54
RP = R + 106312.99
RA = R + 9301255.10
COAST_MASS = 7030.0
A = (RP + RA) / 2
ECC = (RA - RP) / (RA + RP)
N = np.sqrt(MU / A**3)
# Начало дуги не точно в перицентре. Высота растёт по соседним отсчётам.
E0 = np.arccos((1 - R0 / A) / ECC)
B0 = E0 - ECC * np.sin(E0)
PERIOD = 2*np.pi/N
TIME_APO = (np.pi-B0)/N

def acceleration(h, v, m):
    """Проекции сил на вертикаль вверх; сопротивление против v."""
    p = np.exp(-h/H)  # относительное давление в локальной модели
    rho = RHO0 * p
    thrust = T_VAC - (T_VAC - T_SEA) * p
    drag = rho * CD_A * v * abs(v) / 2
    gravity = MU / (R+h)**2
    return (thrust - drag)/m - gravity

def ascent(dt=DT):
    count = int(round((END-START)/dt))
    t = np.linspace(START, END, count+1)
    h, v, m = (np.empty_like(t) for _ in range(3))
    h[0], v[0], m[0] = H0, V0, M0
    for i, step in enumerate(np.diff(t)):
        acc = acceleration(h[i], v[i], m[i])
        h[i+1] = h[i] + v[i]*step + acc*step**2/2
        v[i+1] = v[i] + acc*step
        m[i+1] = m[i] - Q*step
    return pd.DataFrame({'time_s': t, 'height_m': h, 'speed_m_s': v,
                         'mass_kg': m})

def transfer(tau):
    """Уравнение Кеплера: E_anom - e sin(E_anom) = B0 + N*tau.
    Метод бисекции (60 делений); функция строго возрастает при e < 1.
    Величины вычисляются в переданных моментах, без подстановки
    измеренных высот/скоростей после начального состояния.
    """
    tau = np.asarray(tau, dtype=float)
    b = B0 + N*tau
    lo, hi = b-ECC, b+ECC
    for _ in range(60):
        mid = (lo+hi)/2
        left = mid-ECC*np.sin(mid) < b
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    anomaly = (lo+hi)/2
    r = A*(1-ECC*np.cos(anomaly))
    speed = np.sqrt(MU*(2/r-1/A))
    return pd.DataFrame({'time_s': tau, 'height_m': r-R,
                         'speed_m_s': speed})

def main():
    out = BASE/'results'/'model'
    out.mkdir(parents=True, exist_ok=True)
    for name, result, div, xlabel in (
        ('ascent', ascent(), 1, 'Время миссии, с'),
        ('transfer', transfer(np.linspace(0, COAST_END-COAST_START, 2001)),
         3600, 'Время от конца разгона, ч')):
        result.to_csv(out/f'{name}.csv', index=False)
        for key, label, yscale in [('height_m','Высота, '+('м' if div==1 else 'км'), 1 if div==1 else 1000),
                                  ('speed_m_s','Скорость, м/с',1)]:
            fig, ax = plt.subplots(figsize=(8,4))
            ax.plot(result.time_s/div,result[key]/yscale,'--',color='#c62828',label='Модель')
            ax.set(xlabel=xlabel,ylabel=label)
            ax.grid(alpha=.25);ax.legend();fig.tight_layout()
            fig.savefig(out/f'{name}_{key}.png',dpi=180);plt.close(fig)

if __name__ == '__main__':
    main()
