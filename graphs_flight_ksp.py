"""Фактические графики полного полёта по исходному журналу (без модели)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
LOG_FILE = BASE/'logs.xlsx'
TIME = 'Time'
HEIGHT = 'Altitude from the Sea (m)'
SURFACE_SPEED = 'Surface Speed (m/s)'
ORBITAL_SPEED = 'Orbital Velocity (m/s)'
MASS = 'Mass (kg)'
TWR = 'TWR'
SOI = 22065.53  # первый отсчёт относительно Муны

def read_log():
    return pd.read_excel(LOG_FILE)

def main():
    df = read_log()
    out = BASE/'results'/'ksp';out.mkdir(parents=True, exist_ok=True)
    # Разбиваем линии высоты и скоростей при смене центрального тела.
    segments = (df[df[TIME]<SOI], df[df[TIME]>=SOI])
    for name, cols, ylabel, scale, split in [
        ('01_altitude',[HEIGHT],'Высота над текущим телом, км',1000,True),
        ('02_speeds',[SURFACE_SPEED, ORBITAL_SPEED],'Скорость, м/с',1,True),
        ('03_acceleration',['Acceleration (m/s^2)'],'Ускорение по журналу, м/с²',1,True),
        ('04_twr',[TWR],'Тяговооружённость',1,False),
        ('05_mass',[MASS],'Масса, кг',1,False),
        ('06_angles',['Pitch (deg)','Inclination (deg)'],'Угол, градусы',1,True),
        ('07_apsides',['Apoapsis (m)','Periapsis (m)'],'Апсиды по журналу, км',1000,True),
        ('08_gforce',['GForce (g)'],'Перегрузка по журналу, g',1,False),
    ]:
        fig, ax = plt.subplots(figsize=(9,4.5))
        for col, color in zip(cols,['#1769aa','#d97706']):
            for i, part in enumerate(segments if split else (df,)):
                ax.plot(part[TIME]/3600,part[col]/scale,color=color,lw=1.4,label=col if i==0 else None)
        if split:
            ax.axvline(SOI/3600,c='gray',ls=':',label='Первый отсчёт у Муны')
        ax.set(xlabel='Время миссии, ч',ylabel=ylabel)
        ax.grid(alpha=.25);ax.legend(fontsize=9);fig.tight_layout()
        fig.savefig(out/f'{name}.png',dpi=180);plt.close(fig)
if __name__ == '__main__':
    main()
