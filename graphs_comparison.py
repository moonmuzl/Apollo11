"""Красная пунктирная линия — независимый расчёт, синяя — журнал KSP.
Сравниваем только одинаковые моменты времени и системы отсчёта.
Нижняя панель каждой иллюстрации показывает модель минус KSP.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import graphs_mathematical_model as model
from graphs_flight_ksp import read_log, TIME, HEIGHT, SURFACE_SPEED, ORBITAL_SPEED, MASS

BASE = Path(__file__).resolve().parent
BLUE, RED = '#1769aa', '#c62828'

def main():
    out = BASE/'results'/'comparison';out.mkdir(parents=True,exist_ok=True)
    log = read_log()
    launch = log[log[TIME].between(model.START,model.END)]
    coast = log[log[TIME].between(model.COAST_START,model.COAST_END)]
    a = model.ascent()
    t = launch[TIME].to_numpy()
    tau = coast[TIME].to_numpy()-model.COAST_START
    c = model.transfer(tau)
    specs = [
        ('01_height_ascent','Вертикальный взлёт: высота',t,launch[HEIGHT].to_numpy(),np.interp(t,a.time_s,a.height_m),'Высота, м','Время миссии, с',1,1),
        ('02_speed_ascent','Вертикальный взлёт: скорость',t,launch[SURFACE_SPEED].to_numpy(),np.interp(t,a.time_s,a.speed_m_s),'Скорость, м/с','Время миссии, с',1,1),
        ('03_height_transfer','Пассивный перелёт: высота',tau,coast[HEIGHT].to_numpy(),c.height_m.to_numpy(),'Высота над Кербином, км','Время от конца разгона, ч',3600,1000),
        ('04_speed_transfer','Пассивный перелёт: орбитальная скорость',tau,coast[ORBITAL_SPEED].to_numpy(),c.speed_m_s.to_numpy(),'Скорость, м/с','Время от конца разгона, ч',3600,1),
    ]
    rows=[];points=[]
    for name,title,x,ksp,calc,ylabel,xlabel,xdiv,ydiv in specs:
        d=calc-ksp
        rows.append(dict(series=name,n=len(d),rmse=np.sqrt(np.mean(d**2)),mae=np.mean(abs(d)),max_abs=np.max(abs(d)),model_final=calc[-1],ksp_final=ksp[-1],relative_percent=100*d[-1]/ksp[-1]))
        points.append(pd.DataFrame({'series':name,'time_s':x,'ksp':ksp,'model':calc,'error':d}))
        fig,(ax,err)=plt.subplots(2,1,figsize=(8,5.1),sharex=True,gridspec_kw={'height_ratios':[3,1]},layout='constrained')
        ax.plot(x/xdiv,ksp/ydiv,color=BLUE,lw=2,label='KSP — телеметрия')
        ax.plot(x/xdiv,calc/ydiv,color=RED,ls='--',lw=1.6,label='Математическая модель')
        if xdiv==1: ax.scatter(x,ksp/ydiv,color=BLUE,s=13,zorder=3)
        ax.set(title=title,ylabel=ylabel);ax.legend(loc='best')
        err.plot(x/xdiv,d/ydiv,color=RED,lw=1.4)
        err.axhline(0,color='gray',lw=.8)
        err.set(xlabel=xlabel,ylabel='Модель − KSP\n'+('км' if ydiv==1000 else 'м/с' if 'Скорость' in ylabel else 'м'))
        for axis in (ax,err): axis.grid(alpha=.25)
        fig.savefig(out/f'{name}.png',dpi=220);plt.close(fig)
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/'metrics.csv',index=False)
    pd.concat(points,ignore_index=True).to_csv(out/'comparison_points.csv',index=False)
    mass=np.interp(t,a.time_s,a.mass_kg)
    print(metrics.to_string(index=False))
    print('Масса: модель/KSP в 20 с:',mass[-1],launch[MASS].iloc[-1])
    print('RMSE массы:',np.sqrt(np.mean((mass-launch[MASS].to_numpy())**2)))

if __name__ == '__main__':
    main()
