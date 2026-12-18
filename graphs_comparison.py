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
import graphs_mathematical_model as model  # Импортируем математическую модель как модуль model.
from graphs_flight_ksp import read_log, TIME, HEIGHT, SURFACE_SPEED, ORBITAL_SPEED, MASS  # Импортируем чтение журнала и названия его столбцов.

BASE = Path(__file__).resolve().parent
BLUE, RED = '#1769aa', '#c62828'

def main():
    out = BASE/'results'/'comparison';out.mkdir(parents=True,exist_ok=True)
    log = read_log()  # Считываем исходную телеметрию.
    launch = log[log[TIME].between(model.START,model.END)]  # Выбираем записи вертикального участка.
    coast = log[log[TIME].between(model.COAST_START,model.COAST_END)]  # Выбираем записи пассивного участка.
    a = model.ascent()  # Получаем таблицу расчётного взлёта.
    t = launch[TIME].to_numpy()  # Преобразуем время телеметрии в массив.
    tau = coast[TIME].to_numpy()-model.COAST_START  # Отсчитываем время от начала пассивной дуги.
    c = model.transfer(tau)  # Получаем модельные значения в моменты записи KSP.
    specs = [
        ('01_height_ascent','Вертикальный взлёт: высота',t,launch[HEIGHT].to_numpy(),np.interp(t,a.time_s,a.height_m),'Высота, м','Время миссии, с',1,1),  # Высота взлёта: интерполируем модель на времена журнала.
        ('02_speed_ascent','Вертикальный взлёт: скорость',t,launch[SURFACE_SPEED].to_numpy(),np.interp(t,a.time_s,a.speed_m_s),'Скорость, м/с','Время миссии, с',1,1),  # Скорость взлёта: сравниваем с Surface Speed.
        ('03_height_transfer','Пассивный перелёт: высота',tau,coast[HEIGHT].to_numpy(),c.height_m.to_numpy(),'Высота над Кербином, км','Время от конца разгона, ч',3600,1000),  # Высота перелёта: секунды в часы, метры в километры на графике.
        ('04_speed_transfer','Пассивный перелёт: орбитальная скорость',tau,coast[ORBITAL_SPEED].to_numpy(),c.speed_m_s.to_numpy(),'Скорость, м/с','Время от конца разгона, ч',3600,1),  # Скорость перелёта: сравниваем с Orbital Velocity.
    ]
    rows=[];points=[]  # Списки итоговых метрик и отдельных точек.
    for name,title,x,ksp,calc,ylabel,xlabel,xdiv,ydiv in specs:  # Перебираем четыре сравниваемые величины.
        d=calc-ksp  # Знаковое отклонение: модель минус KSP.
        rows.append(dict(series=name,n=len(d),rmse=np.sqrt(np.mean(d**2)),mae=np.mean(abs(d)),max_abs=np.max(abs(d)),model_final=calc[-1],ksp_final=ksp[-1],relative_percent=100*d[-1]/ksp[-1]))  # Число точек, RMSE, MAE, максимум ошибки, конечные значения и процент.
        points.append(pd.DataFrame({'series':name,'time_s':x,'ksp':ksp,'model':calc,'error':d}))  # Сохраняем каждую пару значений и её отклонение.
        fig,(ax,err)=plt.subplots(2,1,figsize=(8,5.1),sharex=True,gridspec_kw={'height_ratios':[3,1]},layout='constrained')  # Две панели с общей осью времени: сравнение и остатки.
        ax.plot(x/xdiv,ksp/ydiv,color=BLUE,lw=2,label='KSP — телеметрия')  # Синяя линия — исходная телеметрия.
        ax.plot(x/xdiv,calc/ydiv,color=RED,ls='--',lw=1.6,label='Математическая модель')  # Красный пунктир — математическая модель.
        if xdiv==1: ax.scatter(x,ksp/ydiv,color=BLUE,s=13,zorder=3)  # На взлёте дополнительно отмечаем точки измерений.
        ax.set(title=title,ylabel=ylabel);ax.legend(loc='best')
        err.plot(x/xdiv,d/ydiv,color=RED,lw=1.4)  # Нижняя панель показывает отклонения без сглаживания.
        err.axhline(0,color='gray',lw=.8)  # Нулевая линия означает совпадение модели и KSP.
        err.set(xlabel=xlabel,ylabel='Модель − KSP\n'+('км' if ydiv==1000 else 'м/с' if 'Скорость' in ylabel else 'м'))
        for axis in (ax,err): axis.grid(alpha=.25)
        fig.savefig(out/f'{name}.png',dpi=220);plt.close(fig)  # Сохраняем график и закрываем фигуру.
    metrics=pd.DataFrame(rows)  # Преобразуем список метрик в таблицу.
    metrics.to_csv(out/'metrics.csv',index=False)  # Записываем итоговые метрики в CSV.
    pd.concat(points,ignore_index=True).to_csv(out/'comparison_points.csv',index=False)  # Объединяем таблицы отдельных точек и сохраняем CSV.
    mass=np.interp(t,a.time_s,a.mass_kg)  # Интерполируем расчётную массу на времена журнала.
    print(metrics.to_string(index=False))
    print('Масса: модель/KSP в 20 с:',mass[-1],launch[MASS].iloc[-1])  # Выводим конечные значения массы для сравнения.
    print('RMSE массы:',np.sqrt(np.mean((mass-launch[MASS].to_numpy())**2)))  # Среднеквадратическое отклонение массы.

if __name__ == '__main__':
    main()
