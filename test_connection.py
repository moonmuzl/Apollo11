import krpc

def main():
    conn = krpc.connect(name="Munalyot Connection Test")

    try:
        vessel = conn.space_center.active_vessel
        flight = vessel.flight()

        print("Подключение успешно!")
        print("Название аппарата:", vessel.name)
        print("Масса:", vessel.mass, "кг")
        print("Высота:", flight.mean_altitude, "м")
        print("Скорость:", flight.speed, "м/с")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
