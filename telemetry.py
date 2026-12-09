
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import krpc


SAMPLE_INTERVAL = 0.5 


def vector_magnitude(vector):
    """Вычисляет длину трёхмерного вектора."""
    return math.sqrt(sum(component ** 2 for component in vector))


def create_streams(conn, vessel, flight):
    """Создаёт потоки телеметрии kRPC."""

    return {
        "universal_time": conn.add_stream(
            getattr, conn.space_center, "ut"
        ),
        "mean_altitude": conn.add_stream(
            getattr, flight, "mean_altitude"
        ),
        "surface_altitude": conn.add_stream(
            getattr, flight, "surface_altitude"
        ),
        "vertical_speed": conn.add_stream(
            getattr, flight, "vertical_speed"
        ),
        "horizontal_speed": conn.add_stream(
            getattr, flight, "horizontal_speed"
        ),
        "speed": conn.add_stream(
            getattr, flight, "speed"
        ),
        "mass": conn.add_stream(
            getattr, vessel, "mass"
        ),
        "thrust": conn.add_stream(
            getattr, vessel, "thrust"
        ),
        "acceleration": conn.add_stream(
            getattr, flight, "acceleration"
        ),
        "g_force": conn.add_stream(
            getattr, flight, "g_force"
        ),
        "apoapsis": conn.add_stream(
            getattr, vessel.orbit, "apoapsis_altitude"
        ),
        "periapsis": conn.add_stream(
            getattr, vessel.orbit, "periapsis_altitude"
        ),
        "pitch": conn.add_stream(
            getattr, flight, "pitch"
        ),
        "heading": conn.add_stream(
            getattr, flight, "heading"
        ),
        "roll": conn.add_stream(
            getattr, flight, "roll"
        ),
    }


def main():
    conn = None

    try:
        print("Подключение к KSP...")

        conn = krpc.connect(name="Munalyot Telemetry")

        vessel = conn.space_center.active_vessel
        flight = vessel.flight()

        print("Подключение успешно!")
        print("Аппарат:", vessel.name)
        print("Центральное тело:", vessel.orbit.body.name)

        streams = create_streams(conn, vessel, flight)

        start_ut = streams["universal_time"]()

        output_dir = Path(__file__).resolve().parent / "data" / "raw"
        output_dir.mkdir(parents=True, exist_ok=True)

        filename = output_dir / (
            f"telemetry_{datetime.now():%Y%m%d_%H%M%S}.csv"
        )

        fields = [
            "universal_time_s",
            "elapsed_time_s",
            "mean_altitude_m",
            "surface_altitude_m",
            "vertical_speed_m_s",
            "horizontal_speed_m_s",
            "speed_m_s",
            "mass_kg",
            "thrust_n",
            "acceleration_m_s2",
            "g_force",
            "apoapsis_altitude_m",
            "periapsis_altitude_m",
            "pitch_deg",
            "heading_deg",
            "roll_deg",
        ]

        print("Сбор телеметрии начат.")
        print("Файл:", filename)
        print("Для остановки нажми Ctrl+C.")

        with filename.open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()

            while True:
                universal_time = streams["universal_time"]()

                acceleration_vector = streams["acceleration"]()

                row = {
                    "universal_time_s": universal_time,
                    "elapsed_time_s": universal_time - start_ut,
                    "mean_altitude_m": streams["mean_altitude"](),
                    "surface_altitude_m": streams["surface_altitude"](),
                    "vertical_speed_m_s": streams["vertical_speed"](),
                    "horizontal_speed_m_s": streams["horizontal_speed"](),
                    "speed_m_s": streams["speed"](),
                    "mass_kg": streams["mass"](),
                    "thrust_n": streams["thrust"](),
                    "acceleration_m_s2": vector_magnitude(
                        acceleration_vector
                    ),
                    "g_force": streams["g_force"](),
                    "apoapsis_altitude_m": streams["apoapsis"](),
                    "periapsis_altitude_m": streams["periapsis"](),
                    "pitch_deg": streams["pitch"](),
                    "heading_deg": streams["heading"](),
                    "roll_deg": streams["roll"](),
                }

                writer.writerow(row)
                file.flush()

                print(
                    f"t = {row['elapsed_time_s']:.1f} c | "
                    f"h = {row['mean_altitude_m']:.1f} м | "
                    f"v = {row['speed_m_s']:.1f} м/с | "
                    f"m = {row['mass_kg']:.1f} кг"
                )

                time.sleep(SAMPLE_INTERVAL)

    except KeyboardInterrupt:
        print("\nСбор телеметрии остановлен.")

    finally:
        if conn is not None:
            conn.close()
            print("Соединение с KSP закрыто.")


if __name__ == "__main__":
    main()
