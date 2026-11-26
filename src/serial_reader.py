
import serial
import time

PORT = "COM7"
BAUD_RATE = 115200


def main():
    with serial.Serial(PORT, BAUD_RATE, timeout=1) as board:
        time.sleep(2)
        board.reset_input_buffer()

        print("Connected to ATOM S3R")
        print("Reading live IMU data...")
        print("Press Ctrl+C to stop.\n")

        try:
            while True:
                line = board.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()

                if not line:
                    continue

                values = line.split(",")

                if len(values) != 7:
                    continue

                try:
                    timestamp, ax, ay, az, gx, gy, gz = map(
                        float, values
                    )
                except ValueError:
                    continue

                print(
                    f"Time: {timestamp:.0f} ms | "
                    f"Accel: ({ax:.3f}, {ay:.3f}, {az:.3f}) | "
                    f"Gyro: ({gx:.3f}, {gy:.3f}, {gz:.3f})"
                )

        except KeyboardInterrupt:
            print("\nDisconnected from ATOM S3R.")


if __name__ == "__main__":
    main()
