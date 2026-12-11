import serial
import time


class GateController:

    def __init__(self, port="/dev/ttyUSB0", baud=9600):

        import os

        port = os.environ.get("PPE_ARDUINO", port)

        self.connection = None
        self.authorized = False
        self.empty_since = None
        self.pending_since = None
        self.clear_time = 3.0
        self.message = "ARDUINO OFFLINE"

        if os.environ.get("PPE_DISABLE_ARDUINO") == "1":
            self.message = "SOFTWARE-ONLY MODE"
            print("Arduino disabled by configuration.")
            return

        try:
            self.connection = serial.Serial(
                port,
                baud,
                timeout=0,
                write_timeout=0.5
            )

            time.sleep(3)

            self.connection.reset_input_buffer()

            self.message = "GATE READY"
            print("Arduino connected:", port)

        except serial.SerialException as e:

            print("Arduino connection failed:", e)
            self.close()


    def update(self, person_present, access, testing=False):

        if self.connection is None:
            return

        now = time.monotonic()

        try:

            while self.connection.in_waiting:

                line = self.connection.readline().decode(
                    errors="replace"
                ).strip()

                if line:
                    print("Arduino:", line)

                if line == "COMPLETE":

                    self.pending_since = None
                    self.message = "ROTATION COMPLETE"

                elif line == "ROTATING":

                    self.message = "TURNSTILE ROTATING"

            if self.pending_since is not None:

                if now - self.pending_since > 3.0:

                    raise serial.SerialException(
                        "Arduino acknowledgement timed out"
                    )

                return

            if testing:

                self.empty_since = None
                self.message = "GATE DISABLED - TEST MODE"
                return

            if not person_present:

                if self.empty_since is None:
                    self.empty_since = now

                if now - self.empty_since >= self.clear_time:

                    self.authorized = False
                    self.message = "GATE READY - NEXT WORKER"

                return

            self.empty_since = None

            if self.authorized:

                self.message = "ACCESS ALREADY GRANTED"
                return

            if access == "OPEN GATE":

                self.authorized = True
                self.pending_since = now

                self.connection.write(b"OPEN\n")

                self.message = "TURNSTILE ROTATING"

                print("PPE verified: OPEN command sent")

            else:

                self.message = "WAITING FOR PPE APPROVAL"

        except serial.SerialException as e:

            print("Arduino communication error:", e)
            self.close()


    def close(self):

        if self.connection is not None:

            try:
                self.connection.write(b"STOP\n")
            except Exception:
                pass

            try:
                self.connection.close()
            except Exception:
                pass

        self.connection = None
        self.message = "ARDUINO OFFLINE"
