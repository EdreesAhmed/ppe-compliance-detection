#include <Servo.h>

Servo gate;

const int SERVO_PIN = 9;
const int STOP = 1500;
const int SPEED = 1600;
const int ROTATION_TIME = 360;

void setup() {
    Serial.begin(9600);

    gate.attach(SERVO_PIN);
    gate.writeMicroseconds(STOP);

    Serial.println("READY");
}

void loop() {
    if (Serial.available() > 0) {
        String command = Serial.readStringUntil('\n');
        command.trim();

        if (command == "OPEN") {

            Serial.println("ROTATING");

            gate.writeMicroseconds(SPEED);
            delay(ROTATION_TIME);
            gate.writeMicroseconds(STOP);

            Serial.println("COMPLETE");
        }

        else if (command == "STOP") {
            gate.writeMicroseconds(STOP);
            Serial.println("STOPPED");
        }
    }
}
