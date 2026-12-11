#include <Servo.h>

Servo gate;

const int STOP = 1500;
const int SPEED = 1600;
const int ROTATION_TIME = 360;

void setup() {
    gate.attach(9);
    gate.writeMicroseconds(STOP);
    delay(3000);
}

void loop() {
    gate.writeMicroseconds(SPEED);
    delay(ROTATION_TIME);

    gate.writeMicroseconds(STOP);
    delay(5000);
}
