#include <Wire.h>

#define MPU6050_ADDR 0x68

int16_t readInt16() {
uint8_t highByte = Wire.read();
uint8_t lowByte = Wire.read();

uint16_t value = ((uint16_t)highByte << 8) | lowByte;
return (int16_t)value;
}

void checkRegister(uint8_t reg, const char* name) {
Wire.beginTransmission(MPU6050_ADDR);
Wire.write(reg);

if (Wire.endTransmission(false) != 0) {
Serial.print(name);
Serial.println(": READ_ERROR");
return;
}

uint8_t received = Wire.requestFrom(
(uint8_t)MPU6050_ADDR,
(uint8_t)1,
(uint8_t)true
);

if (received == 1) {
Serial.print(name);
Serial.print(": ");
Serial.println(Wire.read(), HEX);
} else {
Serial.print(name);
Serial.println(": READ_ERROR");
}
}

void setup() {
Serial.begin(115200);
Wire.begin(21, 22);
delay(1000);

// Wake up MPU6050
Wire.beginTransmission(MPU6050_ADDR);
Wire.write(0x6B);
Wire.write(0x00);

if (Wire.endTransmission() != 0) {
Serial.println("ERROR: MPU6050 not detected!");
while (true) {
delay(1000);
}
}

// Set accelerometer range to +/-2g
Wire.beginTransmission(MPU6050_ADDR);
Wire.write(0x1C);
Wire.write(0x00);
Wire.endTransmission();

// Set gyroscope range to +/-250 degrees/second
Wire.beginTransmission(MPU6050_ADDR);
Wire.write(0x1B);
Wire.write(0x00);
Wire.endTransmission();

// Verify the configuration registers
checkRegister(0x1C, "ACCEL_CONFIG");
checkRegister(0x1B, "GYRO_CONFIG");

Serial.println("MPU6050 diagnostic started.");
delay(500);
}

void loop() {
Wire.beginTransmission(MPU6050_ADDR);
Wire.write(0x3B);

if (Wire.endTransmission(false) != 0) {
Serial.println("I2C_ERROR");
delay(100);
return;
}

uint8_t received = Wire.requestFrom(
(uint8_t)MPU6050_ADDR,
(uint8_t)14,
(uint8_t)true
);

if (received != 14) {
Serial.println("READ_ERROR");
delay(100);
return;
}

int16_t ax = readInt16();
int16_t ay = readInt16();
int16_t az = readInt16();

int16_t temperature = readInt16();

int16_t gx = readInt16();
int16_t gy = readInt16();
int16_t gz = readInt16();

Serial.print(ax);
Serial.print(",");
Serial.print(ay);
Serial.print(",");
Serial.print(az);
Serial.print(",");
Serial.print(gx);
Serial.print(",");
Serial.print(gy);
Serial.print(",");
Serial.println(gz);

delay(20);
}
