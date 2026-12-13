// WristImu: one sketch for BOTH links. Upload this once, then choose USB or
// Bluetooth in start_coach.bat without re-uploading anything.
// LED:  slow blink   = waiting (nothing connected)
//       solid        = streaming (USB or Bluetooth)
//       short blips  = Bluetooth connected but not streaming yet
//       fast blink   = IMU or Bluetooth failed to start (re-upload / power-cycle)

#include <ArduinoBLE.h>
#include <Arduino_BMI270_BMM150.h>
#include <mbed.h>  // WATCHDOG

// ---- Settings ----

const char* deviceName = "LiftIMU";
const float ACC_SCALE = 8000.0f;   // +/-4 g      -> +/-32000 (must match Python)
const float GYRO_SCALE = 16.0f;    // +/-2000 dps -> +/-32000

// One sample: 18 bytes, the same for USB and Bluetooth
struct __attribute__((packed)) Packet {
  uint16_t seq;
  uint32_t t_us;
  int16_t a[3];
  int16_t g[3];
};
const int RECORD = sizeof(Packet);   // 18

// ---- Bluetooth: service, data channel and batch-size setting ----

BLEService imuService("19b10000-e8f2-537e-4f6c-d104768a1214");
const int MAX_BATCH = 6;             // 6 x 18 = 108 bytes
BLECharacteristic imuChar("19b10001-e8f2-537e-4f6c-d104768a1214", BLENotify, RECORD * MAX_BATCH);
BLEUnsignedCharCharacteristic batchChar("19b10002-e8f2-537e-4f6c-d104768a1214", BLERead | BLEWrite);
uint8_t batchSize = 1;
uint8_t bleBuffer[RECORD * MAX_BATCH];
int buffered = 0;
bool wasConnected = false;

// ---- USB: frame = A5 5A + record + XOR check byte (21 bytes) ----

const uint8_t SYNC0 = 0xA5, SYNC1 = 0x5A;
uint8_t frame[2 + RECORD + 1];

uint16_t seq = 0;

// ---- Helpers ----

// Scale a reading to a 16-bit integer (clipped to the range)
int16_t pack(float value, float scale) {
  return (int16_t)constrain(lroundf(value * scale), -32767L, 32767L);
}

// Startup failed: blink fast forever
void fail() {
  while (true) {
    digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
    delay(100);
  }
}

// LED: solid = streaming, short blips = Bluetooth connected, slow blink = waiting
void updateLed(bool streaming, bool bleConnected) {
  unsigned long now = millis();
  if (streaming) {
    digitalWrite(LED_BUILTIN, HIGH);
  } else if (bleConnected) {
    digitalWrite(LED_BUILTIN, (now % 1000) < 80);
  } else {
    digitalWrite(LED_BUILTIN, (now % 1000) < 500);
  }
}

// ---- Setup: sensor, Bluetooth, watchdog ----

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);

  if (!IMU.begin()) fail();
  if (!BLE.begin()) fail();

  // Advertise as LiftIMU
  BLE.setLocalName(deviceName);
  BLE.setDeviceName(deviceName);
  BLE.setAdvertisedService(imuService);
  imuService.addCharacteristic(imuChar);
  imuService.addCharacteristic(batchChar);
  BLE.addService(imuService);
  batchChar.writeValue(1);
  BLE.setAdvertisingInterval(80);
  BLE.setConnectionInterval(6, 12);
  BLE.advertise();

  frame[0] = SYNC0;
  frame[1] = SYNC1;
  mbed::Watchdog::get_instance().start(4000);  // WATCHDOG: reset if stuck for 4 s
}

// ---- Main loop: read one sample, send it on every open link ----

void loop() {
  mbed::Watchdog::get_instance().kick();       // WATCHDOG
  BLE.poll();

  // Bluetooth housekeeping: re-advertise after a disconnect, apply batch size
  bool bleConnected = BLE.connected();
  if (wasConnected && !bleConnected) {
    buffered = 0;
    batchSize = 1;
    batchChar.writeValue(1);
    BLE.advertise();
  }
  wasConnected = bleConnected;
  if (batchChar.written()) {
    batchSize = constrain(batchChar.value(), 1, MAX_BATCH);
    buffered = 0;
  }

  // Which links are open right now
  bool usbStreaming = (bool)Serial;
  bool bleStreaming = bleConnected && imuChar.subscribed();
  if (!bleStreaming) buffered = 0;
  updateLed(usbStreaming || bleStreaming, bleConnected);

  // Read the sensor and pack the sample
  if (!IMU.gyroscopeAvailable()) return;
  float ax, ay, az, gx, gy, gz;
  if (!IMU.readGyroscope(gx, gy, gz)) return;
  if (!IMU.readAcceleration(ax, ay, az)) return;

  Packet p;
  p.seq = seq++;
  p.t_us = micros();
  p.a[0] = pack(ax, ACC_SCALE);
  p.a[1] = pack(ay, ACC_SCALE);
  p.a[2] = pack(az, ACC_SCALE);
  p.g[0] = pack(gx, GYRO_SCALE);
  p.g[1] = pack(gy, GYRO_SCALE);
  p.g[2] = pack(gz, GYRO_SCALE);

  // USB: send the framed sample
  if (usbStreaming) {
    memcpy(frame + 2, &p, RECORD);
    uint8_t check = 0;
    for (int i = 0; i < RECORD; i++) check ^= frame[2 + i];
    frame[2 + RECORD] = check;
    Serial.write(frame, sizeof(frame));
  }
  // Bluetooth: collect samples, send when the batch is full
  if (bleStreaming) {
    memcpy(bleBuffer + buffered * RECORD, &p, RECORD);
    buffered++;
    if (buffered >= batchSize) {
      imuChar.writeValue(bleBuffer, buffered * RECORD);
      buffered = 0;
    }
  }
}
