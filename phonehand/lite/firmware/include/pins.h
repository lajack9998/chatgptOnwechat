// Pins of the common "ESP32-S3 N16R8 CAM" board (camera pin table: Keyestudio MB0184; same as ESP32-S3-EYE).
// Other boards differ: compare with the seller's schematic before powering anything.
#pragma once
#define CAM_XCLK 15
#define CAM_SIOD 4
#define CAM_SIOC 5
#define CAM_Y9 16
#define CAM_Y8 17
#define CAM_Y7 18
#define CAM_Y6 12
#define CAM_Y5 10
#define CAM_Y4 8
#define CAM_Y3 9
#define CAM_Y2 11
#define CAM_VSYNC 6
#define CAM_HREF 7
#define CAM_PCLK 13
// ours (free on that board: not camera, SD card 38-40, USB 19/20, flash / PSRAM 26-37)
#define PIN_NTC 1        // ADC1: works while Wi-Fi is on
#define PIN_CHARGE 2     // charger MOSFET, 10 k pull-down: off while the board boots
#define PIN_PEN 14       // pen lift servo signal
#define PIN_BUS_RX 21    // from the bus servo adapter
#define PIN_BUS_TX 47    // to the bus servo adapter
