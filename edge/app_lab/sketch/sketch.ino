// Arduino UNO Q (STM32U585 MCU) sketch for Arduino App Lab.
// Receives compact rule-based robot control and object detection status from the Linux MPU
// HTTP service (edge/app_lab/python/main.py) over Arduino_RouterBridge.

#include <Arduino_RouterBridge.h>

String g_state = "idle";
String g_led_color = "none";
int g_gripper_pwm = 0;
int g_dx_pct = 0;
int g_dy_pct = 0;

void on_robot_status(String state, String led_color, int gripper_pwm, int dx_pct, int dy_pct) {
    g_state = state;
    g_led_color = led_color;
    g_gripper_pwm = constrain(gripper_pwm, 0, 255);
    g_dx_pct = dx_pct;
    g_dy_pct = dy_pct;

    // Indicate target alignment / grasp readiness using the onboard LED.
    digitalWrite(LED_BUILTIN, (g_state == "aligned" || g_state == "ready_to_grasp") ? HIGH : LOW);

    Serial.print("[MPU->MCU] state=");
    Serial.print(g_state);
    Serial.print(" color=");
    Serial.print(g_led_color);
    Serial.print(" gripper_pwm=");
    Serial.print(g_gripper_pwm);
    Serial.print(" err=(");
    Serial.print(g_dx_pct);
    Serial.print("%, ");
    Serial.print(g_dy_pct);
    Serial.println("%)");
}

void setup() {
    pinMode(LED_BUILTIN, OUTPUT);
    digitalWrite(LED_BUILTIN, LOW);

    Serial.begin(115200);
    Bridge.begin();
    Bridge.provide("robot_status", on_robot_status);
}

void loop() {
    delay(50);
}
