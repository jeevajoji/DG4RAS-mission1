# ==========================================================
# Mission 1: Implements perception, control, and 
# behaviour coordination for autonomous racing on the track.
# ----------------------------------------------------------
# Name : Jeeva Joji Changethu
# Student id : 250399192
# email : 250399192@aston.ac.uk
# ==========================================================

from controller import Robot, Camera, RangeFinder
import numpy as np
import cv2  # imports

TIME_STEP = 25  #  reduced it for complexity 

# speed parameters 
BASE_SPEED = 7.8           # base motor speed
MAX_SPEED = 10.0           # maximum limit
MIN_SPEED_SCALE = 0.92      
MAX_SPEED_SCALE = 1.25     # multiplying factor

# PID Controller Parameters 
KP = 0.9      # Proportional gain
KI = 0.0002   # Integral gain
KD = 0.02     # Derivative gain

# vision settings 
ROI_TOP_RATIO = 0.4        # using bottom 60% of the view
ROI_BOTTOM_RATIO = 1.0
BASELINE_ADAPT_RATE = 0.01 # brightness adaptation rate

# device initialization
bot = Robot()

# camera setup
cam = bot.getDevice("camera")
cam.enable(TIME_STEP)

# depth sensor for debugging 
depth_sensor = bot.getDevice("range-finder")
depth_sensor.enable(TIME_STEP)

# motor setup 
left_motor = bot.getDevice("left_wheel_hinge")
right_motor = bot.getDevice("right_wheel_hinge")
for m in (left_motor, right_motor):
    m.setPosition(float('inf'))   
    m.setVelocity(0.0)

# PID Memory
integral_error = 0
prev_error = 0

# obstacle avoiding state
avoidance_mode = "idle"   # "idle" or "circumvent"
avoidance_bias = 0.0      # steering direction bias
avoidance_timer = 0       # countdown while avoiding

# brightness calibration
print("Calibrating brightness baseline...")
samples = []
for _ in range(20):
    if bot.step(TIME_STEP) == -1:
        break
    frame = np.frombuffer(cam.getImage(), np.uint8).reshape(
        (cam.getHeight(), cam.getWidth(), 4)
    )
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    samples.append(np.mean(gray_frame))

brightness_baseline = np.mean(samples)
print(f"Calibration complete — baseline brightness = {brightness_baseline:.2f}")

# main control loop
frame_count = 0
while bot.step(TIME_STEP) != -1:
    frame_count += 1

    #  preprocessing view from camera 
    raw_image = np.frombuffer(cam.getImage(), np.uint8).reshape(
        (cam.getHeight(), cam.getWidth(), 4)
    )
    rgb_image = cv2.cvtColor(raw_image, cv2.COLOR_BGRA2BGR)
    gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2GRAY)
    height, width = gray_image.shape

    # defining Region of Interest (ROI) 
    roi_top = int(height * ROI_TOP_RATIO)
    roi_bottom = int(height * ROI_BOTTOM_RATIO)
    roi = rgb_image[roi_top:roi_bottom, :]
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # brightness Analysis 
    left_mean = np.mean(gray_roi[:, : width // 2])
    right_mean = np.mean(gray_roi[:, width // 2 :])
    avg_brightness = (left_mean + right_mean) / 2.0

    # adapt to lighting conditions gradually
    brightness_baseline = (1 - BASELINE_ADAPT_RATE) * brightness_baseline + \
                           BASELINE_ADAPT_RATE * avg_brightness

    # depth Sensor Logging for debugging 
    if frame_count % 20 == 0:
        rf_w = depth_sensor.getWidth()
        rf_h = depth_sensor.getHeight()
        rf_data = np.array(depth_sensor.getRangeImage(), dtype=np.float32).reshape((rf_h, rf_w))
        center_patch = rf_data[-2:, rf_w // 3 : 2 * rf_w // 3]
        min_distance = np.nanmin(center_patch)
        print(f"[Depth] Nearest surface: {min_distance:.2f} m")

    # red obstacle detection (HSV color filtering)
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # hue , saturation , value 
    lower_red1 = np.array([0, 100, 80])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 80])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv_roi, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    red_fraction = np.sum(red_mask > 0) / red_mask.size
    red_detected = red_fraction > 0.01  # threshold 

    if red_detected:
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_blob = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest_blob)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                avoidance_bias = (cx - width / 2) / (width / 2)
        else:
            avoidance_bias *= 0.8
    else:
        avoidance_bias *= 0.8

    # obstacle avoidance logic
    if avoidance_mode == "circumvent":
        avoidance_timer -= 1
        turn_strength = np.clip(avoidance_bias * 1.2, -0.6, 0.6)
        speed_scale = 0.5  # slow while avoiding

        left_speed = BASE_SPEED * speed_scale * (1.0 - turn_strength)
        right_speed = BASE_SPEED * speed_scale * (1.0 + turn_strength)

        left_motor.setVelocity(np.clip(left_speed, -MAX_SPEED, MAX_SPEED))
        right_motor.setVelocity(np.clip(right_speed, -MAX_SPEED, MAX_SPEED))

        if avoidance_timer <= 0 or not red_detected:
            print("Obstacle cleared — resuming line tracking.")
            avoidance_mode = "idle"
        continue  # Skipping PID while avoiding

    if red_detected and avoidance_mode == "idle":
        print(f"Red obstacle detected (bias={avoidance_bias:+.2f})")
        avoidance_mode = "circumvent"
        avoidance_timer = 40
        continue

    # PID line following 
    error = (right_mean - left_mean) / 255.0  # Normalize error
    integral_error = np.clip(integral_error + error, -1.0, 1.0)
    derivative_error = error - prev_error

    correction = KP * error + KI * integral_error + KD * derivative_error
    prev_error = error

    # adjust speed dynamically based on how centered the robot is
    abs_error = abs(error)
    speed_scale = np.interp(abs_error, [0.0, 0.15], [MAX_SPEED_SCALE, MIN_SPEED_SCALE])

    # prevent excessive turning at high speed
    correction = np.clip(correction, -0.4, 0.4)

    # compute motor speeds
    left_speed = BASE_SPEED * speed_scale * (1.0 - correction)
    right_speed = BASE_SPEED * speed_scale * (1.0 + correction)

    # apply limits
    left_motor.setVelocity(np.clip(left_speed, -MAX_SPEED, MAX_SPEED))
    right_motor.setVelocity(np.clip(right_speed, -MAX_SPEED, MAX_SPEED))

    # periodic debug info
    if frame_count % 20 == 0:
        print(f"Frame {frame_count:04d} | rot={correction:+.3f} | err={error:+.3f}")
cv2.destroyAllWindows()
