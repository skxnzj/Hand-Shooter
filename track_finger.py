import cv2
import mediapipe as mp
import numpy as np
from open_cam import Camera
import math
import pygame
import time
import random

# =========================
# Sound
# =========================
pygame.mixer.init()
fire_sound = pygame.mixer.Sound("fire.mp3")
reload_sound = pygame.mixer.Sound("reload.mp3")

fire_sound.set_volume(0.8)
reload_sound.set_volume(0.6)

# =========================
# Camera
# =========================
cam = Camera()

# =========================
# MediaPipe
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =========================
# Smoothing (EMA)
# =========================
smooth_x = None
smooth_y = None
alpha = 0.2

# =========================
# Game params
# =========================
target_radius = 15
finger_radius = 8
max_targets = 5

cooldown_ms = 400
last_fire_time = 0

# =========================
# Target helpers
# =========================
def spawn_target(w, h):
    margin = 50
    x = random.randint(margin, w - margin)
    y = random.randint(margin, h - margin)
    return [x, y]

targets = []

# =========================
# Main loop
# =========================
while True:
    frame = cam.read()
    if frame is None:
        continue

    h, w, _ = frame.shape

    # Ensure targets exist (lazy init)
    while len(targets) < max_targets:
        targets.append(spawn_target(w, h))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    black = np.zeros((h, w, 3), dtype=np.uint8)

    # Draw targets
    for tx, ty in targets:
        cv2.circle(black, (tx, ty), target_radius, (0, 0, 255), -1)

    now = int(time.time() * 1000)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        lm = hand.landmark[8]

        raw_x = int(lm.x * w)
        raw_y = int(lm.y * h)

        # EMA smoothing
        if smooth_x is None:
            smooth_x, smooth_y = raw_x, raw_y
        else:
            smooth_x = int(alpha * raw_x + (1 - alpha) * smooth_x)
            smooth_y = int(alpha * raw_y + (1 - alpha) * smooth_y)

        # Draw aim
        cv2.circle(black, (smooth_x, smooth_y), finger_radius, (0, 255, 0), -1)
        cv2.circle(frame, (smooth_x, smooth_y), finger_radius, (0, 255, 0), -1)

        # =========================
        # AUTO SHOOT (hover)
        # =========================
        if now - last_fire_time > cooldown_ms:
            remaining = []
            hit = False

            for tx, ty in targets:
                dist = math.hypot(smooth_x - tx, smooth_y - ty)
                if dist <= target_radius + finger_radius and not hit:
                    hit = True
                    fire_sound.play()
                    reload_sound.play()
                    last_fire_time = now
                else:
                    remaining.append([tx, ty])

            targets = remaining

    # =========================
    # Show
    # =========================
    cv2.imshow("Camera Debug", frame)
    cv2.imshow("Black Screen", black)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

# =========================
# Cleanup
# =========================
cam.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
