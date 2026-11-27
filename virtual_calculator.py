import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading hand tracking model (one-time setup)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete!")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

class Button:
    def __init__(self, pos, width, height, value):
        self.pos = pos
        self.width = width
        self.height = height
        self.value = value

    def draw(self, img, hover=False):
        x, y = self.pos
        color = (200, 230, 255) if hover else (240, 240, 240)
        cv2.rectangle(img, (x, y), (x + self.width, y + self.height), color, cv2.FILLED)
        cv2.rectangle(img, (x, y), (x + self.width, y + self.height), (50, 50, 50), 2)
        cv2.putText(img, self.value, (x + 28, y + 55), cv2.FONT_HERSHEY_PLAIN, 2.5, (30, 30, 30), 3)

    def is_inside(self, x, y):
        bx, by = self.pos
        return bx < x < bx + self.width and by < y < by + self.height

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

keys = [
    ["7", "8", "9", "*"],
    ["4", "5", "6", "-"],
    ["1", "2", "3", "+"],
    ["C", "0", "=", "/"]
]

buttons = []
for row_idx, row in enumerate(keys):
    for col_idx, val in enumerate(row):
        buttons.append(Button((750 + col_idx * 100, 180 + row_idx * 100), 100, 100, val))

equation = ""
last_click_time = 0

while True:
    success, img = cap.read()
    if not success:
        print("Could not access webcam. Check if another app is using it.")
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    cv2.rectangle(img, (750, 80), (1150, 180), (255, 255, 255), cv2.FILLED)
    cv2.rectangle(img, (750, 80), (1150, 180), (50, 50, 50), 2)
    cv2.putText(img, equation[-14:], (765, 145), cv2.FONT_HERSHEY_PLAIN, 3, (20, 20, 20), 3)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    index_pos = None
    pinch_dist = 999

    if result.hand_landmarks:
        hand_lms = result.hand_landmarks[0]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]

        for start, end in HAND_CONNECTIONS:
            cv2.line(img, pts[start], pts[end], (255, 255, 255), 2)
        for pt in pts:
            cv2.circle(img, pt, 4, (0, 120, 255), cv2.FILLED)

        ix, iy = pts[8]   # Index finger tip
        tx, ty = pts[4]   # Thumb tip
        index_pos = (ix, iy)
        pinch_dist = np.hypot(ix - tx, iy - ty)
        cv2.circle(img, (ix, iy), 10, (0, 255, 0), cv2.FILLED)

    for btn in buttons:
        hover = index_pos is not None and btn.is_inside(*index_pos)
        btn.draw(img, hover=hover)

        if hover and pinch_dist < 40 and (time.time() - last_click_time) > 0.6:
            last_click_time = time.time()
            val = btn.value
            if val == "C":
                equation = ""
            elif val == "=":
                try:
                    equation = str(round(eval(equation), 6))
                except Exception:
                    equation = "Error"
            else:
                if equation == "Error":
                    equation = ""
                equation += val

    cv2.imshow("AI Virtual Calculator", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
