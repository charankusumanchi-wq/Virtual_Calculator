import cv2
import mediapipe as mp
import numpy as np
import time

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

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8)
mp_draw = mp.solutions.drawing_utils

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
        break
    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    cv2.rectangle(img, (750, 80), (1150, 180), (255, 255, 255), cv2.FILLED)
    cv2.rectangle(img, (750, 80), (1150, 180), (50, 50, 50), 2)
    cv2.putText(img, equation[-14:], (765, 145), cv2.FONT_HERSHEY_PLAIN, 3, (20, 20, 20), 3)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    index_pos = None
    pinch_dist = 999

    if results.multi_hand_landmarks:
        hand_lms = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)

        idx_tip = hand_lms.landmark[8]
        thm_tip = hand_lms.landmark[4]
        ix, iy = int(idx_tip.x * w), int(idx_tip.y * h)
        tx, ty = int(thm_tip.x * w), int(thm_tip.y * h)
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
