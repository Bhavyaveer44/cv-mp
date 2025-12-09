import cv2
import numpy as np
import mediapipe as mp

# Initialize camera
cap = cv2.VideoCapture(0)

# Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Canvas & Drawing Defaults
canvas = np.zeros((480, 640, 3), dtype=np.uint8)
colors = [(255, 0, 255), (255, 0, 0), (0, 255, 0), (0, 255, 255) , (0, 0, 0)]  # Purple, Blue, Green, Yellow, Eraser
color_names = ["Purple", "Blue", "Green", "Yellow", "Eraser"]
current_color = colors[0]

# Finger tip indices
finger_tips = [4, 8, 12, 16, 20]
prev_x, prev_y = 0, 0

def fingers_up(hand_landmarks):
    landmarks = hand_landmarks.landmark
    fingers = []

    # Thumb
    fingers.append(1 if landmarks[finger_tips[0]].x < landmarks[finger_tips[0] - 1].x else 0)
    # Other fingers
    for tip in finger_tips[1:]:
        fingers.append(1 if landmarks[tip].y < landmarks[tip - 2].y else 0)

    return fingers

def draw_color_palette(frame):
    for i, color in enumerate(colors):
        x = i * 120
        cv2.rectangle(frame, (x, 0), (x + 120, 50), color, -1)
        cv2.putText(frame, color_names[i], (x + 10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0) if color != (0, 0, 0) else (255, 255, 255), 2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    draw_color_palette(frame)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        fingers = fingers_up(hand_landmarks)
        h, w, _ = frame.shape
        index_finger_tip = hand_landmarks.landmark[8]
        cx, cy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)

        # If only index finger is up → Drawing Mode
        if fingers == [0, 1, 0, 0, 0]:
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = cx, cy
            cv2.line(canvas, (prev_x, prev_y), (cx, cy), current_color, 5)
            prev_x, prev_y = cx, cy

        # If all fingers are down → reset drawing state
        else:
            prev_x, prev_y = 0, 0

        # If hand is in palette region (top of screen) → Color Selection Mode
        if cy < 50:
            index = cx // 120
            if 0 <= index < len(colors):
                current_color = colors[index]

        # If all fingers up → Clear canvas
        if fingers == [1, 1, 1, 1, 1]:
            canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Canvas Cleared", (200, 460), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    # Overlay canvas on frame
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv_canvas = cv2.threshold(gray_canvas, 50, 255, cv2.THRESH_BINARY_INV)
    inv_canvas = cv2.cvtColor(inv_canvas, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv_canvas)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.imshow("Air Drawing with Palette", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
