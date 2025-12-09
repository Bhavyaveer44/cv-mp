import cv2
import mediapipe as mp
import numpy as np

# Initialize webcam
cap = cv2.VideoCapture(0)

# Initialize MediaPipe hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

# Finger tips (index finger = 8)
INDEX_TIP = 8
MIDDLE_TIP = 12

# Create a blank canvas to draw on
canvas = None
prev_x, prev_y = 0, 0

def fingers_up(hand_landmarks):
    """Return finger states: 1 if finger is up, 0 otherwise."""
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb
    fingers.append(1 if lm[4].x < lm[3].x else 0)
    # Index, Middle, Ring, Pinky
    for tip in [8, 12, 16, 20]:
        fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)

    return fingers

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        fingers = fingers_up(hand_landmarks)

        # Only index finger up → draw mode
        if fingers == [0, 1, 0, 0, 0]:
            h, w, _ = frame.shape
            index_finger = hand_landmarks.landmark[INDEX_TIP]
            cx, cy = int(index_finger.x * w), int(index_finger.y * h)

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = cx, cy

            # Draw line on canvas
            cv2.line(canvas, (prev_x, prev_y), (cx, cy), (255, 0, 255), 5)
            prev_x, prev_y = cx, cy
        else:
            prev_x, prev_y = 0, 0  # Reset when not drawing

    # Combine the frame and the drawing canvas
    frame = cv2.addWeighted(frame, 1, canvas, 0.7, 0)

    cv2.putText(frame, "Draw with Index Finger (Only Index Up)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Air Drawing App", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
