print("Script started") 
import cv2
import mediapipe as mp

# Setup webcam
cap = cv2.VideoCapture(0)

# Initialize MediaPipe hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Define finger tip landmark indices (thumb, index, middle, ring, pinky)
finger_tips = [4, 8, 12, 16, 20]

def fingers_up(hand_landmarks):
    landmarks = hand_landmarks.landmark
    fingers = []

    # Thumb (check horizontal position)
    fingers.append(1 if landmarks[finger_tips[0]].x < landmarks[finger_tips[0] - 1].x else 0)

    # Other fingers (check vertical position)
    for tip in finger_tips[1:]:
        fingers.append(1 if landmarks[tip].y < landmarks[tip - 2].y else 0)

    return fingers

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame with MediaPipe
    result = hands.process(rgb)

    finger_count = 0

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            fingers = fingers_up(hand_landmarks)
            finger_count = sum(fingers)

    # Display finger count
    cv2.putText(frame, f"Fingers: {finger_count}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX,
                2, (0, 255, 0), 3)

    cv2.imshow("Finger Counter", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()

