import cv2
import mediapipe as mp

# Initialize webcam
cap = cv2.VideoCapture(0)

# MediaPipe hands initialization
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,  # Allow two hands
    min_detection_confidence=0.7
)

# Tip landmarks of fingers: Thumb, Index, Middle, Ring, Pinky
finger_tips = [4, 8, 12, 16, 20]

def fingers_up(hand_landmarks, hand_label):
    """Determine which fingers are up for a given hand."""
    landmarks = hand_landmarks.landmark
    fingers = []

    # Thumb (left vs right)
    if hand_label == "Right":
        fingers.append(1 if landmarks[4].x < landmarks[3].x else 0)
    else:
        fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)

    # Other fingers
    for tip in finger_tips[1:]:
        fingers.append(1 if landmarks[tip].y < landmarks[tip - 2].y else 0)

    return fingers

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    left_count = 0
    right_count = 0

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            label = handedness.classification[0].label  # 'Left' or 'Right'

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            finger_states = fingers_up(hand_landmarks, label)
            count = sum(finger_states)

            if label == "Left":
                left_count = count
            else:
                right_count = count

    # Show counts on screen
    cv2.putText(frame, f"Left Hand: {left_count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 0, 0), 2)
    cv2.putText(frame, f"Right Hand: {right_count}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Both Hands Finger Counter", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
