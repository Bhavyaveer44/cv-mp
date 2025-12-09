import cv2 
import numpy as np 
import time 

# Start webcam
capture_video = cv2.VideoCapture(0) 

# Give the camera time to warm up
time.sleep(2)

background = 0

# Capture background (behind the cloak)
for i in range(60): 
    ret, background = capture_video.read() 
    if not ret:
        continue
    background = np.flip(background, axis=1)  # Flip background horizontally

while True: 
    ret, frame = capture_video.read()
    if not ret:
        break

    frame = np.flip(frame, axis=1)  # Flip frame horizontally
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define red color range in HSV
    lower_red1 = np.array([0, 120, 70]) 
    upper_red1 = np.array([10, 255, 255]) 
    lower_red2 = np.array([170, 120, 70]) 
    upper_red2 = np.array([180, 255, 255]) 

    # Create masks for red cloak
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1) 
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2) 
    red_mask = mask1 + mask2

    # Morphological operations to clean the mask
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
    red_mask = cv2.dilate(red_mask, np.ones((3, 3), np.uint8), iterations=1)

    # Invert mask to get non-red parts
    inverse_mask = cv2.bitwise_not(red_mask)

    # Segment out cloak from the background and frame
    cloak_area = cv2.bitwise_and(background, background, mask=red_mask)
    non_cloak_area = cv2.bitwise_and(frame, frame, mask=inverse_mask)

    # Combine both
    final_output = cv2.addWeighted(cloak_area, 1, non_cloak_area, 1, 0)

    # Show the final output
    cv2.imshow("Invisibility Cloak", final_output)

    # Exit on ESC key
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Cleanup
capture_video.release()
cv2.destroyAllWindows()
