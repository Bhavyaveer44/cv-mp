Project demonstrating simple hand-tracking demos using MediaPipe + OpenCV.


- finger_counter.py

Single-hand finger counter using MediaPipe and OpenCV. Detects one hand, computes which fingers are raised by landmark geometry, and overlays count and landmarks on the webcam feed in real time. Lightweight, useful for gesture-driven demos and experiments.


- finger_counter1.py

Two-hand finger counter that tracks left and right hands separately via MediaPipe. Determines handedness, counts raised fingers per hand, and displays distinct overlays and counts on each side of the webcam stream. Ideal for bilateral gesture recognition testing.


- finger_draw.py

Air-drawing app using the index fingertip as a virtual pen. When the index finger is raised, it draws onto an internal canvas while showing the live camera feed and landmarks. Includes INDEX_TIP constant and fingers_up helper for easy customization.


- finger_draw1.py

Enhanced air-drawing with a top color palette and eraser; select colors by moving the index finger into palette regions. Supports drawing, erasing, thickness control, and live color selection. Key helpers: fingers_up and draw_color_palette for quick integration.


- inv_cloak.py

Invisibility cloak effect that captures a static background, masks a chosen color range (commonly red), and replaces masked regions with the background to create an "invisible" appearance. Uses color thresholds, morphological cleanup, and background frame capture for reliable results.
