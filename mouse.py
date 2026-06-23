import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Initialize Modern MediaPipe Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Fetch the screen resolution
screen_width, screen_height = pyautogui.size()

# Global variables for tracking coordinates across loop iterations
ploc_x, ploc_y = 0, 0
smoothing = 5
frame_reduction = 120

# Download the required model file automatically if you don't have it
import os
import urllib.request

model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand tracking model...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)

# Configure the hand landmarker options
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

# Start webcam and tracking
cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        # Convert frame to MediaPipe's Image format
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Get timestamp in milliseconds
        frame_timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if frame_timestamp_ms == 0:
            frame_timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)

        # Detect hand landmarks
        detection_result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                # Get Index (8), Thumb (4), and Middle (12) tips
                thumb = hand_landmarks[4]
                index = hand_landmarks[8]
                middle = hand_landmarks[12]

                # Convert to pixel coordinates
                t_x, t_y = int(thumb.x * w), int(thumb.y * h)
                i_x, i_y = int(index.x * w), int(index.y * h)
                m_x, m_y = int(middle.x * w), int(middle.y * h)

                # Calculate distances between key fingers
                dist_thumb_index = ((i_x - t_x) ** 2 + (i_y - t_y) ** 2) ** 0.5
                dist_thumb_middle = ((m_x - t_x) ** 2 + (m_y - t_y) ** 2) ** 0.5
                dist_index_middle = ((m_x - i_x) ** 2 + (m_y - i_y) ** 2) ** 0.5

                # 1. SCROLL GESTURE: Index and Middle fingers are close together
                if dist_index_middle < 30:
                    cv2.circle(frame, (i_x, i_y), 10, (255, 255, 0), cv2.FILLED)
                    cv2.circle(frame, (m_x, m_y), 10, (255, 255, 0), cv2.FILLED)

                    # Scroll based on vertical movement speed (y-direction)
                    if ploc_y != 0:
                        diff_y = i_y - ploc_y
                        # If hand moves up, scroll up. If down, scroll down.
                        if abs(diff_y) > 2:  # threshold to prevent micro-scrolling jitter
                            pyautogui.scroll(-int(diff_y * 1.5))

                    ploc_x, ploc_y = i_x, i_y  # Update previous location reference

                # 2. LEFT CLICK GESTURE: Thumb + Index pinch
                elif dist_thumb_index < 25:
                    cv2.circle(frame, (i_x, i_y), 15, (0, 255, 0), cv2.FILLED)
                    pyautogui.click(button='left')
                    pyautogui.sleep(0.15)

                # 3. RIGHT CLICK GESTURE: Thumb + Middle pinch
                elif dist_thumb_middle < 25:
                    cv2.circle(frame, (m_x, m_y), 15, (0, 0, 255), cv2.FILLED)
                    pyautogui.click(button='right')
                    pyautogui.sleep(0.2)

                # 4. MOUSE MOVEMENT: Normal mode when fingers are separated
                else:
                    # Interpolate and smooth movement mapping to screen
                    x3 = np.interp(i_x, (frame_reduction, w - frame_reduction), (0, screen_width))
                    y3 = np.interp(i_y, (frame_reduction, h - frame_reduction), (0, screen_height))

                    cloc_x = ploc_x + (x3 - ploc_x) / smoothing
                    cloc_y = ploc_y + (y3 - ploc_y) / smoothing

                    pyautogui.moveTo(cloc_x, cloc_y)
                    ploc_x, ploc_y = cloc_x, cloc_y

                    # Highlight index finger tracking dot
                    cv2.circle(frame, (i_x, i_y), 8, (255, 0, 255), cv2.FILLED)

        cv2.imshow("Virtual Mouse - Full Control", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()