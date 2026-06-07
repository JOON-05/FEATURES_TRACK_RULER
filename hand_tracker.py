import cv2
import mediapipe as mp
import math
import time
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

#connec pairs for hand mapping
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),      #the fat and short finger
    (0, 5), (5, 6), (6, 7), (7, 8),      #the most used finger
    (5, 9), (9, 10), (10, 11), (11, 12),  #middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),#looked to check if engaged finger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) #cutie finger
]

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cv2.namedWindow("AI Hand Tracking Ruler", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("AI Hand Tracking Ruler", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("Vault Copy: Launching Fullscreen AI Hand Ruler... Press 'q' to exit!")
with HandLandmarker.create_from_options(hand_options) as hand_tracker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
        #lateral inversion
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        hand_result = hand_tracker.detect(mp_image)
#HAND
        if hand_result.hand_landmarks:
            hand_landmarks = hand_result.hand_landmarks[0]
            for conn in HAND_CONNECTIONS:
                pt1 = hand_landmarks[conn[0]]
                pt2 = hand_landmarks[conn[1]]
                cv2.line(frame, (int(pt1.x * w), int(pt1.y * h)), 
                         (int(pt2.x * w), int(pt2.y * h)), (255, 180, 0), 2)
            for lm in hand_landmarks:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 0, 0), -1)
            thumb = hand_landmarks[4]
            index = hand_landmarks[8]
            
            x1, y1 = int(thumb.x * w), int(thumb.y * h)
            x2, y2 = int(index.x * w), int(index.y * h)
            
            cv2.circle(frame, (x1, y1), 8, (0, 255, 0), -1)
            cv2.circle(frame, (x2, y2), 8, (0, 255, 0), -1)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
            pixel_dist = math.hypot(x2 - x1, y2 - y1)
            hand_cm = round(pixel_dist / 5.5, 1)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.putText(frame, f"{hand_cm} cm", (cx - 40, cy - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("AI Hand Tracking Ruler", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or cv2.getWindowProperty("AI Hand Tracking Ruler", cv2.WND_PROP_VISIBLE) < 1:
            break
        time.sleep(0.001)

cap.release()
cv2.destroyAllWindows()