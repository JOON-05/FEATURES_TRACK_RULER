import cv2
import mediapipe as mp
import math
import time
#setting up mediaPipe tasks api configurations
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

#skeleton connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),      #thumb connec.
    (0, 5), (5, 6), (6, 7), (7, 8),      #index connec.
    (5, 9), (9, 10), (10, 11), (11, 12),  #middle connec.
    (9, 13), (13, 14), (14, 15), (15, 16),#ring connec.
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) #cutie finger connec.
]

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE, num_hands=1
)
face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='face_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE, num_faces=1
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cv2.namedWindow("AI Ultimate Tracker Matrix", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("AI Ultimate Tracker Matrix", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("⚡ Booting Version-Safe Dual Skeleton Matrix... Press 'q' or close the window to exit!")

with HandLandmarker.create_from_options(hand_options) as hand_tracker, \
     FaceLandmarker.create_from_options(face_options) as face_tracker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        hand_result = hand_tracker.detect(mp_image)
        face_result = face_tracker.detect(mp_image)

#HANDS
        if hand_result.hand_landmarks:
            hand_landmarks = hand_result.hand_landmarks[0]
            for conn in HAND_CONNECTIONS:
                cv2.line(frame, (int(hand_landmarks[conn[0]].x * w), int(hand_landmarks[conn[0]].y * h)),
                         (int(hand_landmarks[conn[1]].x * w), int(hand_landmarks[conn[1]].y * h)), (255, 180, 0), 2)
            for lm in hand_landmarks:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 0, 0), -1)
                
            x1, y1 = int(hand_landmarks[4].x * w), int(hand_landmarks[4].y * h)
            x2, y2 = int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h)
            cv2.circle(frame, (x1, y1), 8, (0, 255, 0), -1)
            cv2.circle(frame, (x2, y2), 8, (0, 255, 0), -1)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
            
            hand_cm = round(math.hypot(x2 - x1, y2 - y1) / 5.5, 1)
            cv2.putText(frame, f"{hand_cm} cm", ((x1+x2)//2 - 40, (y1+y2)//2 - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

#FACE
        if face_result.face_landmarks:
            face_landmarks = face_result.face_landmarks[0]
            for i in range(0, len(face_landmarks), 2):  
                pt = face_landmarks[i]
                cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 1, (0, 255, 100), -1)

            #major metrics being visible
            nx, ny = int(face_landmarks[168].x * w), int(face_landmarks[168].y * h)
            lx, ly = int(face_landmarks[133].x * w), int(face_landmarks[133].y * h)
            rx, ry = int(face_landmarks[362].x * w), int(face_landmarks[362].y * h)
            cx, cy = int(face_landmarks[0].x * w), int(face_landmarks[0].y * h)
            
            cv2.circle(frame, (nx, ny), 5, (0, 0, 255), -1)   
            cv2.circle(frame, (lx, ly), 5, (0, 255, 255), -1)   
            cv2.circle(frame, (rx, ry), 5, (0, 255, 255), -1)   
            cv2.circle(frame, (cx, cy), 5, (255, 0, 255), -1)   

            cv2.line(frame, (nx, ny), (lx, ly), (255, 255, 255), 2)
            cv2.line(frame, (nx, ny), (rx, ry), (255, 255, 255), 2)
            cv2.line(frame, (nx, ny), (cx, cy), (255, 255, 255), 2)

            eye_l_dist = round(math.hypot(lx - nx, ly - ny) / 6.0, 1)
            eye_r_dist = round(math.hypot(rx - nx, ry - ny) / 6.0, 1)
            lip_dist = round(math.hypot(cx - nx, cy - ny) / 6.0, 1)

            cv2.putText(frame, f"Nose -> L Eye: {eye_l_dist} cm", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(frame, f"Nose -> R Eye: {eye_r_dist} cm", (20, 65), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(frame, f"Nose -> Cupid Bow: {lip_dist} cm", (20, 90), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Tracker Matrix", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or cv2.getWindowProperty("AI Ultimate Tracker Matrix", cv2.WND_PROP_VISIBLE) < 1:
            break   
        time.sleep(0.001)
cap.release()
cv2.destroyAllWindows()