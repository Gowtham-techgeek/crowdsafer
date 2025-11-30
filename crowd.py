import cv2
from ultralytics import YOLO
from plyer import notification
import numpy as np

print("choose input type")
print("1. By given video file path")
print("2. by webcam")
print("To exit continues loop press 's' ")

choice = input("Enter any choice (1 or 2):")
if choice == "1":
    VIDEO_PATH = eval(input("Enter full video path(name with / slash):"))
elif choice == "2":
    VIDEO_PATH = 0
else:
    print("Invalid choice! Using default by webcam")
    VIDEO_PATH = 0

# Given Conditions
CROWD_LIMIT = 10
FALLDETC_LIMIT = 0.8      # FALL detection using width/height

# Loading the input
model_people = YOLO("yolov8n.pt")         # people detection12
model_pose = YOLO("yolov8n-pose.pt")      # fall detection

# Fall Detect Function
def detect_fall_pose(keypoints):
    """
    Fall detected when shoulders & hips almost on same Y-level (horizontal body)
    """
    kp = keypoints[0]
    if kp is None or len(kp) < 13:
        return False

    left_shoulder = kp[5]
    right_shoulder = kp[6]
    left_hip = kp[11]
    right_hip = kp[12]

    ys = [left_shoulder[1], right_shoulder[1], left_hip[1], right_hip[1]]

    if max(ys) - min(ys) < 20:
        return True
    return False

# Video Process
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("ERROR: Cannot open the video file.")
    exit()

# Main
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # CROWD DETECTION
    crowd_results = model_people(frame, stream=True)
    crowd_count = 0

    for r in crowd_results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:  # person
                crowd_count += 1

    # Display crowd count
    cv2.putText(frame, f"CROWD: {crowd_count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Crowd alert
    if crowd_count > CROWD_LIMIT:
        notification.notify(
            title="Crowd Density Alert",
            message=f"High population detected: {crowd_count} people",
            timeout=5
        )
        cv2.putText(frame, "ALERT: HIGH POPULATION!", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

    # FALL DETECTION (POSE MODEL)
    pose_results = model_pose(frame)
    fall_pose_detected = False

    for p in pose_results:
        if p.keypoints is not None:
            if detect_fall_pose(p.keypoints.xy[0].cpu().numpy()):
                fall_pose_detected = True

    # FALL DETECTION (ASPECT RATIO METHOD)
    fall_ar_detected = False
    yolo_results = model_people(frame)

    for result in yolo_results:
        for box in result.boxes:
            if int(box.cls[0]) == 0:  # person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                width = x2 - x1
                height = y2 - y1

                if height > 0:
                    aspect_ratio = width / height

                    if aspect_ratio > FALLDETC_LIMIT:
                        fall_ar_detected = True
                        cv2.rectangle(frame, (x1, y1), (x2, y2),
                                      (0, 0, 255), 2)
                        cv2.putText(frame, "Fall Detected", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (0, 0, 255), 2)
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2),
                                      (0, 255, 0), 2)

    # Fall Alert
    if fall_pose_detected or fall_ar_detected:
        cv2.putText(frame, "EMERGENCY: FALL DETECTED!", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        notification.notify(
            title="Emergency Alert",
            message="A person has fallen!",
            timeout=102
        )

    # Window Alert
    cv2.imshow("Merged Crowd + Fall Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('s'):
        break

cap.release()
cv2.destroyAllWindows()
