import time

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

# ---------------- Configuration ---------------- #

# COCO class IDs used by YOLOv8
COCO_TRAFFIC_LIGHT_ID = 9
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# Simple monocular distance estimation
FOCAL_LENGTH = 500.0  # approximate
REAL_VEHICLE_HEIGHTS = {
    2: 1.5,   # car
    3: 1.2,   # motorcycle
    5: 3.0,   # bus
    7: 2.5,   # truck
}

# Approximate real-world height of a traffic signal head (meters)
REAL_TL_HEIGHT = 1.0

CONFIDENCE_THRESHOLD = 0.25
MAX_DISPLAY_DISTANCE = 40.0
WARNING_DISTANCE = 8.0  # meters


# ---------------- Color estimation for traffic lights ---------------- #

def estimate_signal_color(bgr_patch):
    if bgr_patch is None or bgr_patch.size == 0:
        return 'unknown'

    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
    red2 = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    red = cv2.bitwise_or(red1, red2)
    yellow = cv2.inRange(hsv, (15, 70, 50), (35, 255, 255))
    green = cv2.inRange(hsv, (40, 40, 40), (90, 255, 255))

    scores = {
        'red': int(cv2.countNonZero(red)),
        'yellow': int(cv2.countNonZero(yellow)),
        'green': int(cv2.countNonZero(green)),
    }
    best = max(scores, key=scores.get)
    # Be permissive: if at least a few pixels match, accept that color
    if scores[best] < 3:
        return 'unknown'
    return best


# ---------------- Audio helper (Tamil / English) ---------------- #

class AudioNotifier:
    def __init__(self, language='ta'):
        self.language = language  # 'ta' or 'en'
        self.last_message = None
        self.last_time = 0.0
        self.cooldown = 3.0
        if pyttsx3 is not None:
            self.engine = pyttsx3.init()
        else:
            self.engine = None

    def set_language(self, language):
        self.language = language

    def speak(self, key, distance=None):
        now = time.time()
        if key == self.last_message and now - self.last_time < self.cooldown:
            return

        msg_en = ""
        msg_ta = ""

        if key == 'red_ahead':
            if distance is None:
                msg_en = "Red signal ahead. Please slow down and prepare to stop."
                msg_ta = "Munnaiyil sivappu signal. Thayavu seithu vegathai kuraiththu niruthathirkku thayaaraga irungal."
            else:
                msg_en = f"Red signal ahead at about {distance:.1f} meters. Please slow down and prepare to stop."
                msg_ta = f"Munnaiyil sivappu signal, sagala {distance:.1f} meetar thoorathil ullathu. Vegathai kuraiththu niruthathirkku thayaaraga irungal."
        elif key == 'yellow_ahead':
            if distance is None:
                msg_en = "Yellow signal ahead. Prepare to stop."
                msg_ta = "Munnaiyil manjal signal. Niruthathirkku thayaaraga irungal."
            else:
                msg_en = f"Yellow signal ahead at about {distance:.1f} meters. Prepare to stop."
                msg_ta = f"Munnaiyil manjal signal, sagala {distance:.1f} meetar thoorathil ullathu. Niruthathirkku thayaaraga irungal."
        elif key == 'green_ahead':
            if distance is None:
                msg_en = "Green signal ahead. You may proceed with caution."
                msg_ta = "Munnaiyil pachchai signal. Gavanamaga mundhanthu selungal."
            else:
                msg_en = f"Green signal ahead at about {distance:.1f} meters. You may proceed with caution."
                msg_ta = f"Munnaiyil pachchai signal, sagala {distance:.1f} meetar thoorathil ullathu. Gavanamaga mundhanthu selungal."
        elif key == 'vehicle_close':
            if distance is None:
                msg_en = "Vehicle very close ahead."
                msg_ta = "Munnaiyil vagana miga samippil ullathu."
            else:
                msg_en = f"Vehicle ahead at about {distance:.1f} meters."
                msg_ta = f"Munnaiyil vaganam sagala {distance:.1f} meetar thoorathil ullathu."
        else:
            return

        text = msg_ta if self.language == 'ta' else msg_en
        print(f"[AUDIO-{self.language}] {text}")

        if self.engine is not None:
            try:
                self.engine.stop()
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception:
                pass

        self.last_message = key
        self.last_time = now


# ---------------- Utility: distance estimation ---------------- #

def estimate_distance_meters(bbox, class_id):
    if class_id not in REAL_VEHICLE_HEIGHTS:
        return 0.0
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    if h <= 0:
        return 0.0
    real_h = REAL_VEHICLE_HEIGHTS[class_id]
    return float(FOCAL_LENGTH * real_h / h)


def estimate_tl_distance_meters(bbox):
    """Approximate distance to a traffic signal using its bounding-box height."""
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    if h <= 0:
        return 0.0
    return float(FOCAL_LENGTH * REAL_TL_HEIGHT / h)


# ---------------- Main webcam pipeline ---------------- #

def main():
    print("Loading YOLOv8 model (COCO)...")
    model = YOLO("yolov8n.pt")  # will auto-download if not present

    notifier = AudioNotifier(language='ta')

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open webcam.")
        return

    cv2.namedWindow("CVD Assistant", cv2.WINDOW_NORMAL)

    target_w, target_h = 1280, 720

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame, (target_w, target_h))
        annotated = frame_resized.copy()

        results = model(frame_resized)[0]

        ego_tl_color = 'unknown'
        ego_tl_distance = None
        closest_vehicle = None

        for box in results.boxes:
            bbox = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = bbox
            class_id = int(box.cls[0])
            conf = float(box.conf[0])

            if conf < CONFIDENCE_THRESHOLD:
                continue

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # Traffic light detection (COCO id 9)
            if class_id == COCO_TRAFFIC_LIGHT_ID:
                # Focus mainly on upper part of the image, but allow a bit more area
                if cy > target_h * 0.9:
                    continue
                patch = frame_resized[int(max(0, y1)):int(min(target_h, y2)),
                                      int(max(0, x1)):int(min(target_w, x2))]
                color_name = estimate_signal_color(patch)
                # Estimate distance to this traffic light
                tl_distance = estimate_tl_distance_meters(bbox)
                if tl_distance > 0 and tl_distance < MAX_DISPLAY_DISTANCE:
                    ego_tl_distance = tl_distance
                if color_name != 'unknown':
                    ego_tl_color = color_name
                if color_name == 'red':
                    color = (0, 0, 255)
                elif color_name == 'green':
                    color = (0, 255, 0)
                elif color_name == 'yellow':
                    color = (0, 255, 255)
                else:
                    color = (255, 0, 0)
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                # Always show what the classifier thinks, even if 'unknown'
                label = f"TL-{color_name}"
                if tl_distance > 0:
                    label += f" {tl_distance:.1f}m"
                cv2.putText(annotated, label, (int(x1), int(y1) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            # Vehicle detection for distance
            elif class_id in VEHICLE_CLASSES:
                # Ego lane: middle third of the image width
                if not (target_w * 0.33 <= cx <= target_w * 0.67):
                    continue

                dist_m = estimate_distance_meters(bbox, class_id)
                if dist_m <= 0 or dist_m > MAX_DISPLAY_DISTANCE:
                    continue

                if closest_vehicle is None or dist_m < closest_vehicle['distance']:
                    closest_vehicle = {'distance': dist_m, 'bbox': bbox}

                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(annotated, f"{dist_m:.1f}m", (int(x1), int(y1) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        # Decision + audio
        if ego_tl_color == 'red':
            notifier.speak('red_ahead', distance=ego_tl_distance)
        elif ego_tl_color == 'yellow':
            notifier.speak('yellow_ahead', distance=ego_tl_distance)
        elif ego_tl_color == 'green':
            notifier.speak('green_ahead', distance=ego_tl_distance)

        if closest_vehicle is not None and closest_vehicle['distance'] < WARNING_DISTANCE:
            notifier.speak('vehicle_close', distance=closest_vehicle['distance'])

        # HUD text
        lang_text = 'Tamil' if notifier.language == 'ta' else 'English'
        cv2.putText(annotated, f"Language: {lang_text} (T/E to toggle)", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("CVD Assistant", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t'):
            notifier.set_language('ta')
        elif key == ord('e'):
            notifier.set_language('en')

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
