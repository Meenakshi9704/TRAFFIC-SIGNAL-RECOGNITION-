import os
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

# Add sub-projects to path so we can import their modules
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LANE_PROJ_DIR = os.path.join(BASE_DIR, 'Ultrafast-Lane-Detection-Inference-Pytorch--main', 'Ultrafast-Lane-Detection-Inference-Pytorch--main')
DIST_PROJ_DIR = os.path.join(BASE_DIR, 'Vehicle-Distance-Measurement-System-main', 'Vehicle-Distance-Measurement-System-main')
TL_PROJ_DIR = os.path.join(BASE_DIR, 'Traffic-Light-Detection-using-YOLOv8-main', 'Traffic-Light-Detection-using-YOLOv8-main')

for p in [LANE_PROJ_DIR, DIST_PROJ_DIR, TL_PROJ_DIR]:
    if p not in sys.path:
        sys.path.append(p)

from ultrafastLaneDetector import UltrafastLaneDetector, ModelType

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

# ---------------- Distance / ROI configuration (adapted from Vehicle-Distance-Measurement-System.py) ---------------- #

ROI_ZONES = {
    'LEFT': np.array([[240, 600], [925, 550], [312, 1100], [100, 1100]], dtype=np.int32),
    'MAIN': np.array([[925, 550], [1025, 550], [1712, 1100], [312, 1100]], dtype=np.int32),
    'RIGHT': np.array([[1025, 550], [1802, 600], [1942, 1100], [1712, 1100]], dtype=np.int32)
}

FOCAL_LENGTH = 500
OPTICAL_CENTERS = {'LEFT': (156, 1050), 'MAIN': (1000, 1020), 'RIGHT': (1868, 1050)}
TARGET_CLASSES = [2, 3, 5, 7]  # Car, Motorcycle, Bus, Truck (not used in traffic-only mode)
REAL_VEHICLE_HEIGHTS = {2: 1.55, 3: 1.2, 5: 3.0, 7: 2.5}
CONFIDENCE_THRESHOLD = 0.7
LICENSE_PLATE_CONFIDENCE = 0.475
MAX_DISPLAY_DISTANCE = 30
WARNING_DISTANCES = {'LEFT': 3, 'MAIN': 8, 'RIGHT': 3}
DISTANCE_DISPLAY_THRESHOLDS = {'LEFT': 10, 'RIGHT': 10}
MAIN_ROI_WARNING_THRESHOLD = 8.0

# Traffic-light specific config
REAL_TL_HEIGHT = 1.0
TL_MAX_DISTANCE = 40.0

ENABLE_VEHICLE_DETECTION = False


def is_point_in_roi(point, roi_coordinates):
    return cv2.pointPolygonTest(roi_coordinates, point, False) >= 0


def get_vehicle_roi_zone(center_point):
    for zone_name, roi_coords in ROI_ZONES.items():
        if is_point_in_roi(center_point, roi_coords):
            return zone_name
    return None


def calculate_distance(bbox, class_id, zone_name):
    if class_id not in REAL_VEHICLE_HEIGHTS or zone_name not in OPTICAL_CENTERS:
        return 0.0
    x1, y1, x2, y2 = bbox
    bbox_height = y2 - y1
    if bbox_height <= 0:
        return 0.0
    distance = (REAL_VEHICLE_HEIGHTS[class_id] * FOCAL_LENGTH) / bbox_height
    return float(distance)


def estimate_tl_distance_meters(bbox):
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    if h <= 0:
        return 0.0
    return float(FOCAL_LENGTH * REAL_TL_HEIGHT / h)


# ---------------- Traffic light color estimation from image patch ---------------- #

def estimate_signal_color(bgr_patch):
    if bgr_patch.size == 0:
        return 'unknown'
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Basic masks for red, yellow, green
    red1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
    red2 = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    red = cv2.bitwise_or(red1, red2)
    yellow = cv2.inRange(hsv, (15, 70, 50), (35, 255, 255))
    green = cv2.inRange(hsv, (40, 40, 40), (90, 255, 255))

    red_score = int(cv2.countNonZero(red))
    yellow_score = int(cv2.countNonZero(yellow))
    green_score = int(cv2.countNonZero(green))

    scores = {'red': red_score, 'yellow': yellow_score, 'green': green_score}
    best_color = max(scores, key=scores.get)
    if scores[best_color] < 10:
        return 'unknown'
    return best_color


# ---------------- Audio helper (Tamil / English) ---------------- #

class AudioNotifier:
    def __init__(self, language='ta'):
        self.language = language  # 'ta' or 'en'
        self.last_message = None
        self.last_time = 0.0
        self.last_distance = None
        # Short cooldown so updates feel live while camera is on
        self.cooldown = 0.5  # seconds between repeats
        if pyttsx3 is not None:
            self.engine = pyttsx3.init()
            # Make speech slower and clearer
            try:
                rate = self.engine.getProperty('rate')
                self.engine.setProperty('rate', int(rate * 0.75))
            except Exception:
                pass
        else:
            self.engine = None

    def set_language(self, language):
        self.language = language

    def speak(self, key, traffic_color=None, distance=None):
        now = time.time()

        # If same type of message, only limit by a short time cooldown
        if key == self.last_message and now - self.last_time < self.cooldown:
            return

        msg_en = ""
        msg_ta = ""

        # Normalize traffic_color string
        color_str = (traffic_color or "unknown").lower()

        if key == 'signal_status':
            # Build a generic sentence that directly reflects input color + distance
            if distance is None:
                msg_en = f"Traffic light is {color_str}."
                msg_ta = f"Pokuvarathu signal {color_str} nirathil ullathu."
            else:
                msg_en = f"Traffic light is {color_str} at about {distance:.1f} meters."
                msg_ta = f"Pokuvarathu signal {color_str} nirathil, sagala {distance:.1f} meetar thoorathil ullathu."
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
        self.last_distance = distance


# ---------------- Main integrated pipeline ---------------- #


def main():
    # Initialize models
    print("Initializing lane detector...")
    lane_model_path = os.path.join(LANE_PROJ_DIR, 'models', 'tusimple_18.pth')
    lane_detector = None
    if os.path.exists(lane_model_path):
        print(f"Using lane model at: {lane_model_path}")
        lane_detector = UltrafastLaneDetector(lane_model_path, ModelType.TUSIMPLE, use_gpu=False)
    else:
        print(f"Lane model not found at: {lane_model_path}. Continuing without lane detection.")

    print("Initializing traffic light detector...")
    tl_weights = os.path.join(TL_PROJ_DIR, 'runs', 'detect', 'train', 'weights', 'best.pt')
    traffic_model = None
    if os.path.exists(tl_weights):
        print(f"Using custom traffic-light model at: {tl_weights}")
        traffic_model = YOLO(tl_weights)
    else:
        # Fallback: use generic COCO model you already have
        fallback_tl = os.path.join(BASE_DIR, 'yolov8n.pt')
        print(f"Custom traffic-light weights not found at: {tl_weights}.")
        print(f"Falling back to generic model: {fallback_tl}")
        traffic_model = YOLO(fallback_tl)

    print("Initializing vehicle and license-plate detectors...")
    if ENABLE_VEHICLE_DETECTION:
        vehicle_weights = os.path.join(DIST_PROJ_DIR, 'yolo12x.pt')
        license_plate_weights = os.path.join(DIST_PROJ_DIR, 'license-plate.pt')

        if os.path.exists(vehicle_weights):
            print(f"Using custom vehicle model at: {vehicle_weights}")
            vehicle_model = YOLO(vehicle_weights)
        else:
            fallback_vehicle = os.path.join(BASE_DIR, 'yolov8n.pt')
            print(f"Vehicle model not found at: {vehicle_weights}.")
            print(f"Falling back to generic model: {fallback_vehicle}")
            vehicle_model = YOLO(fallback_vehicle)

        if os.path.exists(license_plate_weights):
            print(f"Using license-plate model at: {license_plate_weights}")
            license_plate_model = YOLO(license_plate_weights)
        else:
            print(f"License-plate model not found at: {license_plate_weights}. Skipping plate detection.")
            license_plate_model = None
    else:
        print("Vehicle and license-plate detection disabled (traffic-light only mode).")
        vehicle_model = None
        license_plate_model = None

    print("Initializing audio (Tamil / English)...")
    notifier = AudioNotifier(language='ta')

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open webcam.")
        return

    cv2.namedWindow("CVD Assistant", cv2.WINDOW_NORMAL)

    # Desired working resolution for all modules
    target_w, target_h = 1280, 720

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame, (target_w, target_h))
        display = frame_resized.copy()

        # --- Lane detection (optional) ---
        ego_x_min, ego_x_max = 0, target_w - 1
        if lane_detector is not None:
            lane_vis = lane_detector.detect_lanes(frame_resized)
            display = lane_vis.copy()

            if getattr(lane_detector, 'lanes_points', None) is not None and len(lane_detector.lanes_points) >= 3:
                lane1 = lane_detector.lanes_points[1]
                lane2 = lane_detector.lanes_points[2]
                all_x = [p[0] for p in lane1] + [p[0] for p in lane2]
                if all_x:
                    ego_x_min = max(0, int(min(all_x)))
                    ego_x_max = min(target_w - 1, int(max(all_x)))

        # --- Traffic light detection ---
        tl_results = traffic_model(frame_resized)[0]
        ego_tl_color = 'unknown'
        ego_tl_distance = None

        for tl_box in tl_results.boxes:
            bbox = tl_box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = bbox
            score = float(tl_box.conf[0])
            class_id = int(tl_box.cls[0])

            if score < 0.5:
                continue

            # When using generic COCO model, keep only class 9 (traffic light)
            if len(traffic_model.names) > 1 and class_id != 9:
                continue

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # Filter: only consider signals roughly above horizon and within ego lane x-range
            if not (ego_x_min <= cx <= ego_x_max) or cy > target_h * 0.9:
                continue

            patch = frame_resized[int(max(0, y1)):int(min(target_h, y2)),
                                  int(max(0, x1)):int(min(target_w, x2))]
            color_name = estimate_signal_color(patch)

            tl_distance = estimate_tl_distance_meters(bbox)
            if tl_distance > 0 and tl_distance < TL_MAX_DISTANCE:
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

            cv2.rectangle(display, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{color_name}"
            if ego_tl_distance is not None:
                label += f" {ego_tl_distance:.1f}m"
            cv2.putText(display, label, (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

        annotated = display

        # --- Decision + audio (traffic light only, unified sentence) ---
        # Only speak when we have a clear traffic light color (no 'unknown').
        if ego_tl_color in ('red', 'green', 'yellow'):
            notifier.speak('signal_status', traffic_color=ego_tl_color, distance=ego_tl_distance)

        # HUD text on main window
        lang_text = 'Tamil' if notifier.language == 'ta' else 'English'
        cv2.putText(annotated, f"Language: {lang_text} (press T/E to toggle)", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # --- Separate status window for traffic signal ---
        status_img = np.zeros((320, 520, 3), dtype=np.uint8)
        status_color = (255, 255, 255)
        if ego_tl_color == 'red':
            status_color = (0, 0, 255)
        elif ego_tl_color == 'green':
            status_color = (0, 255, 0)
        elif ego_tl_color == 'yellow':
            status_color = (0, 255, 255)

        cv2.putText(status_img, "TRAFFIC SIGNAL", (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(status_img, f"Color: {ego_tl_color}", (40, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2, cv2.LINE_AA)

        dist_text = "Distance: N/A"
        if ego_tl_distance is not None:
            dist_text = f"Distance: {ego_tl_distance:.1f} m"
        cv2.putText(status_img, dist_text, (40, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("CVD Assistant", annotated)
        cv2.imshow("Traffic Signal Status", status_img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t'):
            notifier.set_language('ta')
        elif key == ord('e'):
            notifier.set_language('en')

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
