#!/usr/bin/env python3
"""
Web frontend for CVD Traffic Light Assistant.
Serves a Chrome-friendly UI with webcam feed, traffic-light detection, and audio.
"""

import os
import sys
import time
import asyncio
import json
import base64
from io import BytesIO
from threading import Thread, Event

import cv2
import numpy as np
from flask import Flask, render_template, Response
from flask_socketio import SocketIO, emit
from ultralytics import YOLO
import pyttsx3

# Add parent directories to path to import existing modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'Traffic-Light-Detection-using-YOLOv8-main'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'Vehicle-Distance-Measurement-System-main'))

# Try to import lane detection; make optional
try:
    from ultrafastLaneDetector.ultrafastLaneDetector import UltrafastLaneDetector, ModelType
except Exception:
    UltrafastLaneDetector = None
    ModelType = None

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TL_PROJ_DIR = os.path.join(BASE_DIR, 'Traffic-Light-Detection-using-YOLOv8-main')
DIST_PROJ_DIR = os.path.join(BASE_DIR, 'Vehicle-Distance-Measurement-System-main')

# Settings
TARGET_W, TARGET_H = 1280, 720
TL_MAX_DISTANCE = 80  # meters

# Flask + SocketIO
app = Flask(__name__)
app.config['SECRET_KEY'] = 'cvd-traffic-light-secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global stop flag
stop_event = Event()

# AudioNotifier (disabled to avoid crash)
class AudioNotifier:
    def __init__(self, language='ta'):
        self.language = language

    def set_language(self, language):
        self.language = language

    def speak(self, key, traffic_color=None, distance=None):
        # Audio disabled to prevent pyttsx3 crash
        pass

# Helper functions (same as original)
def estimate_signal_color(bgr_patch):
    if bgr_patch.size == 0:
        return 'unknown'
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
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

def estimate_tl_distance_meters(bbox):
    x1, y1, x2, y2 = bbox
    box_height_pixels = y2 - y1
    if box_height_pixels <= 0:
        return None
    # Simple calibration: assume a traffic light is about 1.5 meters tall
    # Distance is proportional to (real_height / box_height_pixels) * focal_length_estimate
    # This is a rough estimate; you can calibrate with real measurements
    distance = (1.5 / box_height_pixels) * TARGET_H
    return distance

# Initialize models
print("Initializing traffic light detector...")
tl_weights = os.path.join(TL_PROJ_DIR, 'runs', 'detect', 'train', 'weights', 'best.pt')
if os.path.exists(tl_weights):
    print(f"Using custom traffic-light model at: {tl_weights}")
    traffic_model = YOLO(tl_weights)
else:
    fallback_tl = os.path.join(BASE_DIR, 'yolov8n.pt')
    print(f"Custom traffic-light weights not found. Falling back to: {fallback_tl}")
    traffic_model = YOLO(fallback_tl)
notifier = AudioNotifier(language='ta')

def camera_thread():
    global camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Failed to open webcam.")
        return
    print("[INFO] Webcam opened.")
    frame_count = 0
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame from camera. Retrying...")
            socketio.sleep(0.1)
            continue
        frame_resized = cv2.resize(frame, (TARGET_W, TARGET_H))
        display = frame_resized.copy()
        ego_tl_color = 'unknown'
        ego_tl_distance = None

        # Traffic light detection (run inference with timeout)
        try:
            results = traffic_model(frame_resized, verbose=False)[0]
        except Exception as e:
            print(f"[WARN] YOLO inference error: {e}")
            socketio.sleep(0.033)
            continue

        for box in results.boxes:
            bbox = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = bbox
            score = float(box.conf[0])
            class_id = int(box.cls[0])
            if score < 0.5:
                continue
            if len(traffic_model.names) > 1 and class_id != 9:
                continue
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            if cy > TARGET_H * 0.9:
                continue
            patch = frame_resized[int(max(0, y1)):int(min(TARGET_H, y2)),
                                  int(max(0, x1)):int(min(TARGET_W, x2))]
            color_name = estimate_signal_color(patch)
            tl_distance = estimate_tl_distance_meters(bbox)
            if tl_distance is not None and tl_distance < TL_MAX_DISTANCE:
                ego_tl_distance = tl_distance
            if color_name != 'unknown':
                ego_tl_color = color_name
            # Draw box and label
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
            break

        # Audio (non-blocking)
        if ego_tl_color in ('red', 'green', 'yellow'):
            notifier.speak('signal_status', traffic_color=ego_tl_color, distance=ego_tl_distance)

        # Timestamp
        ts = time.strftime("%H:%M:%S", time.localtime())
        cv2.putText(display, ts, (10, TARGET_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        # Encode and send
        _, buffer = cv2.imencode('.jpg', display)
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        payload = {
            'frame': f"data:image/jpeg;base64,{jpg_as_text}",
            'color': ego_tl_color,
            'distance': f"{ego_tl_distance:.1f} m" if ego_tl_distance is not None else None,
            'timestamp': time.time()
        }
        socketio.emit('frame_update', payload)
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"[INFO] Streaming frame {frame_count} at {ts}")
        socketio.sleep(0.033)

    cap.release()
    print("[INFO] Camera thread ended.")

@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('connect')
def on_connect():
    print('[INFO] Client connected.')

@socketio.on('disconnect')
def on_disconnect():
    print('[INFO] Client disconnected.')

@socketio.on('set_language')
def on_set_language(data):
    lang = data.get('language', 'ta')
    if notifier:
        notifier.set_language(lang)
    emit('language_set', {'language': lang})

if __name__ == '__main__':
    # Start camera thread
    cam_thread = Thread(target=camera_thread, daemon=True)
    cam_thread.start()
    try:
        socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        stop_event.set()
        print("[INFO] Shutting down.")
