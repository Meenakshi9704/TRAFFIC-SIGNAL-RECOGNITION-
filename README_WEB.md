# CVD Traffic Light Assistant – Web Frontend

A Chrome‑friendly web UI for the CVD traffic‑light assistant.  
Shows live webcam feed with traffic‑light detection, color + distance, and audio alerts in Tamil or English.

---

## Quick Start (Windows)

1. **Open a terminal** in this folder:
   ```text
   c:\Users\armee\OneDrive\Desktop\traffic light
   ```

2. **Run the launcher** (double‑click or from terminal):
   ```bash
   run_web.bat
   ```
   - It will install any missing packages.
   - Starts the Flask+SocketIO server on `http://localhost:5000`.
   - Opens Chrome automatically at that address.

3. **Use the UI**
   - Live video feed appears on the left.
   - Traffic‑light status (color + distance) on the right.
   - Click **English** / **தமிழ்** to toggle audio language.
   - Audio plays through the browser (TTS) whenever a red/yellow/green signal is detected.

---

## What You’ll See

- **Video panel**: Webcam feed with bounding boxes and labels (e.g., `red 12.3m`).
- **Status panel**:
  - Large color indicator (RED / GREEN / YELLOW / UNKNOWN).
  - Distance line (e.g., `Distance: 12.3 m`).
  - Language toggle buttons.
- **Audio**: Continuous, live announcements:
  - English: “Traffic light is red at about 12.3 meters.”
  - Tamil: “Pokuvarathu signal red nirathil, sagala 12.3 meetar thoorathil ullathu.”

---

## Manual Start (if you don’t use the batch file)

1. Install dependencies:
   ```bash
   pip install -r requirements_web.txt
   ```

2. Run the web app:
   ```bash
   python web_app.py
   ```

3. Open Chrome and go to:
   ```
   http://localhost:5000
   ```

---

## How It Works

- **Backend (`web_app.py`)**:
  - Flask + SocketIO serves the page and streams video frames via WebSocket.
  - Uses the same YOLO model and color/distance logic as the original script.
  - Audio via `pyttsx3` (runs on the server, not the browser).

- **Frontend (`templates/index.html`)**:
  - Pure HTML/CSS/JS, no heavy frameworks.
  - Receives frames and status updates over WebSocket.
  - Shows a clean, responsive UI suitable for CVD drivers.

---

## Troubleshooting

- **Camera not opening**: Close any other apps using the webcam (Zoom, Teams, Camera app).
- **No audio**: Ensure the server can access the default audio device; the TTS runs on the server side.
- **Page not loading**: Verify `http://localhost:5000` is reachable; check that the terminal shows “Running on http://0.0.0.0:5000”.
- **Dependencies error**: Run `pip install -r requirements_web.txt` again.

---

## Customization

- Change the port in `web_app.py` (edit `socketio.run(app, host='0.0.0.0', port=5000, ...)`).
- Adjust the TTS rate or language strings inside `AudioNotifier`.
- Modify the UI layout/style in `templates/index.html`.

---

**Enjoy a clean, Chrome‑friendly CVD traffic‑light assistant!**
