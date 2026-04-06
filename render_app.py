# render_app.py
import os
from web_app import app, socketio, camera_thread, stop_event
from threading import Thread

if __name__ == '__main__':
    # Start camera thread
    cam_thread = Thread(target=camera_thread, daemon=True)
    cam_thread.start()
    # Render/Railway provide PORT env variable
    port = int(os.environ.get('PORT', 5000))
    socketio.run(app, host='0.0.0.0', port=port, debug=False, allow_unsafe_werkzeug=True)
