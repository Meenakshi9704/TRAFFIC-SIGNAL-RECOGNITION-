# Deploy CVD Traffic Light Assistant on Netlify

This guide deploys the **frontend** to Netlify (static hosting) and the **backend** to a free service like Render or Railway.

---

## 1. Deploy Frontend to Netlify

### 1.1 Create a Netlify Account
- Go to [netlify.com](https://www.netlify.com) and sign up for free.

### 1.2 Drag and Drop
- Open the `netlify` folder inside your project.
- Drag the `netlify` folder onto the Netlify “Sites” page.
- Netlify will deploy it instantly and give you a URL like `https://random-name.netlify.app`.

### 1.3 Update Backend URL (Important)
- Open `netlify/index.html`.
- Find this line:
  ```js
  const BACKEND_URL = 'https://your-backend-url.onrender.com';
  ```
- Replace `https://your-backend-url.onrender.com` with your actual backend URL (see Step 2).

### 1.4 Redeploy
- After editing, re-upload the `netlify` folder or use Git integration for automatic updates.

---

## 2. Deploy Backend to Render (Free)

### 2.1 Prepare Backend
- Create a new file `render_app.py` in your project root:

```python
# render_app.py
import os
from web_app import app, socketio, camera_thread, stop_event
from threading import Thread

if __name__ == '__main__':
    # Start camera thread
    cam_thread = Thread(target=camera_thread, daemon=True)
    cam_thread.start()
    # Render provides PORT env variable
    port = int(os.environ.get('PORT', 5000))
    socketio.run(app, host='0.0.0.0', port=port, debug=False, allow_unsafe_werkzeug=True)
```

- Add `requirements.txt` (if not already present):

```txt
opencv-python>=4.8.0
ultralytics>=8.0.0
flask>=2.3.0
flask-socketio>=5.3.0
pyttsx3>=2.90
numpy>=1.24.0
gunicorn>=20.1.0
eventlet>=0.33.0
```

### 2.2 Push to GitHub
- Create a new GitHub repository.
- Push your project files, including `render_app.py` and `requirements.txt`.

### 2.3 Deploy on Render
- Go to [render.com](https://render.com), sign up for free.
- Click **New > Web Service**.
- Connect your GitHub repo.
- Build Command: `pip install -r requirements.txt`
- Start Command: `python render_app.py`
- Choose **Free** instance type.
- Deploy.

### 2.4 Get Backend URL
- After deployment, Render gives you a URL like `https://your-app.onrender.com`.
- Copy this URL and update `BACKEND_URL` in `netlify/index.html`.

---

## 3. Deploy Backend on Railway (Alternative)

- Go to [railway.app](https://railway.app) and sign up.
- Create a new project from your GitHub repo.
- Set environment variable `PORT=5000`.
- Railway will deploy and give you a URL.
- Update `BACKEND_URL` in `netlify/index.html`.

---

## 4. Final Checks

- Open your Netlify URL in Chrome.
- You should see the UI.
- If the backend is running, you’ll see live video and status.
- If backend is offline, you’ll see a red “Backend server is offline” banner.

---

## 5. Optional: Custom Domain

- On Netlify, go to Site settings > Domain management to add a custom domain.
- On Render/Railway, you can also add a custom domain for the backend.

---

## 6. Troubleshooting

- **No video**: Ensure backend is running and URL is correct.
- **CORS errors**: Backend must use `cors_allowed_origins="*"` (already set).
- **Build fails**: Check `requirements.txt` and Python versions.
- **Audio not working**: Audio is disabled in the current web version to avoid crashes. You can re-enable by fixing `pyttsx3` issues.

---

**You now have a CVD Traffic Light Assistant hosted on Netlify with a live backend!**
