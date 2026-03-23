@echo off
echo Installing dependencies (if needed)...
pip install -r requirements_web.txt

echo.
echo Starting CVD Traffic Light Assistant web app...
echo The app will be available at: http://localhost:5000
echo Opening Chrome automatically...
start chrome http://localhost:5000

python web_app.py
pause
