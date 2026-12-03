# VISTA – laptop brain + caregiver dashboard

This is the software that runs on your **laptop**. It does five things:

1. Reads the camera and keeps only the **last 10 seconds in memory** (nothing is stored).
2. Receives sensor data, fall and SOS signals from the ESP32 over Wi-Fi.
3. **SOS button on the cane:** the Telegram notification with the location goes out immediately; the 15-second clip (10 s before + 5 s after) follows a few seconds later.
4. **Automatic fall detection:** waits **10 seconds** first so the user can press Cancel (nothing is sent if they do).
5. **Cancel button on the cane** (pressed after an SOS): the caregiver gets "this SOS is NOT real, sent by mistake" and the clip is **deleted** (or never sent if it hadn't gone out yet).

It works with **no hardware** (fake camera + fake sensors) so you can start today.

---

## Step 1 – Install (one time)
1. Install **Python 3.10+** from python.org (tick "Add Python to PATH").
2. Install **VS Code** (optional but nice).
3. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   ```

## Step 2 – Run it
```
python app.py
```
Open **http://localhost:5000** in your browser. You will see the dashboard.
Click **Simulate fall** and a red banner counts down 10 seconds.
- Click **I'm safe – cancel** during the countdown: nothing is sent.
- Wait for it to finish: "Alert sent" (in the terminal you'll see the dry-run message).
- Then click **It was a mistake**: a "false alarm" message is sent and the clip is deleted.

## Step 3 – Set up Telegram (so the caregiver really gets alerts)
1. In Telegram, search **@BotFather**, send `/newbot`, follow the steps and copy the **token**.
2. The caregiver opens your new bot and presses **Start**.
3. Open this in a browser (put your token): `https://api.telegram.org/bot<TOKEN>/getUpdates`
   and find `"chat":{"id": 123456789`. That number is the **chat id**.
4. Put both in `config.py` (or set `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`) and restart.
   The dashboard pill changes from "Telegram: dry run" to "Telegram ready".

## Step 4 – Connect the real camera
Ask the hardware teammate for the ESP32-CAM stream address (usually `http://192.168.x.x:81/stream`).
Put it in `config.py` as `CAMERA_SOURCE`. To test the buffer with your laptop webcam use `"0"`.
Laptop and ESP32 must be on the **same Wi-Fi** (use a phone hotspot for the demo).

## Step 5 – Connect the ESP32 (give this to your hardware teammate)
Laptop address = your laptop's IP (run `ipconfig` on Windows, look for IPv4), e.g. `192.168.43.10`.
All calls go to `http://<laptop-ip>:5000`.

| What | Call | Body |
|---|---|---|
| Send sensor data (every ~0.5 s) | `POST /api/sensor` | `{"front":120,"left":200,"right":90,"back":250,"down":100,"lat":13.0067,"lng":80.2206,"battery":87}` |
| Fall detected or SOS button | `POST /api/trigger` | `{"type":"fall"}` or `{"type":"sos"}` |
| Cancel button pressed | `POST /api/cancel` | (empty) |
| Read sensitivity settings | `GET /api/settings` | returns `warn_cm, danger_cm, vibration, language` |
| Latest detected object (to speak) | `GET /api/latest_detection` | returns `{"label":"stairs","conf":0.8}` |

Distances are in cm. `down` should read about `ground_normal_cm` (default 100) on flat ground.
Obstacle detection and vibration stay on the ESP32. The laptop dashboard only shows location and fall/SOS alerts with footage.
You can test any call from your laptop, for example:
```
curl -X POST http://localhost:5000/api/trigger -H "Content-Type: application/json" -d "{\"type\":\"sos\"}"
```

## Virtual cane (no hardware needed)
While the real cane does not exist, open **http://localhost:5000/cane** in a second browser window (or on a phone:
`http://<laptop-ip>:5000/cane`, same Wi-Fi). It behaves like the ESP32 and uses the same API:
- 5 sliders = the ultrasonic sensors (front, left, right, back, down) + quick scenarios (wall ahead, step down...).
- **SOS / CANCEL / Simulate a fall** buttons = the cane buttons. Watch the dashboard react.
- Vibration indicators and spoken warnings (English / Tamil / Hindi) from the device speaker.
- Your phone's GPS can be sent as the location ("Use my location" needs https on phones; otherwise type lat/lng).
When the real hardware is ready, the ESP32 simply calls the same endpoints (Step 5).

## Step 6 – ML: detect objects and signs, and SPEAK them
The laptop looks at the camera, finds objects/signs and speaks short phrases such as
"person on your left", "stairs ahead, close", "stop sign ahead". Position (left / ahead / right) comes from where the
object is in the picture, and "close" means it fills a big part of the picture.

**6A. Ready-made model (30 minutes, no training)**
1. `pip install ultralytics` (large download) and `pip install pyttsx3` (already in requirements.txt).
2. In `config.py` set `ENABLE_YOLO` default to `"1"`. Restart. The first run downloads `yolov8n.pt` (needs internet once).
3. Walk in front of the webcam / show a chair, a person, a phone photo of a stop sign. You should hear the phrase
   and see `[AUDIO] ...` lines in the black window.
It already knows: person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign, bench, chair, dog.

**6B. Your own classes (stairs, door, pole, pothole, signs...) – free, 1–2 days**
1. Choose 4–6 classes. Write them as short lower-case names, e.g. `stairs`, `door`, `pole`, `pothole`, `pedestrian crossing`, `no entry`.
2. Go to roboflow.com (free account) → *Create project* → *Object Detection*. Upload photos
   (your own phone/ESP32-CAM photos are best, 80–150 per class, different light and distance).
   Also search **Roboflow Universe** for existing datasets of your classes and *Fork/Download* them into your project.
3. Label them in Roboflow (draw a box around each object, choose the class). Click *Generate* → *Export* → **YOLOv8**
   → *show download code* (you'll need the API key, workspace and project name).
4. Open **colab.research.google.com** → *Upload* the file `train_vista_colab.ipynb` from this folder.
   Choose Runtime → *Change runtime type* → **T4 GPU**. Run the cells from top to bottom (instructions are inside).
5. The last cell downloads **`best.pt`**. Put it in this folder.
6. In `config.py` set `YOLO_MODEL` to `"yolov8n.pt,best.pt"` (ready-made + yours). Make sure your class names are in
   `ANNOUNCE_CLASSES`. Restart the app.
7. Write down the mAP50 numbers from Colab for your presentation.

**Audio settings (config.py):** `SPEAK` (on/off), `SPEAK_COOLDOWN` (seconds before the same thing is repeated),
`ANNOUNCE_CLASSES` (what is allowed to be spoken), `YOLO_CONF` (higher = fewer false alarms).
On Windows the voice is the built-in English voice. Tamil/Hindi: the ESP32 can play pre-recorded prompts instead –
it can read the latest object name from `GET /api/latest_detection` (fields `label`, `phrase`).

**Signs with writing (e.g. "EXIT")**: training a class such as `exit` or `wet floor` works if you have photos of it.
Reading arbitrary text on signs needs OCR, which is slow on a laptop – leave it as future scope.

## Files
- `app.py` – the whole backend (camera buffer, alert logic, Telegram, API)
- `dashboard.html` – the dashboard page
- `cane.html` – the virtual cane (hardware simulator)
- `config.py` – the only file you need to edit
- `clips/` – created automatically, only contains clips of **sent** alerts (auto-deleted after 24 h)

## Known limits (be honest about these in the demo)
- Fall detection itself comes from the ESP32 (accelerometer). This software only reacts to it.
- The laptop must be on the same network as the device.
- No password on the API. Fine for a demo on your own hotspot, not for real deployment.
