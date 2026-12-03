"""
VISTA settings. Change values here (or set them as environment variables).
You normally only need to edit the lines marked  <-- EDIT
"""
import os


def _env(name, default):
    return os.getenv(name, default)


# ---- Camera -------------------------------------------------------------
# "fake"  -> a pretend camera (use this first, no hardware needed)
# "0"     -> your laptop webcam (good for testing the buffer)
# "http://192.168.1.50:81/stream" -> the ESP32-CAM stream (ask your hardware teammate for the URL)
CAMERA_SOURCE = _env("CAMERA_SOURCE", "fake")          # <-- EDIT

# ---- Telegram (caregiver alerts) ---------------------------------------
# Leave empty to run in "dry run" mode: messages are printed in the terminal
# and shown in the dashboard, but nothing is actually sent.
TELEGRAM_BOT_TOKEN = _env("TELEGRAM_BOT_TOKEN", "")    # <-- EDIT (from @BotFather)
TELEGRAM_CHAT_ID = _env("TELEGRAM_CHAT_ID", "")        # <-- EDIT (caregiver's chat id)

# ---- Alert timing -------------------------------------------------------
GRACE_SECONDS = int(_env("GRACE_SECONDS", "10"))       # AUTOMATIC fall detection: time to press Cancel before anything is sent
SOS_GRACE_SECONDS = int(_env("SOS_GRACE_SECONDS", "0"))  # SOS button: 0 = sent immediately (cancel afterwards sends a "not real" message)
PRE_SECONDS = int(_env("PRE_SECONDS", "10"))           # seconds of video kept BEFORE the event (in memory only)
POST_SECONDS = int(_env("POST_SECONDS", "5"))          # seconds of video recorded AFTER the event
FPS = int(_env("FPS", "10"))                           # frames per second kept in the buffer
CLIP_RETENTION_HOURS = int(_env("CLIP_RETENTION_HOURS", "24"))  # saved clips are auto-deleted after this

# ---- Simulation ---------------------------------------------------------
# When True and the ESP32 is not sending data, the dashboard shows fake sensor values.
SIMULATE_SENSORS = _env("SIMULATE_SENSORS", "1") == "1"

# ---- ML (object detection on the laptop) -------------------------------
ENABLE_YOLO = _env("ENABLE_YOLO", "1") == "1"          # <-- set to 1 after:  pip install ultralytics
# One model, or several separated by commas. Recommended once you have trained your own:  "yolov8n.pt,best.pt"
# (yolov8n.pt = ready-made: people, vehicles, traffic light, stop sign...   best.pt = YOUR classes: stairs, door, pole, signs...)
YOLO_MODEL = _env("YOLO_MODEL", "yolov8n.pt")
YOLO_CONF = float(_env("YOLO_CONF", "0.45"))

# ---- Defaults for the ESP32 / dashboard settings ------------------------
DEFAULT_LAT = float(_env("DEFAULT_LAT", "13.009388955544122"))    # used until the GPS sends a real location (Chennai)
DEFAULT_LNG = float(_env("DEFAULT_LNG", "80.0035794500758"))

# ---- Audio feedback (speaks what the camera sees) ------------------------
SPEAK = _env("SPEAK", "1") == "1"                      # speak detections through the laptop speaker
SPEAK_COOLDOWN = int(_env("SPEAK_COOLDOWN", "6"))      # don't repeat the same object within this many seconds
# Only these objects/signs are announced (lower-case, comma separated). Your own trained class names must be listed here.
# Leave empty ("") to announce everything the model sees.
ANNOUNCE_CLASSES = _env("ANNOUNCE_CLASSES",
     "person,bicycle,car,motorcycle,bus,truck,traffic light,stop sign,bench,chair,dog,"
     "bottle,cell phone,laptop,cup,backpack,"
     "stairs,door,pole,pothole,pedestrian crossing,no entry,exit,wet floor").split(",")