"""
VISTA - laptop "brain" + caregiver dashboard.

Run it with:   python app.py
Then open:     http://localhost:5000

What it does
  1. Reads the camera stream and keeps ONLY the last few seconds in memory (nothing is written to disk).
  2. Receives sensor data / SOS / fall signals from the ESP32 over Wi-Fi.
  3. When a fall or SOS happens: waits a short grace period so the user can cancel a false alarm.
  4. If not cancelled: saves a short clip (before + after the event) and sends it with the
     location to the caregiver on Telegram.
  5. If the user cancels AFTER the alert was sent: sends "false alarm" and deletes the clip.
"""
import collections
import datetime
import json
import os
import queue
import random
import shutil
import subprocess
import threading
import time
import uuid

import cv2
import numpy as np
import requests
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

import config

BASE = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.join(BASE, "clips")
EVENTS_FILE = os.path.join(BASE, "events.json")
SETTINGS_FILE = os.path.join(BASE, "settings.json")
os.makedirs(CLIPS_DIR, exist_ok=True)

lock = threading.RLock()
app = Flask(__name__, static_folder=None)

SENSOR_NAMES = ["front", "left", "right", "back", "down"]


def now():
    return time.time()


def fmt_time(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%d %b %H:%M:%S")


def log(*a):
    print(datetime.datetime.now().strftime("[%H:%M:%S]"), *a, flush=True)


# --------------------------------------------------------------------------
# Settings (the dashboard can change these, the ESP32 can read them)
# --------------------------------------------------------------------------
DEFAULT_SETTINGS = {
    "warn_cm": 100,        # amber alert distance
    "danger_cm": 50,       # red alert distance
    "vibration": 7,        # 1-10
    "language": "en",      # en / ta / hi
    "ground_normal_cm": 100,  # what the downward sensor reads on flat ground
    "ground_tolerance_cm": 25,
}


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


settings = {**DEFAULT_SETTINGS, **load_json(SETTINGS_FILE, {})}


def save_settings():
    with open(SETTINGS_FILE, "w") as f:
        json.dump(settings, f, indent=2)


# --------------------------------------------------------------------------
# Live state
# --------------------------------------------------------------------------
state = {
    "sensors": {k: None for k in SENSOR_NAMES},
    "gps": {"lat": config.DEFAULT_LAT, "lng": config.DEFAULT_LNG, "real": False},
    "battery": 100,
    "last_real_data": 0.0,
    "simulated": False,
    "detections": [],  # newest first: {label, conf, time}
}

events = load_json(EVENTS_FILE, [])
for _e in events:  # anything left "pending" from a previous run can never be completed
    if _e.get("status") in ("pending", "sending"):
        _e["status"] = "cancelled"
        _e["note"] = "Server restarted before this alert was sent"
internal = {}  # per-event data that lives in RAM only (video frames)


def save_events():
    with lock:
        with open(EVENTS_FILE, "w") as f:
            json.dump(events[:200], f, indent=2)


# --------------------------------------------------------------------------
# Camera: reads frames and keeps a rolling buffer IN MEMORY
# --------------------------------------------------------------------------
class Camera(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.buffer = collections.deque(maxlen=config.PRE_SECONDS * config.FPS)  # (timestamp, jpeg bytes)
        self.collectors = []
        self.connected = False
        self.models = None
        self.history = []  # labels seen in the last few looks (to ignore one-off false detections)
        self.yolo_failed = False

    # -- helpers --
    def snapshot(self):
        with lock:
            return list(self.buffer)

    def add_collector(self, seconds):
        c = {"frames": [], "until": now() + seconds}
        with lock:
            self.collectors.append(c)
        return c

    def _fake_frame(self, i):
        img = np.full((240, 320, 3), 40, np.uint8)
        x = int((i * 6) % 280)
        cv2.rectangle(img, (x, 90), (x + 40, 150), (80, 180, 255), -1)
        cv2.putText(img, "SIMULATED CAMERA", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(img, fmt_time(now()), (10, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        return img

    def _detect(self, frame):
        if not config.ENABLE_YOLO or self.yolo_failed:
            return
        try:
            if self.models is None:
                from ultralytics import YOLO  # imported late so the app still runs without it
                self.models = []
                for name in config.YOLO_MODEL.split(","):
                    self.models.append(YOLO(name.strip()))
                    log("YOLO model loaded:", name.strip())
            h, w = frame.shape[:2]
            allowed = {x.strip().lower() for x in config.ANNOUNCE_CLASSES if x.strip()}
            found = []
            for model in self.models:
                res = model(frame, verbose=False)[0]
                for b in res.boxes:
                    conf = float(b.conf)
                    label = str(model.names[int(b.cls)]).replace("_", " ")
                    if conf < config.YOLO_CONF or (allowed and label.lower() not in allowed):
                        continue
                    x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                    phrase, area = describe(label, (x1, y1, x2, y2), w, h)
                    found.append({"label": label, "conf": round(conf, 2), "phrase": phrase, "area": area,
                                  "time": fmt_time(now())})
            # only trust things seen in at least STABLE_MIN of the last STABLE_WINDOW looks
            window = getattr(config, "STABLE_WINDOW", 3)
            need = getattr(config, "STABLE_MIN", 2)
            self.history = (self.history + [{d["label"] for d in found}])[-window:]
            found = [d for d in found if sum(d["label"] in seen for seen in self.history) >= need]
            if found:
                found.sort(key=lambda d: d["area"], reverse=True)  # biggest = closest first
                with lock:
                    state["detections"] = (found[:3] + state["detections"])[:8]
                seen_labels = set()
                for d in found:  # biggest first; one entry per kind of object
                    if d["label"] in seen_labels:
                        continue
                    seen_labels.add(d["label"])
                    speaker.observe(d["label"], d["phrase"])
        except Exception as e:  # never crash the camera because of ML
            self.yolo_failed = True
            log("YOLO disabled because of an error:", e)

    # -- main loop --
    def run(self):
        src = config.CAMERA_SOURCE
        cap = None
        i = 0
        last_store = 0.0
        last_detect = 0.0
        while True:
            try:
                if src == "fake":
                    frame = self._fake_frame(i)
                    i += 1
                    self.connected = True
                    time.sleep(1.0 / config.FPS)
                else:
                    if cap is None:
                        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
                    ok, frame = cap.read()
                    if not ok:
                        self.connected = False
                        cap.release()
                        cap = None
                        time.sleep(2)
                        continue
                    self.connected = True
                t = now()
                if t - last_store < 1.0 / config.FPS:
                    continue
                last_store = t
                orig = frame
                frame = cv2.resize(frame, (320, 240))
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if not ok:
                    continue
                item = (t, jpg.tobytes())
                with lock:
                    self.buffer.append(item)  # old frames fall off the end automatically
                    for c in self.collectors:
                        if t <= c["until"]:
                            c["frames"].append(item)
                    self.collectors = [c for c in self.collectors if c["until"] > t]
                if config.ENABLE_YOLO and t - last_detect > 0.5:
                    last_detect = t
                    self._detect(orig)
            except Exception as e:
                self.connected = False
                log("Camera error:", e)
                time.sleep(2)


def describe(label, box, w, h):
    """Turn a detection box into a short spoken sentence, e.g. 'stairs ahead, close'."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2 / w
    side = "on your left" if cx < 0.33 else "on your right" if cx > 0.67 else "ahead"
    area = max(0.0, (x2 - x1) * (y2 - y1)) / float(w * h)
    close = ", close" if area > 0.25 else ""
    return f"{label} {side}{close}", area


class Speaker(threading.Thread):
    """Speaks short phrases through the default audio device, without repeating the same thing too often.
    Tries pyttsx3 first; if that is silent or fails, uses Windows' built-in speech (PowerShell) instead."""

    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize=6)
        self.state = {}  # label -> what we last said about it
        self.mode = "pyttsx3"   # becomes "powershell" if pyttsx3 does not work
        self.engine = None

    def observe(self, label, phrase):
        """Called on every look for every thing that is currently visible.
        Speaks only when: it is NEW (or came back after being gone), or its position/closeness CHANGED and stayed changed."""
        t = now()
        gone_after = getattr(config, "GONE_SECONDS", 4)
        min_gap = getattr(config, "SPEAK_COOLDOWN", 4)
        repeat_after = getattr(config, "REPEAT_AFTER", 0)   # 0 = never repeat while nothing changes
        st = self.state.get(label)
        speak = False
        if st is None or t - st["seen"] > gone_after:
            speak = True
            st = {"phrase": phrase, "spoken": t, "seen": t, "cand": None, "cand_n": 0}
            self.state[label] = st
        else:
            st["seen"] = t
            if phrase != st["phrase"]:
                # it moved: only announce if the new position holds for 2 looks and we did not just speak
                if phrase == st["cand"]:
                    st["cand_n"] += 1
                else:
                    st["cand"], st["cand_n"] = phrase, 1
                if st["cand_n"] >= 2 and t - st["spoken"] >= min_gap:
                    speak = True
            else:
                st["cand"], st["cand_n"] = None, 0
                if repeat_after and t - st["spoken"] >= repeat_after:
                    speak = True
        if speak:
            st["phrase"], st["spoken"], st["cand"], st["cand_n"] = phrase, t, None, 0
            self.say(phrase)

    def say(self, text):
        log("[AUDIO]", text)
        if config.SPEAK:
            try:
                self.q.put_nowait(text)
            except queue.Full:
                pass

    def _speak_pyttsx3(self, text):
        if self.engine is None:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", 170)
            self.engine.setProperty("volume", 1.0)
        self.engine.say(text)
        self.engine.runAndWait()

    def _speak_powershell(self, text):
        safe = "".join(ch for ch in text if ch.isalnum() or ch in " ,.-")
        ps = ("Add-Type -AssemblyName System.Speech; "
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "$s.Volume = 100; $s.Speak('" + safe + "')")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=30)

    def run(self):
        if not config.SPEAK:
            return
        while True:
            text = self.q.get()
            started = time.time()
            try:
                if self.mode == "pyttsx3":
                    try:
                        self._speak_pyttsx3(text)
                        took = time.time() - started
                        if took < 0.25:  # returned instantly = it did not really speak
                            raise RuntimeError("pyttsx3 finished instantly (silent)")
                    except Exception as e:
                        log("[VOICE] pyttsx3 did not work (" + str(e) + ") - switching to Windows speech")
                        self.mode = "powershell"
                        self.engine = None
                        self._speak_powershell(text)
                else:
                    self._speak_powershell(text)
                log("[VOICE] spoke '%s' in %.1fs via %s" % (text, time.time() - started, self.mode))
            except Exception as e:
                log("[VOICE] could not speak:", e)


speaker = Speaker()


camera = Camera()


# --------------------------------------------------------------------------
# Telegram (or dry run)
# --------------------------------------------------------------------------
def tg_ready():
    return bool(config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID)


def tg_call(method, data=None, files=None):
    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/{method}"
    r = requests.post(url, data=data, files=files, timeout=60)
    if not r.ok:
        raise RuntimeError(f"Telegram error {r.status_code}: {r.text[:200]}")


def send_text(text):
    if not tg_ready():
        log("[DRY RUN - Telegram not set up] MESSAGE:", text.replace("\n", " | "))
        return
    tg_call("sendMessage", {"chat_id": config.TELEGRAM_CHAT_ID, "text": text})


def send_location(lat, lng):
    if tg_ready():
        tg_call("sendLocation", {"chat_id": config.TELEGRAM_CHAT_ID, "latitude": lat, "longitude": lng})


def send_video(path, caption):
    if not tg_ready():
        log("[DRY RUN - Telegram not set up] VIDEO saved at:", path)
        return
    with open(path, "rb") as f:
        tg_call("sendVideo", {"chat_id": config.TELEGRAM_CHAT_ID, "caption": caption, "supports_streaming": "true"},
                files={"video": f})


# --------------------------------------------------------------------------
# Clip creation
# --------------------------------------------------------------------------
def to_h264(src, dst):
    """Phones/Telegram play H.264 mp4. OpenCV writes a different codec, so convert if ffmpeg exists."""
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = None
    if not exe:
        return src
    r = subprocess.run([exe, "-y", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                        "-movflags", "+faststart", "-an", dst], capture_output=True)
    if r.returncode == 0 and os.path.exists(dst):
        os.remove(src)
        return dst
    return src


def build_clip(frames, name):
    if not frames:
        return None
    frames = sorted(frames, key=lambda f: f[0])
    first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    duration = max(frames[-1][0] - frames[0][0], 0.5)
    fps = max(1.0, min(30.0, len(frames) / duration))
    raw = os.path.join(CLIPS_DIR, name + "_raw.mp4")
    out = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _, jpg in frames:
        out.write(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
    out.release()
    final = to_h264(raw, os.path.join(CLIPS_DIR, name + ".mp4"))
    return os.path.basename(final)


# --------------------------------------------------------------------------
# Events: fall / SOS -> grace period -> send ; cancel logic
# --------------------------------------------------------------------------
def find_event(eid):
    for e in events:
        if e["id"] == eid:
            return e
    return None


def pending_event():
    for e in events:
        if e["status"] in ("pending", "sending"):
            return e
    return None


def maps_link(lat, lng):
    return f"https://www.google.com/maps?q={lat},{lng}"


def trigger(kind, source="device"):
    """kind = 'fall' or 'sos'. Returns the event (existing one if an alert is already pending)."""
    with lock:
        p = pending_event()
        if p:
            return p
        t0 = now()
        ev = {
            "id": uuid.uuid4().hex[:8],
            "type": kind,
            "source": source,
            "time": fmt_time(t0),
            "t0": t0,
            "deadline": t0 + (config.GRACE_SECONDS if kind == "fall" else config.SOS_GRACE_SECONDS),
            "status": "pending",
            "lat": state["gps"]["lat"],
            "lng": state["gps"]["lng"],
            "clip": None,
            "note": "",
        }
        # copy of the last PRE_SECONDS of video + start collecting POST_SECONDS more (RAM only)
        internal[ev["id"]] = {"pre": camera.snapshot(), "post": camera.add_collector(config.POST_SECONDS)}
        events.insert(0, ev)
        save_events()
    log(f"{kind.upper()} detected - alert will be sent in {max(0, int(ev['deadline'] - t0))}s unless cancelled")
    threading.Thread(target=finalize, args=(ev["id"],), daemon=True).start()
    return ev


def finalize(eid):
    ev = find_event(eid)
    time.sleep(max(0, ev["deadline"] - now()))
    with lock:
        if ev["status"] != "pending":  # cancelled during the grace period -> nothing is sent or saved
            internal.pop(eid, None)
            return
        ev["status"] = "sent"
        ev["sent_at"] = fmt_time(now())
        ev["note"] = "Alert sent. Footage follows in a few seconds."
        save_events()
    title = "FALL DETECTED" if ev["type"] == "fall" else "SOS BUTTON PRESSED"
    mode = "" if tg_ready() else "Dry run (Telegram not set up). "
    problems = []
    # 1) the notification with the location goes out immediately
    try:
        send_text(f"VISTA ALERT: {title}\nTime: {ev['time']}\nLocation: {maps_link(ev['lat'], ev['lng'])}\n"
                  f"If this was a mistake you will get a follow-up message.")
        send_location(ev["lat"], ev["lng"])
    except Exception as e:
        problems.append(f"telegram failed: {e}")
    # 2) the footage follows once the 'after the event' seconds have been recorded
    time.sleep(max(0, ev["t0"] + config.POST_SECONDS + 0.5 - now()))
    with lock:
        if ev["status"] != "sent":  # user already said "mistake" -> no footage is sent or saved
            internal.pop(eid, None)
            return
        data = internal.pop(eid, {"pre": [], "post": {"frames": []}})
    clip = None
    try:
        clip = build_clip(data["pre"] + data["post"]["frames"], f"event_{ev['id']}")
    except Exception as e:
        problems.append(f"clip failed: {e}")
    with lock:
        if ev["status"] != "sent" and clip:  # cancelled while the clip was being made
            try:
                os.remove(os.path.join(CLIPS_DIR, clip))
            except OSError:
                pass
            return
        ev["clip"] = clip
        save_events()
    try:
        if clip:
            send_video(os.path.join(CLIPS_DIR, clip), f"Short clip around the event ({ev['time']})")
    except Exception as e:
        problems.append(f"video failed: {e}")
    with lock:
        if ev["status"] == "sent":
            ev["note"] = mode + ("; ".join(problems) if problems else "Alert and footage delivered.")
            save_events()
    log(f"Alert {ev['id']} processed. {ev['note']}")


def cancel(reason="user pressed cancel"):
    """Cancel the pending alert, or tell the caregiver the last alert was a mistake."""
    with lock:
        p = pending_event()
        if p and p["status"] == "pending":
            p["status"] = "cancelled"
            p["note"] = "Cancelled by user before sending. No alert, no video saved."
            internal.pop(p["id"], None)
            save_events()
            log("Pending alert cancelled - nothing sent")
            return {"result": "cancelled_before_send", "event": p["id"]}
        last = next((e for e in events if e["status"] == "sent"), None)
        if last and now() - last["t0"] < 3600:
            last["status"] = "cancelled_after_sent"
            last["note"] = "User marked this alert as a mistake. Clip deleted."
            clip = last.get("clip")
            last["clip"] = None
            save_events()
        else:
            return {"result": "nothing_to_cancel"}
    if clip:
        try:
            os.remove(os.path.join(CLIPS_DIR, clip))
        except OSError:
            pass
    try:
        send_text(f"VISTA: FALSE ALARM. The {'SOS' if last['type'] == 'sos' else 'fall'} message sent at {last['time']} is NOT real - it was sent by mistake. The user is safe. Please ignore it.")
    except Exception as e:
        log("Could not send cancel message:", e)
    log("Alert already sent - follow-up 'false alarm' message sent")
    return {"result": "cancelled_after_send", "event": last["id"]}


# --------------------------------------------------------------------------
# Background helpers: simulated sensors + old-clip cleanup
# --------------------------------------------------------------------------
def simulator():
    vals = {k: 150.0 for k in SENSOR_NAMES}
    vals["down"] = float(settings["ground_normal_cm"])
    while True:
        time.sleep(0.5)
        if not config.SIMULATE_SENSORS:
            continue
        with lock:
            if now() - state["last_real_data"] < 5:
                continue
            for k in ["front", "left", "right", "back"]:
                vals[k] = min(250, max(15, vals[k] + random.uniform(-18, 18)))
            vals["down"] = settings["ground_normal_cm"] + random.uniform(-4, 4)
            state["sensors"] = {k: int(v) for k, v in vals.items()}
            state["simulated"] = True
            state["battery"] = max(5, state["battery"] - 0.01)


def cleaner():
    while True:
        time.sleep(600)
        cutoff = now() - config.CLIP_RETENTION_HOURS * 3600
        for fn in os.listdir(CLIPS_DIR):
            p = os.path.join(CLIPS_DIR, fn)
            try:
                if os.path.getmtime(p) < cutoff:
                    os.remove(p)
            except OSError:
                pass


def ground_status(v):
    if v is None:
        return "unknown"
    n, tol = settings["ground_normal_cm"], settings["ground_tolerance_cm"]
    if v > n + tol:
        return "drop"      # ground got further away: step down / hole
    if v < n - tol:
        return "raised"    # ground got closer: step up / obstacle
    return "flat"


# --------------------------------------------------------------------------
# API used by the dashboard AND the ESP32
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return send_file(os.path.join(BASE, "dashboard.html"))


@app.route("/cane")
def cane_page():
    """The 'virtual cane': sliders for the sensors + SOS / Cancel / Fall buttons (stands in for the real hardware)."""
    return send_file(os.path.join(BASE, "cane.html"))


@app.route("/api/state")
def api_state():
    with lock:
        p = pending_event()
        pend = None
        if p:
            pend = {"id": p["id"], "type": p["type"], "status": p["status"],
                    "seconds_left": max(0, int(round(p["deadline"] - now())))}
        return jsonify({
            "sensors": state["sensors"],
            "ground_status": ground_status(state["sensors"].get("down")),
            "gps": state["gps"],
            "battery": int(state["battery"]),
            "device_online": now() - state["last_real_data"] < 5,
            "simulated": state["simulated"] and now() - state["last_real_data"] >= 5,
            "camera_connected": camera.connected,
            "camera_source": str(config.CAMERA_SOURCE),
            "detections": state["detections"],
            "pending": pend,
            "events": [{k: v for k, v in e.items() if k not in ("t0", "deadline")} for e in events[:15]],
            "settings": settings,
            "telegram_ready": tg_ready(),
            "grace_seconds": config.GRACE_SECONDS,
            "pre_seconds": config.PRE_SECONDS,
            "post_seconds": config.POST_SECONDS,
            "yolo": config.ENABLE_YOLO and not camera.yolo_failed,
        })


@app.route("/api/sensor", methods=["POST"])
def api_sensor():
    """ESP32 posts JSON like {"front":120,"left":200,"right":90,"back":250,"down":100,"lat":13.0,"lng":80.2,"battery":87}"""
    d = request.get_json(silent=True) or {}
    with lock:
        for k in SENSOR_NAMES:
            if k in d and d[k] is not None:
                state["sensors"][k] = int(d[k])
        if "lat" in d and "lng" in d and d["lat"] and d["lng"]:
            state["gps"] = {"lat": float(d["lat"]), "lng": float(d["lng"]), "real": True}
        if "battery" in d:
            state["battery"] = float(d["battery"])
        state["last_real_data"] = now()
        state["simulated"] = False
    return jsonify({"ok": True})


@app.route("/api/trigger", methods=["POST"])
def api_trigger():
    """ESP32 (or the dashboard demo button) posts {"type":"fall"} or {"type":"sos"}"""
    d = request.get_json(silent=True) or {}
    kind = d.get("type", "sos")
    if kind not in ("fall", "sos"):
        return jsonify({"ok": False, "error": "type must be 'fall' or 'sos'"}), 400
    ev = trigger(kind, d.get("source", "device"))
    return jsonify({"ok": True, "event": ev["id"], "grace_seconds": config.GRACE_SECONDS})


@app.route("/api/cancel", methods=["POST"])
def api_cancel():
    return jsonify({"ok": True, **cancel()})


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        d = request.get_json(silent=True) or {}
        with lock:
            for k in DEFAULT_SETTINGS:
                if k in d:
                    settings[k] = type(DEFAULT_SETTINGS[k])(d[k])
            save_settings()
    return jsonify(settings)


@app.route("/api/latest_detection")
def api_latest_detection():
    """ESP32 can poll this to speak the latest detected object through the earphone."""
    with lock:
        d = state["detections"][0] if state["detections"] else None
    return jsonify(d or {})


@app.route("/clips/<path:name>")
def clips(name):
    return send_from_directory(CLIPS_DIR, name)


if __name__ == "__main__":
    camera.start()
    speaker.start()
    threading.Thread(target=simulator, daemon=True).start()
    threading.Thread(target=cleaner, daemon=True).start()
    log("VISTA dashboard running -> open http://localhost:5000")
    log("Camera source:", config.CAMERA_SOURCE, "| Telegram:", "READY" if tg_ready() else "not set up (dry run)")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
