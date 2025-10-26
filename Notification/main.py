# main.py
import tkinter as tk
from tkinter import ttk, messagebox
from threading import Thread, Event
import json
import time
import os
import math
from collections import deque
import webbrowser
from pathlib import Path
import numpy as np
import cv2
import mediapipe as mp
from plyer import notification
from dotenv import load_dotenv
import simpleaudio as sa
import pystray
from PIL import Image, ImageDraw

# -------------------------
# Config / globals
# -------------------------
APP_NAME = "CalmLab Wellness"
CONFIG_FILE = "wellness_config.json"
GAMES_HTML = "games.html"   # Path to local games file (open when peace sign detected)
CHIME_FILE = "chime.wav"
load_dotenv()  # loads GEMINI_API_KEY into env if present

# detection defaults (can be adjusted by UI sensitivity)
SENS_MAP = {
    'Low': {'eye_thresh': 0.20, 'eye_duration': 6, 'yawn_thresh': 0.65, 'smile_thresh': 0.03, 'frown_thresh': -0.02},
    'Medium': {'eye_thresh': 0.22, 'eye_duration': 4, 'yawn_thresh': 0.6,  'smile_thresh': 0.035,'frown_thresh': -0.017},
    'High': {'eye_thresh': 0.26, 'eye_duration': 2, 'yawn_thresh': 0.55, 'smile_thresh': 0.04, 'frown_thresh': -0.014}
}

# -------------------------
# Utilities: audio & notifications
# -------------------------
def play_chime():
    try:
        if os.path.exists(CHIME_FILE):
            wave_obj = sa.WaveObject.from_wave_file(CHIME_FILE)
            play_obj = wave_obj.play()
            # do not block
        else:
            # fallback: no audio file, just do nothing
            pass
    except Exception as e:
        print("Audio error:", e)

def notify(title, msg):
    # plyer cross-platform notification
    try:
        notification.notify(title=title, message=msg, app_name=APP_NAME, timeout=6)
    except Exception as e:
        print("Notify error:", e)

# -------------------------
# Simple config persist
# -------------------------
def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE,'r') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_config(cfg):
    with open(CONFIG_FILE,'w') as f:
        json.dump(cfg, f, indent=2)

# -------------------------
# Gesture / face helpers (MediaPipe landmarks)
# -------------------------
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

# Indices for eyes & mouth approximated for MediaPipe face mesh
# We'll use an average of relevant landmarks to compute EAR-like metric
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]  # approximate
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [61, 291, 13, 14, 78, 308]  # corners & lips
LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291
UPPER_LIP = 13
LOWER_LIP = 14

def eye_aspect_ratio(landmarks, eye_idx):
    # landmarks is list of (x,y) normalized
    a = np.array(landmarks[eye_idx[1]])
    b = np.array(landmarks[eye_idx[2]])
    c = np.array(landmarks[eye_idx[5]])
    d = np.array(landmarks[eye_idx[4]])
    # vertical distance avg
    vert = (np.linalg.norm(a-b) + np.linalg.norm(c-d)) / 2.0
    left = np.array(landmarks[eye_idx[0]])
    right = np.array(landmarks[eye_idx[3]])
    horiz = np.linalg.norm(left - right)
    if horiz == 0:
        return 1.0
    return vert / horiz

def mouth_aspect_rel(landmarks):
    # ratio between mouth height and width
    left = np.array(landmarks[LEFT_MOUTH_CORNER])
    right = np.array(landmarks[RIGHT_MOUTH_CORNER])
    top = np.array(landmarks[UPPER_LIP])
    bottom = np.array(landmarks[LOWER_LIP])
    width = np.linalg.norm(left-right)
    height = np.linalg.norm(top-bottom)
    if width == 0:
        return 0.0
    return height / width

def mouth_corner_vertical_offset(landmarks):
    # positive when corners are higher (smile), negative when lower (frown)
    left = np.array(landmarks[LEFT_MOUTH_CORNER])
    right = np.array(landmarks[RIGHT_MOUTH_CORNER])
    center_y = (landmarks[UPPER_LIP][1] + landmarks[LOWER_LIP][1]) / 2.0
    # normalized offset: average y difference (note: mediaPipe y increases downward)
    offset = -((left[1] - center_y) + (right[1] - center_y)) / 2.0
    return offset

# -------------------------
# Hand gesture helpers (using MediaPipe Hands)
# We'll implement:
# - multi-wave detection (5 directional oscillations within 5s)
# - thumbs-up and peace sign detection heuristics
# -------------------------
def hand_centroid(hand_landmarks):
    xs = [lm.x for lm in hand_landmarks.landmark]
    ys = [lm.y for lm in hand_landmarks.landmark]
    return (sum(xs)/len(xs), sum(ys)/len(ys))

def fingers_up(hand_landmarks):
    # returns list True/False for thumb..pinky
    lm = hand_landmarks.landmark
    tips = [4, 8, 12, 16, 20]
    pip = [3, 6, 10, 14, 18]
    res = []
    # For thumb compare x position because thumb moves sideways
    wrist_x = lm[0].x
    if lm[tips[0]].x < lm[pip[0]].x:  # left hand heuristic; flip for right-hand but we keep simple
        res.append(True)
    else:
        res.append(False)
    for i in range(1,5):
        res.append(lm[tips[i]].y < lm[pip[i]].y)
    return res

def is_thumbs_up(hand_landmarks):
    f = fingers_up(hand_landmarks)
    # thumb up and others folded
    return f[0] and not any(f[1:])

def is_peace_sign(hand_landmarks):
    f = fingers_up(hand_landmarks)
    # index and middle up, others folded
    return f[1] and f[2] and not (f[0] or f[3] or f[4])

# -------------------------
# Detection Thread: runs in background, posts notifications and triggers gestures
# -------------------------
class Detector(Thread):
    def __init__(self, stop_event: Event, notify_callback, config_getter):
        super().__init__(daemon=True)
        self.stop_event = stop_event
        self.notify_callback = notify_callback
        self.get_config = config_getter

        # trackers for states
        self.eye_closed_frames = 0
        self.yawn_frames = 0
        self.smile_hold = 0
        self.frown_hold = 0
        self.last_smile_time = 0

        # hand wave detection - track centroid x history with timestamps to detect oscillations
        self.hand_positions = deque()  # entries: (time, x)
        self.wave_count_window = 5.0
        self.required_waves = 5

        # post-timer gesture listening toggle (used to accept thumbs-up / peace after timer)
        self.post_timer_mode = False
        self.post_timer_start = 0

    def run(self):
        cap = cv2.VideoCapture(0)
        mp_face_mesh = mp_face.FaceMesh(static_image_mode=False, refine_landmarks=True, max_num_faces=1)
        mp_hands_detector = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
        sensitivity_name = 'Medium'
        sens = SENS_MAP[sensitivity_name]
        last_notify = {'tired':0,'happy':0,'sad':0,'wave':0}
        notify_cooldown = 8  # seconds between same notifications

        # small sliding window for EAR
        ear_window = deque(maxlen=12)

        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img.flags.writeable = False
            face_res = mp_face_mesh.process(img)
            img.flags.writeable = True

            # update sensitivity from UI each loop
            cfg = self.get_config()
            sensitivity_name = cfg.get('sensitivity','Medium')
            sens = SENS_MAP.get(sensitivity_name, SENS_MAP['Medium'])

            # Face processing
            if face_res.multi_face_landmarks:
                face_lms = face_res.multi_face_landmarks[0].landmark
                h,w,_ = frame.shape
                norm = [(lm.x, lm.y) for lm in face_lms]  # normalized coords
                # convert to pixel coordinates when needed
                ear_l = eye_aspect_ratio(norm, LEFT_EYE_IDX)
                ear_r = eye_aspect_ratio(norm, RIGHT_EYE_IDX)
                ear = (ear_l + ear_r)/2.0
                ear_window.append(ear)
                ear_mean = np.mean(ear_window)
                mar = mouth_aspect_rel(norm)
                corner_offset = mouth_corner_vertical_offset(norm)

                # Tiredness: low EAR sustained OR yawn (high MAR)
                if ear_mean < sens['eye_thresh']:
                    self.eye_closed_frames += 1
                else:
                    self.eye_closed_frames = 0
                if mar > sens['yawn_thresh']:
                    self.yawn_frames += 1
                else:
                    self.yawn_frames = 0

                # Happiness detection (smile)
                if corner_offset > sens['smile_thresh']:
                    self.smile_hold += 1
                else:
                    self.smile_hold = 0
                # Sadness detection (frown)
                if corner_offset < sens['frown_thresh']:
                    self.frown_hold += 1
                else:
                    self.frown_hold = 0

                now = time.time()
                # thresholds (frames -> seconds)
                fps = 20.0
                if self.eye_closed_frames / fps >= sens['eye_duration']:  # sustained eyes closed
                    if now - last_notify['tired'] > notify_cooldown:
                        self.notify_callback('Tiredness detected', 'You look tired — consider a short break or a focused breath.') 
                        last_notify['tired'] = now

                if self.yawn_frames / fps >= 1.1:  # yawn detected
                    if now - last_notify['tired'] > notify_cooldown:
                        self.notify_callback('Yawning detected', 'You yawned — maybe stretch or take a short walk.') 
                        last_notify['tired'] = now

                if self.smile_hold / fps >= 1.0:
                    if now - last_notify['happy'] > notify_cooldown:
                        self.notify_callback('Nice smile 😄', 'You look happy — keep it up!') 
                        last_notify['happy'] = now

                if self.frown_hold / fps >= 1.0:
                    if now - last_notify['sad'] > notify_cooldown:
                        self.notify_callback('Detected sadness', 'If you need a break, show a peace sign to open relaxation tools.') 
                        last_notify['sad'] = now

            # Hand detection & wave logic
            hands_res = mp_hands_detector.process(img)
            if hands_res.multi_hand_landmarks:
                hand = hands_res.multi_hand_landmarks[0]
                cx, cy = hand_centroid(hand)
                tnow = time.time()
                # append (t, x)
                self.hand_positions.append((tnow, cx))
                # prune
                while self.hand_positions and (tnow - self.hand_positions[0][0]) > self.wave_count_window:
                    self.hand_positions.popleft()
                # detect directional zero-crossings to count waves
                xs = [x for (_,x) in self.hand_positions]
                # count sign changes of successive diffs
                diffs = np.diff(xs)
                sign_changes = np.sum(np.sign(diffs[:-1]) * np.sign(diffs[1:]) < 0)  # approximates oscillations
                # If oscillations high enough within window, trigger
                if sign_changes >= (self.required_waves - 1):
                    if time.time() - last_notify['wave'] > 6:
                        # wave trigger detected
                        self.notify_callback('Assistant Summon', 'Wave detected — opening assistant.')
                        last_notify['wave'] = time.time()
                        # reset positions to avoid repeated triggers
                        self.hand_positions.clear()
                        # post a GUI action (we use notify_callback to pass special commands)
                        self.notify_callback('__ACTION__OPEN_CHAT__','')
                # check for thumbs up / peace sign gestures (post-timer mode)
                # convert Mediapipe hand landmarks to a small wrapper with .landmark list
                # we detect thumb/peace heuristics
                # finger detection helper expects landmark-like objects; we can reuse is_thumbs_up/is_peace_sign
                if hands_res.multi_hand_landmarks:
                    if is_thumbs_up(hand):
                        # thumbs up
                        if self.post_timer_mode:
                            self.notify_callback('__ACTION__THUMBS_UP__','')
                            # once consumed, leave post_timer_mode
                            self.post_timer_mode = False
                    if is_peace_sign(hand):
                        if self.post_timer_mode:
                            self.notify_callback('__ACTION__PEACE__','')
                            self.post_timer_mode = False

            else:
                # no hand
                pass

            # tiny sleep to reduce CPU
            time.sleep(0.02)

        # closing
        cap.release()
        mp_face_mesh.close()
        mp_hands_detector.close()

# -------------------------
# UI and App orchestration
# -------------------------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_NAME)
        self.config = load_config()
        # default UI values
        self.config.setdefault('last_timer_minutes', 60)
        self.config.setdefault('sensitivity','Medium')
        self.config.setdefault('notif_tired', True)
        self.config.setdefault('notif_happy', True)
        self.config.setdefault('notif_sad', True)
        self.config.setdefault('notif_wave', True)

        # Stop event for thread
        self.stop_event = Event()
        self.detector = None

        self.create_ui()
        self.create_tray_icon()

    def create_ui(self):
        frm = ttk.Frame(self.root, padding=12)
        frm.pack(fill='both', expand=True)

        # random cheerful quote
        quote = tk.Label(frm, text=self.random_quote(), font=('Inter', 14), wraplength=520, justify='center')
        quote.pack(pady=6)

        # timer entry + presets
        row = ttk.Frame(frm)
        row.pack(fill='x', pady=8)
        ttk.Label(row, text="Focus Timer (minutes):").pack(side='left')
        self.timer_var = tk.IntVar(value=self.config.get('last_timer_minutes', 60))
        self.timer_entry = ttk.Entry(row, textvariable=self.timer_var, width=8)
        self.timer_entry.pack(side='left', padx=6)
        ttk.Button(row, text="1 Hour", command=lambda: self.timer_var.set(60)).pack(side='left', padx=4)
        self.use_prev_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="Use previous timer", variable=self.use_prev_var).pack(side='left', padx=8)

        # sensitivity and toggles
        opts = ttk.Frame(frm); opts.pack(fill='x', pady=6)
        ttk.Label(opts, text="Notification Sensitivity:").pack(side='left')
        self.sens_var = tk.StringVar(value=self.config.get('sensitivity','Medium'))
        ttk.OptionMenu(opts, self.sens_var, self.sens_var.get(), 'Low','Medium','High').pack(side='left', padx=6)

        # toggles for specific notifications
        toggles = ttk.Frame(frm); toggles.pack(fill='x', pady=6)
        self.tired_var = tk.BooleanVar(value=self.config.get('notif_tired', True))
        self.happy_var = tk.BooleanVar(value=self.config.get('notif_happy', True))
        self.sad_var = tk.BooleanVar(value=self.config.get('notif_sad', True))
        self.wave_var = tk.BooleanVar(value=self.config.get('notif_wave', True))
        ttk.Checkbutton(toggles, text="Tiredness", variable=self.tired_var).pack(side='left', padx=6)
        ttk.Checkbutton(toggles, text="Happiness", variable=self.happy_var).pack(side='left', padx=6)
        ttk.Checkbutton(toggles, text="Sadness", variable=self.sad_var).pack(side='left', padx=6)
        ttk.Checkbutton(toggles, text="Hand Wave", variable=self.wave_var).pack(side='left', padx=6)

        # start button
        start_btn = ttk.Button(frm, text="Start", command=self.start_session)
        start_btn.pack(pady=12)

        # small status
        self.status_lbl = ttk.Label(frm, text="Idle", foreground='#9aa3a6')
        self.status_lbl.pack()

        # ensure root close handling
        self.root.protocol("WM_DELETE_WINDOW", self.on_quit)

    def random_quote(self):
        quotes = [
            "Small steps forward — that's progress 🌱",
            "Breathe. Focus. Repeat. ✨",
            "One focused minute is better than ten distracted ones.",
            "You're doing fine — keep the rhythm.",
            "Take a breath, then a step.",
        ]
        import random
        return random.choice(quotes)

    def get_config_snapshot(self):
        # return runtime config for detector
        return {
            'sensitivity': self.sens_var.get(),
            'notif_tired': bool(self.tired_var.get()),
            'notif_happy': bool(self.happy_var.get()),
            'notif_sad': bool(self.sad_var.get()),
            'notif_wave': bool(self.wave_var.get()),
        }

    def notify_callback(self, title, msg):
        # central place detector calls to push notifications / actions
        # special commands are strings beginning with '__ACTION__'
        if title.startswith('__ACTION__'):
            if title == '__ACTION__OPEN_CHAT__':
                self.open_chat_window()
            elif title == '__ACTION__THUMBS_UP__':
                self._on_thumbs_up()
            elif title == '__ACTION__PEACE__':
                self._on_peace()
            return

        # check toggles
        if 'Tired' in title and not self.tired_var.get(): return
        if 'smile' in title.lower() and not self.happy_var.get(): return
        if 'sad' in title.lower() and not self.sad_var.get(): return
        if 'Wave' in title and not self.wave_var.get(): return

        notify(title, msg)
        print("Notify:", title, msg)

    def start_session(self):
        # persist settings
        minutes = int(self.timer_var.get()) if not self.use_prev_var.get() else int(self.config.get('last_timer_minutes', 60))
        self.config['last_timer_minutes'] = minutes
        self.config['sensitivity'] = self.sens_var.get()
        self.config['notif_tired'] = bool(self.tired_var.get())
        self.config['notif_happy'] = bool(self.happy_var.get())
        self.config['notif_sad'] = bool(self.sad_var.get())
        self.config['notif_wave'] = bool(self.wave_var.get())
        save_config(self.config)

        # hide main window and minimize to tray
        self.root.withdraw()
        self.status_lbl.config(text="Running — webcam active")
        # start detector thread
        self.stop_event.clear()
        self.detector = Detector(self.stop_event, self.notify_callback, self.get_config_snapshot)
        self.detector.start()

        # start focus timer (non-blocking)
        Thread(target=self._run_timer, args=(minutes*60,), daemon=True).start()

    def _run_timer(self, secs):
        # timer loop
        t0 = time.time()
        remaining = secs
        while remaining > 0 and not self.stop_event.is_set():
            time.sleep(1)
            remaining = secs - (time.time() - t0)
        if self.stop_event.is_set():
            return
        # timer complete actions
        play_chime()
        notify("Focus session complete", "Show ✌️ for relaxation games, or 👍 to add 30 minutes.")
        # enable post-timer gesture listening for 30 seconds
        if self.detector:
            self.detector.post_timer_mode = True
            self.detector.post_timer_start = time.time()
            # give a 30s window
            Thread(target=self._post_timer_window, daemon=True).start()

    def _post_timer_window(self):
        # 30s window for gestures
        start = time.time()
        while time.time() - start < 30 and not self.stop_event.is_set():
            time.sleep(0.5)
        if self.detector:
            self.detector.post_timer_mode = False

    def _on_thumbs_up(self):
        # extend session by 30 min
        notify("Session extended", "Adding 30 minutes to your focus session.")
        # we create a new timer thread of 30 minutes
        Thread(target=self._run_timer, args=(30*60,), daemon=True).start()

    def _on_peace(self):
        # open local games HTML
        try:
            path = Path(GAMES_HTML).resolve().as_uri()
            webbrowser.open(path)
            notify("Relaxation", "Opening relaxation games.")
        except Exception as e:
            notify("Open failed", f"Could not open {GAMES_HTML}: {e}")

    def open_chat_window(self):
        # create a chat window (copilot style) — placeholder for Gemini integration
        win = tk.Toplevel(self.root)
        win.title("Calm Copilot")
        win.geometry("600x480")
        win.configure(bg="#0b0b0c")
        # simple dark UI
        frame = ttk.Frame(win, padding=10)
        frame.pack(fill='both', expand=True)
        chat_log = tk.Text(frame, bg="#0b0b12", fg="#e6eef6", insertbackground='white', wrap='word')
        chat_log.pack(fill='both', expand=True)
        entry = ttk.Entry(frame)
        entry.pack(fill='x', pady=6)
        def send_msg(*_):
            q = entry.get().strip()
            if not q: return
            chat_log.insert('end', "You: " + q + "\\n")
            entry.delete(0,'end')
            # call Gemini (placeholder)
            chat_log.insert('end', "Assistant: Thinking...\\n")
            # perform async call so UI not blocked
            Thread(target=self._call_gemini, args=(q, chat_log), daemon=True).start()
        entry.bind('<Return>', send_msg)
        ttk.Button(frame, text="Send", command=send_msg).pack()

    def _call_gemini(self, prompt, chat_log_widget):
        """
        Placeholder: replace this with a proper call to Google Gemini's API.
        The API details and endpoint shape can change — consult official docs.
        Put API key in .env as GEMINI_API_KEY

        Example pseudocode (do NOT include your key here):
            api_key = os.getenv('GEMINI_API_KEY')
            headers = { 'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json' }
            payload = { 'prompt': prompt, 'max_output_tokens': 512, ... }
            r = requests.post(API_ENDPOINT, headers=headers, json=payload)
            text = r.json()['...']
        """
        api_key = os.getenv('GEMINI_API_KEY')
        # For now we simulate a fast, encouraging reply
        time.sleep(0.8)
        reply = "Nice work — short and sweet: keep going  — try 25 min blocks, then a 5 min break."
        # update chat log on main thread
        def put_reply():
            chat_log_widget.insert('end', "Assistant: " + reply + "\\n")
            chat_log_widget.see('end')
        self.root.after(0, put_reply)

    def create_tray_icon(self):
        # create a tiny icon for tray (PIL Image)
        img = Image.new('RGB', (64,64), color=(10,10,10))
        d = ImageDraw.Draw(img)
        d.ellipse((8,8,56,56), fill=(15,70,60))
        menu = pystray.Menu(
            pystray.MenuItem('Show', lambda: self.root.after(0, self.show_window)),
            pystray.MenuItem('Quit', lambda : self.root.after(0, self.on_quit))
        )
        self.tray_icon = pystray.Icon("calmlab", img, "CalmLab", menu)

        # run tray in background thread
        t = Thread(target=self.tray_icon.run, daemon=True)
        t.start()

    def show_window(self):
        self.root.deiconify()
        self.root.lift()

    def on_quit(self):
        if messagebox.askokcancel("Quit", "Close CalmLab?"):
            # stop detector and tray
            self.stop_event.set()
            try:
                self.tray_icon.stop()
            except:
                pass
            self.root.destroy()

# -------------------------
# Entrypoint
# -------------------------
def main():
    root = tk.Tk()
    app = App(root)
    root.mainloop()

if __name__ == '__main__':
    main()
