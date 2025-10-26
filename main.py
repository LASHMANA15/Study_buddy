# -*- coding: utf-8 -*-
"""
Intelligent Wellness Assistant (Final Version)
An advanced, AI-powered study coach using high-precision computer vision to provide
non-intrusive support, boost focus, and enhance the study experience.
This version uses external HTML files for chatbot and games and features a new gesture system.
"""

# ==============================================================================
# 1. IMPORTS
# ==============================================================================
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import random
import json
import math
import os
import webbrowser
import logging
import csv
from datetime import datetime

try:
    import cv2
    import mediapipe as mp
    from plyer import notification
    from PIL import Image, ImageDraw
    from pystray import MenuItem as item, Icon as icon
except ImportError as e:
    missing_lib = str(e).split("'")[1]
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "Missing Library",
        f"A required library '{missing_lib}' is not installed.\n\n"
        f"Please install it by running:\n"
        f"pip install {missing_lib}"
    )
    root.destroy()
    exit()

# ==============================================================================
# 2. CONFIGURATION AND CONSTANTS
# ==============================================================================
CONFIG_FILE = "wellness_config.json"
LOG_FILE = "wellness_log.txt"
STUDY_CSV_FILE = "study_log.csv"

# --- High-Precision Detection Constants ---
THRESHOLDS = {
    "EAR_TIRED": 0.24, "EAR_SLEEP": 0.21,
    "SMILE_SCORE": 0.6, "SAD_SCORE": -0.1,
}
FRAME_COUNTERS = {
    "TIRED": 40, "SLEEP": 180, "SMILE": 30, "SAD": 40
}
# --- Gesture Control Constants ---
GESTURE_HOLD_TIMES = { "CLOSED_FIST": 2.0 }
WAVE_COUNT_TRIGGER = 5
WAVE_TIME_WINDOW = 5  # seconds
NOTIFICATION_COOLDOWN = 30  # seconds

# ==============================================================================
# 3. HELPER FUNCTIONS
# ==============================================================================
def setup_logging():
    """Configures logging to a file and the console."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - [%(threadName)s] - %(message)s',
        filename=LOG_FILE,
        filemode='w'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logging.getLogger('').addHandler(console)

def create_icon_image():
    """Generates a Pillow image for the system tray icon."""
    width, height, color1, color2 = 64, 64, (34, 139, 34), (255, 255, 255) # Forest Green
    image = Image.new('RGB', (width, height), color1)
    dc = ImageDraw.Draw(image)
    dc.line((16, 48, 32, 20, 48, 48), fill=color2, width=6) # Abstract "W" for Wellness
    return image
    
def log_study_session(duration_minutes):
    """Logs a completed study session to a CSV file."""
    header = ["timestamp", "duration_minutes"]
    file_exists = os.path.isfile(STUDY_CSV_FILE)
    try:
        with open(STUDY_CSV_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(header)
            writer.writerow([datetime.now().isoformat(), round(duration_minutes, 2)])
        logging.info(f"Logged study session of {duration_minutes:.2f} minutes.")
    except IOError as e:
        logging.error(f"Failed to write to study log: {e}")

# ==============================================================================
# 4. MAIN APPLICATION UI CLASS
# ==============================================================================
class WellnessApp:
    """The main class for the Wellness Assistant application UI."""
    def __init__(self, root):
        self.root = root
        self.detection_engine = None
        self.tray_icon = None
        self.settings = self._load_settings()
        self.root.title("Intelligent Wellness Assistant")
        self.root.geometry("450x400")
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        self._setup_widgets()

    def _setup_widgets(self):
        main_frame = ttk.Frame(self.root, padding="20"); main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(
            main_frame, text="Your intelligent study coach.",
            wraplength=400, justify=tk.CENTER, font=("Segoe UI", 12, "bold")
        ).pack(pady=(0, 10))
        
        ttk.Label(
            main_frame, text=random.choice([
                "The secret of getting ahead is getting started.",
                "Believe you can and you're halfway there.",
                "The expert in anything was once a beginner."
            ]), wraplength=400, justify=tk.CENTER, font=("Segoe UI", 10, "italic")
        ).pack(pady=(0, 20))
        
        timer_frame = ttk.LabelFrame(main_frame, text="Set Your Focus Timer (minutes)", padding="10")
        timer_frame.pack(fill=tk.X, pady=10)
        self.timer_var = tk.StringVar(value=str(self.settings["last_timer_minutes"]))
        self.timer_entry = ttk.Entry(timer_frame, textvariable=self.timer_var, width=10)
        self.timer_entry.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        
        self.start_button = ttk.Button(main_frame, text="Start Monitoring", command=self.start_detection)
        self.start_button.pack(pady=20, ipady=10, fill=tk.X)

    def start_detection(self):
        try:
            timer_minutes = int(self.timer_var.get())
            if timer_minutes <= 0: raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Input", "Timer must be a positive number.")
            return
        
        self.settings["last_timer_minutes"] = timer_minutes
        self._save_settings()
        
        self.root.withdraw()
        self.detection_engine = DetectionEngine(self)
        self.detection_engine.start()
        
        threading.Thread(target=self._setup_tray_icon, daemon=True).start()

    def send_notification(self, title, message):
        try:
            notification.notify(title=title, message=message, app_name="Wellness Assistant", timeout=10)
        except Exception as e:
            logging.error(f"Failed to send notification: {e}")
            
    def _on_closing(self, force=False):
        if force or messagebox.askokcancel("Quit", "Are you sure you want to stop the Wellness Assistant?"):
            logging.info("Application shutting down.")
            if self.detection_engine: self.detection_engine.stop()
            if self.tray_icon: self.tray_icon.stop()
            self.root.destroy()

    def _load_settings(self):
        defaults = {"last_timer_minutes": 25}
        try:
            with open(CONFIG_FILE, 'r') as f:
                config = json.load(f)
            defaults.update(config)
            return defaults
        except (FileNotFoundError, json.JSONDecodeError):
            return defaults

    def _save_settings(self):
        with open(CONFIG_FILE, 'w') as f:
            json.dump(self.settings, f, indent=4)

    def _setup_tray_icon(self):
        image = create_icon_image()
        menu = (item('Show', self._show_window), item('Quit', lambda: self._on_closing(True)))
        self.tray_icon = icon("WellnessAssistant", image, "Wellness Assistant", menu)
        logging.info("System tray icon running.")
        self.tray_icon.run()

    def _show_window(self):
        self.root.after(0, self.root.deiconify)

# ==============================================================================
# 5. DETECTION ENGINE CLASS (The Core Logic)
# ==============================================================================
class DetectionEngine:
    """Handles all computer vision processing in a separate background thread."""
    def __init__(self, app_controller):
        self.app = app_controller
        self.running = False
        self.thread = None
        self.start_time = time.time()
        self.last_notification_time = 0
        self.gesture_start_time = {"CLOSED_FIST": 0}
        self.wave_timestamps = []
        self.counters = {k: 0 for k in FRAME_COUNTERS}
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._detection_loop, name="DetectionThread", daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _detection_loop(self):
        cap = cv2.VideoCapture(0)
        logging.info("Detection thread started.")
        
        while self.running:
            success, frame = cap.read()
            if not success: continue
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            results_face = self.face_mesh.process(rgb_frame)
            results_hands = self.hands.process(rgb_frame)
            
            if results_face.multi_face_landmarks:
                self._process_face(results_face.multi_face_landmarks[0], frame.shape[:2])
            
            if results_hands.multi_hand_landmarks:
                self._process_hands(results_hands.multi_hand_landmarks)

            time.sleep(0.05)
            
        cap.release()
        logging.info("Detection thread stopped.")

    def _process_face(self, face_landmarks, frame_shape):
        """Analyzes face landmarks to detect emotions and states."""
        landmarks = face_landmarks.landmark
        h, w = frame_shape
        
        avg_ear = self._calculate_ear(landmarks, w, h)
        smile_score = self._calculate_smile_score(landmarks)
        
        self.counters['SLEEP'] = self.counters['SLEEP'] + 1 if avg_ear < THRESHOLDS["EAR_SLEEP"] else 0
        self.counters['TIRED'] = self.counters['TIRED'] + 1 if avg_ear < THRESHOLDS["EAR_TIRED"] else 0
        self.counters['SMILE'] = self.counters['SMILE'] + 1 if smile_score > THRESHOLDS["SMILE_SCORE"] else 0
        
        current_time = time.time()
        if current_time - self.last_notification_time > NOTIFICATION_COOLDOWN:
            if self.counters['SLEEP'] > FRAME_COUNTERS['SLEEP']:
                self.app.send_notification("😴 Sleep Detected", "You seem to have dozed off. A quick walk can help re-energize you!")
                self.counters.update({"SLEEP": 0, "TIRED": 0}); self.last_notification_time = current_time
            elif self.counters['TIRED'] > FRAME_COUNTERS['TIRED']:
                self.app.send_notification("Tiredness Detected", "Your eyes look heavy. Remember to blink and take a short stretch break!")
                self.counters.update({"TIRED": 0}); self.last_notification_time = current_time
            elif self.counters['SMILE'] > FRAME_COUNTERS['SMILE']:
                self.app.send_notification("😄 Happiness Detected!", "That's a great smile! Keep up the positive energy.")
                self.counters['SMILE'] = 0; self.last_notification_time = current_time
    
    def _process_hands(self, hand_landmarks_list):
        """Analyzes hand landmarks for intentional gestures."""
        is_waving, is_fist, is_thumbs_up = False, False, False
        
        for hand_landmarks in hand_landmarks_list:
            if self._is_waving(hand_landmarks): is_waving = True
            if self._is_closed_fist(hand_landmarks): is_fist = True
            if self._is_thumbs_up(hand_landmarks): is_thumbs_up = True
            
        current_time = time.time()
        
        # --- High-Precision Waving Gesture for Chatbot ---
        if is_waving:
            # Add a timestamp for the wave, but only if the last wave was a short time ago, to register a "new" wave
            if not self.wave_timestamps or current_time - self.wave_timestamps[-1] > 0.5:
                self.wave_timestamps.append(current_time)
        
        # Keep only waves within the time window
        self.wave_timestamps = [t for t in self.wave_timestamps if current_time - t < WAVE_TIME_WINDOW]
        
        if len(self.wave_timestamps) >= WAVE_COUNT_TRIGGER:
            logging.info("Multi-wave gesture recognized! Opening chatbot.")
            webbrowser.open('chatbot.html')
            self.wave_timestamps = [] # Reset after triggering
            time.sleep(3) # Add a small delay to prevent immediate re-triggering

        # --- Closed Fist Gesture for Games ---
        if is_fist and len(hand_landmarks_list) == 1:
            if self.gesture_start_time["CLOSED_FIST"] == 0:
                self.gesture_start_time["CLOSED_FIST"] = current_time
            elif current_time - self.gesture_start_time["CLOSED_FIST"] > GESTURE_HOLD_TIMES["CLOSED_FIST"]:
                logging.info("Closed fist gesture held! Opening games.")
                webbrowser.open('games.html')
                self.gesture_start_time["CLOSED_FIST"] = 0 # Reset
                time.sleep(3)
        else:
            self.gesture_start_time["CLOSED_FIST"] = 0 # Reset if gesture is broken

        # --- Thumbs Up for Study Time ---
        if is_thumbs_up and len(hand_landmarks_list) == 1:
            elapsed_seconds = time.time() - self.start_time
            minutes, seconds = divmod(elapsed_seconds, 60)
            log_study_session(elapsed_seconds / 60) # Log the session
            self.app.send_notification("Study Time Check!", f"Great work! You've been focused for {int(minutes)} minutes and {int(seconds)} seconds.")
            time.sleep(3) # Cooldown
            
    # --- Landmark Calculation & Gesture Helpers ---
    def _calculate_ear(self, landmarks, w, h):
        left_eye_indices = [362, 385, 387, 263, 373, 380]; right_eye_indices = [33, 160, 158, 133, 153, 144]
        def get_ear_for_eye(eye_indices):
            coords = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
            p2_p6 = math.hypot(coords[1][0]-coords[5][0], coords[1][1]-coords[5][1])
            p3_p5 = math.hypot(coords[2][0]-coords[4][0], coords[2][1]-coords[4][1])
            p1_p4 = math.hypot(coords[0][0]-coords[3][0], coords[0][1]-coords[3][1])
            return (p2_p6 + p3_p5) / (2.0 * p1_p4) if p1_p4 != 0 else 0
        return (get_ear_for_eye(left_eye_indices) + get_ear_for_eye(right_eye_indices)) / 2.0
        
    def _calculate_smile_score(self, landmarks):
        lip_corner_l = landmarks[61]; lip_corner_r = landmarks[291]
        mouth_center_y = (landmarks[13].y + landmarks[14].y) / 2
        return (mouth_center_y - lip_corner_l.y) + (mouth_center_y - lip_corner_r.y)

    def _is_waving(self, hand_landmarks):
        wrist = hand_landmarks.landmark[0]
        fingertips = [hand_landmarks.landmark[i] for i in [8, 12, 16, 20]]
        return all(tip.y < wrist.y for tip in fingertips)

    def _is_closed_fist(self, hand_landmarks):
        wrist = hand_landmarks.landmark[0]
        # Check if fingertips are closer to the wrist than the middle knuckles
        knuckle_dist_sum = sum(math.hypot(hand_landmarks.landmark[i].x - wrist.x, hand_landmarks.landmark[i].y - wrist.y) for i in [5, 9, 13, 17])
        tip_dist_sum = sum(math.hypot(hand_landmarks.landmark[i].x - wrist.x, hand_landmarks.landmark[i].y - wrist.y) for i in [8, 12, 16, 20])
        return tip_dist_sum < knuckle_dist_sum

    def _is_thumbs_up(self, hand_landmarks):
        thumb_tip = hand_landmarks.landmark[4]
        index_pip = hand_landmarks.landmark[6] # Proximal joint of index finger
        pinky_mcp = hand_landmarks.landmark[17] # Base of pinky
        # Check if thumb is up and above other finger joints
        return thumb_tip.y < index_pip.y and thumb_tip.y < pinky_mcp.y

# ==============================================================================
# 6. APPLICATION ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    setup_logging()
    logging.info("Application starting...")
    main_root = tk.Tk()
    app = WellnessApp(main_root)
    main_root.mainloop()
    logging.info("Application closed.")

3