# -*- coding: utf-8 -*-
"""
Advanced Wellness Assistant
An intelligent study coach that uses computer vision to monitor user wellness
and provide real-time, non-intrusive support to enhance focus and reduce fatigue.
"""

# ==============================================================================
# 1. IMPORTS
# ==============================================================================
# --- Standard Library Imports ---
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import time
import random
import json
import math
import os
import webbrowser
import logging
from queue import Queue

# --- Third-Party Library Imports ---
# Make sure to install these libraries using pip
# pip install opencv-python mediapipe pillow pystray plyer google-generativeai python-dotenv
try:
    import cv2
    import mediapipe as mp
    from plyer import notification
    from PIL import Image, ImageDraw
    from pystray import MenuItem as item, Icon as icon
    import google.generativeai as genai
    from dotenv import load_dotenv
except ImportError as e:
    # If a library is missing, show a user-friendly error and exit.
    missing_lib = str(e).split("'")[1]
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "Missing Library",
        f"The required library '{missing_lib}' is not installed.\n\n"
        f"Please install it by running:\n"
        f"pip install {missing_lib}"
    )
    root.destroy()
    exit()

# ==============================================================================
# 2. CONFIGURATION AND CONSTANTS
# ==============================================================================
# --- File and Logging Configuration ---
CONFIG_FILE = "wellness_config.json"
LOG_FILE = "wellness_log.txt"

# --- API Key Configuration ---
load_dotenv()
API_KEY = os.getenv("API_KEY")

# --- AI Model Configuration ---
if API_KEY:
    try:
        genai.configure(api_key=API_KEY)
        print("Google AI API configured successfully.")
    except Exception as e:
        print(f"WARNING: Could not configure Google AI. Error: {e}")
        API_KEY = None
else:
    print("WARNING: API_KEY not found in .env file. AI features will be disabled.")

# --- UI Constants ---
CHEERFUL_QUOTES = [
    "The secret of getting ahead is getting started.",
    "Believe you can and you're halfway there.",
    "The only way to do great work is to love what you do.",
    "Your limitation—it's only your imagination.",
    "Push yourself, because no one else is going to do it for you.",
    "Success is not final, failure is not fatal: it is the courage to continue that counts.",
    "The expert in anything was once a beginner.",
    "The future belongs to those who believe in the beauty of their dreams.",
    "Don’t watch the clock; do what it does. Keep going.",
    "It does not matter how slowly you go as long as you do not stop.",
    "Study hard, for the well is deep, and our brains are shallow.",
    "A little progress each day adds up to big results.",
    "The beautiful thing about learning is that nobody can take it away from you."
]

# --- Detection Constants (Tunable Sensitivity) ---
# These thresholds determine how sensitive the detection is.
# EAR: Eye Aspect Ratio. Lower means eyes are more closed.
# MAR: Mouth Aspect Ratio. Higher means mouth is more open (yawn).
# SMILE: A positive value derived from lip corner positions.
# SAD: A negative value derived from lip corner positions.
# CONSEC_FRAMES: How many consecutive frames a state must be held to trigger a notification.
THRESHOLDS = {
    "medium": {
        "EAR_THRESHOLD": 0.23, "EAR_CONSEC_FRAMES": 40,
        "YAWN_MAR_THRESHOLD": 0.7, "YAWN_CONSEC_FRAMES": 25,
        "SMILE_THRESHOLD": 0.5, "SMILE_CONSEC_FRAMES": 30,
        "SAD_THRESHOLD": 0.1, "SAD_CONSEC_FRAMES": 40
    },
    "low": {  # Less sensitive, fewer notifications
        "EAR_THRESHOLD": 0.21, "EAR_CONSEC_FRAMES": 70,
        "YAWN_MAR_THRESHOLD": 0.8, "YAWN_CONSEC_FRAMES": 35,
        "SMILE_THRESHOLD": 0.6, "SMILE_CONSEC_FRAMES": 40,
        "SAD_THRESHOLD": 0.08, "SAD_CONSEC_FRAMES": 50
    },
    "high": {  # More sensitive, more notifications
        "EAR_THRESHOLD": 0.25, "EAR_CONSEC_FRAMES": 25,
        "YAWN_MAR_THRESHOLD": 0.65, "YAWN_CONSEC_FRAMES": 20,
        "SMILE_THRESHOLD": 0.4, "SMILE_CONSEC_FRAMES": 20,
        "SAD_THRESHOLD": 0.12, "SAD_CONSEC_FRAMES": 30
    }
}
# --- Gesture Control Constants ---
HAND_WAVE_COUNT = 5  # Number of waves required
HAND_WAVE_WINDOW = 5  # In seconds

# --- Notification Cooldowns ---
GLOBAL_NOTIFICATION_COOLDOWN = 30  # seconds
DRESS_COMPLIMENT_DELAY = 15 # seconds

# ==============================================================================
# 3. HELPER FUNCTIONS AND CLASSES
# ==============================================================================

def setup_logging():
    """Configures the application's logging system."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename=LOG_FILE,
        filemode='a'
    )
    # Also log to console
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

def create_icon_image():
    """Generates a Pillow image for the system tray icon."""
    width, height = 64, 64
    color1, color2 = (70, 130, 180), (255, 255, 255)  # Blue and white
    image = Image.new('RGB', (width, height), color1)
    dc = ImageDraw.Draw(image)
    # A simple, abstract "wellness" icon (e.g., a smiling face)
    dc.arc((10, 15, 54, 50), 45, 135, fill=color2, width=6)
    dc.point((22, 28), fill=color2)
    dc.point((42, 28), fill=color2)
    return image

# ==============================================================================
# 4. AI CHATBOT WINDOW (ChatGPT-style UI)
# ==============================================================================
class ChatWindow(tk.Toplevel):
    """A Toplevel window for the AI chatbot, styled like ChatGPT."""

    def __init__(self, master):
        """Initializes the chatbot window."""
        super().__init__(master)
        self.title("AI Study Buddy")
        self.geometry("450x600")
        self.configure(bg="#343541")
        self.attributes('-topmost', True)  # Keep the window on top

        self.model = None
        self.is_api_configured = bool(API_KEY)
        if self.is_api_configured:
            try:
                self.model = genai.GenerativeModel('gemini-pro')
            except Exception as e:
                logging.error(f"Failed to initialize Gemini Pro model: {e}")
                self.is_api_configured = False

        self._setup_widgets()
        if not self.is_api_configured:
            self._display_message("AI Buddy: API key not configured or invalid. Please check your .env file.\n")

    def _setup_widgets(self):
        """Creates and places all the widgets in the chat window."""
        # Chat history display
        self.chat_history = scrolledtext.ScrolledText(
            self, state='disabled', wrap=tk.WORD, bg="#343541", fg="white",
            font=("Segoe UI", 11), bd=0, relief=tk.FLAT, padx=10, pady=10
        )
        self.chat_history.pack(expand=True, fill=tk.BOTH)

        # User input area
        input_frame = tk.Frame(self, bg="#40414f", pady=10, padx=10)
        input_frame.pack(fill=tk.X)

        self.user_input = tk.Entry(
            input_frame, bg="#40414f", fg="white", font=("Segoe UI", 11),
            insertbackground="white", bd=0, relief=tk.FLAT
        )
        self.user_input.pack(side=tk.LEFT, expand=True, fill=tk.X, ipady=5)
        self.user_input.bind("<Return>", self._send_message_event)

        self.send_button = tk.Button(
            input_frame, text="➤", bg="#343541", fg="white", bd=0,
            command=self._send_message_event, font=("Segoe UI", 12, "bold")
        )
        self.send_button.pack(side=tk.RIGHT, padx=5)

    def _display_message(self, message, sender="bot"):
        """Displays a message in the chat history."""
        self.chat_history.config(state='normal')
        if sender == "user":
            self.chat_history.insert(tk.END, f"You: {message}\n\n")
        else:
            self.chat_history.insert(tk.END, f"AI Buddy: {message}\n\n")
        self.chat_history.config(state='disabled')
        self.chat_history.yview(tk.END)  # Auto-scroll to the bottom

    def _send_message_event(self, event=None):
        """Handles the send message event from button click or Enter key."""
        if not self.is_api_configured:
            messagebox.showerror("API Error", "Google AI API key not found or invalid.")
            return

        question = self.user_input.get().strip()
        if not question:
            return

        self._display_message(question, sender="user")
        self.user_input.delete(0, tk.END)
        self.send_button.config(state=tk.DISABLED)

        # Run AI response in a separate thread to keep UI responsive
        threading.Thread(target=self._get_ai_response, args=(question,)).start()

    def _get_ai_response(self, question):
        """Fetches a response from the Gemini AI and displays it."""
        self._display_message("Thinking...")
        try:
            prompt = (
                "You are Blendy, a cheerful and happy AI study buddy. Your goal is to keep the user motivated. "
                "Keep your answers short, precise, and encouraging. A student asked: "
                f"{question}"
            )
            response = self.model.generate_content(prompt)
            
            # --- IMPROVED ERROR HANDLING ---
            # Check if the response was blocked by safety filters
            if response.prompt_feedback.block_reason:
                error_message = f"Sorry, my response was blocked. Reason: {response.prompt_feedback.block_reason.name}"
                self._display_message(error_message)
                logging.warning(f"AI response blocked. Reason: {response.prompt_feedback.block_reason.name}")
            else:
                self._display_message(response.text)
        except Exception as e:
            logging.error(f"AI response error: {e}")
            # Provide a more specific error for authentication issues
            if "API_KEY_INVALID" in str(e):
                 self._display_message(f"Authentication Error: Your API Key is invalid. Please check your .env file.")
            else:
                self._display_message(f"Sorry, an error occurred while connecting to the AI service.")
        finally:
            self.send_button.config(state=tk.NORMAL)


# ==============================================================================
# 5. MAIN APPLICATION CLASS
# ==============================================================================
class WellnessApp:
    """The main class for the Wellness Assistant application."""

    def __init__(self, root):
        """Initializes the main application window and variables."""
        self.root = root
        self.detection_thread = None
        self.app_running = threading.Event()
        self.start_time = 0
        self.total_study_duration = 0
        self.timer_completed_flag = False
        self.chat_window = None
        self.tray_icon = None
        self.notification_queue = Queue() # Thread-safe communication

        self.settings = self._load_settings()

        self.root.title("Wellness Assistant")
        self.root.geometry("450x550")
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)

        self._setup_ui_style()
        self._setup_widgets()

    # --- UI Setup Methods ---
    def _setup_ui_style(self):
        """Configures the visual style of the Tkinter widgets."""
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TLabel", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10))
        style.configure("TCheckbutton", font=("Segoe UI", 10))
        style.configure("TRadiobutton", font=("Segoe UI", 10))
        style.configure("Accent.TButton", font=("Segoe UI", 12, "bold"))

    def _setup_widgets(self):
        """Creates and arranges all widgets in the main window."""
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        self._create_header(main_frame)
        self._create_timer_widgets(main_frame)
        self._create_sensitivity_widgets(main_frame)
        self._create_notification_toggles(main_frame)
        self._create_start_button(main_frame)

    def _create_header(self, parent):
        """Creates the header with the cheerful quote."""
        ttk.Label(
            parent, text=random.choice(CHEERFUL_QUOTES),
            wraplength=400, justify=tk.CENTER, font=("Segoe UI", 10, "italic")
        ).pack(pady=(0, 20))

    def _create_timer_widgets(self, parent):
        """Creates the widgets for the focus timer setup."""
        frame = ttk.LabelFrame(parent, text="Focus Timer (in minutes)", padding="10")
        frame.pack(fill=tk.X, pady=10)
        self.timer_var = tk.StringVar(value=str(self.settings["last_timer_minutes"]))
        self.timer_entry = ttk.Entry(frame, textvariable=self.timer_var, width=10)
        self.timer_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(frame, text="1 Hr", command=lambda: self.timer_var.set("60")).pack(side=tk.LEFT, padx=5)
        ttk.Button(frame, text="3 Hrs", command=lambda: self.timer_var.set("180")).pack(side=tk.LEFT, padx=5)
        self.use_previous_var = tk.BooleanVar(value=self.settings.get("use_previous", False))
        ttk.Checkbutton(
            frame, text="Use previous", variable=self.use_previous_var, command=self._toggle_timer_entry
        ).pack(side=tk.RIGHT, padx=5)
        self._toggle_timer_entry()

    def _create_sensitivity_widgets(self, parent):
        """Creates the widgets for sensitivity selection."""
        frame = ttk.LabelFrame(parent, text="Notification Sensitivity", padding="10")
        frame.pack(fill=tk.X, pady=10)
        self.sensitivity_var = tk.StringVar(value=self.settings.get("sensitivity", "medium"))
        ttk.Radiobutton(frame, text="Low", variable=self.sensitivity_var, value="low").pack(side=tk.LEFT, padx=10, expand=True)
        ttk.Radiobutton(frame, text="Medium", variable=self.sensitivity_var, value="medium").pack(side=tk.LEFT, padx=10, expand=True)
        ttk.Radiobutton(frame, text="High", variable=self.sensitivity_var, value="high").pack(side=tk.LEFT, padx=10, expand=True)

    def _create_notification_toggles(self, parent):
        """Creates the checkboxes to enable/disable notifications."""
        frame = ttk.LabelFrame(parent, text="Enable Notifications", padding="10")
        frame.pack(fill=tk.X, pady=10)
        self.notif_vars = {
            "tired": tk.BooleanVar(value=self.settings["notifications"]["tired"]),
            "happy": tk.BooleanVar(value=self.settings["notifications"]["happy"]),
            "sad": tk.BooleanVar(value=self.settings["notifications"]["sad"]),
            "hand_wave": tk.BooleanVar(value=self.settings["notifications"]["hand_wave"]),
            "dress": tk.BooleanVar(value=self.settings["notifications"]["dress"])
        }
        ttk.Checkbutton(frame, text="Tired/Sleep", variable=self.notif_vars["tired"]).grid(row=0, column=0, sticky="w", padx=5, pady=2)
        ttk.Checkbutton(frame, text="Happy/Sad", variable=self.notif_vars["happy"]).grid(row=0, column=1, sticky="w", padx=5, pady=2)
        ttk.Checkbutton(frame, text="Hand Wave", variable=self.notif_vars["hand_wave"]).grid(row=1, column=0, sticky="w", padx=5, pady=2)
        ttk.Checkbutton(frame, text="Outfit Compliment", variable=self.notif_vars["dress"]).grid(row=1, column=1, sticky="w", padx=5, pady=2)

    def _create_start_button(self, parent):
        """Creates the main start button."""
        self.start_button = ttk.Button(
            parent, text="Start Wellness Assistant",
            command=self.start_detection, style="Accent.TButton"
        )
        self.start_button.pack(pady=20, ipady=10, fill=tk.X)

    # --- Application Logic Methods ---
    def start_detection(self):
        """Validates settings, saves them, and starts the background detection thread."""
        try:
            timer_minutes = int(self.timer_var.get())
            if timer_minutes <= 0: raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Input", "Timer must be a positive number.")
            return

        self.settings.update({
            "last_timer_minutes": timer_minutes,
            "use_previous": self.use_previous_var.get(),
            "sensitivity": self.sensitivity_var.get()
        })
        for key in self.notif_vars:
            self.settings["notifications"][key] = self.notif_vars[key].get()

        self._save_settings()
        logging.info("Starting detection with settings: %s", self.settings)

        self.root.withdraw()  # Hide the main window
        self.app_running.set()
        self.start_time = time.time()
        self.total_study_duration = timer_minutes * 60
        self.timer_completed_flag = False

        self.detection_thread = threading.Thread(target=self._detection_logic, daemon=True)
        self.detection_thread.start()

        threading.Thread(target=self._setup_tray_icon, daemon=True).start()

    def _get_dress_compliment(self, frame):
        """Uses Gemini Vision to generate a compliment about the user's attire."""
        if not API_KEY or not self.settings["notifications"]["dress"]:
            return
        logging.info("Requesting dress compliment from AI.")
        try:
            vision_model = genai.GenerativeModel('gemini-pro-vision')
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            prompt = (
                "You are a friendly and positive AI assistant. Look at this person and give them a short, "
                "kind compliment about their clothing, like the color or style. Be respectful and cheerful. "
                "If you cannot clearly see the clothing, just say something nice and encouraging about their focus."
            )
            response = vision_model.generate_content([prompt, pil_img])
            self.send_notification("A Quick Compliment!", response.text)
            logging.info("Dress compliment sent.")
        except Exception as e:
            logging.error(f"Dress compliment AI error: {e}")

    # --- Core Detection Loop (Separate Thread) ---
    def _detection_logic(self):
        """The main loop for capturing webcam frames and running detection models."""
        # Initialize Mediapipe solutions
        cap = cv2.VideoCapture(0)
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)

        # Get thresholds based on the selected sensitivity
        T = THRESHOLDS[self.settings.get("sensitivity", "medium")]

        # State tracking variables
        counters = {"tired": 0, "sleep": 0, "yawn": 0, "smile": 0, "sad": 0}
        last_wave_times = []
        last_notification_time = 0
        dress_compliment_given = False

        logging.info("Detection logic thread started.")
        while self.app_running.is_set():
            success, frame = cap.read()
            if not success:
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1) # Flip for a mirror view
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame for face and hands
            results_face = face_mesh.process(rgb_frame)
            results_hands = hands.process(rgb_frame)

            h, w, _ = frame.shape
            current_time = time.time()

            # --- Timed Events ---
            # Send outfit compliment once, near the beginning of the session
            if not dress_compliment_given and (current_time - self.start_time) > DRESS_COMPLIMENT_DELAY:
                threading.Thread(target=self._get_dress_compliment, args=(frame,)).start()
                dress_compliment_given = True

            # Check for study timer completion
            elapsed_time = current_time - self.start_time
            if not self.timer_completed_flag and elapsed_time >= self.total_study_duration:
                self.root.bell()  # Play system sound
                self.send_notification(
                    "🎉 Session Complete!",
                    "Awesome job! Show a Peace Sign (✌️) to relax with games, or a Thumbs Up (👍) to add 30 more minutes."
                )
                self.timer_completed_flag = True
                logging.info("Study session timer completed.")

            # --- Face Landmark Processing for Emotion/State ---
            if results_face.multi_face_landmarks:
                face_landmarks = results_face.multi_face_landmarks[0].landmark
                
                # Calculate metrics for eyes, mouth, and smile
                avg_ear = self._calculate_ear(face_landmarks, w, h)
                mar = self._calculate_mar(face_landmarks, w, h)
                smile_val = self._calculate_smile(face_landmarks)

                # Update counters based on metrics
                counters["tired"] = counters["tired"] + 1 if avg_ear < T["EAR_THRESHOLD"] else 0
                counters["yawn"] = counters["yawn"] + 1 if mar > T["YAWN_MAR_THRESHOLD"] else 0
                counters["smile"] = counters["smile"] + 1 if smile_val > T["SMILE_THRESHOLD"] else 0
                counters["sad"] = counters["sad"] + 1 if smile_val < -T["SAD_THRESHOLD"] else 0

                # --- Trigger Precise Notifications with Cooldown ---
                if current_time - last_notification_time > GLOBAL_NOTIFICATION_COOLDOWN:
                    if self.settings["notifications"]["tired"] and (counters["tired"] > T["EAR_CONSEC_FRAMES"] or counters["yawn"] > T["YAWN_CONSEC_FRAMES"]):
                        self.send_notification("Precision Alert: Tiredness Detected", "Your eyes are getting heavy. A 2-minute stretch will work wonders!")
                        logging.info("Tiredness detected and notification sent.")
                        counters.update({"tired": 0, "yawn": 0})
                        last_notification_time = current_time
                    elif self.settings["notifications"]["happy"] and counters["smile"] > T["SMILE_CONSEC_FRAMES"]:
                        self.send_notification("Precision Alert: Happiness Detected", "That's a great smile! Glad you're enjoying your study session. 😄")
                        logging.info("Happiness detected and notification sent.")
                        counters["smile"] = 0
                        last_notification_time = current_time
                    elif self.settings["notifications"]["sad"] and counters["sad"] > T["SAD_CONSEC_FRAMES"]:
                        self.send_notification("Precision Alert: Sadness Detected", "You seem down. Remember to be kind to yourself. A short break might help clear your mind.")
                        logging.info("Sadness detected and notification sent.")
                        counters["sad"] = 0
                        last_notification_time = current_time

            # --- Hand Landmark Processing for Gestures ---
            if results_hands.multi_hand_landmarks:
                for hand_landmarks in results_hands.multi_hand_landmarks:
                    # Multi-Wave Detection for Chatbot
                    if self._is_waving(hand_landmarks) and self.settings["notifications"]["hand_wave"]:
                        last_wave_times.append(current_time)
                        # Keep only recent waves
                        last_wave_times = [t for t in last_wave_times if current_time - t < HAND_WAVE_WINDOW]
                        if len(last_wave_times) >= HAND_WAVE_COUNT:
                            # --- GESTURE CONFIRMATION ADDED ---
                            print("✅ Multi-wave gesture recognized! Opening chatbot...")
                            self.root.after(0, self._open_chat_window)
                            logging.info("Multi-wave detected, opening chatbot.")
                            last_wave_times = []  # Reset counter

                    # Post-Session Gesture Detection
                    if self.timer_completed_flag:
                        if self._is_thumbs_up(hand_landmarks):
                            self.total_study_duration += 30 * 60
                            self.timer_completed_flag = False
                            self.send_notification("Timer Extended!", "Great choice! 30 more minutes added. Let's do this! 💪")
                            logging.info("Timer extended by 30 minutes via thumbs up.")
                        elif self._is_peace_sign(hand_landmarks):
                            logging.info("Peace sign detected, opening games and quitting.")
                            webbrowser.open('games.html')
                            self.root.after(0, self._on_closing, True) # Force close
                            break

            time.sleep(0.1)  # Reduce CPU usage

        cap.release()
        logging.info("Detection thread stopped.")

    # --- Landmark Calculation Helpers ---
    def _calculate_ear(self, landmarks, w, h):
        """Calculates the Eye Aspect Ratio for a set of eye landmarks."""
        def get_ear_for_eye(eye_indices):
            coords = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
            p2_p6 = math.hypot(coords[1][0] - coords[5][0], coords[1][1] - coords[5][1])
            p3_p5 = math.hypot(coords[2][0] - coords[4][0], coords[2][1] - coords[4][1])
            p1_p4 = math.hypot(coords[0][0] - coords[3][0], coords[0][1] - coords[3][1])
            return (p2_p6 + p3_p5) / (2.0 * p1_p4) if p1_p4 != 0 else 0
        
        left_eye_indices = [362, 385, 387, 263, 373, 380]
        right_eye_indices = [33, 160, 158, 133, 153, 144]
        return (get_ear_for_eye(left_eye_indices) + get_ear_for_eye(right_eye_indices)) / 2.0

    def _calculate_mar(self, landmarks, w, h):
        """Calculates the Mouth Aspect Ratio for yawning."""
        mouth_indices = [61, 291, 0, 17] # Left, Right, Top, Bottom
        coords = [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indices]
        vertical_dist = math.hypot(coords[2][0] - coords[3][0], coords[2][1] - coords[3][1])
        horizontal_dist = math.hypot(coords[0][0] - coords[1][0], coords[0][1] - coords[1][1])
        return vertical_dist / horizontal_dist if horizontal_dist != 0 else 0

    def _calculate_smile(self, landmarks):
        """Calculates a value to represent smiling or frowning."""
        lip_corner_l = landmarks[61].y
        lip_corner_r = landmarks[291].y
        mouth_center = (landmarks[13].y + landmarks[14].y) / 2
        return (mouth_center - lip_corner_l) + (mouth_center - lip_corner_r)

    # --- Gesture Detection Helpers ---
    def _is_waving(self, hand_landmarks):
        """Checks if the hand is in a waving position (all fingers up)."""
        wrist = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.WRIST]
        fingertips = [
            hand_landmarks.landmark[mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP],
            hand_landmarks.landmark[mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP],
            hand_landmarks.landmark[mp.solutions.hands.HandLandmark.RING_FINGER_TIP],
            hand_landmarks.landmark[mp.solutions.hands.HandLandmark.PINKY_TIP]
        ]
        return all(tip.y < wrist.y for tip in fingertips)

    def _is_thumbs_up(self, hand_landmarks):
        """Checks for a thumbs-up gesture."""
        wrist = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.WRIST]
        thumb_tip = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.THUMB_TIP]
        index_knuckle = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.INDEX_FINGER_MCP]
        # Check if thumb is up and other fingers are below the wrist or curled
        return thumb_tip.y < index_knuckle.y and all(hand_landmarks.landmark[i].y > wrist.y for i in [8, 12, 16, 20])
    
    def _is_peace_sign(self, hand_landmarks):
        """Checks for a peace sign gesture."""
        wrist = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.WRIST]
        index_tip = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP]
        middle_tip = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP]
        ring_tip = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.RING_FINGER_TIP]
        pinky_tip = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.PINKY_TIP]
        # Index and middle are up, ring and pinky are down
        return index_tip.y < wrist.y and middle_tip.y < wrist.y and ring_tip.y > wrist.y and pinky_tip.y > wrist.y

    # --- Window and System Tray Management ---
    def _on_closing(self, force=False):
        """Handles the window closing event."""
        if force or messagebox.askokcancel("Quit", "Quit Wellness Assistant?"):
            logging.info("Application shutting down.")
            self.app_running.clear()  # Signal threads to stop
            if self.tray_icon:
                self.tray_icon.stop()
            self.root.destroy()

    def send_notification(self, title, message):
        """Sends a desktop notification in a thread-safe way."""
        try:
            notification.notify(
                title=title,
                message=message,
                app_name="Wellness Assistant",
                timeout=10
            )
        except Exception as e:
            logging.error(f"Failed to send notification: {e}")

    def _load_settings(self):
        """Loads settings from the config file, with defaults for missing keys."""
        defaults = {
            "last_timer_minutes": 60,
            "use_previous": False,
            "sensitivity": "medium",
            "notifications": {
                "tired": True, "happy": True, "sad": True,
                "hand_wave": True, "dress": True
            }
        }
        try:
            with open(CONFIG_FILE, 'r') as f:
                config = json.load(f)
            # Ensure all keys exist to prevent KeyErrors on new versions
            config.setdefault("sensitivity", defaults["sensitivity"])
            config.setdefault("notifications", {}).update({
                k: v for k, v in defaults["notifications"].items()
                if k not in config.get("notifications", {})
            })
            return config
        except (FileNotFoundError, json.JSONDecodeError):
            return defaults

    def _save_settings(self):
        """Saves current settings to the config file."""
        with open(CONFIG_FILE, 'w') as f:
            json.dump(self.settings, f, indent=4)

    def _setup_tray_icon(self):
        """Creates and runs the system tray icon."""
        image = create_icon_image()
        menu = (item('Show', self._show_window), item('Quit', lambda: self._on_closing(True)))
        self.tray_icon = icon("WellnessAssistant", image, "Wellness Assistant", menu)
        logging.info("System tray icon running.")
        self.tray_icon.run()

    def _show_window(self):
        """Makes the main window visible."""
        self.root.after(0, self.root.deiconify)

    def _open_chat_window(self):
        """Opens or focuses the AI chatbot window."""
        if self.chat_window is None or not self.chat_window.winfo_exists():
            self.chat_window = ChatWindow(self.root)
        self.chat_window.deiconify()
        self.chat_window.focus_force()

    def _toggle_timer_entry(self):
        """Enables or disables the timer entry based on the 'Use previous' checkbox."""
        state = tk.DISABLED if self.use_previous_var.get() else tk.NORMAL
        self.timer_entry.config(state=state)
        if self.use_previous_var.get():
            self.timer_var.set(str(self.settings["last_timer_minutes"]))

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


