import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import cv2
import mediapipe as mp
import threading
import time
import random
import json
import math
import os
import webbrowser
from plyer import notification
from PIL import Image, ImageDraw
from pystray import MenuItem as item, Icon as icon
import google.generativeai as genai
from dotenv import load_dotenv
# Cheerful quotes for the UI
CHEERFUL_QUOTES = [
    "The secret of getting ahead is getting started.",
    "Believe you can and you're halfway there.",
    "The only way to do great work is to love what you do.",
    "Success is not final, failure is not fatal: it is the courage to continue that counts.",
    "Your limitation—it's only your imagination.",
    "Push yourself, because no one else is going to do it for you."
]
# --- CONFIGURATION ---
CONFIG_FILE = "wellness_config.json"
load_dotenv()
API_KEY = os.getenv("API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)

# --- DETECTION CONSTANTS (Tunable) ---
# [Sensitivity: Medium] - Default values
THRESHOLDS = {
    "medium": {
        "EAR_THRESHOLD": 0.23, "EAR_CONSEC_FRAMES": 40, "SLEEP_CONSEC_FRAMES": 150,
        "YAWN_MAR_THRESHOLD": 0.7, "YAWN_CONSEC_FRAMES": 25,
        "SMILE_THRESHOLD": 0.5, "SMILE_CONSEC_FRAMES": 30,
        "SAD_THRESHOLD": 0.1, "SAD_CONSEC_FRAMES": 40
    },
    "low": { # Less sensitive
        "EAR_THRESHOLD": 0.21, "EAR_CONSEC_FRAMES": 70, "SLEEP_CONSEC_FRAMES": 200,
        "YAWN_MAR_THRESHOLD": 0.8, "YAWN_CONSEC_FRAMES": 35,
        "SMILE_THRESHOLD": 0.6, "SMILE_CONSEC_FRAMES": 40,
        "SAD_THRESHOLD": 0.08, "SAD_CONSEC_FRAMES": 50
    },
    "high": { # More sensitive
        "EAR_THRESHOLD": 0.25, "EAR_CONSEC_FRAMES": 25, "SLEEP_CONSEC_FRAMES": 100,
        "YAWN_MAR_THRESHOLD": 0.65, "YAWN_CONSEC_FRAMES": 20,
        "SMILE_THRESHOLD": 0.4, "SMILE_CONSEC_FRAMES": 20,
        "SAD_THRESHOLD": 0.12, "SAD_CONSEC_FRAMES": 30
    }
}
# Gesture constants
HAND_WAVE_COUNT = 5
HAND_WAVE_WINDOW = 5 # seconds

# --- HELPER FUNCTIONS ---
def create_icon_image():
    # ... (code is the same as before)
    width, height, color1, color2 = 64, 64, (70, 130, 180), (255, 255, 255)
    image = Image.new('RGB', (width, height), color1)
    dc = ImageDraw.Draw(image)
    dc.arc((10, 15, 54, 50), 45, 135, fill=color2, width=6); dc.point((22, 28), fill=color2); dc.point((42, 28), fill=color2)
    return image

# --- AI CHATBOT WINDOW (ChatGPT Theme) ---
class ChatWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("AI Study Buddy")
        self.geometry("450x600")
        self.configure(bg="#343541")
        self.attributes('-topmost', True)

        try:
            self.model = genai.GenerativeModel('gemini-pro')
            self.is_api_configured = True
        except Exception:
            self.is_api_configured = False

        self.setup_widgets()
        if not self.is_api_configured:
            self.display_message("AI Buddy: API key not configured. Please check your .env file.\n")

    def setup_widgets(self):
        self.chat_history = scrolledtext.ScrolledText(self, state='disabled', wrap=tk.WORD, bg="#343541", fg="white", font=("Segoe UI", 11), bd=0, relief=tk.FLAT, padx=10, pady=10)
        self.chat_history.pack(expand=True, fill=tk.BOTH)

        input_frame = tk.Frame(self, bg="#40414f", pady=10, padx=10)
        input_frame.pack(fill=tk.X)

        self.user_input = tk.Entry(input_frame, bg="#40414f", fg="white", font=("Segoe UI", 11), insertbackground="white", bd=0, relief=tk.FLAT)
        self.user_input.pack(side=tk.LEFT, expand=True, fill=tk.X, ipady=5)
        self.user_input.bind("<Return>", self.send_message)

        self.send_button = tk.Button(input_frame, text="➤", bg="#343541", fg="white", bd=0, command=self.send_message, font=("Segoe UI", 12, "bold"))
        self.send_button.pack(side=tk.RIGHT, padx=5)

    def display_message(self, message, sender="bot"):
        self.chat_history.config(state='normal')
        if sender == "user":
            self.chat_history.insert(tk.END, f"You: {message}\n\n")
        else:
            self.chat_history.insert(tk.END, f"AI Buddy: {message}\n\n")
        self.chat_history.config(state='disabled')
        self.chat_history.yview(tk.END)

    def send_message(self, event=None):
        if not self.is_api_configured:
            messagebox.showerror("API Error", "Google AI API key not found. Check your .env file.")
            return
        question = self.user_input.get().strip()
        if not question: return
        self.display_message(question, sender="user")
        self.user_input.delete(0, tk.END)
        self.send_button.config(state=tk.DISABLED)
        threading.Thread(target=self.get_ai_response, args=(question,)).start()

    def get_ai_response(self, question):
        self.display_message("Thinking...")
        try:
            prompt = f"You are Blendy, a cheerful and happy AI study buddy. Your goal is to keep the user motivated. Keep your answers short, precise, and encouraging. A student asked: {question}"
            response = self.model.generate_content(prompt)
            self.display_message(response.text)
        except Exception as e:
            self.display_message(f"Sorry, an error occurred: {e}")
        finally:
            self.send_button.config(state=tk.NORMAL)

# --- MAIN APPLICATION ---
class WellnessApp:
    def __init__(self, root):
        self.root = root
        # ... (most variables are the same) ...
        self.detection_thread = None
        self.app_running = threading.Event()
        self.start_time = 0
        self.total_study_duration = 0
        self.timer_completed_flag = False
        self.chat_window = None
        self.tray_icon = None

        self.settings = self.load_settings()
        self.root.title("Wellness Assistant"); self.root.geometry("450x500")
        self.setup_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # --- UI Setup ---
    def setup_widgets(self):
        main_frame = ttk.Frame(self.root, padding="20"); main_frame.pack(fill=tk.BOTH, expand=True)
        # ... (Quote label is the same) ...
        ttk.Label(main_frame, text=random.choice(CHEERFUL_QUOTES), wraplength=400, justify=tk.CENTER, font=("Segoe UI", 10, "italic")).pack(pady=(0, 20))
        
        # Timer Section
        timer_frame = ttk.LabelFrame(main_frame, text="Focus Timer (in minutes)", padding="10"); timer_frame.pack(fill=tk.X, pady=10)
        self.timer_var = tk.StringVar(value=str(self.settings["last_timer_minutes"])); self.timer_entry = ttk.Entry(timer_frame, textvariable=self.timer_var, width=10); self.timer_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(timer_frame, text="1 Hr", command=lambda: self.timer_var.set("60")).pack(side=tk.LEFT, padx=5); ttk.Button(timer_frame, text="3 Hrs", command=lambda: self.timer_var.set("180")).pack(side=tk.LEFT, padx=5)
        self.use_previous_var = tk.BooleanVar(value=self.settings.get("use_previous", False)); ttk.Checkbutton(timer_frame, text="Use previous", variable=self.use_previous_var, command=self.toggle_timer_entry).pack(side=tk.RIGHT, padx=5); self.toggle_timer_entry()

        # Sensitivity Settings
        sensitivity_frame = ttk.LabelFrame(main_frame, text="Notification Sensitivity", padding="10"); sensitivity_frame.pack(fill=tk.X, pady=10)
        self.sensitivity_var = tk.StringVar(value=self.settings.get("sensitivity", "medium"))
        ttk.Radiobutton(sensitivity_frame, text="Low", variable=self.sensitivity_var, value="low").pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(sensitivity_frame, text="Medium", variable=self.sensitivity_var, value="medium").pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(sensitivity_frame, text="High", variable=self.sensitivity_var, value="high").pack(side=tk.LEFT, padx=10)

        # ... (Notification toggles and start button are the same) ...
        notif_frame = ttk.LabelFrame(main_frame, text="Enable Notifications", padding="10"); notif_frame.pack(fill=tk.X, pady=10)
        self.notif_vars = {"tired": tk.BooleanVar(value=self.settings["notifications"]["tired"]), "sleeping": tk.BooleanVar(value=self.settings["notifications"]["sleeping"]), "happy": tk.BooleanVar(value=self.settings["notifications"]["happy"]), "sad": tk.BooleanVar(value=self.settings["notifications"]["sad"]), "hand_wave": tk.BooleanVar(value=self.settings["notifications"]["hand_wave"])}
        ttk.Checkbutton(notif_frame, text="Tired/Sleep", variable=self.notif_vars["tired"]).grid(row=0, column=0); ttk.Checkbutton(notif_frame, text="Happy", variable=self.notif_vars["happy"]).grid(row=0, column=1); ttk.Checkbutton(notif_frame, text="Sad", variable=self.notif_vars["sad"]).grid(row=1, column=0); ttk.Checkbutton(notif_frame, text="Hand Wave", variable=self.notif_vars["hand_wave"]).grid(row=1, column=1)
        self.start_button = ttk.Button(main_frame, text="Start Wellness Assistant", command=self.start_detection, style="Accent.TButton"); self.start_button.pack(pady=20, ipady=10, fill=tk.X); ttk.Style().configure("Accent.TButton", font=("Segoe UI", 12, "bold"))

    # --- App Logic ---
    def start_detection(self):
        # ... (saves settings, including new sensitivity) ...
        try: timer_minutes = int(self.timer_var.get()); assert timer_minutes > 0
        except: messagebox.showerror("Invalid Input", "Timer must be a positive number."); return
        self.settings["last_timer_minutes"] = timer_minutes; self.settings["use_previous"] = self.use_previous_var.get(); self.settings["sensitivity"] = self.sensitivity_var.get()
        for key in self.notif_vars: self.settings["notifications"][key] = self.notif_vars[key].get()
        self.save_settings(); self.root.withdraw(); self.app_running.set()
        self.start_time = time.time(); self.total_study_duration = timer_minutes * 60; self.timer_completed_flag = False
        self.detection_thread = threading.Thread(target=self.detection_logic, daemon=True); self.detection_thread.start()
        threading.Thread(target=self.setup_tray_icon, daemon=True).start()
    
    def open_chat_window(self):
        if self.chat_window is None or not self.chat_window.winfo_exists():
            self.chat_window = ChatWindow(self.root)
        self.chat_window.deiconify()

    # --- DETECTION LOGIC (HEAVILY UPGRADED) ---
    def detection_logic(self):
        cap = cv2.VideoCapture(0)
        mp_hands = mp.solutions.hands; hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
        mp_face_mesh = mp.solutions.face_mesh; face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)
        
        # Get thresholds based on sensitivity setting
        T = THRESHOLDS[self.settings.get("sensitivity", "medium")]
        
        # State counters and timers
        counters = {"tired": 0, "sleep": 0, "yawn": 0, "smile": 0, "sad": 0}
        last_wave_times = []
        last_notification_time = 0

        while self.app_running.is_set():
            success, frame = cap.read()
            if not success: time.sleep(0.1); continue
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results_face = face_mesh.process(rgb_frame)
            results_hands = hands.process(rgb_frame)
            h, w, _ = frame.shape
            current_time = time.time()

            # --- Timer Completion Logic ---
            elapsed_time = current_time - self.start_time
            if not self.timer_completed_flag and elapsed_time >= self.total_study_duration:
                self.root.bell() # Play alarm sound
                self.send_notification("🎉 Session Complete!", "Awesome job! Show a Peace Sign (✌️) to relax with games, or a Thumbs Up (👍) to add 30 more minutes.")
                self.timer_completed_flag = True

            # --- High-Precision Gesture & Emotion Detection ---
            if results_face.multi_face_landmarks:
                face_landmarks = results_face.multi_face_landmarks[0].landmark
                
                # --- Emotion/State Calculations ---
                def get_ear(eye_indices):
                    coords = [(face_landmarks[i].x * w, face_landmarks[i].y * h) for i in eye_indices]
                    p2_p6 = math.hypot(coords[1][0]-coords[5][0], coords[1][1]-coords[5][1])
                    p3_p5 = math.hypot(coords[2][0]-coords[4][0], coords[2][1]-coords[4][1])
                    p1_p4 = math.hypot(coords[0][0]-coords[3][0], coords[0][1]-coords[3][1])
                    return (p2_p6 + p3_p5) / (2.0 * p1_p4) if p1_p4 != 0 else 0
                
                avg_ear = (get_ear([362,385,387,263,373,380]) + get_ear([33,160,158,133,153,144])) / 2.0
                if avg_ear < T["EAR_THRESHOLD"]: counters["tired"]+=1; counters["sleep"]+=1
                else: counters["tired"], counters["sleep"] = 0, 0
                
                # ... (Similar logic for MAR, Smile, Sadness)
                mouth_coords = [(face_landmarks[i].x*w, face_landmarks[i].y*h) for i in [61, 291, 0, 17]]
                mar = math.hypot(mouth_coords[2][0]-mouth_coords[3][0], mouth_coords[2][1]-mouth_coords[3][1]) / math.hypot(mouth_coords[0][0]-mouth_coords[1][0], mouth_coords[0][1]-mouth_coords[1][1])
                if mar > T["YAWN_MAR_THRESHOLD"]: counters["yawn"]+=1
                else: counters["yawn"]=0

                lip_corner_l, lip_corner_r = face_landmarks[61].y, face_landmarks[291].y
                mouth_center = (face_landmarks[13].y + face_landmarks[14].y)/2
                smile_val = (mouth_center - lip_corner_l) + (mouth_center - lip_corner_r)
                if smile_val > T["SMILE_THRESHOLD"]: counters["smile"]+=1
                else: counters["smile"]=0
                
                if smile_val < -T["SAD_THRESHOLD"]: counters["sad"]+=1
                else: counters["sad"]=0

                # --- Trigger Precise Notifications (with cooldown) ---
                if current_time - last_notification_time > 20: # Global cooldown
                    if self.settings["notifications"]["tired"] and (counters["tired"] > T["EAR_CONSEC_FRAMES"] or counters["yawn"] > T["YAWN_CONSEC_FRAMES"]):
                        self.send_notification("Precision Alert: Tiredness Detected", "Your eyes are getting heavy. A 2-minute stretch will work wonders!"); counters["tired"], counters["yawn"] = 0,0; last_notification_time = current_time
                    elif self.settings["notifications"]["happy"] and counters["smile"] > T["SMILE_CONSEC_FRAMES"]:
                        self.send_notification("Precision Alert: Happiness Detected", "That's a great smile! Glad to see you're enjoying your study session. 😄"); counters["smile"]=0; last_notification_time = current_time
                    elif self.settings["notifications"]["sad"] and counters["sad"] > T["SAD_CONSEC_FRAMES"]:
                        self.send_notification("Precision Alert: Sadness Detected", "You seem down. Remember to be kind to yourself. A short break might help clear your mind."); counters["sad"]=0; last_notification_time = current_time

            if results_hands.multi_hand_landmarks:
                for hand_landmarks in results_hands.multi_hand_landmarks:
                    # --- Multi-Wave Detection for Chatbot ---
                    wrist = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.WRIST]; fingertips = [hand_landmarks.landmark[i] for i in [8,12,16,20]]
                    if self.settings["notifications"]["hand_wave"] and all(tip.y < wrist.y for tip in fingertips):
                        last_wave_times.append(current_time)
                        last_wave_times = [t for t in last_wave_times if current_time - t < HAND_WAVE_WINDOW]
                        if len(last_wave_times) >= HAND_WAVE_COUNT:
                            self.root.after(0, self.open_chat_window)
                            last_wave_times = [] # Reset counter
                    
                    # --- Post-Session Gesture Detection ---
                    if self.timer_completed_flag:
                        thumb_tip, index_tip, middle_tip, pinky_tip = hand_landmarks.landmark[4], hand_landmarks.landmark[8], hand_landmarks.landmark[12], hand_landmarks.landmark[20]
                        # Thumbs up
                        if thumb_tip.y < index_tip.y and all(hand_landmarks.landmark[i].y > wrist.y for i in [8,12,16,20]):
                             self.total_study_duration += 30 * 60; self.timer_completed_flag = False; self.send_notification("Timer Extended!", "Great choice! 30 more minutes of focus time added. Let's do this! 💪")
                        # Peace sign
                        if index_tip.y < wrist.y and middle_tip.y < wrist.y and pinky_tip.y > wrist.y:
                            webbrowser.open('games.html'); self.on_closing() # Open games and quit app

            time.sleep(0.1)
        
        cap.release()
        print("Detection thread stopped.")
        
    # Other methods are unchanged and can be copied from previous versions
    def on_closing(self):
        if messagebox.askokcancel("Quit", "Quit Wellness Assistant?"): self.app_running.clear(); self.tray_icon.stop(); self.root.destroy()
    def send_notification(self, title, message):
        try: notification.notify(title=title, message=message, app_name="Wellness Assistant", timeout=10)
        except Exception as e: print(f"Error: {e}")
    # ... include load_settings, save_settings, setup_tray_icon, show_window, toggle_timer_entry from previous code ...
    def load_settings(self):
        try:
            with open(CONFIG_FILE, 'r') as f: return json.load(f)
        except: return {"last_timer_minutes": 60, "use_previous": False, "sensitivity": "medium", "notifications": {"tired": True, "sleeping": True, "happy": True, "sad": True, "hand_wave": True}}
    def save_settings(self):
        with open(CONFIG_FILE, 'w') as f: json.dump(self.settings, f, indent=4)
    def setup_tray_icon(self):
        self.tray_icon = icon("WellnessAssistant", create_icon_image(), "Wellness Assistant", (item('Show', self.show_window), item('Quit', self.on_closing))); self.tray_icon.run()
    def show_window(self): self.root.deiconify()
    def toggle_timer_entry(self):
        state = tk.DISABLED if self.use_previous_var.get() else tk.NORMAL; self.timer_entry.config(state=state); self.timer_var.set(str(self.settings["last_timer_minutes"]))

if __name__ == "__main__":
    main_root = tk.Tk()
    app = WellnessApp(main_root)
    main_root.mainloop()