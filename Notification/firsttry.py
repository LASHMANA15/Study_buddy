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
from plyer import notification
from PIL import Image, ImageDraw
from pystray import MenuItem as item, Icon as icon
import google.generativeai as genai
from dotenv import load_dotenv

# --- CONFIGURATION & CONSTANTS ---
CONFIG_FILE = "wellness_config.json"
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 20
SLEEP_CONSEC_FRAMES = 120
YAWN_MAR_THRESHOLD = 0.7
HAND_WAVE_COOLDOWN = 10
DEHYDRATION_INTERVAL = 3600

# --- LOAD API KEY ---
load_dotenv()
API_KEY = os.getenv("API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)

# --- HELPER FUNCTIONS ---
def create_icon_image():
    width, height, color1, color2 = 64, 64, (70, 130, 180), (255, 255, 255)
    image = Image.new('RGB', (width, height), color1)
    dc = ImageDraw.Draw(image)
    dc.arc((10, 15, 54, 50), 45, 135, fill=color2, width=6)
    return image

# --- AI CHATBOT WINDOW CLASS ---
class ChatWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("AI Study Buddy")
        self.geometry("400x500")
        self.attributes('-topmost', True) # Keep the window on top

        # Configure Gemini model
        try:
            self.model = genai.GenerativeModel('gemini-pro')
            self.is_api_configured = True
        except Exception as e:
            self.is_api_configured = False
            print(f"AI Model Error: {e}. Check API Key.")

        self.setup_widgets()
        if not self.is_api_configured:
            self.display_message("AI Buddy (Bot): API key not configured. Please check your .env file.\n\n")

    def setup_widgets(self):
        self.chat_history = scrolledtext.ScrolledText(self, state='disabled', wrap=tk.WORD, font=("Segoe UI", 10))
        self.chat_history.pack(padx=10, pady=10, expand=True, fill=tk.BOTH)

        input_frame = ttk.Frame(self, padding=(10, 0, 10, 10))
        input_frame.pack(fill=tk.X)

        self.user_input = ttk.Entry(input_frame, font=("Segoe UI", 10))
        self.user_input.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.user_input.bind("<Return>", self.send_message)

        self.send_button = ttk.Button(input_frame, text="Send", command=self.send_message)
        self.send_button.pack(side=tk.RIGHT, padx=(5, 0))

    def display_message(self, message):
        self.chat_history.config(state='normal')
        self.chat_history.insert(tk.END, message)
        self.chat_history.config(state='disabled')
        self.chat_history.yview(tk.END)

    def send_message(self, event=None):
        if not self.is_api_configured:
            messagebox.showerror("API Error", "Google AI API key is not configured. Please set it in the .env file.")
            return

        question = self.user_input.get().strip()
        if not question:
            return

        self.display_message(f"You: {question}\n\n")
        self.user_input.delete(0, tk.END)
        self.send_button.config(state=tk.DISABLED)

        # Run API call in a separate thread to keep UI responsive
        threading.Thread(target=self.get_ai_response, args=(question,)).start()

    def get_ai_response(self, question):
        self.display_message("AI Buddy (Bot): Thinking...\n\n")
        try:
            prompt = f"You are a friendly and encouraging AI study buddy. A student has a doubt. Explain the following concept clearly and concisely: {question}"
            response = self.model.generate_content(prompt)
            self.display_message(f"AI Buddy (Bot): {response.text}\n\n")
        except Exception as e:
            self.display_message(f"AI Buddy (Bot): Sorry, I encountered an error: {e}\n\n")
        finally:
            self.send_button.config(state=tk.NORMAL)


# --- MAIN APPLICATION CLASS ---
class WellnessApp:
    def __init__(self, root):
        self.root = root
        # ... (rest of __init__ is the same as before) ...
        self.chat_window = None # To hold the reference to the chat window

        self.root.title("Wellness Assistant")
        self.root.geometry("450x450")
        
        self.detection_thread = None
        self.app_running = threading.Event()
        self.start_time = 0
        self.tray_icon = None

        self.settings = self.load_settings()
        self.setup_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def open_chat_window(self):
        """Opens the AI chat window if it's not already open."""
        if self.chat_window is None or not self.chat_window.winfo_exists():
            self.chat_window = ChatWindow(self.root)
        self.chat_window.deiconify() # Bring to front
        
    # --- Detection Logic ---
    def detection_logic(self):
        """The main loop for webcam detection. Runs in a background thread."""
        cap = cv2.VideoCapture(0)
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)

        last_wave_time = 0
        # ... (other state counters are the same) ...
        tired_counter, sleep_counter, yawn_counter = 0, 0, 0
        last_hydration_time = time.time()

        while self.app_running.is_set():
            success, frame = cap.read()
            if not success:
                time.sleep(0.1)
                continue
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results_hands = hands.process(rgb_frame)

            # --- UPDATED Hand Wave Detection ---
            if self.settings["notifications"]["hand_wave"] and results_hands.multi_hand_landmarks:
                current_time = time.time()
                if current_time - last_wave_time > HAND_WAVE_COOLDOWN:
                    for hand_landmarks in results_hands.multi_hand_landmarks:
                        wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
                        fingertips = [
                            hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP],
                            hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP],
                        ]
                        # A more robust check: if index and middle fingertips are above the wrist
                        if all(tip.y < wrist.y for tip in fingertips):
                            # Instead of sending a notification, open the chat window
                            self.root.after(0, self.open_chat_window)
                            last_wave_time = current_time
                            break

            # ... (Tiredness, Sleep, and Dehydration logic remains the same) ...
            results_face = face_mesh.process(rgb_frame)
            if results_face.multi_face_landmarks:
                # ... (EAR and MAR calculation logic is unchanged) ...
                h, w, _ = frame.shape
                face_landmarks = results_face.multi_face_landmarks[0].landmark
                
                left_eye_indices, right_eye_indices = [362, 385, 387, 263, 373, 380], [33, 160, 158, 133, 153, 144]
                def calculate_ear(eye_indices, landmarks):
                    coords = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
                    p2_p6 = math.hypot(coords[1][0] - coords[5][0], coords[1][1] - coords[5][1])
                    p3_p5 = math.hypot(coords[2][0] - coords[4][0], coords[2][1] - coords[4][1])
                    p1_p4 = math.hypot(coords[0][0] - coords[3][0], coords[0][1] - coords[3][1])
                    return (p2_p6 + p3_p5) / (2.0 * p1_p4) if p1_p4 != 0 else 0
                
                avg_ear = (calculate_ear(left_eye_indices, face_landmarks) + calculate_ear(right_eye_indices, face_landmarks)) / 2.0
                
                if avg_ear < EAR_THRESHOLD: tired_counter += 1; sleep_counter += 1
                else: tired_counter, sleep_counter = 0, 0
                
                if self.settings["notifications"]["tired"] and tired_counter > EAR_CONSEC_FRAMES:
                    self.send_notification("You seem tired!", "A quick stretch can do wonders! ✨")
                    tired_counter = 0; time.sleep(5)
                if self.settings["notifications"]["sleeping"] and sleep_counter > SLEEP_CONSEC_FRAMES:
                    self.send_notification("😴 Sleepy Head!", "Looks like you're dozing off. Time for a power nap?")
                    sleep_counter = 0; time.sleep(10)
            
            if self.settings["notifications"]["dehydrated"] and (time.time() - last_hydration_time > DEHYDRATION_INTERVAL):
                self.send_notification("💧 Stay Hydrated!", "Time for a water break! Your brain will thank you.")
                last_hydration_time = time.time()
                
            time.sleep(0.1)
        
        cap.release()
        cv2.destroyAllWindows()
        hands.close()
        face_mesh.close()
        print("Detection thread stopped.")

    # --- Other methods (load_settings, save_settings, setup_widgets, etc.) ---
    # These methods remain unchanged from the previous version.
    def load_settings(self):
        try:
            with open(CONFIG_FILE, 'r') as f: return json.load(f)
        except: return {"last_timer_minutes": 60, "use_previous": False, "notifications": {"tired": True, "sleeping": True, "dehydrated": True, "hand_wave": True}}
    def save_settings(self):
        with open(CONFIG_FILE, 'w') as f: json.dump(self.settings, f, indent=4)
    def setup_widgets(self):
        main_frame = ttk.Frame(self.root, padding="20"); main_frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(main_frame, text=random.choice(["The secret of getting ahead is getting started.", "Believe you can and you're halfway there."]), wraplength=400, justify=tk.CENTER, font=("Segoe UI", 10, "italic")).pack(pady=(0, 20))
        timer_frame = ttk.LabelFrame(main_frame, text="Focus Timer (in minutes)", padding="10"); timer_frame.pack(fill=tk.X, pady=10)
        self.timer_var = tk.StringVar(value=str(self.settings["last_timer_minutes"])); self.timer_entry = ttk.Entry(timer_frame, textvariable=self.timer_var, width=10); self.timer_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(timer_frame, text="1 Hour", command=lambda: self.timer_var.set("60")).pack(side=tk.LEFT, padx=5)
        self.use_previous_var = tk.BooleanVar(value=self.settings.get("use_previous", False)); ttk.Checkbutton(timer_frame, text="Use previous", variable=self.use_previous_var, command=self.toggle_timer_entry).pack(side=tk.RIGHT, padx=5); self.toggle_timer_entry()
        notif_frame = ttk.LabelFrame(main_frame, text="Enable Notifications", padding="10"); notif_frame.pack(fill=tk.X, pady=10)
        self.notif_vars = {"tired": tk.BooleanVar(value=self.settings["notifications"]["tired"]), "sleeping": tk.BooleanVar(value=self.settings["notifications"]["sleeping"]), "dehydrated": tk.BooleanVar(value=self.settings["notifications"]["dehydrated"]), "hand_wave": tk.BooleanVar(value=self.settings["notifications"]["hand_wave"])}
        ttk.Checkbutton(notif_frame, text="Tiredness", variable=self.notif_vars["tired"]).grid(row=0, column=0, sticky=tk.W, padx=5); ttk.Checkbutton(notif_frame, text="Sleeping", variable=self.notif_vars["sleeping"]).grid(row=0, column=1, sticky=tk.W, padx=5); ttk.Checkbutton(notif_frame, text="Dehydration", variable=self.notif_vars["dehydrated"]).grid(row=1, column=0, sticky=tk.W, padx=5); ttk.Checkbutton(notif_frame, text="Hand Wave", variable=self.notif_vars["hand_wave"]).grid(row=1, column=1, sticky=tk.W, padx=5)
        self.start_button = ttk.Button(main_frame, text="Start Wellness Assistant", command=self.start_detection, style="Accent.TButton"); self.start_button.pack(pady=20, ipady=10, fill=tk.X); ttk.Style().configure("Accent.TButton", font=("Segoe UI", 12, "bold"))
    def toggle_timer_entry(self):
        state = tk.DISABLED if self.use_previous_var.get() else tk.NORMAL; self.timer_entry.config(state=state); self.timer_var.set(str(self.settings["last_timer_minutes"]))
    def start_detection(self):
        try: timer_minutes = int(self.timer_var.get()); assert timer_minutes > 0
        except: messagebox.showerror("Invalid Input", "Please enter a valid, positive number for the timer."); return
        self.settings["last_timer_minutes"] = timer_minutes; self.settings["use_previous"] = self.use_previous_var.get()
        for key, var in self.notif_vars.items(): self.settings["notifications"][key] = var.get()
        self.save_settings(); self.root.withdraw(); self.app_running.set(); self.start_time = time.time()
        self.detection_thread = threading.Thread(target=self.detection_logic, daemon=True); self.detection_thread.start()
        threading.Thread(target=self.setup_tray_icon, daemon=True).start()
    def setup_tray_icon(self):
        self.tray_icon = icon("WellnessAssistant", create_icon_image(), "Wellness Assistant", (item('Show', self.show_window), item('Quit', self.on_closing))); self.tray_icon.run()
    def show_window(self): self.root.deiconify()
    def on_closing(self):
        if messagebox.askokcancel("Quit", "Do you want to quit?"): self.app_running.clear(); self.tray_icon.stop(); self.root.destroy()
    def send_notification(self, title, message):
        try: notification.notify(title=title, message=message, app_name="Wellness Assistant", timeout=10)
        except Exception as e: print(f"Error sending notification: {e}")

# --- APPLICATION ENTRY POINT ---
if __name__ == "__main__":
    main_root = tk.Tk()
    app = WellnessApp(main_root)
    main_root.mainloop()

