import cv2
import mediapipe as mp
import time
import threading
from tkinter import Tk, Label, Button
from plyer import notification
import math # Added for distance calculation

# Initialize Mediapipe Face Mesh
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

class TirednessDetector:
    # FIX 1: Corrected the constructor name from _init_ to __init__
    def __init__(self):
        self.face_mesh = mp_face.FaceMesh(max_num_faces=1)
        self.cap = cv2.VideoCapture(0)
        self.tired_frames = 0
        self.running = True

    def get_ear(self, landmarks, img_w, img_h):
        # Using left eye indices from mediapipe
        left_eye = [33, 160, 158, 133, 153, 144]
        coords = [(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in left_eye]
        
        # FIX 2: Corrected the math for calculating Euclidean distance.
        # Using math.hypot for a clean and accurate distance calculation.
        A = math.hypot(coords[1][0] - coords[5][0], coords[1][1] - coords[5][1])
        B = math.hypot(coords[2][0] - coords[4][0], coords[2][1] - coords[4][1])
        C = math.hypot(coords[0][0] - coords[3][0], coords[0][1] - coords[3][1])
        
        ear = (A + B) / (2.0 * C)
        return ear

    def detect(self):
        EAR_THRESHOLD = 0.25
        CONSEC_FRAMES = 20

        while self.running:
            success, frame = self.cap.read()
            if not success:
                continue
            
            h, w, _ = frame.shape
            # To improve performance, optionally mark the image as not writeable to pass by reference.
            frame.flags.writeable = False
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(frame_rgb)
            frame.flags.writeable = True

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    ear = self.get_ear(face_landmarks.landmark, w, h)

                    if ear < EAR_THRESHOLD:
                        self.tired_frames += 1
                    else:
                        self.tired_frames = 0

                    if self.tired_frames > CONSEC_FRAMES:
                        notification.notify(
                            title="😴 You Look Tired!",
                            message="Take a short break or stretch a bit 💪",
                            timeout=5
                        )
                        self.tired_frames = 0
                        # Add a longer sleep after notification to prevent spamming
                        time.sleep(10)

            time.sleep(0.05)  # Limit processing rate

        self.cap.release()

# --- GUI Part ---
detector = None
detection_thread = None

def start_detection():
    global detector, detection_thread
    if detector is None:
        detector = TirednessDetector()
        detection_thread = threading.Thread(target=detector.detect)
        detection_thread.start()
        print("Tiredness detection started.")

def stop_app():
    global detector
    if detector:
        detector.running = False # Signal the thread to stop
    root.destroy() # Close the window

def remind_hydration():
    while True:
        # Wait for 1 hour
        time.sleep(3600) 
        notification.notify(
            title="💧 Hydration Reminder",
            message="Stay hydrated! Take a sip of water now 🥤",
            timeout=5
        )

# --- Tkinter UI ---
root = Tk()
root.title("Wellness Assistant")
root.geometry("300x200")

Label(root, text="Wellness Assistant", font=("Arial", 16)).pack(pady=10)
Label(root, text="Detects tiredness & reminds hydration").pack(pady=5)
Button(root, text="Start Detection", command=start_detection).pack(pady=20)

# Start hydration reminder thread
hydration_thread = threading.Thread(target=remind_hydration, daemon=True)
hydration_thread.start()

# Make sure the detection thread stops when the window is closed
root.protocol("WM_DELETE_WINDOW", stop_app)

root.mainloop()

# Ensure the detection thread is joined if it's running
if detection_thread and detection_thread.is_alive():
    detection_thread.join()
