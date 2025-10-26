import tkinter as tk
from tkinter import scrolledtext
import google.generativeai as genai
from dotenv import load_dotenv
import os

# Load the .env file
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# Configure the Gemini API
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")

# Create the main Tkinter window
root = tk.Tk()
root.title("StudyHub Chatbot")
root.geometry("600x600")
root.configure(bg="#E9F1FA")

# --- Title Label ---
title_label = tk.Label(
    root, text="🤖 StudyHub Chatbot", font=("Helvetica", 18, "bold"),
    bg="#007ACC", fg="white", pady=10
)
title_label.pack(fill="x")

# --- Chat Display ---
chat_display = scrolledtext.ScrolledText(
    root, wrap=tk.WORD, font=("Segoe UI", 12),
    bg="#F7FAFC", fg="#1A1A1A", bd=0, relief="flat"
)
chat_display.pack(padx=10, pady=10, fill="both", expand=True)
chat_display.insert(tk.END, "👋 Hello! I’m StudyHub — your AI assistant.\n\n")
chat_display.configure(state="disabled")

# --- Frame for entry and send button ---
input_frame = tk.Frame(root, bg="#E9F1FA")
input_frame.pack(fill="x", padx=10, pady=10)

user_input = tk.Entry(input_frame, font=("Segoe UI", 12), relief="flat", bg="white", fg="#000")
user_input.pack(side="left", fill="x", expand=True, padx=(0, 10), ipady=8)

def send_message():
    user_text = user_input.get().strip()
    if not user_text:
        return

    # Display user message
    chat_display.configure(state="normal")
    chat_display.insert(tk.END, f"You: {user_text}\n", "user")
    chat_display.tag_config("user", foreground="#0056A6", font=("Segoe UI", 12, "bold"))
    chat_display.configure(state="disabled")
    chat_display.yview(tk.END)
    user_input.delete(0, tk.END)

    root.update()

    try:
        # Get AI response
        response = model.generate_content(user_text)
        ai_text = response.text.strip()
    except Exception as e:
        ai_text = f"[Error: {e}]"

    # Display AI response
    chat_display.configure(state="normal")
    chat_display.insert(tk.END, f"AI: {ai_text}\n\n", "ai")
    chat_display.tag_config("ai", foreground="#1A1A1A", font=("Segoe UI", 12))
    chat_display.configure(state="disabled")
    chat_display.yview(tk.END)

send_btn = tk.Button(
    input_frame, text="Send", command=send_message,
    bg="#007ACC", fg="white", font=("Segoe UI", 12, "bold"),
    activebackground="#005F9E", activeforeground="white",
    relief="flat", padx=20, pady=6, cursor="hand2"
)
send_btn.pack(side="right")

# Press Enter to send
root.bind('<Return>', lambda event=None: send_message())

root.mainloop()
