import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras.models import load_model

model = load_model("diabetes_retina_model.h5")
labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (150, 150)) / 255.0
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img)[0]
    return labels[np.argmax(pred)], max(pred)

def login_success():
    login_frame.pack_forget()
    main_frame.pack()

def authenticate():
    if username_entry.get() == "admin" and password_entry.get() == "1234":
        login_success()
    else:
        messagebox.showerror("Error", "Invalid credentials")

def upload_image():
    path = filedialog.askopenfilename()
    if path:
        pred, conf = predict_image(path)
        img = Image.open(path)
        img = img.resize((200, 200))
        tk_img = ImageTk.PhotoImage(img)
        panel.configure(image=tk_img)
        panel.image = tk_img
        result_lbl.config(text=f"Prediction: {pred}\nConfidence: {conf:.2f}")

# GUI
root = tk.Tk()
root.title("Diabetic Retinopathy Detector")

# Login
login_frame = tk.Frame(root)
tk.Label(login_frame, text="Username:").pack()
username_entry = tk.Entry(login_frame)
username_entry.pack()
tk.Label(login_frame, text="Password:").pack()
password_entry = tk.Entry(login_frame, show="*")
password_entry.pack()
tk.Button(login_frame, text="Login", command=authenticate).pack()
login_frame.pack()

# Main App
main_frame = tk.Frame(root)
tk.Button(main_frame, text="Upload Retinal Image", command=upload_image).pack()
panel = tk.Label(main_frame)
panel.pack()
result_lbl = tk.Label(main_frame, text="Prediction: ", font=("Arial", 14))
result_lbl.pack()

root.mainloop()
