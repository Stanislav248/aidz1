"""Розпізнавання жестів: Teachable Machine (Keras) + OpenCV + Tkinter."""
import os
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

MODEL_PATH = os.path.join("model", "keras_model.h5")
LABELS_PATH = os.path.join("model", "labels.txt")
IMG_SIZE = 224


def load_labels(path):
    labels = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # формат Teachable Machine: "0 Руки вгору"
            parts = line.split(" ", 1)
            labels.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)
    return labels


class GestureApp:
    def __init__(self, root):
        self.root = root
        root.title("Розпізнавання жестів")
        root.configure(bg="#1e1e2e")

        if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
            messagebox.showerror(
                "Модель не знайдено",
                "Покладіть keras_model.h5 і labels.txt у папку model/",
            )
            root.destroy()
            return

        from tensorflow.keras.models import load_model

        self.model = load_model(MODEL_PATH, compile=False)
        self.labels = load_labels(LABELS_PATH)

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Помилка", "Не вдалося відкрити вебкамеру")
            root.destroy()
            return

        self.running = True
        self.mirror = tk.BooleanVar(value=True)

        self.video = tk.Label(root, bg="black")
        self.video.pack(padx=12, pady=12)

        self.gesture_var = tk.StringVar(value="...")
        tk.Label(root, textvariable=self.gesture_var, font=("Segoe UI", 28, "bold"),
                 fg="#a6e3a1", bg="#1e1e2e").pack()

        self.conf_var = tk.StringVar(value="")
        tk.Label(root, textvariable=self.conf_var, font=("Segoe UI", 14),
                 fg="#cdd6f4", bg="#1e1e2e").pack()

        self.bar_frame = tk.Frame(root, bg="#1e1e2e")
        self.bar_frame.pack(fill="x", padx=20, pady=10)
        self.bars = []
        for name in self.labels:
            row = tk.Frame(self.bar_frame, bg="#1e1e2e")
            row.pack(fill="x", pady=2)
            tk.Label(row, text=name, width=16, anchor="w", fg="#cdd6f4",
                     bg="#1e1e2e").pack(side="left")
            canvas = tk.Canvas(row, height=14, bg="#313244", highlightthickness=0)
            canvas.pack(side="left", fill="x", expand=True)
            self.bars.append(canvas)

        controls = tk.Frame(root, bg="#1e1e2e")
        controls.pack(pady=(0, 12))
        tk.Checkbutton(controls, text="Дзеркало", variable=self.mirror,
                       fg="#cdd6f4", bg="#1e1e2e", selectcolor="#313244",
                       activebackground="#1e1e2e").pack(side="left", padx=10)
        tk.Button(controls, text="Вийти", command=self.close).pack(side="left", padx=10)

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.update_frame()

    def predict(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # центральне квадратне обрізання, як у Teachable Machine
        h, w = rgb.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        crop = rgb[y0:y0 + s, x0:x0 + s]
        img = cv2.resize(crop, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
        img = (img / 127.5) - 1.0
        return self.model.predict(img[np.newaxis, ...], verbose=0)[0]

    def update_frame(self):
        if not self.running:
            return
        ok, frame = self.cap.read()
        if ok:
            if self.mirror.get():
                frame = cv2.flip(frame, 1)

            probs = self.predict(frame)
            idx = int(np.argmax(probs))
            self.gesture_var.set(self.labels[idx] if idx < len(self.labels) else str(idx))
            self.conf_var.set(f"Впевненість: {probs[idx] * 100:.1f}%")

            for canvas, p in zip(self.bars, probs):
                canvas.delete("all")
                canvas.update_idletasks()
                canvas.create_rectangle(0, 0, canvas.winfo_width() * float(p), 14,
                                        fill="#89b4fa", width=0)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (640, 480))
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video.configure(image=photo)
            self.video.image = photo

        self.root.after(30, self.update_frame)

    def close(self):
        self.running = False
        if hasattr(self, "cap"):
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    GestureApp(root)
    root.mainloop()
