🖐️ Hand Gesture Mouse Controller using Python & MediaPipe

A real-time hand gesture–based virtual mouse controller that allows users to control the system cursor using hand movements captured via a webcam.
The project uses Computer Vision, MediaPipe Hand Tracking, and PyAutoGUI to perform mouse operations like move, click, drag, scroll, and right-click — without touching a physical mouse.

📌 Project Overview

This application:

Detects a single hand in real time using a webcam

Tracks 21 hand landmarks

Recognizes specific finger gestures

Maps gestures to mouse actions

Provides visual feedback and gesture guidance on screen

The system runs completely in real time and works on standard webcams.

✨ Features

🎯 Smooth cursor movement

🖱️ Left click, right click

🧲 Click & drag

📜 Scroll up / down

🖐️ Gesture-based control (no keyboard or mouse)

🎥 Live visual feedback with gesture indicators

🧠 Intelligent gesture priority handling

🧠 Technologies Used

Python

OpenCV

MediaPipe (Hands)

NumPy

PyAutoGUI

Math & Time modules

🖥️ Gesture Controls
Gesture	Description	Action
☝️ Index finger up	Only index finger	Move cursor
✌️ Index + Middle	Pinch fingers	Left click
🤟 Index + Middle + Ring	Hold	Drag
👌 Thumb + Index	Pinch	Right click
🖐️ All 5 fingers open	Palm open	Scroll up / down
✊ Fist / Unknown	No gesture	Idle
📷 Working Principle

Webcam captures frames

MediaPipe detects hand landmarks

Distances & finger states are calculated

Gesture is identified using rules

Corresponding mouse action is triggered

UI shows current mode and guidance

📁 Project Structure
hand-gesture-mouse/
│
├── hand_mouse.py   # Main application file
├── README.md

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/your-username/hand-gesture-mouse.git
cd hand-gesture-mouse

2️⃣ Install Required Libraries
pip install opencv-python mediapipe numpy pyautogui

3️⃣ Run the Application
python hand_mouse.py

🧪 System Requirements

Webcam (internal or external)

Python 3.8+

Windows / macOS / Linux

Good lighting conditions for accurate detection

📊 Visual Feedback

Green box → Active gesture area

Finger status indicators (T, I, M, R, P)

Mode display (MOVE, CLICK, DRAG, SCROLL, IDLE)

Gesture guide on right side of screen
