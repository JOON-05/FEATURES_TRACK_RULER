# AI Omni-Tracker Matrix
A real-time, computer vision dashboard built with Python, OpenCV, and the modern MediaPipe Tasks API. This application concurrently runs dense facial mesh mapping and 21-joint skeletal hand tracking to measure dynamic biometric proportions in a fully resizable fullscreen interface.

##  Features
- **Dual-Pipeline Inference:** Processes face and hand tracking models simultaneously in a single execution loop without thread lockups.
- **Biometric Proportion Analytics:** Calculates real-time physical distances (in cm) from the nose bridge anchor to the inner eye corners and cupid's bow.
- **Interactive Hand Ruler:** Maps distance metrics between the thumb tip and index fingertip on the fly.

##  Tech Stack
- Python, OpenCV, MediaPipe (Tasks API), NumPy

##  Setup & Installation

1. **Install dependencies:**
   ```bash
   pip install opencv-python mediapipe numpy