# Real-Time Facial Mesh & Skeletal Hand Ruler

A real-time, computer vision dashboard suite built with Python, OpenCV, and the modern MediaPipe Tasks API. This repository houses standalone and concurrent inference engines designed to map high-density facial landmark nodes and 21-joint skeletal hand frameworks within an interactive fullscreen dashboard environment.

##  Repository Features

### 1. Unified Dual Skeleton Matrix (`full_matrix_tracker.py`)
- **Dual-Pipeline Inference:** Runs face and hand tracking models concurrently within a single execution loop without thread lockups.
- **Biometric Proportion Analytics:** Calculates real-time distance measurements (in cm) from the nose bridge anchor point to the inner eye corners and cupid's bow.
- **Interactive Ruler:** Traces dynamic fingertip distance metrics between your thumb and index tips on the fly.

### 2. Standalone Hand Tracking Ruler (`hand_tracker.py`)
- **Lightweight Core Matrix:** Strips away the heavy face mesh tracking pipeline to focus strictly on ultra-fast, high-performance hand landmarking.
- **21-Joint Skeletal Mapping:** Visualizes complete digital bone lines and live millimeter tracking nodes in a dedicated workspace.

##  Tech Stack
- **Language:** Python 3.13+
- **Libraries:** OpenCV, MediaPipe (Tasks API), NumPy

##  Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_GITHUB_USERNAME/HAND_TRACK_RULER.git](https://github.com/YOUR_GITHUB_USERNAME/HAND_TRACK_RULER.git)
   cd HAND_TRACK_RULER
