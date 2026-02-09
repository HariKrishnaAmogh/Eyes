# Eyes 👁️  
### Real-Time Facial Stress & Agitation Analysis

Eyes is a real-time computer vision system that analyzes facial landmarks to estimate stress and agitation levels from live webcam input. The project focuses on interpretable, landmark-based feature extraction rather than black-box emotion classifiers.

---

## Features

- Real-time face detection and multi-face tracking
- Facial landmark extraction (eyes, brows, jaw, mouth, nose)
- Stress & agitation scoring using:
  - Eye openness
  - Brow furrow intensity
  - Jaw clench estimation
- Per-face stress visualization and ID tracking
- Designed for research, security, and human-centered ML applications

---

## Demo

Below is an example of the system running in real time:

![Demo](demo.png)

---

## How It Works

The system follows a modular pipeline:

1. **Face Detection**
   - Detects faces from live webcam frames

2. **Landmark Extraction**
   - Extracts facial landmarks using MediaPipe

3. **Feature Extraction**
   - Computes physiological stress indicators from landmarks

4. **Visualization**
   - Displays tracked faces, IDs, and stress indicators in real time

---

## Installation 📦

1. Clone the Repository:
    ```bash
    git clone https://github.com/HariKrishnaAmogh/Eyes.git
    cd Eyes

2. Create & Activate a Virtual Environment:
    ```bash
    # If on MacOS/Linux
    python3 -m venv venv  
    source venv/bin/activate

    #If on Windows
    python -m venv venv 
    venv\Scripts\activate

    #If you see a permission error (Execution Policy Restriction), Run this command:
    Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

3. Install Dependencies:
    ```bash
    pip install -r requirements.txt

4. Run the Main Script:
    ```bash
    python test_camera.py

## Project Structure:
core/
|-- face_detection.py      # Face detection logic
|-- landmarks.py           # Facial landmark extraction
|-- feature_extraction.py  # Stress-related feature computation
|-- tracking.py            # Multi-face centroid tracking






