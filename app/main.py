# DeepFake Detection System

An end-to-end pipeline that detects manipulated (deepfake) videos using a PyTorch model, served in real time through a Streamlit web app.

## Overview

Upload a video, and the app extracts frames, preprocesses them, runs them through a trained PyTorch model, and returns a **Real / Fake** verdict with a confidence score.

## How It Works

```
Video upload -> Frame extraction -> Preprocessing -> Model inference -> Confidence-based classification -> Result in UI
```

1. **Video upload:** the user uploads a video through the Streamlit interface.
2. **Frame extraction:** a sequence of 20 frames is extracted from the video using OpenCV.
3. **Preprocessing:** each frame is resized to 112x112 and normalized with ImageNet mean and standard deviation.
4. **Model inference:** the PyTorch model processes the frame sequence and outputs a single prediction with a confidence score.
5. **Classification:** the video is labeled **REAL** or **FAKE**. Predictions below 70% confidence are flagged as low confidence.

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Deep learning | PyTorch, torchvision |
| Video / image processing | OpenCV |
| Web app | Streamlit |

## Model Details

- **Task:** binary video classification (Real vs Fake)
- **Model:** `DeepfakeDetector` (PyTorch), 2 output classes
- **Input:** sequence of 20 frames per video, resized to 112x112
- **Normalization:** ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
- **Output:** predicted class (1 = Real, 0 = Fake) with a confidence percentage
- **Low-confidence threshold:** 70%

## Project Structure

```
.
├── app/                # App components
├── model/              # Model definition
├── utils/              # Dataset loading, preprocessing and prediction helpers
├── app.py              # Streamlit entry point
├── requirements.txt    # Dependencies
├── sample.mp4          # Sample video for testing
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/deepfake-detection-system.git
cd deepfake-detection-system
```

### 2. Create an environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

## Usage

1. Open the app.
2. Upload a video file (MP4 / AVI / MOV), or use the included `sample.mp4` to try it quickly.
3. Wait for processing.
4. View the prediction (REAL / FAKE) and the confidence score.

## Limitations

- Performance depends on the training data and may drop on unseen manipulation methods.
- Works best on clear, front-facing faces; heavy compression or low light can reduce accuracy.
- Not intended as the sole source of truth for high-stakes decisions.

## Future Work

- Test on more datasets for better generalization
- Add explainability (e.g. Grad-CAM heatmaps)
- Improve handling of low-confidence predictions
