# DeepFake Detection System

An end-to-end pipeline that detects manipulated (deepfake) faces in videos, served in real time through a Streamlit web app.

**Live demo:** [add your deployed app link here]

![App screenshot](assets/demo.png)
<!-- Add a screenshot of the app to an assets/ folder and keep this line. -->

---

## Overview

Upload a video, and the app extracts frames, preprocesses the detected faces, runs them through a trained PyTorch model, and returns a **Real / Fake** verdict with a confidence score.

## How It Works

```
Video upload -> Frame extraction -> Face preprocessing -> Model inference -> Confidence-based classification -> Result in UI
```

1. **Video upload:** the user uploads a video through the Streamlit interface.
2. **Frame extraction:** OpenCV samples frames from the video.
3. **Preprocessing:** frames are resized and normalized to match the model's input.
4. **Model inference:** a PyTorch model scores each frame.
5. **Classification:** frame-level scores are aggregated into a final prediction with a confidence value. Videos below the confidence threshold are flagged as uncertain.

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Deep learning | PyTorch |
| Video / image processing | OpenCV |
| Web app | Streamlit |

## Model Details

- **Architecture:** [e.g. CNN / EfficientNet / ResNet, fill in]
- **Dataset:** [e.g. FaceForensics++ / DFDC / Celeb-DF, fill in]
- **Input size:** [e.g. 224x224]
- **Frames sampled per video:** [e.g. every Nth frame / 16 frames]
- **Aggregation method:** [e.g. mean of frame probabilities]
- **Confidence threshold:** [e.g. 0.5]

## Results

| Metric | Value |
|---|---|
| Accuracy | [fill in] |
| Precision | [fill in] |
| Recall | [fill in] |
| F1-score | [fill in] |

Evaluated on: [test split / dataset name]

## Project Structure

```
.
├── app.py              # Streamlit app
├── model/              # Model definition and weights
├── utils/              # Frame extraction and preprocessing helpers
├── requirements.txt
└── README.md
```
<!-- Adjust to match your actual repo layout. -->

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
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
2. Upload a video file (MP4 / AVI / MOV).
3. Wait for processing.
4. View the prediction and confidence score.

## Limitations

- Performance depends on the training data and may drop on unseen manipulation methods.
- Works best on clear, front-facing faces; heavy compression or low light can reduce accuracy.
- Not intended as a sole source of truth for high-stakes decisions.

## Future Work

- Add temporal modeling across frames
- Test on more datasets for better generalization
- Add explainability (e.g. Grad-CAM heatmaps)

## Author

**Sneha Singh**
GitHub: [add link] | LinkedIn: [add link]
