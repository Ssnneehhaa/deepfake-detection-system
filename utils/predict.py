import torch
import numpy as np
import cv2
from torch import nn
from torchvision import transforms
import os

sm = nn.Softmax(dim=1)

im_size = 112
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((im_size, im_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# =========================
# MAIN FUNCTION
# =========================
def predict_video(model, img, original_frame, video_path):

    model.eval()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Video not found or cannot open:", video_path)
        return [-1, 0]

    output_path = video_path.replace(".mp4", "_output.mp4")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps if fps > 0 else 20, (width, height))

    frame_results = []
    frame_count = 0
    max_frames = 50

    print("Processing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Process every 5th frame
        if frame_count % 5 != 0:
            out.write(frame)
            continue

        frame = cv2.resize(frame, (640, 480))
        display_frame = frame.copy()

        # Center crop
        h, w, _ = frame.shape
        x1, y1 = w // 4, h // 4
        x2, y2 = 3 * w // 4, 3 * h // 4

        face = frame[y1:y2, x1:x2]

        if face is None or face.size == 0:
            face = frame

        # Model prediction
        face_tensor = transform(face).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            output = model(face_tensor.to('cpu'))

        if isinstance(output, tuple):
            logits = output[1]
        else:
            logits = output

        probs = sm(logits)

        fake_prob = probs[0][0].item()
        real_prob = probs[0][1].item()

        print("Fake prob:", fake_prob)

        frame_results.append(fake_prob)

        # Draw box
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        text = f"Fake: {fake_prob:.2f} | Real: {real_prob:.2f}"
        cv2.putText(display_frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        out.write(display_frame)

        if len(frame_results) >= max_frames:
            break

    cap.release()
    out.release()

    print("Total frames used:", len(frame_results))

    # =========================
    # FINAL RESULT
    # =========================
    if len(frame_results) == 0:
        print("⚠️ No frames processed — fallback")
        return [-1, 50]

    frame_results = np.array(frame_results)

    # 🔥 Take top confident frames
    top_k = min(15, len(frame_results))
    top_frames = np.sort(frame_results)[-top_k]

    avg_fake = np.mean(top_frames)

    # 🔥 Smoother thresholds
    if avg_fake > 0.65:
        final_prediction = 0  # FAKE
    elif avg_fake < 0.35:
        final_prediction = 1  # REAL
    else:
        final_prediction = -1  # UNCERTAIN

    # 🔥 Better confidence (no fake 100%)
    confidence = abs(avg_fake - 0.5) * 200
    confidence = min(confidence, 95)

    print("\n========== FINAL RESULT ==========")
    print("Prediction:", "FAKE" if final_prediction == 0 else "REAL" if final_prediction == 1 else "UNCERTAIN")
    print("Confidence:", round(confidence, 2))

    return [final_prediction, confidence]