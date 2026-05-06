import torch
from torchvision import transforms

from model.model import DeepfakeDetector
from utils.dataset import VideoDataset
from utils.predict import predict_video

# Settings
im_size = 112
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((im_size, im_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# 👉 PUT YOUR VIDEO PATH HERE
video_path = ["C://Users//Sneha//OneDrive//Desktop//deepfake-detection-system//sample.mp4"]

# Dataset
dataset = VideoDataset(video_path, sequence_length=20, transform=train_transforms)

# Model
model = DeepfakeDetector(2)
model.load_state_dict(torch.load("model.pt", map_location="cpu"))  # update path later
model.eval()

# Prediction
for i in range(len(video_path)):
    print("Processing:", video_path[i])

    # 🔥 FIRST get prediction
    frames, original_frame = dataset[i]
    prediction = predict_video(model, frames, original_frame, './')

    # 🔥 THEN use it
    pred_class, confidence = prediction

    # 1 = REAL, 0 = FAKE
    if pred_class == 1:
        label = "REAL"
    else:
        label = "FAKE"

    # Add confidence info
    if confidence < 70:
        label += " (low confidence)"

    print("Final Prediction:", label)