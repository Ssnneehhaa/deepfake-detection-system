import torch
from torch.utils.data import Dataset
import numpy as np
import cv2


class VideoDataset(Dataset):
    def __init__(self, video_names, sequence_length=20, transform=None):
        self.video_names = video_names
        self.transform = transform
        self.count = sequence_length

        # Load face detector once
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        video_path = self.video_names[idx]
        frames = []

        # 🔥 Better frame sampling across video
        total_frames = 100
        step = max(1, total_frames // self.count)
        start = np.random.randint(0, step)

        for i, frame in enumerate(self.frame_extract(video_path)):

            if frame is None:
                continue

            # 🔥 Sample frames across video
            if i % step != start:
                continue

            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) > 0:
                # 🔥 Take largest face
                faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
                (x, y, w, h) = faces[0]

                # 🔥 Add padding (very important for context)
                pad = int(0.2 * w)

                x = max(0, x - pad)
                y = max(0, y - pad)
                w = min(frame.shape[1] - x, w + 2 * pad)
                h = min(frame.shape[0] - y, h + 2 * pad)

                frame = frame[y:y+h, x:x+w]

            # Apply transform safely
            if self.transform:
                try:
                    original_frame = frame.copy()
                    frame = self.transform(frame)
                    frames.append(frame)
                except:
                    continue

            # Stop when enough frames collected
            if len(frames) == self.count:
                break

        # 🚨 Handle no frames case
        if len(frames) == 0:
            raise ValueError("No frames extracted. Check video path.")

        # Fill remaining frames if needed
        while len(frames) < self.count:
            frames.append(frames[-1])

        frames = torch.stack(frames)

        return frames.unsqueeze(0), original_frame

    def frame_extract(self, path):
        vidObj = cv2.VideoCapture(path)
        success = True

        while success:
            success, image = vidObj.read()
            if success:
                yield image