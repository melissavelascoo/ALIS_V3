import cv2
import numpy as np
from paths import LSTM_DATASET_DIR, LSTM_SPLITS_DIR

raw_videos_dir = LSTM_DATASET_DIR / "raw_videos"

VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv", ".wmv", ".m4v"}

data = np.load(str(LSTM_SPLITS_DIR / "dataset_10fold.npz"), allow_pickle=False)
used = set(data["sources"].astype(str).tolist())

short_clips = []
low_hand_or_dup = []

for action_dir in sorted(d for d in raw_videos_dir.iterdir() if d.is_dir()):
    action = action_dir.name
    for vpath in sorted(action_dir.iterdir()):
        if not (vpath.is_file() and vpath.suffix.lower() in VIDEO_EXTS):
            continue
        key = f"{action}/{vpath.name}"
        if key in used:
            continue

        cap = cv2.VideoCapture(str(vpath))
        n_frames = 0
        while cap.isOpened():
            ret, _ = cap.read()
            if not ret:
                break
            n_frames += 1
        cap.release()

        if n_frames < 30:
            short_clips.append((key, n_frames))
        else:
            low_hand_or_dup.append((key, n_frames))

print(f"Usados en dataset_10fold.npz: {len(used)}")
print(f"No usados totales:            {len(short_clips) + len(low_hand_or_dup)}")
print(f"  - Por < 30 frames:          {len(short_clips)}")
print(f"  - Con >= 30 frames (baja deteccion de manos o duplicado): {len(low_hand_or_dup)}")