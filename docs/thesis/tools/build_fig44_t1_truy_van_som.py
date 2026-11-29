"""Hình 4.4 (t1-truy-van-som.png): lượt T1 F1 trạng thái 7, chế độ theo sự kiện.

Quy ước hiển thị: chỉ lật dọc khung hình thô (OpenGL) -> đúng hướng camera thật,
thống nhất với Hình 4.3 (scripts/generate_failure_figure.py). Phép xoay 180 độ chỉ
là quy ước ảnh đầu vào của X-VLA, không dùng để hiển thị.
Crop là ảnh gương của crop cũ trong khung xoay 180 độ,
nên nội dung từng ô giống hệt bản cũ, chỉ hết bị soi gương.
"""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
EP = REPO / "experiments/evaluation/decision_event_dev12_t1_t3_20261120_wsl/episodes/T1_F1_seen_state7"
OUT = REPO / "docs/thesis/latex/figures/t1-truy-van-som.png"
STEPS = (0, 142, 409, 1000)
W, H, PAD, HGAP, VGAP = 240, 180, 4, 4, 8
# Old crops (rotated-180 frame): agentview x=12,y=56; wrist x=2,y=52. Mirror x for vflip frame.
CROPS = {"agentview_image": (256 - W - 12, 56), "robot0_eye_in_hand_image": (256 - W - 2, 52)}


def frame(video, index):
    cap = cv2.VideoCapture(str(EP / f"{video}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, img = cap.read()
    assert ok, (video, index)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[::-1]  # vertical flip only


def main():
    canvas = np.full((2 * PAD + 2 * H + VGAP, 2 * PAD + 4 * W + 3 * HGAP, 3), 255, np.uint8)
    for row, (video, (x, y)) in enumerate(CROPS.items()):
        for col, step in enumerate(STEPS):
            top, left = PAD + row * (H + VGAP), PAD + col * (W + HGAP)
            canvas[top:top + H, left:left + W] = frame(video, step)[y:y + H, x:x + W]
    Image.fromarray(canvas).save(OUT)
    print("saved", OUT, canvas.shape)


if __name__ == "__main__":
    main()
