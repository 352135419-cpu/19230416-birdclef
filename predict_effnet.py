import os
import librosa
import numpy as np
import torch
import torch.nn as nn

from torchvision.models import efficientnet_b0


MODEL_PATH = r"D:\kaggle\output\effnet_bird_80_best_model.pth"
CLASS_PATH = r"D:\kaggle\output\effnet_80_classes.npy"

SR = 32000
DURATION = 5
N_MELS = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_mel(file_path):
    y, sr = librosa.load(file_path, sr=SR)

    need_len = SR * DURATION

    if len(y) < need_len:
        y = np.pad(y, (0, need_len - len(y)))
    else:
        start = (len(y) - need_len) // 2
        y = y[start:start + need_len]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=N_MELS,
        n_fft=2048,
        hop_length=512,
        fmax=16000
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

    x = torch.tensor(mel_db, dtype=torch.float32)
    x = x.unsqueeze(0)
    x = x.repeat(3, 1, 1)
    x = x.unsqueeze(0)

    return x


def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    classes = np.load(CLASS_PATH, allow_pickle=True)
    num_classes = len(classes)

    model = efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, classes


def predict_bird(file_path):
    model, classes = load_model()

    x = extract_mel(file_path)
    x = x.to(device)

    with torch.no_grad():
        output = model(x)
        prob = torch.softmax(output, dim=1)[0]

    top_probs, top_idxs = torch.topk(prob, k=3)

    results = []

    for rank, (p, idx) in enumerate(zip(top_probs, top_idxs), start=1):
        label = classes[idx.item()]
        confidence = p.item()
        results.append((rank, label, confidence))

    return results


if __name__ == "__main__":
    print("BirdCLEF2026 EfficientNet-B0 80类鸟类声音识别")
    print("当前设备:", device)

    file_path = input("请输入音频路径：").strip().replace('"', "")

    if not os.path.exists(file_path):
        print("文件不存在，请检查路径")
    else:
        results = predict_bird(file_path)

        print("\nTop-3 识别结果：")
        for rank, label, conf in results:
            print(f"{rank}. {label}    置信度: {conf:.4f}")