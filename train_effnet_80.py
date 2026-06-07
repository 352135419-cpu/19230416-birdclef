import os
import random
import librosa
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


DATA_DIR = r"D:\kaggle\birdclef-2026\train_audio"
OUTPUT_DIR = r"D:\kaggle\output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(OUTPUT_DIR, "effnet_bird_80_best_model.pth")
CLASS_PATH = os.path.join(OUTPUT_DIR, "effnet_80_classes.npy")
ACC_PATH = os.path.join(OUTPUT_DIR, "effnet_80_accuracy.png")
LOSS_PATH = os.path.join(OUTPUT_DIR, "effnet_80_loss.png")


SR = 32000
DURATION = 5
N_MELS = 128

TOP_N_CLASSES = 80
MAX_PER_CLASS = None

EPOCHS = 40
BATCH_SIZE = 24
LEARNING_RATE = 3e-4
RANDOM_SEED = 42


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_SEED)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前使用设备:", device)


def augment_audio(y):
    if random.random() < 0.5:
        y = y * random.uniform(0.8, 1.2)

    if random.random() < 0.5:
        shift = random.randint(-SR // 2, SR // 2)
        y = np.roll(y, shift)

    if random.random() < 0.5:
        noise = np.random.randn(len(y))
        y = y + 0.003 * noise

    return y


def extract_mel(file_path, augment=False):
    y, sr = librosa.load(file_path, sr=SR)

    need_len = SR * DURATION

    if len(y) < need_len:
        y = np.pad(y, (0, need_len - len(y)))
    else:
        if augment:
            start = random.randint(0, len(y) - need_len)
        else:
            start = (len(y) - need_len) // 2

        y = y[start:start + need_len]

    if augment:
        y = augment_audio(y)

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

    return mel_db.astype(np.float32)


def spec_augment(mel):
    _, freq, time = mel.shape

    if random.random() < 0.5:
        f = random.randint(0, 16)
        f0 = random.randint(0, max(1, freq - f))
        mel[:, f0:f0 + f, :] = 0

    if random.random() < 0.5:
        t = random.randint(0, 24)
        t0 = random.randint(0, max(1, time - t))
        mel[:, :, t0:t0 + t] = 0

    return mel


class BirdDataset(Dataset):
    def __init__(self, file_paths, labels, is_train=True):
        self.file_paths = file_paths
        self.labels = labels
        self.is_train = is_train

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        file_path = self.file_paths[index]
        label = self.labels[index]

        mel = extract_mel(file_path, augment=self.is_train)
        mel = np.expand_dims(mel, axis=0)
        mel = torch.tensor(mel, dtype=torch.float32)

        if self.is_train:
            mel = spec_augment(mel)

        mel = mel.repeat(3, 1, 1)

        label = torch.tensor(label, dtype=torch.long)

        return mel, label


print("\n开始读取类别...")

class_counts = {}

for bird_name in os.listdir(DATA_DIR):
    bird_path = os.path.join(DATA_DIR, bird_name)

    if not os.path.isdir(bird_path):
        continue

    audio_files = [
        f for f in os.listdir(bird_path)
        if f.endswith(".ogg")
    ]

    class_counts[bird_name] = len(audio_files)


top_classes = [
    item[0]
    for item in sorted(
        class_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )[:TOP_N_CLASSES]
]

print("本次使用类别数:", len(top_classes))
print("类别列表:", top_classes)


file_paths = []
labels = []

for bird_name in top_classes:
    bird_path = os.path.join(DATA_DIR, bird_name)

    audio_files = [
        f for f in os.listdir(bird_path)
        if f.endswith(".ogg")
    ]

    if MAX_PER_CLASS is not None:
        audio_files = audio_files[:MAX_PER_CLASS]

    print(f"{bird_name}: {len(audio_files)} 条")

    for audio_name in audio_files:
        file_paths.append(os.path.join(bird_path, audio_name))
        labels.append(bird_name)


encoder = LabelEncoder()
labels_encoded = encoder.fit_transform(labels)

np.save(CLASS_PATH, encoder.classes_)

print("\n样本总数:", len(file_paths))
print("类别总数:", len(encoder.classes_))
print("类别文件保存到:", CLASS_PATH)


train_paths, val_paths, train_labels, val_labels = train_test_split(
    file_paths,
    labels_encoded,
    test_size=0.2,
    random_state=RANDOM_SEED,
    stratify=labels_encoded
)

print("训练集数量:", len(train_paths))
print("验证集数量:", len(val_paths))


train_dataset = BirdDataset(train_paths, train_labels, is_train=True)
val_dataset = BirdDataset(val_paths, val_labels, is_train=False)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


num_classes = len(encoder.classes_)

weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=torch.cuda.is_available()
)


def train_one_epoch(model, loader):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    loop = tqdm(loader, desc="训练中", leave=False)

    for x, y in loop:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            output = model(x)
            loss = criterion(output, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)

        pred = torch.argmax(output, dim=1)

        all_preds.extend(pred.detach().cpu().numpy())
        all_labels.extend(y.detach().cpu().numpy())

        loop.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)

    return avg_loss, acc


def evaluate(model, loader):
    model.eval()

    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        loop = tqdm(loader, desc="验证中", leave=False)

        for x, y in loop:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                output = model(x)
                loss = criterion(output, y)

            total_loss += loss.item() * x.size(0)

            pred = torch.argmax(output, dim=1)

            all_preds.extend(pred.detach().cpu().numpy())
            all_labels.extend(y.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)

    return avg_loss, acc, all_labels, all_preds


best_val_acc = 0.0
patience = 10
wait = 0

train_acc_list = []
val_acc_list = []
train_loss_list = []
val_loss_list = []

print("\n开始训练 EfficientNet-B0 80类模型...")

for epoch in range(EPOCHS):
    print(f"\n第 {epoch + 1}/{EPOCHS} 轮")

    train_loss, train_acc = train_one_epoch(model, train_loader)
    val_loss, val_acc, val_true, val_pred = evaluate(model, val_loader)

    scheduler.step(val_acc)

    train_loss_list.append(train_loss)
    val_loss_list.append(val_loss)
    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)

    print(
        f"训练损失: {train_loss:.4f} | "
        f"训练准确率: {train_acc:.4f} | "
        f"验证损失: {val_loss:.4f} | "
        f"验证准确率: {val_acc:.4f}"
    )

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        wait = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": encoder.classes_,
                "num_classes": num_classes,
                "sr": SR,
                "duration": DURATION,
                "n_mels": N_MELS
            },
            MODEL_PATH
        )

        print("当前模型效果更好，已保存:", MODEL_PATH)
    else:
        wait += 1

    if wait >= patience:
        print("验证集效果连续多轮没有提升，提前结束训练")
        break


checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

val_loss, val_acc, val_true, val_pred = evaluate(model, val_loader)

print("\n最佳验证集准确率:", val_acc)

print("\n分类报告:")
print(
    classification_report(
        val_true,
        val_pred,
        target_names=encoder.classes_,
        zero_division=0
    )
)


plt.figure(figsize=(8, 5))
plt.plot(train_acc_list, label="train accuracy")
plt.plot(val_acc_list, label="val accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("EfficientNet-B0 80 Classes Accuracy")
plt.legend()
plt.savefig(ACC_PATH)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(train_loss_list, label="train loss")
plt.plot(val_loss_list, label="val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("EfficientNet-B0 80 Classes Loss")
plt.legend()
plt.savefig(LOSS_PATH)
plt.close()

print("\n训练结束")
print("最佳模型保存位置:", MODEL_PATH)
print("类别文件保存位置:", CLASS_PATH)
print("准确率曲线保存位置:", ACC_PATH)
print("损失曲线保存位置:", LOSS_PATH)