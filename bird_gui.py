import os
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0


MODEL_PATH = r"D:\kaggle\output\effnet_bird_80_best_model.pth"
CLASS_PATH = r"D:\kaggle\output\effnet_80_classes.npy"
TAXONOMY_PATH = r"D:\kaggle\birdclef-2026\taxonomy.csv"

SR = 32000
DURATION = 5
N_MELS = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_taxonomy():
    if not os.path.exists(TAXONOMY_PATH):
        return {}

    df = pd.read_csv(TAXONOMY_PATH)
    info = {}

    for _, row in df.iterrows():
        label = str(row.get("primary_label", ""))
        info[label] = {
            "common_name": row.get("common_name", "未知"),
            "scientific_name": row.get("scientific_name", "未知")
        }

    return info


taxonomy_info = load_taxonomy()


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


model, classes = load_model()


def predict_bird(file_path):
    x = extract_mel(file_path).to(device)

    with torch.no_grad():
        output = model(x)
        prob = torch.softmax(output, dim=1)[0]

    top_probs, top_idxs = torch.topk(prob, k=3)

    results = []

    for p, idx in zip(top_probs, top_idxs):
        label = classes[idx.item()]
        results.append((label, p.item()))

    return results


def choose_file():
    file_path = filedialog.askopenfilename(
        title="选择鸟鸣音频",
        filetypes=[
            ("Audio Files", "*.ogg *.wav *.mp3"),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    file_path_var.set(file_path)
    status_var.set("正在识别，请稍等...")
    result_var.set("分析中")
    common_var.set("")
    science_var.set("")
    confidence_var.set("")
    progress_bar["value"] = 0

    for item in top_tree.get_children():
        top_tree.delete(item)

    root.update()

    try:
        results = predict_bird(file_path)
        best_label, best_conf = results[0]

        info = taxonomy_info.get(best_label, {})
        common_name = info.get("common_name", "暂无对应英文名")
        scientific_name = info.get("scientific_name", "暂无对应学名")

        result_var.set(best_label)
        common_var.set(f"英文名：{common_name}")
        science_var.set(f"学名：{scientific_name}")
        confidence_var.set(f"置信度：{best_conf:.4f}")
        progress_bar["value"] = best_conf * 100

        for rank, (label, conf) in enumerate(results, start=1):
            bird_info = taxonomy_info.get(label, {})
            cname = bird_info.get("common_name", "未知")

            top_tree.insert(
                "",
                "end",
                values=(rank, label, cname, f"{conf:.4f}")
            )

        status_var.set("识别完成")

    except Exception as e:
        messagebox.showerror("识别失败", str(e))
        status_var.set("识别失败，请重新选择音频")
        result_var.set("识别失败")


root = tk.Tk()
root.title("基于声音的鸟类识别系统")
root.geometry("850x640")
root.resizable(False, False)
root.configure(bg="#EEF3F8")


style = ttk.Style()
style.theme_use("clam")

style.configure(
    "TProgressbar",
    thickness=14,
    troughcolor="#E5E7EB",
    background="#2563EB"
)

style.configure(
    "Treeview",
    font=("Microsoft YaHei", 10),
    rowheight=28
)

style.configure(
    "Treeview.Heading",
    font=("Microsoft YaHei", 10, "bold")
)


title = tk.Label(
    root,
    text="基于声音的鸟类识别系统",
    font=("Microsoft YaHei", 25, "bold"),
    bg="#EEF3F8",
    fg="#111827"
)
title.pack(pady=(24, 4))


subtitle = tk.Label(
    root,
    text="BirdCLEF2026 · EfficientNet-B0 · 80类鸟类识别",
    font=("Microsoft YaHei", 11),
    bg="#EEF3F8",
    fg="#6B7280"
)
subtitle.pack()


main_card = tk.Frame(
    root,
    bg="white",
    width=720,
    height=450,
    highlightbackground="#D1D5DB",
    highlightthickness=1
)
main_card.pack(pady=24)
main_card.pack_propagate(False)


btn = tk.Button(
    main_card,
    text="选择音频并识别",
    command=choose_file,
    font=("Microsoft YaHei", 13, "bold"),
    bg="#2563EB",
    fg="white",
    activebackground="#1D4ED8",
    activeforeground="white",
    relief="flat",
    width=18,
    height=2,
    cursor="hand2"
)
btn.pack(pady=(24, 12))


file_path_var = tk.StringVar(value="暂未选择音频文件")

file_label = tk.Label(
    main_card,
    textvariable=file_path_var,
    font=("Microsoft YaHei", 9),
    bg="white",
    fg="#6B7280",
    wraplength=650,
    justify="center"
)
file_label.pack(pady=(0, 16))


result_var = tk.StringVar(value="等待上传音频")
common_var = tk.StringVar(value="")
science_var = tk.StringVar(value="")
confidence_var = tk.StringVar(value="")


result_label = tk.Label(
    main_card,
    textvariable=result_var,
    font=("Microsoft YaHei", 26, "bold"),
    bg="white",
    fg="#111827"
)
result_label.pack()


common_label = tk.Label(
    main_card,
    textvariable=common_var,
    font=("Microsoft YaHei", 11),
    bg="white",
    fg="#374151"
)
common_label.pack(pady=(4, 0))


science_label = tk.Label(
    main_card,
    textvariable=science_var,
    font=("Microsoft YaHei", 11),
    bg="white",
    fg="#374151"
)
science_label.pack()


confidence_label = tk.Label(
    main_card,
    textvariable=confidence_var,
    font=("Microsoft YaHei", 12, "bold"),
    bg="white",
    fg="#2563EB"
)
confidence_label.pack(pady=(8, 4))


progress_bar = ttk.Progressbar(
    main_card,
    orient="horizontal",
    mode="determinate",
    length=430,
    maximum=100
)
progress_bar.pack(pady=(0, 18))


top_title = tk.Label(
    main_card,
    text="Top-3 预测结果",
    font=("Microsoft YaHei", 12, "bold"),
    bg="white",
    fg="#111827"
)
top_title.pack(pady=(0, 6))


top_tree = ttk.Treeview(
    main_card,
    columns=("rank", "label", "common", "conf"),
    show="headings",
    height=3
)

top_tree.heading("rank", text="排名")
top_tree.heading("label", text="类别标签")
top_tree.heading("common", text="英文名")
top_tree.heading("conf", text="置信度")

top_tree.column("rank", width=60, anchor="center")
top_tree.column("label", width=120, anchor="center")
top_tree.column("common", width=350, anchor="center")
top_tree.column("conf", width=100, anchor="center")

top_tree.pack()


status_var = tk.StringVar(value="请选择一段鸟鸣音频进行识别")

status_label = tk.Label(
    root,
    textvariable=status_var,
    font=("Microsoft YaHei", 10),
    bg="#EEF3F8",
    fg="#6B7280"
)
status_label.pack()


bottom = tk.Label(
    root,
    text=f"模型：EfficientNet-B0 80类    特征：Mel频谱图    设备：{device}",
    font=("Microsoft YaHei", 9),
    bg="#EEF3F8",
    fg="#9CA3AF"
)
bottom.pack(side="bottom", pady=12)


root.mainloop()