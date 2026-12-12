"""Garment-type confusion matrix on the test set: which types the original VGG11 mistakes for which.
Run from the project folder: python evaluation/confusions.py"""
import sys
sys.path.insert(0, ".")
import csv
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from fashionvgg import FashionDataset, VGGClassifier, make_transforms, pick_device, read_records
from eval import CHECKPOINT, TEST_IMAGES, TEST_ANNOTATIONS, run_model

device = pick_device(False)
ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
names = ckpt["category_names"]
model = VGGClassifier(len(names), len(ckpt["attribute_names"]), variant=ckpt["variant"]).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
records, cat_map, att_map, _, _ = read_records(TEST_ANNOTATIONS)
data = FashionDataset(records, Path(TEST_IMAGES), cat_map, att_map, make_transforms(ckpt["image_size"], training=False), training=False)
probs, true, _, _ = run_model(model, DataLoader(data, batch_size=32), device)

true_idx, pred_idx = true.argmax(axis=1), probs.argmax(axis=1)
matrix = np.zeros((len(names), len(names)), dtype=int)
np.add.at(matrix, (true_idx, pred_idx), 1)

Path("evaluation/results").mkdir(parents=True, exist_ok=True)
with open("evaluation/results/confusion_matrix.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["true \\ predicted"] + names)
    for name, row in zip(names, matrix):
        writer.writerow([name] + list(row))

for j, name in enumerate(names):
    total, right = matrix[j].sum(), matrix[j, j]
    if total == 0 or right == total:
        continue
    wrong = [(matrix[j, k], names[k]) for k in np.argsort(-matrix[j]) if k != j and matrix[j, k] > 0]
    mark = "  <- F1 0" if right == 0 and matrix[:, j].sum() == 0 else ""
    print(f"{name}: {right}/{total} right{mark}")
    print("   predicted as: " + ", ".join(f"{other} {count}" for count, other in wrong))
