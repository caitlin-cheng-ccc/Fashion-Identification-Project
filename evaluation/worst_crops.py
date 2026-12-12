"""Save the 3 worst test predictions (the same 3 eval.py prints): each full photo and the garment's box crop.
Run from the project folder: python evaluation/worst_crops.py"""
import sys
sys.path.insert(0, ".")
import argparse
import shutil
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from fashionvgg import FashionDataset, VGGClassifier, make_transforms, pick_device, read_records
from eval import CHECKPOINT, TEST_IMAGES, TEST_ANNOTATIONS, run_model, top_choice

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cutoff", type=float, default=0.10, help="attribute cutoff (eval.py picks 0.10 on validation)")
parser.add_argument("--output", type=Path, default=Path("evaluation/results/worst_predictions"))
args = parser.parse_args()

device = pick_device(False)
ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
cat_names = ckpt["category_names"]
model = VGGClassifier(len(cat_names), len(ckpt["attribute_names"]), variant=ckpt["variant"]).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
records, cat_map, att_map, _, _ = read_records(TEST_ANNOTATIONS)
data = FashionDataset(records, Path(TEST_IMAGES), cat_map, att_map, make_transforms(ckpt["image_size"], training=False), training=False)
cat_probs, cat_true, att_probs, att_true = run_model(model, DataLoader(data, batch_size=32), device)
cat_pred, att_pred = top_choice(cat_probs), att_probs >= args.cutoff

args.output.mkdir(parents=True, exist_ok=True)
worst = np.lexsort(((att_true != att_pred).sum(axis=1), (cat_true != cat_pred).sum(axis=1)))[::-1][:3]
for i in worst:
    r = records[i]
    short = Path(r["file_name"]).stem[:8]
    x, y, w, h = r["bbox"]
    shutil.copy(Path(TEST_IMAGES) / r["file_name"], args.output / f"worst_full_{short}.jpg")
    Image.open(Path(TEST_IMAGES) / r["file_name"]).convert("RGB").crop((x, y, x + w, y + h)).save(args.output / f"worst_crop_{short}.jpg")
    true_name = cat_names[cat_true[i].argmax()]
    pred_name = cat_names[cat_pred[i].argmax()]
    print(f"{r['file_name']} box {r['bbox']}: true {true_name}, predicted {pred_name}")
print(f"Saved to {args.output}")
