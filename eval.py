import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, multilabel_confusion_matrix
from fashionvgg import FashionDataset, VGGClassifier, make_transforms, pick_device, read_records

CHECKPOINT = "vgg_garments.pt"
TEST_IMAGES = "data/validate/images/test"
TEST_ANNOTATIONS = "data/validate/instances_attributes_val2020.json"
TRAIN_ANNOTATIONS = "data/train/instances_attributes_train2020.json"

def run_model(model, loader, device):
    cat_probs, cat_true, att_probs, att_true = [], [], [], []
    with torch.no_grad():
        for images, categories, attributes in loader:
            category_logits, attribute_logits = model(images.to(device))
            cat_probs.append(torch.sigmoid(category_logits).cpu())
            att_probs.append(torch.sigmoid(attribute_logits).cpu())
            cat_true.append(categories)
            att_true.append(attributes)
    return [torch.cat(x).numpy() for x in (cat_probs, cat_true, att_probs, att_true)]

def baseline(train_true, num_test):
    "Predict the most common training labels for every image"
    k = max(1, round(train_true.sum(axis=1).mean()))
    top = np.argsort(-train_true.mean(axis=0))[:k]
    prediction = np.zeros((num_test, train_true.shape[1]))
    prediction[:, top] = 1
    return prediction

def evaluate():
    device = pick_device(False)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    cat_names, att_names = checkpoint["category_names"], checkpoint["attribute_names"]
    model = VGGClassifier(len(cat_names), len(att_names), variant=checkpoint["variant"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records, cat_map, att_map, _, _ = read_records(TEST_ANNOTATIONS)
    dataset = FashionDataset(records, Path(TEST_IMAGES), cat_map, att_map, make_transforms(checkpoint["image_size"], training=False), training=False)
    cat_probs, cat_true, att_probs, att_true = run_model(model, DataLoader(dataset, batch_size=32), device)
    cat_pred = cat_probs >= 0.5
    att_pred = att_probs >= 0.5

    train_records, train_cat_map, train_att_map, _, _ = read_records(TRAIN_ANNOTATIONS)
    train_cat = np.zeros((len(train_records), len(train_cat_map)))
    train_att = np.zeros((len(train_records), len(train_att_map)))
    for row, r in enumerate(train_records):
        train_cat[row, train_cat_map[r["category_id"]]] = 1
        for a in r["attribute_ids"]: train_att[row, train_att_map[a]] = 1

    # Macro-F1: VGG vs. baseline
    for head, true, pred, train in (("Categories", cat_true, cat_pred, train_cat), ("Attributes", att_true, att_pred, train_att)):
        vgg = f1_score(true, pred, average="macro", zero_division=0)
        base = f1_score(true, baseline(train, len(true)), average="macro", zero_division=0)
        print(f"{head}: VGG macro-F1 {vgg:.4f}, baseline macro-F1 {base:.4f}")

    # Per-label F1 and category confusion matrices
    with open("per_label_f1.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "type", "f1", "TN", "FP", "FN", "TP"])
        for kind, names, true, pred in (("category", cat_names, cat_true, cat_pred), ("attribute", att_names, att_true, att_pred)):
            f1s = f1_score(true, pred, average=None, zero_division=0)
            for name, f1, m in zip(names, f1s, multilabel_confusion_matrix(true, pred)):
                writer.writerow([name, kind, round(f1, 4), *m.ravel()])

    # garments with the most mistakes
    worst = np.lexsort(((att_true != att_pred).sum(axis=1), (cat_true != cat_pred).sum(axis=1)))[::-1][:3]
    for i in worst:
        true_names = [cat_names[j] for j in np.flatnonzero(cat_true[i])]
        pred_names = [cat_names[j] for j in np.flatnonzero(cat_pred[i])]
        print(f"{records[i]['file_name']} box {records[i]['bbox']}: true {true_names}, predicted {pred_names}")

if __name__ == "__main__":
    evaluate()