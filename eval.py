import csv
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, multilabel_confusion_matrix
from fashionvgg import FashionDataset, VGGClassifier, make_transforms, pick_device, read_records

CHECKPOINT = "vgg_garments.pt"
TEST_IMAGES = "data/validate/images/test"
TEST_ANNOTATIONS = "data/validate/instances_attributes_val2020.json"
TRAIN_IMAGES = "data/train/images/train"
TRAIN_ANNOTATIONS = "data/train/instances_attributes_train2020.json"
SEED, VALIDATION_FRACTION = 42, 0.1 
MIN_EXAMPLES = 20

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

def top_choice(probs):
    pred = np.zeros_like(probs)
    pred[np.arange(len(probs)), probs.argmax(axis=1)] = 1
    return pred

def macro(true, pred, min_examples=1):
    keep = true.sum(axis=0) >= min_examples
    return f1_score(true[:, keep], pred[:, keep], average="macro", zero_division=0)

def micro(true, pred):
    return f1_score(true, pred, average="micro", zero_division=0)

def validation_records(train_records):
    "Rebuild the validation split exactly as fashionvgg.py's train() does"
    random.seed(SEED)
    file_names = sorted(set(r["file_name"] for r in train_records))
    random.shuffle(file_names)
    validation_files = set(file_names[:max(1, int(len(file_names) * VALIDATION_FRACTION))])
    return [r for r in train_records if r["file_name"] in validation_files]

def evaluate():
    device = pick_device(False)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    cat_names, att_names = checkpoint["category_names"], checkpoint["attribute_names"]
    model = VGGClassifier(len(cat_names), len(att_names), variant=checkpoint["variant"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    transform = make_transforms(checkpoint["image_size"], training=False)

    records, cat_map, att_map, _, _ = read_records(TEST_ANNOTATIONS)
    dataset = FashionDataset(records, Path(TEST_IMAGES), cat_map, att_map, transform, training=False)
    cat_probs, cat_true, att_probs, att_true = run_model(model, DataLoader(dataset, batch_size=32), device)

    train_records, train_cat_map, train_att_map, _, _ = read_records(TRAIN_ANNOTATIONS)
    train_cat = np.zeros((len(train_records), len(train_cat_map)))
    train_att = np.zeros((len(train_records), len(train_att_map)))
    for row, r in enumerate(train_records):
        train_cat[row, train_cat_map[r["category_id"]]] = 1
        for a in r["attribute_ids"]: train_att[row, train_att_map[a]] = 1
    base_cat = baseline(train_cat, len(cat_true))
    base_att = baseline(train_att, len(att_true))

    # attribute cutoff chosen on the validation split, never on test
    val = FashionDataset(validation_records(train_records), Path(TRAIN_IMAGES), train_cat_map, train_att_map, transform, training=False)
    _, _, val_att_probs, val_att_true = run_model(model, DataLoader(val, batch_size=32), device)
    cutoff = max(np.arange(0.05, 0.55, 0.05), key=lambda t: macro(val_att_true, val_att_probs >= t))
    
    # 2. updated scoring: one category per garment, attribute cutoff from validation, only labels in the test set
    cat_pred, att_pred = top_choice(cat_probs), att_probs >= cutoff
    print(f"Evaluated {len(records)} garment crops from {len({r['file_name'] for r in records})} images")
    print(f"Top category (attribute cutoff {cutoff:.2f} from validation):")
    print(f"  Categories: VGG macro-F1 {macro(cat_true, cat_pred):.4f}, baseline {macro(cat_true, base_cat):.4f} | "
          f"{MIN_EXAMPLES}+ test examples {macro(cat_true, cat_pred, MIN_EXAMPLES):.4f} | accuracy {micro(cat_true, cat_pred):.4f}")
    print(f"  Attributes: VGG macro-F1 {macro(att_true, att_pred):.4f}, baseline {macro(att_true, base_att):.4f} | "
          f"{MIN_EXAMPLES}+ test examples {macro(att_true, att_pred, MIN_EXAMPLES):.4f} | micro-F1 {micro(att_true, att_pred):.4f}")

    with open("per_label_f1.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["label", "type", "f1", "TN", "FP", "FN", "TP"])
        for kind, names, true, pred in (
            ("category", cat_names, cat_true, cat_pred),
            ("attribute", att_names, att_true, att_pred),
        ):
            f1s = f1_score(true, pred, average=None, zero_division=0)
            for name, f1, matrix in zip(names, f1s, multilabel_confusion_matrix(true, pred)):
                writer.writerow([name, kind, round(f1, 4), *matrix.ravel()])

    # 3 test garments with the most mistakes
    worst = np.lexsort(((att_true != att_pred).sum(axis=1), (cat_true != cat_pred).sum(axis=1)))[::-1][:3]
    for i in worst:
        true_names = [cat_names[j] for j in np.flatnonzero(cat_true[i])]
        pred_names = [cat_names[j] for j in np.flatnonzero(cat_pred[i])]
        print(f"{records[i]['file_name']} box {records[i]['bbox']}: true {true_names}, predicted {pred_names}")

if __name__ == "__main__":
    evaluate()
