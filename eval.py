import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, multilabel_confusion_matrix
from fashionvgg import FashionDataset, VGGClassifier, make_transforms, pick_device, read_records

def run_model(model, loader, device):
    cat_scores, cat_true, att_probs, att_true = [], [], [], []
    with torch.no_grad():
        for images, categories, attributes in loader:
            category_logits, attribute_logits = model(images.to(device))
            cat_scores.append(category_logits.cpu())
            att_probs.append(torch.sigmoid(attribute_logits).cpu())
            cat_true.append(categories)
            att_true.append(attributes)
    return [torch.cat(x).numpy() for x in (cat_scores, cat_true, att_probs, att_true)]

def baseline(train_true, num_test):
    "Predict the most common training labels for every image"
    k = max(1, round(train_true.sum(axis=1).mean()))
    top = np.argsort(-train_true.mean(axis=0))[:k]
    prediction = np.zeros((num_test, train_true.shape[1]))
    prediction[:, top] = 1
    return prediction

def evaluate(args):
    device = pick_device(args.cpu)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cat_names, att_names = checkpoint["category_names"], checkpoint["attribute_names"]
    model = VGGClassifier(len(cat_names), len(att_names), variant=checkpoint["variant"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records, cat_map, att_map, test_cat_names, test_att_names = read_records(args.annotations)
    if test_cat_names != cat_names or test_att_names != att_names:
        raise ValueError("Evaluation label order differs from the checkpoint.")
    if args.exclude_images:
        excluded = set(args.exclude_images.read_text(encoding="utf-8").splitlines())
        records = [record for record in records if record["file_name"] not in excluded]

    train_records = None
    if args.train_annotations:
        train_records, train_cat_map, train_att_map, train_cat_names, train_att_names = read_records(args.train_annotations)
        if train_cat_names != cat_names or train_att_names != att_names:
            raise ValueError("Training label order differs from the checkpoint.")
        train_files = {record["file_name"] for record in train_records}
        if any(record["file_name"] in train_files for record in records):
            raise ValueError("Evaluation images overlap with the training annotation file.")

    if not records:
        raise ValueError("No garment crops available for evaluation.")
    dataset = FashionDataset(records, args.images, cat_map, att_map,
                             make_transforms(checkpoint["image_size"], training=False),
                             training=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    cat_scores, cat_true, att_probs, att_true = run_model(model, loader, device)
    cat_top1 = cat_scores.argmax(axis=1)
    cat_pred = np.eye(len(cat_names), dtype=bool)[cat_top1]
    att_pred = att_probs >= 0.5

    print(f"Evaluated {len(records)} garment crops from {len({r['file_name'] for r in records})} images")
    print(f"Category accuracy (top-1): {np.mean(cat_true.argmax(axis=1) == cat_top1):.4f}")
    print(f"Category macro-F1: {f1_score(cat_true, cat_pred, average='macro', zero_division=0):.4f}")
    print(f"Attribute macro-F1: {f1_score(att_true, att_pred, average='macro', zero_division=0):.4f}")
    print(f"Attribute micro-F1: {f1_score(att_true, att_pred, average='micro', zero_division=0):.4f}")

    if train_records is not None:
        train_cat = np.zeros((len(train_records), len(train_cat_map)), dtype=bool)
        train_att = np.zeros((len(train_records), len(train_att_map)), dtype=bool)
        for row, record in enumerate(train_records):
            train_cat[row, train_cat_map[record["category_id"]]] = True
            for attribute in record["attribute_ids"]:
                train_att[row, train_att_map[attribute]] = True
        for head, true, train in (("Category", cat_true, train_cat), ("Attribute", att_true, train_att)):
            score = f1_score(true, baseline(train, len(true)), average="macro", zero_division=0)
            print(f"{head} baseline macro-F1: {score:.4f}")

    with args.per_label_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "type", "f1", "TN", "FP", "FN", "TP"])
        for kind, names, true, pred in (("category", cat_names, cat_true, cat_pred), ("attribute", att_names, att_true, att_pred)):
            f1s = f1_score(true, pred, average=None, zero_division=0)
            for name, f1, m in zip(names, f1s, multilabel_confusion_matrix(true, pred)):
                writer.writerow([name, kind, round(f1, 4), *m.ravel()])

    worst = np.argsort(-(cat_true != cat_pred).sum(axis=1))[:3]
    for i in worst:
        true_names = [cat_names[j] for j in np.flatnonzero(cat_true[i])]
        pred_names = [cat_names[j] for j in np.flatnonzero(cat_pred[i])]
        print(f"{records[i]['file_name']}: true {true_names}, predicted {pred_names}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate VGG on held-out Fashionpedia garment crops.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, help="Check image overlap and report a training-label baseline.")
    parser.add_argument("--exclude-images", type=Path, help="Text file of image filenames to exclude, one per line.")
    parser.add_argument("--per-label-csv", type=Path, default=Path("per_label_f1.csv"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
