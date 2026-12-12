"""Compare VGG11, ResNet-50, and the two combined (plain average, one weight, per-label weights)."""
import sys
sys.path.insert(0, ".")
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from fashionvgg import FashionDataset, VGGClassifier, make_transforms, pick_device, read_records
from fashionresnet import ResNetClassifier, blend, category_weights, attribute_weights, MIN_VALIDATION_EXAMPLES
from eval import (TEST_IMAGES, TEST_ANNOTATIONS, TRAIN_IMAGES, TRAIN_ANNOTATIONS,
                  run_model, baseline, top_choice, macro, validation_records)

def load(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    sizes = len(checkpoint["category_names"]), len(checkpoint["attribute_names"])
    if checkpoint["variant"] == "resnet50":
        model = ResNetClassifier(*sizes, pretrained=False)
    else:
        model = VGGClassifier(*sizes, variant=checkpoint["variant"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint

def scores(cat_true, cat_pred, att_true, att_pred):
    return [macro(cat_true, cat_pred), macro(att_true, att_pred)]

def compare(vgg_path, resnet_path):
    Path("evaluation/results").mkdir(parents=True, exist_ok=True)
    device = pick_device(False)
    vgg, vgg_ckpt = load(vgg_path, device)
    resnet, resnet_ckpt = load(resnet_path, device)
    for key in ("category_names", "attribute_names", "image_size"):
        if vgg_ckpt[key] != resnet_ckpt[key]:
            raise ValueError(f"The two checkpoints have different {key}")
    cat_names, att_names = vgg_ckpt["category_names"], vgg_ckpt["attribute_names"]
    transform = make_transforms(vgg_ckpt["image_size"], training=False)

    records, cat_map, att_map, _, _ = read_records(TEST_ANNOTATIONS)
    test = DataLoader(FashionDataset(records, Path(TEST_IMAGES), cat_map, att_map, transform, training=False), batch_size=32)
    train_records, train_cat_map, train_att_map, _, _ = read_records(TRAIN_ANNOTATIONS)
    val = DataLoader(FashionDataset(validation_records(train_records), Path(TRAIN_IMAGES), train_cat_map, train_att_map,
                                    transform, training=False), batch_size=32)

    probs = {}
    for name, model in (("VGG11", vgg), ("ResNet-50", resnet)):
        print(f"Running {name} on test and validation...")
        cat_probs, cat_true, att_probs, att_true = run_model(model, test, device)
        val_cat_probs, val_cat_true, val_att_probs, val_att_true = run_model(model, val, device)
        probs[name] = (cat_probs, att_probs, val_cat_probs, val_att_probs)
    v, r = probs["VGG11"], probs["ResNet-50"]
    probs["VGG11 + ResNet-50 (average)"] = tuple(blend(a, b, 0.5) for a, b in zip(v, r))

    cat_overall, cat_w = category_weights(v[2], r[2], val_cat_true)
    att_overall, att_w, _ = attribute_weights(v[3], r[3], val_att_true)
    probs["VGG11 + ResNet-50 (one weight)"] = (blend(v[0], r[0], cat_overall), blend(v[1], r[1], att_overall),
                                               None, blend(v[3], r[3], att_overall))
    probs["VGG11 + ResNet-50 (per-label weights)"] = (blend(v[0], r[0], cat_w), blend(v[1], r[1], att_w),
                                                      None, blend(v[3], r[3], att_w))
    print(f"Overall VGG11 weight: garment types {cat_overall:.1f}, attributes {att_overall:.1f} (ResNet-50 gets 1 - w)")
    val_counts = np.concatenate([val_cat_true.sum(axis=0), val_att_true.sum(axis=0)])
    with open("evaluation/results/compare_resnet_weights.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["label", "type", "validation_examples", "vgg11_weight", "resnet50_weight", "source"])
        for i, (label, kind, w, overall) in enumerate(
                [(n, "category", w, cat_overall) for n, w in zip(cat_names, cat_w)] +
                [(n, "attribute", w, att_overall) for n, w in zip(att_names, att_w)]):
            source = "own" if val_counts[i] >= MIN_VALIDATION_EXAMPLES else f"overall (<{MIN_VALIDATION_EXAMPLES} validation examples)"
            writer.writerow([label, kind, int(val_counts[i]), round(w, 1), round(1 - w, 1), source])

    train_cat = np.zeros((len(train_records), len(train_cat_map)))
    train_att = np.zeros((len(train_records), len(train_att_map)))
    for row, r in enumerate(train_records):
        train_cat[row, train_cat_map[r["category_id"]]] = 1
        for a in r["attribute_ids"]:
            train_att[row, train_att_map[a]] = 1
    rows = [["Baseline", "-", *scores(cat_true, baseline(train_cat, len(cat_true)), att_true, baseline(train_att, len(att_true)))]]

    per_label = {}
    for name, (cat_probs, att_probs, _, val_att_probs) in probs.items():
        cutoff = max(np.arange(0.05, 0.55, 0.05), key=lambda t: macro(val_att_true, val_att_probs >= t))
        cat_pred, att_pred = top_choice(cat_probs), att_probs >= cutoff
        rows.append([name, f"{cutoff:.2f}", *scores(cat_true, cat_pred, att_true, att_pred)])
        per_label[name] = np.concatenate([f1_score(cat_true, cat_pred, average=None, zero_division=0),
                                          f1_score(att_true, att_pred, average=None, zero_division=0)])

    header = ["Model", "Cutoff", "Type macro-F1", "Attr macro-F1"]
    print(f"\n{len(records)} test garments from {len({r['file_name'] for r in records})} images")
    print(f"{header[0]:<38}" + "".join(f"{h:>15}" for h in header[1:]))
    for row in rows:
        print(f"{row[0]:<38}" + "".join(f"{v:>15}" if isinstance(v, str) else f"{v:>15.4f}" for v in row[1:]))
    with open("evaluation/results/compare_resnet.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([r[:2] + [round(v, 4) for v in r[2:]] for r in rows])

    in_test = np.concatenate([cat_true.sum(axis=0), att_true.sum(axis=0)])
    names = [(n, "category") for n in cat_names] + [(n, "attribute") for n in att_names]
    with open("evaluation/results/compare_resnet_per_label.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["label", "type", "test_examples", *per_label, "resnet_minus_vgg"])
        for i, (label, kind) in enumerate(names):
            if in_test[i] == 0:
                continue
            values = [round(per_label[m][i], 4) for m in per_label]
            writer.writerow([label, kind, int(in_test[i]), *values, round(values[1] - values[0], 4)])
    diff = per_label["ResNet-50"] - per_label["VGG11"]
    for kind, part in (("garment types", slice(0, len(cat_names))), ("attributes", slice(len(cat_names), None))):
        d, keep = diff[part], in_test[part] > 0
        print(f"ResNet-50 vs VGG11 on {kind}: better on {(d[keep] > 0).sum()}, worse on {(d[keep] < 0).sum()}, "
              f"same on {(d[keep] == 0).sum()}")
    print("Saved compare_resnet.csv, compare_resnet_per_label.csv and compare_resnet_weights.csv to evaluation/results/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vgg", default="vgg_garments.pt")
    parser.add_argument("--resnet", default="resnet50_garments.pt")
    args = parser.parse_args()
    compare(args.vgg, args.resnet)
