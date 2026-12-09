import argparse
from collections import Counter

import numpy as np
from sklearn.metrics import f1_score
from fashionvgg import read_records
import describe
from describe import GarmentPredictor

CHECKPOINT = "vgg_garments.pt"
YOLO_WEIGHTS = "deepfashion2_yolov8s-seg.pt"
TEST_IMAGES = "data/validate/images/test"
TEST_ANNOTATIONS = "data/validate/instances_attributes_val2020.json"
THRESHOLD = 0.1
IOU_MATCH = 0.5
SKIPPED = getattr(describe, "BORING_CLASSES", set())

def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0

def match(truths, predictions):
    "Pair each true garment with at most one predicted garment, best overlap first"
    pairs = sorted(((iou(t[1], p["bbox"]), i, j) for i, t in enumerate(truths) for j, p in enumerate(predictions)), reverse=True)
    matched, used = {}, set()
    for overlap, i, j in pairs:
        if overlap >= IOU_MATCH and i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    return matched

def evaluate_pipeline(threshold=THRESHOLD, cpu=False):
    predictor = GarmentPredictor(CHECKPOINT, cpu=cpu)
    records, cat_map, att_map, cat_names, att_names = read_records(TEST_ANNOTATIONS)
    kept_attributes = [a for a in att_names if a not in SKIPPED]
    column = {a: i for i, a in enumerate(kept_attributes)}

    yolo_classes = getattr(describe, "YOLO_TO_GARMENT", None)
    detectable = set(n for group in yolo_classes.values() for n in group) if yolo_classes else set(cat_names)
    detectable.intersection_update(predictor.category_names)
    truths_per_file = {}
    for r in records:
        truths = truths_per_file.setdefault(r["file_name"], [])
        name = cat_names[cat_map[r["category_id"]]]
        if name in detectable:
            x, y, w, h = r["bbox"]
            attributes = {att_names[att_map[a]] for a in r["attribute_ids"]} - SKIPPED
            truths.append((name, (x, y, x + w, y + h), attributes))

    def vector(names):
        v = np.zeros(len(kept_attributes), dtype=int)
        for n in names:
            if n in column:
                v[column[n]] = 1
        return v

    true_cat, pipe_cat, true_att, pipe_att, found = [], [], [], [], []
    predicted_total = category_hits_per_photo = 0
    for file_name, truths in truths_per_file.items():
        predictions = predictor.predict(f"{TEST_IMAGES}/{file_name}", yolo_weights=YOLO_WEIGHTS, threshold=threshold)
        predicted_total += len(predictions)
        reference_counts = Counter(name for name, _, _ in truths)
        prediction_counts = Counter(p["category"] for p in predictions)
        category_hits_per_photo += sum((reference_counts & prediction_counts).values())
        matched = match(truths, predictions)
        for i, (name, _, attributes) in enumerate(truths):
            true_cat.append(name)
            true_att.append(vector(attributes))
            if i in matched:
                p = predictions[matched[i]]
                found.append(len(true_cat) - 1)
                pipe_cat.append(p["category"])
                pipe_att.append(vector(p["attributes"]))
            else:
                pipe_cat.append("missed")
                pipe_att.append(vector([]))

    labels = sorted(set(true_cat))
    true_att, pipe_att = np.array(true_att), np.array(pipe_att)
    def cat_macro(rows):
        return f1_score([true_cat[i] for i in rows], [pipe_cat[i] for i in rows], labels=labels, average="macro", zero_division=0)
    def att_macro(rows):
        present = true_att[rows].sum(axis=0) > 0
        return f1_score(true_att[rows][:, present], pipe_att[rows][:, present], average="macro", zero_division=0)
    every = list(range(len(true_cat)))

    print(f"Annotations: {TEST_ANNOTATIONS}")
    print(f"Checkpoint: {CHECKPOINT}; detector: {YOLO_WEIGHTS}; attribute cutoff: {threshold:g}")
    print(f"Evaluated {len(truths_per_file)} images")
    print(f"Test garments the pipeline can detect: {len(true_cat)}; garments it predicted: {predicted_total}")
    print(f"Category recall by photo: {category_hits_per_photo / len(true_cat):.4f} "
          f"({category_hits_per_photo}/{len(true_cat)}; exact labels, one use per prediction)")
    print(f"Detection: recall {len(found) / len(true_cat):.4f}, precision {len(found) / max(1, predicted_total):.4f} (IoU >= {IOU_MATCH})")
    print(f"Categories: macro-F1 on found garments {cat_macro(found):.4f}, end to end {cat_macro(every):.4f}, "
          f"accuracy on found garments {np.mean([true_cat[i] == pipe_cat[i] for i in found]):.4f}")
    print(f"Attributes: macro-F1 on found garments {att_macro(found):.4f}, end to end {att_macro(every):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the full garment pipeline on Fashionpedia.")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Minimum attribute score")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    evaluate_pipeline(threshold=args.threshold, cpu=args.cpu)
