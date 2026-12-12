"""Train and evaluate visual outfit compatibility on Fashionpedia."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
import random

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from describe import GarmentPredictor

MODES = ("rectangular", "masked")
MODELS = ("mlp", "logistic")
MASK_FILL = (124, 116, 104)
SEED = 42


def fingerprint(path):
    with open(path, "rb") as source:
        return file_digest(source, "sha256").hexdigest()


def visual_crop(crop, annotation, box, mode):
    if mode == "rectangular":
        return crop
    from recommend import garment_mask

    mask = garment_mask(crop, annotation["segmentation"], box)
    return Image.composite(crop, Image.new("RGB", crop.size, MASK_FILL), mask)


def pair_features(query, candidate):
    return torch.cat((query, candidate, (query - candidate).abs(), query * candidate), dim=-1)


def make_model(kind):
    if kind == "logistic":
        return nn.Linear(2048, 1)
    return nn.Sequential(nn.Linear(2048, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))


def load_model(path, vgg_path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["vgg_sha256"] != fingerprint(vgg_path):
        raise ValueError("The compatibility model requires the VGG checkpoint used for training.")
    if checkpoint["crop_mode"] not in MODES or checkpoint["kind"] not in MODELS:
        raise ValueError("Unsupported compatibility checkpoint.")
    model = make_model(checkpoint["kind"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["crop_mode"]


@torch.inference_mode()
def rank_visual(query, candidates, embeddings, model):
    device = next(model.parameters()).device
    anchor = embeddings[query["annotation_id"]].to(device)
    scores = []
    for start in range(0, len(candidates), 512):
        batch = candidates[start:start + 512]
        targets = torch.stack([embeddings[row["annotation_id"]] for row in batch]).to(device)
        scores.extend(model(pair_features(anchor.expand_as(targets), targets)).flatten().tolist())
    return [row for _, row in sorted(zip(scores, candidates), key=lambda pair: -pair[0])]


def load_annotations(path, images):
    from recommend import GARMENT_GROUPS

    dataset = json.loads(path.read_text())
    roles = {category: role for role, group in GARMENT_GROUPS.items() for category in group}
    categories = {row["id"]: row["name"] for row in dataset["categories"]}
    by_image = defaultdict(list)
    for row in dataset["annotations"]:
        category = categories[row["category_id"]]
        if category in roles and min(row["bbox"][2:]) >= 16:
            row["wearer_category"] = category
            row["role"] = roles[category]
            by_image[row["image_id"]].append(row)
    filenames = {row["file_name"] for row in dataset["images"]}
    records = {
        row["file_name"]: (images / row["file_name"], by_image[row["id"]])
        for row in dataset["images"] if row["id"] in by_image
    }
    return dataset["categories"], filenames, records


PERSON_MIN_COVERAGE = 0.90
PERSON_MIN_MARGIN = 0.20


def person_coverage(mask, box, person):
    """Count the fraction of visible garment pixels inside a person box."""
    import math

    left, top, _, _ = box
    x1, y1, x2, y2 = person
    region = (
        max(0, math.floor(x1) - left), max(0, math.floor(y1) - top),
        min(mask.width, math.ceil(x2) - left), min(mask.height, math.ceil(y2) - top),
    )
    if region[0] >= region[2] or region[1] >= region[3]:
        return 0.0
    return mask.crop(region).histogram()[255] / mask.histogram()[255]


def belongs_to_main_person(mask, box, people):
    main, *others = people
    coverage = person_coverage(mask, box, main)
    if coverage < PERSON_MIN_COVERAGE:
        return False
    return all(coverage - person_coverage(mask, box, other) >= PERSON_MIN_MARGIN for other in others)


def screen_images(records, filenames, detector, device, batch_size):
    from recommend import crop_box, garment_mask

    counts = Counter()
    for start in range(0, len(filenames), batch_size):
        chunk = [records[name] for name in filenames[start:start + batch_size]]
        paths = [str(path) for path, _ in chunk]
        detections = detector.predict(paths, classes=[0], conf=0.25, imgsz=640, device=str(device), verbose=False)
        for (path, annotations), detection in zip(chunk, detections, strict=True):
            people = detection.boxes.xyxy.cpu().tolist()
            if not people:
                counts["no_person"] += 1
                continue
            people.sort(key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
            if len(people) > 1:
                counts["multi_person_images"] += 1
            accepted = []
            with Image.open(path) as source:
                image = source.convert("RGB")
            for row in annotations:
                box = crop_box(row["bbox"], image.size)
                if min(box[2] - box[0], box[3] - box[1]) < 16:
                    counts["garment_rejected_box"] += 1
                    continue
                try:
                    mask = garment_mask(image.crop(box), row["segmentation"], box)
                except (ValueError, KeyError, TypeError):
                    counts["garment_rejected_mask"] += 1
                    continue
                if not mask.getbbox():
                    counts["garment_rejected_mask"] += 1
                    continue
                if not belongs_to_main_person(mask, box, people):
                    counts["garment_rejected_person_assignment"] += 1
                    continue
                accepted.append((row, box))
            if accepted:
                counts["accepted_images"] += 1
                if len(people) > 1:
                    counts["accepted_multi_person_images"] += 1
                counts["accepted_garments"] += len(accepted)
                yield image, path, accepted
            else:
                counts["no_accepted_garments"] += 1
        if start and start % (batch_size * 64) == 0:
            print(f"Screened {start}/{len(filenames)} photos", flush=True)
    print(f"Screening counts: {dict(counts)}", flush=True)


@torch.inference_mode()
def extract(records, filenames, detector, predictor, batch_size, *, baselines=False, crop_modes=MODES):
    from recommend import garment_color, GARMENT_GROUPS
    from describe import BORING_CLASSES

    predictor.model.requires_grad_(False)
    rows, buffers = [], {mode: [] for mode in crop_modes}
    chunks = {mode: [] for mode in crop_modes}
    category_indices = {
        role: [i for i, name in enumerate(predictor.category_names) if name in group]
        for role, group in GARMENT_GROUPS.items()
    }
    owner = []

    def flush():
        for mode in crop_modes:
            batch = torch.stack(buffers[mode]).to(predictor.device)
            vectors = predictor.model.embed(batch)
            chunks[mode].append(vectors.cpu())
            buffers[mode].clear()
            if baselines and mode == "rectangular":
                categories = predictor.model.category_head(vectors).sigmoid().cpu().tolist()
                attributes = predictor.model.attribute_head(vectors).sigmoid().cpu().tolist()
                for row, scores, attr in zip(owner, categories, attributes, strict=True):
                    best = max(category_indices[row["role"]], key=scores.__getitem__)
                    row["category"] = predictor.category_names[best]
                    row["category_score"] = scores[best]
                    row["attributes"] = [
                        name for name, score in zip(predictor.attribute_names, attr)
                        if score >= 0.5 and name not in BORING_CLASSES
                    ]
        owner.clear()

    for image, path, garments in screen_images(records, filenames, detector, predictor.device, batch_size):
        for annotation, box in garments:
            crop = image.crop(box)
            row = {
                "annotation_id": annotation["id"], "image_id": annotation["image_id"],
                "filename": path.name, "source_image": str(path), "bbox": box, "role": annotation["role"], "wearer_category": annotation["wearer_category"],
            }
            if baselines:
                row["color"] = garment_color(crop, annotation["segmentation"], box)
            rows.append(row)
            owner.append(row)
            for mode in crop_modes:
                buffers[mode].append(predictor.transform(visual_crop(crop, annotation, box, mode)))
            if len(owner) >= batch_size:
                flush()
    if owner:
        flush()
    if not rows:
        raise ValueError("The person and mask filters accepted no garments.")
    return rows, {mode: torch.cat(chunks[mode]) for mode in crop_modes}


def pair_pools(rows):
    from recommend import COMPLEMENTS

    categories, outfits = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        categories[row["wearer_category"]].append(i)
        outfits[row["image_id"]].append(i)
    pairs = [
        (query, target) for indices in outfits.values() for query in indices for target in indices
        if rows[target]["role"] in COMPLEMENTS[rows[query]["role"]]
    ]
    return pairs, categories


def sampled_pairs(rows, seed):
    rng = random.Random(seed)
    pairs, categories = pair_pools(rows)
    samples, labels = [], []
    for query, target in pairs:
        pool = categories[rows[target]["wearer_category"]]
        # Rejection sampling avoids rebuilding large, near-identical category pools.
        if all(rows[i]["image_id"] == rows[query]["image_id"] for i in pool):
            continue
        replacement = rng.choice(pool)
        while rows[replacement]["image_id"] == rows[query]["image_id"]:
            replacement = rng.choice(pool)
        samples.extend(((query, target), (query, replacement)))
        labels.extend((1.0, 0.0))
    if not samples:
        raise ValueError("No eligible positive/negative pairs in this split. Increase the image sample.")
    return TensorDataset(torch.tensor(samples), torch.tensor(labels))


def fit(train, val, train_vectors, val_vectors, kind, device, epochs, patience, seed):
    torch.manual_seed(seed)
    model = make_model(kind).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    train_vectors, val_vectors = train_vectors.to(device), val_vectors.to(device)
    train_batches = DataLoader(train, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_batches = DataLoader(val, batch_size=256)

    def run(batches, vectors, training):
        model.train(training)
        total = 0.0
        with torch.set_grad_enabled(training):
            for indices, labels in batches:
                indices, labels = indices.to(device), labels.to(device)
                query, candidate = vectors[indices].unbind(dim=1)
                logits = model(pair_features(query, candidate)).flatten()
                loss = loss_fn(logits, labels)
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total += loss.item() * len(labels)
        return total / len(batches.dataset)

    best_loss, history, state = float("inf"), [], None
    for epoch in range(1, epochs + 1):
        training_loss = run(train_batches, train_vectors, True)
        val_loss = run(val_batches, val_vectors, False)
        history.append({"epoch": epoch, "training_loss": training_loss, "validation_loss": val_loss})
        print(f"{kind} epoch {epoch}: train={training_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif state is not None and epoch - best_epoch >= patience:
            break
    if state is None:
        raise ValueError("No finite validation loss.")
    return {"state_dict": state, "validation_loss": best_loss, "best_epoch": best_epoch, "history": history}


def benchmark(rows, vectors, models, rules, seed, distractors, task_limit, catalog_queries,
              *, extra_rankers=None):
    from outfit_rules import rule_scores
    from recommend import eligible_candidates, rank_candidates

    rng = random.Random(seed)
    pairs, categories = pair_pools(rows)
    rng.shuffle(pairs)
    embeddings = {
        mode: {row["annotation_id"]: vector for row, vector in zip(rows, matrix, strict=True)}
        for mode, matrix in vectors.items()
    }
    extra_rankers = extra_rankers or {}
    variants = ["random", "handcrafted", "handcrafted_no_confidence", *rules, *models, *extra_rankers]
    scores = {mode: rule_scores(entries) for mode, entries in rules.items()}

    def rankings(query, candidates):
        order = candidates.copy()
        rng.shuffle(order)
        yield "random", order
        yield "handcrafted", rank_candidates(query, order)
        yield "handcrafted_no_confidence", rank_candidates(query, order, category_confidence=False)
        for mode, lookup in scores.items():
            yield mode, rank_candidates(query, order, lookup, mode)
        for name, (model, mode) in models.items():
            yield name, rank_visual(query, order, embeddings[mode], model)
        for name, ranker in extra_rankers.items():
            yield name, ranker(query, order)

    def summarize(tasks, score_targets):
        hits, reciprocal = Counter(), Counter()
        overlap, eligible = Counter(), set()
        shown = defaultdict(set)
        repeated, seen = Counter(), defaultdict(set)
        count = 0
        for query, candidates, target_id in tasks:
            count += 1
            eligible.update(row["annotation_id"] for row in candidates)
            tops = {}
            for name, ranked in rankings(query, candidates):
                ids = [row["annotation_id"] for row in ranked]
                top = tuple(ids[:3])
                repeated[name] += top in seen[name]
                seen[name].add(top)
                shown[name].update(top)
                tops[name] = set(top)
                if score_targets:
                    rank = ids.index(target_id) + 1
                    hits[name] += rank == 1
                    reciprocal[name] += 1 / rank
            for a, b in combinations(variants, 2):
                overlap[a, b] += len(tops[a] & tops[b]) / min(3, len(candidates))
        if count == 0:
            raise ValueError("No evaluation tasks met the candidate requirements.")
        metrics = {}
        for name in variants:
            metrics[name] = {
                "coverage_at_3": len(shown[name]) / len(eligible),
                "repeated_ordered_top_3_fraction": repeated[name] / count,
            }
            if score_targets:
                metrics[name].update(top1=hits[name] / count, mrr=reciprocal[name] / count)
        return {
            "tasks": count, "eligible_catalog_items": len(eligible), "metrics": metrics,
            "overlap_at_3": {f"{a} vs {b}": value / count for (a, b), value in overlap.items()},
        }

    def fill_in():
        # Evaluate at most one randomly chosen target per query.
        seen = set()
        for query, target in pairs:
            if query in seen:
                continue
            pool = [
                i for i in categories[rows[target]["wearer_category"]]
                if rows[i]["image_id"] != rows[query]["image_id"]
            ]
            if len(pool) < distractors:
                continue
            seen.add(query)
            yield rows[query], [rows[target], *(rows[i] for i in rng.sample(pool, distractors))], rows[target]["annotation_id"]
            if task_limit and len(seen) >= task_limit:
                break

    def full_catalog():
        queries = sorted({query for query, _ in pairs})
        rng.shuffle(queries)
        for query in queries[:catalog_queries]:
            candidates = eligible_candidates(rows[query], rows)
            if candidates:
                yield rows[query], candidates, None

    return {
        "seed": seed, "distractors_per_task": distractors, "catalog_size": len(rows),
        "fill_in_the_blank": summarize(fill_in(), True),
        "full_catalog": summarize(full_catalog(), False),
    }


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-annotations", type=Path, default=Path("data/train/instances_attributes_train2020.json"))
    parser.add_argument("--train-images", type=Path, default=Path("data/train/images/train"))
    parser.add_argument("--test-annotations", type=Path, default=Path("data/validate/instances_attributes_val2020.json"))
    parser.add_argument("--test-images", type=Path, default=Path("data/validate/images/test"))
    parser.add_argument("--vgg", type=Path, default=Path("vgg_garments.pt"))
    parser.add_argument("--person-weights", type=Path, required=True)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16, help="Image and embedding extraction batch size")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--distractors", type=int, default=9)
    parser.add_argument("--catalog-queries", type=int, default=100)
    parser.add_argument("--pilot-images", type=int, help="Smoke test on this many training photos, without accessing external evaluation data")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    for name in ("epochs", "patience", "batch_size", "threads", "distractors", "catalog_queries"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    if args.pilot_images is not None and args.pilot_images < 30:
        parser.error("--pilot-images must be at least 30.")
    if args.pilot_images and args.rules:
        parser.error("Use the full run for external FP-growth rules, which may include pilot photos.")
    if not args.person_weights.is_file():
        parser.error("--person-weights must point to a local COCO YOLO weights file.")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    from fashionvgg import read_records
    # Match the VGG split, whose eligible filenames come from read_records().
    vgg_records, *_ = read_records(args.train_annotations)
    fit_val = sorted({row["file_name"] for row in vgg_records})
    del vgg_records
    random.Random(SEED).shuffle(fit_val)
    val_set = set(fit_val[:max(1, len(fit_val) // 10)])
    _, train_names, records = load_annotations(args.train_annotations, args.train_images)
    train = [name for name in fit_val if name in records and name not in val_set]
    val = [name for name in fit_val if name in records and name in val_set]
    if args.pilot_images:
        size = args.pilot_images // 3
        pilot_test = val[size:2 * size]
        val = val[:size]
        train = train[:args.pilot_images - 2 * size]
    settings = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "vgg_split_seed": SEED, "torch_version": str(torch.__version__), "vgg_sha256": fingerprint(args.vgg),
        "person_weights_sha256": fingerprint(args.person_weights),
        "person_filter": {
            "image_size": 640, "confidence": 0.25, "selection": "largest_box",
            "min_mask_inside_person": PERSON_MIN_COVERAGE,
            "min_coverage_margin": PERSON_MIN_MARGIN,
        },
        "source_photo_counts": {"train": len(train), "validation": len(val)},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    detector = YOLO(str(args.person_weights))
    predictor = GarmentPredictor(args.vgg, cpu=args.cpu)
    if detector.names.get(0) != "person":
        parser.error("--person-weights must have person as class 0.")
    print(f"Extracting training embeddings from {len(train)} photos on {predictor.device}", flush=True)
    train_rows, train_vectors = extract(records, train, detector, predictor, args.batch_size)
    print(f"Extracting validation embeddings from {len(val)} photos", flush=True)
    val_rows, val_vectors = extract(records, val, detector, predictor, args.batch_size)
    train_examples = sampled_pairs(train_rows, args.seed)
    val_examples = sampled_pairs(val_rows, args.seed + 1)
    settings["pair_counts"] = {"train": len(train_examples), "validation": len(val_examples)}
    settings["garment_counts"] = {"train": len(train_rows), "validation": len(val_rows)}

    trials, models = {}, {}
    for mode in MODES:
        for kind in MODELS:
            name = f"{kind}_{mode}"
            print(f"Fitting {name}", flush=True)
            result = fit(train_examples, val_examples, train_vectors[mode], val_vectors[mode], kind,
                         predictor.device, args.epochs, args.patience, args.seed)
            checkpoint = {"crop_mode": mode, "kind": kind, "vgg_sha256": settings["vgg_sha256"],
                          "state_dict": result.pop("state_dict")}
            path = args.output / f"{name}.pt"
            torch.save({**checkpoint, "best_epoch": result["best_epoch"], "validation_loss": result["validation_loss"]}, path)
            trials[name] = result
            models[name] = load_model(path, args.vgg, predictor.device)

    import shutil
    best = min((name for name in trials if name.startswith("mlp_")), key=lambda name: trials[name]["validation_loss"])
    shutil.copyfile(args.output / f"{best}.pt", args.output / "compatibility_model.pt")
    (args.output / "training.json").write_text(json.dumps({**settings, "selected_mlp": best, "trials": trials}, indent=2) + "\n")
    print(f"Selected {best} using validation loss. Evaluating frozen checkpoints.", flush=True)

    if args.pilot_images:
        evaluation_records, test = records, pilot_test
    else:
        del records
        _, _, evaluation_records = load_annotations(args.test_annotations, args.test_images)
        test = sorted(name for name in evaluation_records if name not in train_names)
    test_rows, test_vectors = extract(evaluation_records, test, detector, predictor, args.batch_size, baselines=True)
    rules = json.loads(args.rules.read_text())["rules"] if args.rules else {}
    metrics = benchmark(test_rows, test_vectors, models, rules, args.seed + 2, args.distractors, 0, args.catalog_queries)
    (args.output / "evaluation.json").write_text(json.dumps({
        "pilot": bool(args.pilot_images), "evaluation_images_screened": len(test),
        "selected_mlp": best, **metrics,
    }, indent=2) + "\n")
    print(f"Saved checkpoint, loss histories, and evaluation to {args.output}", flush=True)


if __name__ == "__main__":
    main()
