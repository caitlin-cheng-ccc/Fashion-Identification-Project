"""Learn garment pairing rules from Fashionpedia training outfits."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


RULES_PATH = Path("results/fashionpedia/outfit_rules.json")


def garment_label(item, mode):
    return item["category"] if mode == "type" else f'{item["category"]} | {item["color"]}'


def rule_scores(rules):
    return {
        (row["query"], row["candidate"]): (row["confidence"], row["lift"], row["support"])
        for row in rules
    }


def measure_colors(path, garments):
    from PIL import Image

    from recommend import garment_color

    if not garments:
        return []
    with Image.open(path) as original:
        image = original.convert("RGB")
    labels = []
    for category, box, segmentation in garments:
        color = garment_color(image.crop(box), segmentation, box)
        if color != "unknown":
            labels.append(garment_label({"category": category, "color": color}, "type-color"))
    return labels


def training_outfits(dataset, image_dir, include_color, workers):
    from recommend import GARMENT_GROUPS, crop_box

    names = {row["id"]: row["name"] for row in dataset["categories"]}
    supported = set().union(*GARMENT_GROUPS.values())
    images = {row["id"]: row for row in dataset["images"]}
    by_image = defaultdict(list)
    for item in dataset["annotations"]:
        category = names[item["category_id"]]
        if category not in supported:
            continue
        image = images[item["image_id"]]
        box = crop_box(item["bbox"], (image["width"], image["height"]))
        if min(box[2] - box[0], box[3] - box[1]) >= 16:
            by_image[item["image_id"]].append((category, box, item["segmentation"]))

    per_image = [by_image.get(image_id, []) for image_id in images]
    outfits = {"type": [[category for category, _, _ in items] for items in per_image]}
    if include_color:
        paths = (image_dir / row["file_name"] for row in images.values())
        if workers == 1:
            outfits["type-color"] = list(map(measure_colors, paths, per_image))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                outfits["type-color"] = list(pool.map(measure_colors, paths, per_image, chunksize=16))
    return outfits

def mine_rules(outfits, min_support):
    import pandas as pd
    from mlxtend.frequent_patterns import association_rules, fpgrowth
    from mlxtend.preprocessing import TransactionEncoder

    if not any(outfits):
        return []
    encoder = TransactionEncoder()
    encoded = encoder.fit_transform(outfits)
    transactions = pd.DataFrame(encoded, columns=encoder.columns_)
    itemsets = fpgrowth(transactions, min_support=min_support, max_len=2, use_colnames=True)
    if not any(len(items) == 2 for items in itemsets["itemsets"]):
        return []
    rules = association_rules(itemsets, num_itemsets=len(outfits), metric="lift", min_threshold=1)
    return [
        {
            "query": next(iter(row.antecedents)),
            "candidate": next(iter(row.consequents)),
            "support": row.support,
            "confidence": row.confidence,
            "lift": row.lift,
        }
        for row in rules.itertuples(index=False)
    ]


def evaluate(dataset, catalog, learned_rules):
    """Measure whether top-three results recover held-out outfit labels."""
    from recommend import COMPLEMENTS, matches

    names = {row["id"]: row["name"] for row in dataset["categories"]}
    annotations = {row["id"]: row for row in dataset["annotations"]}
    outfits = defaultdict(list)
    for item in catalog:
        annotation = annotations.get(item["annotation_id"])
        if not annotation or annotation["image_id"] != item["image_id"]:
            raise ValueError("The catalog must come from the supplied held-out annotations.")
        outfits[item["image_id"]].append({
            **item, "category": names[annotation["category_id"]],
        })

    variants = {"baseline": None, **{mode: rule_scores(rows) for mode, rows in learned_rules.items()}}
    totals = dict.fromkeys(("type", "type-color"), 0)
    hits = {variant: dict.fromkeys(totals, 0) for variant in variants}
    for query in catalog:
        partners = [
            item for item in outfits[query["image_id"]]
            if item["annotation_id"] != query["annotation_id"]
            and item["role"] in COMPLEMENTS[query["role"]]
        ]
        if not partners:
            continue
        targets = {
            "type": {garment_label(item, "type") for item in partners},
            "type-color": {
                garment_label(item, "type-color") for item in partners if item["color"] != "unknown"
            },
        }
        for mode, labels in targets.items():
            totals[mode] += bool(labels)
        for variant, scores in variants.items():
            top = matches(query, catalog, scores, "type" if variant == "baseline" else variant)
            for mode, labels in targets.items():
                hits[variant][mode] += any(garment_label(item, mode) in labels for item in top)

    return {
        "eligible_queries": totals,
        "hit_at_3": {
            variant: {mode: counts[mode] / total if total else None for mode, total in totals.items()}
            for variant, counts in hits.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--annotations", type=Path, default=Path("data/train/instances_attributes_train2020.json"))
    train.add_argument("--images", type=Path, default=Path("data/train/images/train"))
    train.add_argument("--output", type=Path, default=RULES_PATH)
    train.add_argument("--min-support", type=float, default=0.002)
    train.add_argument("--include-color", action="store_true")
    train.add_argument("--workers", type=int, default=4, help="Processes for training color extraction")
    test = commands.add_parser("evaluate")
    test.add_argument("--annotations", type=Path, default=Path("data/validate/instances_attributes_val2020.json"))
    test.add_argument("--catalog", type=Path, default=Path("results/fashionpedia/recommendations/catalog.json"))
    test.add_argument("--rules", type=Path, default=RULES_PATH)
    args = parser.parse_args()

    if args.command == "train" and not 0 < args.min_support <= 1:
        parser.error("--min-support must be in (0, 1].")
    if args.command == "train" and args.workers < 1:
        parser.error("--workers must be at least 1.")
    with args.annotations.open() as source:
        dataset = json.load(source)
    if args.command == "train":
        outfits = training_outfits(dataset, args.images, args.include_color, args.workers)
        del dataset
        rules = {mode: mine_rules(rows, args.min_support) for mode, rows in outfits.items()}
        model = {"min_support": args.min_support, "training_images": len(outfits["type"]), "rules": rules}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(model, indent=2) + "\n")
        print(f"Saved {', '.join(f'{len(rows)} {mode}' for mode, rows in rules.items())} rules to {args.output}")
    else:
        rules = json.loads(args.rules.read_text())["rules"]
        catalog = json.loads(args.catalog.read_text())
        print(json.dumps(evaluate(dataset, catalog, rules), indent=2))


if __name__ == "__main__":
    main()
