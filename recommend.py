"""Recommend complementary Fashionpedia garments from annotated crops."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from describe import BORING_CLASSES, GarmentPredictor, short_name
from outfit_rules import garment_label, rule_scores


TOPS = {"top, t-shirt, sweatshirt", "shirt, blouse", "sweater"}
BOTTOMS = {"pants", "shorts", "skirt"}
DRESSES = {"dress"}
OUTERWEAR = {"cardigan", "jacket", "coat", "vest", "cape"}
GARMENT_GROUPS = {"top": TOPS, "bottom": BOTTOMS, "dress": DRESSES, "outerwear": OUTERWEAR}
COMPLEMENTS = {
    "top": {"bottom"},
    "bottom": {"top"},
    "dress": {"outerwear"},
    "outerwear": {"dress", "top"},
}
NEUTRALS = {"black", "dark gray", "gray", "light gray", "white", "beige", "brown", "navy"}
COLOR_PAIRS = {
    frozenset(pair) for pair in (
        ("red", "light blue"), ("dark red", "olive"), ("pink", "green"),
        ("orange", "blue"), ("yellow", "purple"), ("olive", "pink"),
        ("yellow", "light blue"), ("dark green", "light blue"),
    )
}
PLAIN = "plain (pattern)"
PATTERNS = {
    "printed", "abstract", "cartoon", "letters, numbers", "camouflage", "check", "dot",
    "fair isle", "floral", "geometric", "paisley", "stripe", "houndstooth (pattern)",
    "herringbone (pattern)", "chevron", "argyle", "leopard", "snakeskin (pattern)",
    "cheetah", "peacock", "zebra", "giraffe", "toile de jouy", "plant",
}
RESULTS = Path("results/fashionpedia")
# Keep the historical recommender color labels used by the learned rules.
RECOMMENDATION_COLORS = {
    'black': (20, 20, 20),
    'dark gray': (70, 70, 70),
    'gray': (128, 128, 128),
    'light gray': (195, 195, 195),
    'white': (245, 245, 245),
    'beige': (215, 195, 160),
    'brown': (110, 70, 40),
    'dark red': (120, 20, 30),
    'red': (200, 30, 40),
    'pink': (240, 150, 180),
    'orange': (235, 125, 35),
    'yellow': (235, 215, 60),
    'olive': (110, 110, 40),
    'green': (50, 140, 60),
    'dark green': (20, 70, 40),
    'light blue': (140, 185, 230),
    'blue': (40, 80, 190),
    'navy': (25, 35, 75),
    'purple': (110, 50, 140),
}
PALETTE_LAB = cv2.cvtColor(
    np.array(list(RECOMMENDATION_COLORS.values()), dtype=np.float32).reshape(1, -1, 3) / 255,
    cv2.COLOR_RGB2LAB,
)[0]


def crop_box(box, size):
    x, y, width, height = box
    return (
        max(0, math.floor(x)), max(0, math.floor(y)),
        min(size[0], math.ceil(x + width)), min(size[1], math.ceil(y + height)),
    )


def decode_rle(segmentation):
    """Decode Fashionpedia's compressed COCO mask in column-major order."""
    height, width = segmentation["size"]
    counts = []
    run = shift = 0
    for char in segmentation["counts"]:
        digit = ord(char) - 48
        run |= (digit & 31) << shift
        shift += 5
        if digit & 32:
            continue
        if digit & 16:
            run -= 1 << shift
        counts.append(run + counts[-2] if len(counts) > 2 else run)
        run = shift = 0
    if shift or sum(counts) != height * width or any(count < 0 for count in counts):
        raise ValueError("Invalid Fashionpedia segmentation mask")
    values = np.arange(len(counts), dtype=np.uint8) % 2 * 255
    return Image.fromarray(np.repeat(values, counts).reshape((height, width), order="F"))


def garment_mask(crop, segmentation, box):
    if isinstance(segmentation, dict):
        mask = decode_rle(segmentation).crop(box)
    else:
        mask = Image.new("L", crop.size)
        draw = ImageDraw.Draw(mask)
        for polygon in segmentation:
            points = [(x - box[0], y - box[1]) for x, y in zip(polygon[::2], polygon[1::2])]
            if len(points) >= 3:
                draw.polygon(points, fill=255)
    return mask


def garment_color(crop, segmentation, box):
    mask = garment_mask(crop, segmentation, box)
    # Erode the boundary to reduce background pixels, especially on narrow crops.
    pixels = np.asarray(crop)
    interior = cv2.erode(np.asarray(mask), np.ones((5, 5), dtype=np.uint8))
    selected = pixels[interior > 0]
    if not len(selected):
        selected = pixels[np.asarray(mask) > 0]
    if not len(selected):
        return "unknown"
    selected = selected[::max(1, len(selected) // 4096)]
    lab = cv2.cvtColor(selected.reshape(1, -1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0]
    distances = ((lab[:, None, :] - PALETTE_LAB) ** 2).sum(axis=2)
    return list(RECOMMENDATION_COLORS)[np.bincount(distances.argmin(axis=1)).argmax()]


def predict_catalog(dataset, predictor, threshold, *, embeddings=None, crop_mode=None):
    images = {item["id"]: item for item in dataset["images"]}
    names = {item["id"]: item["name"] for item in dataset["categories"]}
    role_by_name = {name: role for role, group in GARMENT_GROUPS.items() for name in group}
    by_image = {}
    for item in dataset["annotations"]:
        if names[item["category_id"]] in role_by_name:
            by_image.setdefault(item["image_id"], []).append(item)

    catalog = []
    for image_id, items in by_image.items():
        source = images[image_id]["file_name"]
        with Image.open(source) as original:
            image = original.convert("RGB")
        batch, rows, visual = [], [], []
        for item in items:
            box = crop_box(item["bbox"], image.size)
            if min(box[2] - box[0], box[3] - box[1]) < 16:
                continue
            crop = image.crop(box)
            if embeddings is not None:
                from compatibility import visual_crop

                visual.append(predictor.transform(visual_crop(crop, item, box, crop_mode)))
            rows.append({
                "annotation_id": item["id"], "image_id": image_id, "source_image": source,
                "bbox": box, "color": garment_color(crop, item["segmentation"], box),
                "role": role_by_name[names[item["category_id"]]],
            })
            batch.append(predictor.transform(crop))
        if not batch:
            continue
        with torch.inference_mode():
            categories, attributes = predictor.model(torch.stack(batch).to(predictor.device))
            if embeddings is not None:
                vectors = predictor.model.embed(torch.stack(visual).to(predictor.device)).cpu()
                embeddings.update((row["annotation_id"], vector) for row, vector in zip(rows, vectors))
            categories = categories.sigmoid().cpu().numpy()
            attributes = attributes.sigmoid().cpu().numpy()
        for item, category_scores, scores in zip(rows, categories, attributes):
            allowed = GARMENT_GROUPS[item["role"]]
            best = max(
                (i for i, name in enumerate(predictor.category_names) if name in allowed),
                key=category_scores.__getitem__,
            )
            item.update(
                category=predictor.category_names[best], category_score=float(category_scores[best]),
                unrestricted_category=predictor.category_names[int(category_scores.argmax())],
                attributes=[
                    name for name, score in zip(predictor.attribute_names, scores)
                    if score >= threshold and name not in BORING_CLASSES
                ],
            )
            catalog.append(item)
    return catalog


def rank_candidates(query, catalog, learned_scores=None, rule_mode="type", *, category_confidence=True):
    '''
    Creates outfit pairs and ranks them '''
    ranked = []
    query_label = garment_label(query, rule_mode) if learned_scores else None
    for item in catalog:
        first, second = query["color"], item["color"]
        color_score = 0
        if frozenset((first, second)) in COLOR_PAIRS:
            color_score = 2
        elif "unknown" not in (first, second) and (first == second or {first, second} & NEUTRALS):
            color_score = 1
        pattern_bonus = bool(PATTERNS.intersection(query["attributes"]) and PLAIN in item["attributes"])
        learned_rank = ()
        if learned_scores:
            candidate_label = garment_label(item, rule_mode)
            confidence, lift, support = learned_scores.get((query_label, candidate_label), (0, 0, 0))
            learned_rank = (-confidence, -lift, -support)
        rank = (*learned_rank, -color_score, -pattern_bonus)
        if category_confidence:
            rank += (-item["category_score"], item["annotation_id"])
        ranked.append((rank, item))
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0])]


def eligible_candidates(query, catalog):
    roles = COMPLEMENTS[query["role"]]
    return [item for item in catalog if item["role"] in roles and item["image_id"] != query["image_id"]]


def matches(query, catalog, learned_scores=None, rule_mode="type"):
    return rank_candidates(query, eligible_candidates(query, catalog), learned_scores, rule_mode)[:3]


def save_preview(results, output):
    cell_width, cell_height = 235, 255
    sheet = Image.new("RGB", (cell_width * 4, cell_height * len(results)), "#f5f3ef")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for row, result in enumerate(results):
        for column, item in enumerate([result["query"], *result["recommendations"]]):
            x, y = column * cell_width, row * cell_height
            title = result["crop"] if column == 0 else f"Match {column}"
            draw.text((x + 10, y + 8), title, fill="#201d19", font=font)
            with Image.open(item["source_image"]) as original:
                crop = ImageOps.contain(original.crop(item["bbox"]).convert("RGB"), (215, 195))
            sheet.paste(crop, (x + (cell_width - crop.width) // 2, y + 34))
            label = f"{item['color']} {short_name(item['category'])}"
            draw.text((x + 10, y + 232), label, fill="#201d19", font=font)
        if not result["recommendations"]:
            draw.text((cell_width + 10, row * cell_height + 36), "No eligible matches", fill="#201d19", font=font)
    sheet.save(output)


def predict_photo_catalog(paths, predictor, threshold, garment_weights, person_weights):
    from ultralytics import YOLO

    people = YOLO(str(person_weights))
    roles = {name: role for role, names in GARMENT_GROUPS.items() for name in names}
    catalog = []
    for image_id, path in enumerate(dict.fromkeys(path.resolve() for path in paths)):
        predictions = predictor.predict(
            path, yolo_weights=str(garment_weights), threshold=threshold, person_detector=people,
        )
        with Image.open(path) as photo:
            image = photo.convert("RGB")
        for prediction in predictions:
            category = prediction["category"]
            box = prediction["bbox"]
            polygon = [coordinate for point in prediction["outline"] for coordinate in point]
            if category not in roles or len(polygon) < 6:
                continue
            catalog.append({
                "annotation_id": len(catalog), "image_id": image_id, "source_image": str(path),
                "category": category, "role": roles[category], "bbox": box,
                "segmentation": [polygon], "category_score": prediction["category_score"],
                "color": garment_color(image.crop(box), [polygon], box),
                "attributes": prediction["attributes"],
            })
    return catalog


def cache_crop_embeddings(catalog, embed, *, crop_mode="rectangular", batch_size=32):
    from collections import defaultdict
    from compatibility import visual_crop

    by_image = defaultdict(list)
    for row in catalog:
        by_image[row["source_image"]].append(row)
    crops, ids, cache = [], [], {}

    def flush():
        cache.update(zip(ids, embed(crops), strict=True))
        crops.clear()
        ids.clear()

    for source, rows in by_image.items():
        with Image.open(source) as photo:
            image = photo.convert("RGB")
        for row in rows:
            box = row["bbox"]
            crops.append(visual_crop(image.crop(box), row, box, crop_mode))
            ids.append(row["annotation_id"])
            if len(ids) == batch_size:
                flush()
    if ids:
        flush()
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/validate/instances_attributes_val2020.json"))
    parser.add_argument("--images", type=Path, default=Path("data/validate/images/test"))
    parser.add_argument("--queries", type=Path, default=RESULTS / "recommendation_queries/queries.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "recommendations")
    parser.add_argument("--checkpoint", default="vgg_garments.pt")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--rules", type=Path, help="Optional JSON model from outfit_rules.py train")
    parser.add_argument("--rule-mode", choices=("type", "type-color"), default="type")
    parser.add_argument("--compatibility-model", type=Path, help="Rank by a trained visual compatibility checkpoint")
    parser.add_argument("--polyvore-model", type=Path, help="Rank by the frozen Vasileva et al. checkpoint")
    parser.add_argument("--photos", type=Path, nargs="+", help="Build the catalog from unannotated images")
    parser.add_argument("--photo-queries", type=int, default=4, help="Number of local garment queries to visualize")
    parser.add_argument("--garment-weights", type=Path, default=Path("deepfashion2_yolov8s-seg.pt"))
    parser.add_argument("--person-weights", type=Path, default=Path("yolov8n.pt"))
    parser.add_argument("--compare", action="store_true", help="Render a row per query and enabled ranker")
    args = parser.parse_args()
    if not args.compare and sum(model is not None for model in (args.rules, args.compatibility_model, args.polyvore_model)) > 1:
        parser.error("Choose one scoring model or pass --compare.")
    if args.photo_queries < 1:
        parser.error("--photo-queries must be positive.")

    def handcrafted(query, candidates):
        return rank_candidates(query, candidates)

    rankers = {"Handcrafted": handcrafted}
    if args.rules:
        try:
            rules = json.loads(args.rules.read_text())["rules"][args.rule_mode]
            learned_scores = rule_scores(rules)
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"Could not load {args.rule_mode} rules: {error}")

        def rank_rules(query, candidates):
            return rank_candidates(query, candidates, learned_scores, args.rule_mode)

        rankers["FP-growth"] = rank_rules

    predictor = GarmentPredictor(args.checkpoint, cpu=args.cpu)
    compatibility, embeddings, crop_mode = None, None, None
    if args.compatibility_model:
        from compatibility import load_model, rank_visual

        compatibility, crop_mode = load_model(args.compatibility_model, args.checkpoint, predictor.device)
        embeddings = {}

        def rank_custom(query, candidates):
            return rank_visual(query, candidates, embeddings, compatibility)

        model_label = "Fashionpedia MLP"
        training_path = args.compatibility_model.with_name("training.json")
        if args.compare and training_path.is_file():
            training = json.loads(training_path.read_text())
            if training.get("arguments", {}).get("pilot_images"):
                model_label += " (pilot)"
        rankers[model_label] = rank_custom

    if args.photos:
        catalog = predict_photo_catalog(
            args.photos, predictor, args.threshold, args.garment_weights, args.person_weights,
        )
        examples = []
        seen = set()
        for row in catalog:
            if row["image_id"] not in seen and eligible_candidates(row, catalog):
                examples.append((row, f"Photo {row['image_id'] + 1}"))
                seen.add(row["image_id"])
            if len(examples) == args.photo_queries:
                break
        if compatibility is not None:
            @torch.inference_mode()
            def vgg_embed(crops):
                batch = torch.stack([predictor.transform(crop) for crop in crops]).to(predictor.device)
                return predictor.model.embed(batch).cpu()

            embeddings = cache_crop_embeddings(catalog, vgg_embed, crop_mode=crop_mode)
    else:
        dataset = json.loads(args.annotations.read_text())
        for image in dataset["images"]:
            image["file_name"] = str(args.images / image["file_name"])
        catalog = predict_catalog(dataset, predictor, args.threshold, embeddings=embeddings, crop_mode=crop_mode)
        by_id = {item["annotation_id"]: item for item in catalog}
        with args.queries.open(newline="") as manifest:
            examples = [
                (by_id[int(row["annotation_id"])], row["crop"])
                for row in csv.DictReader(manifest) if row["group"] in GARMENT_GROUPS
            ]
    if not examples:
        parser.error("No supported query garments with candidates were found.")

    if args.polyvore_model:
        from polyvore_compatibility import PolyvoreCompatibility

        polyvore = PolyvoreCompatibility(args.polyvore_model, predictor.device)
        polyvore_embeddings = cache_crop_embeddings(catalog, polyvore.embed)

        def rank_polyvore(query, candidates):
            return polyvore.rank(query, candidates, polyvore_embeddings)

        rankers["Polyvore pretrained"] = rank_polyvore

    methods = list(rankers) if args.compare else [next(reversed(rankers))]
    results = []
    for query, label in examples:
        candidates = eligible_candidates(query, catalog)
        for method in methods:
            result = {
                "crop": f"{label} / {method}" if args.compare else label,
                "query": query,
                "recommendations": rankers[method](query, candidates)[:3],
            }
            if args.compare or args.polyvore_model:
                result["method"] = method
            results.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    (args.output / "recommendations.json").write_text(json.dumps(results, indent=2) + "\n")
    save_preview(results, args.output / "pairings.png")
    print(f"Indexed {len(catalog)} crops and saved {len(results)} query pairings to {args.output}")


if __name__ == "__main__":
    main()
