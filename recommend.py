"""Index individual garment images and recommend matching pieces."""

import argparse
import csv
import json
import os
from pathlib import Path

from describe import COLORS, GarmentPredictor, make_sentence, short_name


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CATALOG_FIELDS = ("image", "category", "color", "attributes", "description")

TOPS = {"top, t-shirt, sweatshirt", "shirt, blouse", "sweater"}
BOTTOMS = {"pants", "shorts", "skirt"}
LAYERS = {"cardigan", "jacket", "coat", "vest", "cape"}
ONE_PIECES = {"dress", "jumpsuit"}
ACCESSORIES = {"shoe", "bag, wallet", "belt"}
COMPLEMENTS = {
    **dict.fromkeys(TOPS, (BOTTOMS, LAYERS, ACCESSORIES)),
    **dict.fromkeys(BOTTOMS, (TOPS, LAYERS, ACCESSORIES)),
    **dict.fromkeys(LAYERS, (TOPS | ONE_PIECES, BOTTOMS, ACCESSORIES)),
    **dict.fromkeys(ONE_PIECES, (LAYERS, ACCESSORIES)),
    **dict.fromkeys(ACCESSORIES, (ONE_PIECES | TOPS, BOTTOMS | LAYERS)),
}

NEUTRALS = {"black", "dark gray", "gray", "light gray", "white", "beige", "brown", "navy"}
COLOR_PAIRS = {
    frozenset(pair) for pair in (
        ("red", "light blue"), ("dark red", "olive"), ("pink", "green"),
        ("orange", "blue"), ("yellow", "purple"), ("olive", "pink"),
        ("yellow", "light blue"), ("dark green", "light blue"),
    )
}


def load_catalog_review(review, category_names):
    if review is None:
        return {}
    choices = {}
    with review.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not {"image", "category", "color"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Review CSV needs image, category, and color columns: {review}")
        for row in reader:
            image = (review.parent / row["image"]).resolve()
            if image in choices:
                raise ValueError(f"Duplicate review for {image}")
            if row["category"] not in category_names or row["color"] not in COLORS:
                raise ValueError(f"Unknown reviewed category or color for {image}")
            choices[image] = row
    return choices


def build_catalog(image_dir, catalog, predictor, *, threshold, review=None):
    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No supported images in {image_dir}")

    reviewed = load_catalog_review(review, predictor.category_names)
    if review is not None and reviewed.keys() != {path.resolve() for path in images}:
        raise ValueError("The review CSV must cover exactly the images being indexed.")

    rows = []
    for path in images:
        try:
            prediction, = predictor.predict(path, threshold=threshold)
        except OSError as error:
            raise ValueError(f"Cannot read catalog image {path}: {error}") from error
        verified = reviewed.get(path.resolve(), prediction)
        category = verified["category"]
        color = verified["color"]
        flags = [field for field in ("category", "color") if verified[field] != prediction[field]]
        attributes = [] if "category" in flags else prediction["attributes"]
        rows.append({
            "image": os.path.relpath(path.resolve(), catalog.parent.resolve()),
            "category": category,
            "color": color,
            "attributes": json.dumps(attributes, ensure_ascii=False),
            "description": make_sentence(short_name(category), color, attributes),
            "predicted_category": prediction["category"],
            "category_score": prediction["category_score"],
            "predicted_color": prediction["color"],
            "predicted_attributes": json.dumps(prediction["attributes"], ensure_ascii=False),
            "review_flags": ", ".join(flags) if review is not None else "unreviewed",
        })

    with catalog.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def color_match(first, second):
    if frozenset((first, second)) in COLOR_PAIRS:
        return 2, f"{first.capitalize()} and {second} are a preferred color pairing."
    if first == second:
        return 1, f"Both pieces use {first} for a tonal pairing."
    if first in NEUTRALS or second in NEUTRALS:
        neutral = second if second in NEUTRALS else first
        return 1, f"{neutral.capitalize()} works as a neutral in this pairing."
    return 0, "This color combination is ranked by garment category."


def recommend_items(query, query_path, catalog):
    groups = COMPLEMENTS.get(query["category"], ())
    category_ranks = {
        category: rank for rank, group in enumerate(groups) for category in group
    }
    query_path = query_path.resolve()
    candidates = []
    with catalog.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not set(CATALOG_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Invalid catalog CSV: {catalog}. Rebuild it with build-catalog.")
        for row in reader:
            category = row["category"]
            if category not in category_ranks:
                continue
            path = (catalog.parent / row["image"]).resolve()
            if path == query_path or not path.is_file():
                continue
            score, color_reason = color_match(query["color"], row["color"])
            priority = (-score, category_ranks[category], str(path))
            category_reason = (
                f"Pairs {short_name(query['category'])} with {short_name(category)}."
            )
            candidates.append((priority, {
                "image": str(path),
                "category": category,
                "color": row["color"],
                "attributes": json.loads(row["attributes"]),
                "description": row["description"],
                "reasons": [category_reason, color_reason],
            }))

    candidates.sort(key=lambda candidate: candidate[0])
    return [item for _, item in candidates[:3]]


def box_area(prediction):
    left, top, right, bottom = prediction["bbox"]
    return (right - left) * (bottom - top)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--checkpoint", default="vgg_garments.pt")
    common.add_argument("--threshold", type=float, default=0.5)
    common.add_argument("--cpu", action="store_true")

    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-catalog", parents=[common], help="Index a folder of single garments")
    build.add_argument("--images", type=Path, required=True)
    build.add_argument("--catalog", type=Path, required=True)
    build.add_argument("--review", type=Path, help="CSV of verified image, category, and color labels")

    query = commands.add_parser("recommend", parents=[common], help="Find up to three complementary pieces")
    query.add_argument("--image", type=Path, required=True)
    query.add_argument("--catalog", type=Path, default=Path("clothing_catalog/catalog.csv"))
    query.add_argument("--yolo-weights", help="Detect garments in a full outfit photo")
    selection = query.add_mutually_exclusive_group()
    selection.add_argument("--list-garments", action="store_true", help="List numbered garments and exit")
    selection.add_argument("--garment", type=int, help="Select a listed garment number (default: 1)")
    query.add_argument("--json", action="store_true", help="Print the description and matches as JSON")
    args = parser.parse_args()

    try:
        predictor = GarmentPredictor(args.checkpoint, cpu=args.cpu)
        if args.command == "build-catalog":
            count = build_catalog(
                args.images, args.catalog, predictor, threshold=args.threshold, review=args.review
            )
            print(f"Indexed {count} images in {args.catalog}")
            return

        predictions = predictor.predict(args.image, yolo_weights=args.yolo_weights, threshold=args.threshold)
        if not predictions:
            parser.exit(1, "No supported garments detected. Try a photo cropped to a single garment.\n")
        predictions.sort(key=lambda item: (-box_area(item), item["bbox"], item["category"]))
        if args.list_garments:
            if args.json:
                garments = [dict(item, number=index) for index, item in enumerate(predictions, 1)]
                print(json.dumps({"garments": garments}, indent=2))
            else:
                for index, item in enumerate(predictions, 1):
                    print(f"{index}. {item['sentence']}  Box {item['bbox']}")
            return
        number = args.garment if args.garment is not None else 1
        if not 1 <= number <= len(predictions):
            raise ValueError(
                f"Garment {number} is out of range (1–{len(predictions)}). Use --list-garments."
            )
        garment = dict(predictions[number - 1], number=number)
        matches = recommend_items(garment, args.image, args.catalog)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    if args.json:
        print(json.dumps({"garment": garment, "recommendations": matches}, indent=2))
        return

    print(garment["sentence"])
    for rank, item in enumerate(matches, start=1):
        print(f"{rank}. {item['description']}")
        print(f"   {item['image']}")
        print("   " + " ".join(item["reasons"]))
    if not matches:
        print("No complementary catalog items found.")


if __name__ == "__main__":
    main()
