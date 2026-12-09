import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

from describe import GarmentPredictor, YOLO_TO_GARMENT, short_name


def compare_garments(items, predictions, supported_categories):
    by_category = defaultdict(deque)
    for index, prediction in enumerate(predictions):
        by_category[short_name(prediction["category"])].append(index)

    results = []
    for item in items:
        category = item["fashionpedia_category_candidate"]
        comparison = {"reference": item, "prediction_index": None}
        if not category:
            comparison["status"] = "unmapped"
        elif (category := short_name(category)) not in supported_categories:
            comparison["status"] = "unsupported"
        elif by_category[category]:
            comparison.update(status="hit", prediction_index=by_category[category].popleft())
        else:
            comparison["status"] = "miss"
        results.append(comparison)
    return results


def evaluate(args):
    predictor = GarmentPredictor(args.checkpoint, cpu=args.cpu)
    supported_categories = {
        short_name(category)
        for categories in YOLO_TO_GARMENT.values()
        for category in categories
        if category in predictor.category_names
    }
    described = eligible = category_hits = attribute_hits = attribute_total = 0
    garment_hits = garment_total = unsupported = unmapped = 0
    with args.references.open() as references, args.output.open("w") as output:
        for line in references:
            reference = json.loads(line)
            if reference["status"] != "available":
                continue
            described += 1
            image = reference["image_path"]
            items = reference["wardrobe"] + reference["accessories"]
            pieces = [
                item for item in items
                if item["key_piece"] and item["fashionpedia_category_candidate"]
            ]
            predictions = predictor.predict(
                image, yolo_weights=args.yolo_weights, threshold=args.threshold
            )
            comparisons = compare_garments(items, predictions, supported_categories)
            for comparison in comparisons:
                status = comparison["status"]
                garment_hits += status == "hit"
                garment_total += status in {"hit", "miss"}
                unsupported += status == "unsupported"
                unmapped += status == "unmapped"
            result = {
                "image_path": image, "predictions": predictions, "garment_comparisons": comparisons,
            }
            if len(pieces) == 1:
                eligible += 1
                piece = pieces[0]
                category = short_name(piece["fashionpedia_category_candidate"])
                attributes = set(piece["fashionpedia_attribute_candidates"])
                matching = [p for p in predictions if short_name(p["category"]) == category]
                # Score one crop so attributes from different garments cannot combine.
                selected = max(
                    matching, key=lambda p: p["category_score"], default=None
                )
                matched = attributes.intersection(selected["attributes"]) if selected else set()
                category_hits += bool(selected)
                if selected:
                    attribute_hits += len(matched)
                    attribute_total += len(attributes)
                result.update(
                    reference=piece, category_hit=bool(selected), matched_prediction=selected,
                    matched_attributes=sorted(matched), missed_attributes=sorted(attributes - matched),
                )
            else:
                result["skip_reason"] = "Expected exactly one mapped Key Piece"
            output.write(json.dumps(result, ensure_ascii=False) + "\n")

    metrics = [
        ("Described looks", str(described)),
        ("Looks with one mapped Key Piece", str(eligible)),
        ("Key Piece category recall", rate(category_hits, eligible)),
        ("All described garments category recall (supported categories)", rate(garment_hits, garment_total)),
        ("Reference items excluded from all-garment recall", f"{unsupported} unsupported, {unmapped} unmapped"),
        ("Mapped attribute recall given a category hit", rate(attribute_hits, attribute_total)),
    ]
    summary = "\n".join(
        ["| Metric | Result |", "| --- | --- |"]
        + [f"| {label} | {value} |" for label, value in metrics]
    )
    print(summary)
    print(f"Per-photo results saved to {args.output}")
    if args.update_readme:
        readme = Path("README.md")
        before, begin, rest = readme.read_text().partition("<!-- nowfashion-results:start -->")
        _, end, after = rest.partition("<!-- nowfashion-results:end -->")
        if not begin or not end:
            raise ValueError("Missing Now Fashion results markers in README.md")
        settings = (
            f"Checkpoint `{args.checkpoint}`, detector `{args.yolo_weights}`, "
            f"attribute threshold `{args.threshold:g}`.\n\n"
        )
        readme.write_text(f"{before}{begin}\n{settings}{summary}\n{end}{after}")


def rate(hits, total):
    return f"{hits / total:.1%} ({hits}/{total})" if total else "N/A (0/0)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Now Fashion Key Pieces and described garments.")
    parser.add_argument("--references", type=Path, default=Path("clothing_catalog/nowfashion_wardrobe.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("clothing_catalog/nowfashion_eval_results.jsonl"))
    parser.add_argument("--checkpoint", default="vgg_garments.pt")
    parser.add_argument("--yolo-weights", default="deepfashion2_yolov8s-seg.pt")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--update-readme", action="store_true", help="Save aggregate scores in README.md")
    evaluate(parser.parse_args())
