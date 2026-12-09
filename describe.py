import argparse
import json
import sys
from contextlib import redirect_stdout

import torch
from PIL import Image

from fashionvgg import VGGClassifier, make_transforms, pick_device

# Classes that are considered uninformative for clothing description
BORING_CLASSES = { "symmetrical", "no non-textile material", "no special manufacturing technique",
    "no waistline", }

YOLO_TO_GARMENT = {
    "short_sleeved_shirt": ["top, t-shirt, sweatshirt", "shirt, blouse", "sweater"],
    "long_sleeved_shirt": ["top, t-shirt, sweatshirt", "shirt, blouse", "cardigan"],
    "short_sleeved_outwear": ["jacket", "coat", "cardigan", "vest"],
    "long_sleeved_outwear": ["jacket", "coat", "cardigan", "cape"],
    "vest": ["top, t-shirt, sweatshirt", "shirt, blouse", "vest"],
    "sling": ["top, t-shirt, sweatshirt", "shirt, blouse"],
    "shorts": ["shorts"],
    "trousers": ["pants"],
    "skirt": ["skirt"],
    "short_sleeved_dress": ["dress", "jumpsuit"],
    "long_sleeved_dress": ["dress", "jumpsuit"],
    "vest_dress": ["dress", "jumpsuit"],
    "sling_dress": ["dress", "jumpsuit"],
}

# Really bad color approximation because lazy
COLORS = {"black": (20, 20, 20),
    "dark gray": (70, 70, 70),
    "gray": (128, 128, 128),
    "light gray": (195, 195, 195),
    "white": (245, 245, 245),
    "beige": (215, 195, 160),
    "brown": (110, 70, 40),
    "dark red": (120, 20, 30),
    "red": (200, 30, 40),
    "pink": (240, 150, 180),
    "orange": (235, 125, 35),
    "yellow": (235, 215, 60),
    "olive": (110, 110, 40),
    "green": (50, 140, 60),
    "dark green": (20, 70, 40),
    "light blue": (140, 185, 230),
    "blue": (40, 80, 190),
    "navy": (25, 35, 75),
    "purple": (110, 50, 140),}

def closest_color(rgb):
    r, g, b = rgb
    min_distance = float('inf')
    closest_name = None
    for name, (cr, cg, cb) in COLORS.items():
        distance = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if distance < min_distance:
            min_distance = distance
            closest_name = name
    return closest_name

def find_color_of_clothes(image):
    width, height = image.size
    crop_out_background = image.crop((width // 4, height // 4, width - width // 4, height - height // 4))
    crop_out_background = crop_out_background.resize((50, 50))  # fewer pixels, so it's faster

    # Reduce the picture to 5 colors, then find the one that covers the most pixels.
    reduced = crop_out_background.quantize(colors=5)
    pixel_count, color_number = max(reduced.getcolors())
    palette = reduced.getpalette()  # list of numbers: r, g, b, r, g, b, ...
    most_common_color = tuple(palette[color_number * 3 : color_number * 3 + 3])
    return closest_color(most_common_color)

def short_name(category_name):
    return category_name.split(",")[0].strip()

def join_words(words):
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + " and " + words[-1]

def make_sentence(garment, color, details):
    if garment in ("pants", "shorts", "tights", "glasses"):
        sentence = f"These {garment} are {color}."
    else:
        sentence = f"This {garment} is {color}."
    if len(details) > 0:
        sentence += f" Details: {join_words(details)}."
    return sentence

def garment_regions(image, weights, device, *, detector=None):
    if weights is None:
        yield (0, 0, image.width, image.height), None
        return

    if detector is None:
        from ultralytics import YOLO

        detector = YOLO(weights)
    result = detector.predict(image, device=str(device), verbose=False)[0]
    if not YOLO_TO_GARMENT.keys() & set(result.names.values()):
        raise ValueError("YOLO weights do not use any of the expected clothing labels.")

    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        if label not in YOLO_TO_GARMENT:
            continue
        left, top, right, bottom = map(int, box.xyxy[0].tolist())
        bbox = (max(0, left), max(0, top), min(image.width, right), min(image.height, bottom))
        if bbox[2] - bbox[0] >= 2 and bbox[3] - bbox[1] >= 2:
            yield bbox, YOLO_TO_GARMENT[label]


class GarmentPredictor:
    def __init__(self, checkpoint_path, *, cpu=False):
        self.device = pick_device(cpu)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.category_names = checkpoint["category_names"]
        self.attribute_names = checkpoint["attribute_names"]
        self.model = VGGClassifier(
            len(self.category_names), len(self.attribute_names), variant=checkpoint["variant"]
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.transform = make_transforms(checkpoint["image_size"], training=False)
        self.detector = None
        self.detector_weights = None

    def predict(self, image_path, *, yolo_weights=None, threshold=0.5):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        predictions = []
        with redirect_stdout(sys.stderr):
            if yolo_weights is not None and yolo_weights != self.detector_weights:
                from ultralytics import YOLO

                self.detector = YOLO(yolo_weights)
                self.detector_weights = yolo_weights
            regions = list(garment_regions(image, yolo_weights, self.device, detector=self.detector))
        for bbox, allowed_categories in regions:
            candidates = [
                index for index, name in enumerate(self.category_names)
                if allowed_categories is None or name in allowed_categories
            ]
            if not candidates:
                continue

            crop = image.crop(bbox)
            batch = self.transform(crop).unsqueeze(0).to(self.device)
            with torch.no_grad():
                category_logits, attribute_logits = self.model(batch)

            category_scores = category_logits.sigmoid()[0].tolist()
            attribute_scores = attribute_logits.sigmoid()[0].tolist()
            best_index = max(candidates, key=category_scores.__getitem__)
            attributes = [
                name for name, score in sorted(
                    zip(self.attribute_names, attribute_scores), key=lambda pair: pair[1], reverse=True
                )
                if score >= threshold and name not in BORING_CLASSES
            ]
            predictions.append({
                "bbox": list(bbox),
                "category": self.category_names[best_index],
                "category_score": category_scores[best_index],
                "color": find_color_of_clothes(crop),
                "attributes": attributes,
            })

        for prediction in predictions:
            prediction["sentence"] = make_sentence(
                short_name(prediction["category"]), prediction["color"], prediction["attributes"]
            )
        return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--yolo-weights", help="Clothing detector weights for full outfit photos")
    parser.add_argument("--threshold", type=float, default=0.5, help="Minimum attribute score")
    parser.add_argument("--json", action="store_true", help="Output garment predictions as JSON")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    predictor = GarmentPredictor(args.checkpoint, cpu=args.cpu)
    predictions = predictor.predict(
        args.image, yolo_weights=args.yolo_weights, threshold=args.threshold
    )

    if args.json:
        print(json.dumps(predictions, indent=2))
    elif predictions:
        for prediction in predictions:
            print(prediction["sentence"])
    else:
        print("No supported garments detected.")


if __name__ == "__main__":
    main()
