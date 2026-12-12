import argparse
import json
import sys
from contextlib import redirect_stdout
import colorsys

import torch
from PIL import Image, ImageDraw

from fashionvgg import VGGClassifier, make_transforms, pick_device

# Classes that are considered uninformative for clothing description
BORING_CLASSES = { "symmetrical", "no non-textile material", "no special manufacturing technique",
    "no waistline", }

YOLO_TO_GARMENT = {
    "short_sleeved_shirt": ["top, t-shirt, sweatshirt", "shirt, blouse", "sweater", "jacket"],
    "long_sleeved_shirt": ["top, t-shirt, sweatshirt", "shirt, blouse", "cardigan", "jacket"],
    "short_sleeved_outwear": ["jacket", "coat", "cardigan", "vest"],
    "long_sleeved_outwear": ["jacket", "coat", "cardigan", "cape"],
    "vest": ["top, t-shirt, sweatshirt", "shirt, blouse", "vest"],
    "sling": ["top, t-shirt, sweatshirt", "shirt, blouse"],
    "shorts": ["shorts", "pants", "skirt"],
    "trousers": ["pants", "skirt", "shorts"],
    "skirt": ["skirt", "pants", "shorts"],
    "short_sleeved_dress": ["dress", "jumpsuit"],
    "long_sleeved_dress": ["dress", "jumpsuit"],
    "vest_dress": ["dress", "jumpsuit"],
    "sling_dress": ["dress", "jumpsuit"],
}

UPPER_LABELS = {"short_sleeved_shirt", "long_sleeved_shirt", "short_sleeved_outwear", "long_sleeved_outwear", "vest", "sling"}
BOTTOM_LABELS = {"shorts", "trousers", "skirt"}
DRESS_LABELS = {"short_sleeved_dress", "long_sleeved_dress", "vest_dress", "sling_dress"}

MIN_CONFIDENCE = 0.5
INNER_TOP_CONFIDENCE = 0.2
ZOOM_CONFIDENCE = 0.1

# Now stopped being lazy
COLORS = {
    "cerulean": "#007BA7", "pastel orange": "#ffc067", "green sage": "#98a869",
    "dark pink": "#c11c84", "chili red": "#cd1c18", "slate gray": "#6d8196",
    "forest green": "#2e6f40", "olive green": "#636b2f", "steel blue": "#4682B4",
    "coral pink": "#F88379", "carnation pink": "#FFA6C9", "red purple": "#E40078",
    "citrine": "#E4D00A", "straw": "#E4D96F", "strawberry": "#FA5053",
    "boysenberry": "#873260", "malachite": "#0BDA51", "orchid pink": "#F2BDCD",
    "snow": "#FFFAFA", "true blue": "#2D68C4", "flamingo pink": "#FC8EAC",
    "honeydew": "#F0FFF0", "carnelian": "#B31B1B", "sepia brown": "#704214",
    "rusty red": "#DA2C43", "medium blue": "#0000CD", "hot magenta": "#FF1DCE",
    "violet": "#7f00ff", "orchid": "#ed80e9", "light pink": "#ffb5c0", "nude": "#f7d9bc",
    "mahogany": "#c04000", "burnt orange": "#be5103", "blue-green": "#00cec8",
    "light gray": "#d3d3d3", "light yellow": "#ffffc5", "rose gold": "#dea193",
    "plum": "#8e4585", "neon pink": "#ff13f0", "beige": "#ede8d0", "red-brown": "#942222",
    "mimosa": "#f2b949", "mustard yellow": "#ffce1b", "yellow-orange": "#ffb343",
    "gray": "#898989", "canary yellow": "#FFEF00", "onyx": "#353839", "mauve pink": "#E0B0FF",
    "blush": "#DE5D83", "wine": "#722F37", "emerald": "#50C878", "opal": "#A8C3BC",
    "ruby": "#E0115F", "pumpkin": "#FF7518", "alabaster white": "#FAFAFA",
    "evergreen": "#05472A", "maize": "#FBEC5D", "almond": "#EED9C4", "ochre": "#CC7722",
    "dark cyan": "#008b8b", "avocado green": "#568203", "spring green": "#00FF7F",
    "antique white": "#FAEBD7", "dark magenta": "#8B008B", "spanish orange": "#E86100",
    "dark brown": "#654321", "mint green": "#adebb3", "copper": "#c68346", "brick red": "#c04657",
    "hunter green": "#2c5f34", "purple blue": "#6a5acd", "ecru": "#e0cd95",
    "gunmetal gray": "#353e43", "royal blue": "#305cde", "neon orange": "#ff5c00",
    "dark green": "#06402b", "misty blue": "#b5c7eb", "lime green": "#89f336",
    "sky blue": "#82c8e5", "champagne": "#f7e6ca", "terracotta": "#e35336", "cherry": "#d20a2e",
    "mocha": "#6d3b07", "cornflower blue": "#6395ee", "powder blue": "#b8e3e9",
    "platinum": "#d9d9d9", "scarlet": "#ed2100", "salmon": "#ff7e70", "orange": "#ffa500",
    "red": "#ff2c2c", "neon purple": "#8a00c4", "baby blue": "#8fd9fb", "sand": "#cbbd93",
    "cobalt blue": "#0047ab", "bright yellow": "#ffed29", "cognac": "#a2574f",
    "aubergine": "#372528", "rust": "#b7410e", "pastel green": "#80ef80", "light purple": "#dab1da",
    "burgundy": "#660033", "pastel blue": "#b3ebf2", "pastel red": "#ff746c", "light blue": "#90d5ff",
    "gold": "#efbf04", "jade green": "#00bb77", "fuchsia": "#ff00ff", "dark yellow": "#ba8e23",
    "coral": "#ff8559", "yellow": "#ffde21", "dusty rose": "#dca1a1", "jet black": "#252525",
    "charcoal": "#4a4a4a", "red-orange": "#ff4b33", "green": "#008000", "ebony": "#5d6658",
    "blood red": "#780606", "aqua": "#00fff0", "off-white": "#f2f0ef", "white": "#ffffff",
    "amaranth": "#e83256", "burnt sienna": "#ed7b58", "mauve": "#e0afff", "dark orange": "#c76e00",
    "blue": "#0000ff", "pink": "#ff8da1", "blush pink": "#ff7782", "mint blue": "#98fbcb",
    "pistachio": "#84b067", "lavender": "#d3d3ff", "cinnabar": "#e84b3d", "purple": "#9d00ff",
    "moss green": "#7e8c54", "neon green": "#2cff05", "glaucous": "#678dc6", "kelly green": "#4cbb17",
    "lilac": "#a47dab", "soft pink": "#e89eb8", "tan": "#d6b588", "vermillion": "#e73121",
    "slate blue": "#557c99", "saffron": "#f1c338", "sage": "#bbb791", "magenta": "#fd3db5",
    "mulberry": "#C54B8C", "marigold": "#EAA221", "oatmeal": "#D1B399", "columbia blue": "#C4D8E2",
    "ruby red": "#9B111E", "cardinal red": "#C41E3A", "eucalyptus": "#44D7A8", "cadet blue": "#5F9EA0",
    "wisteria": "#C9A0DC", "thistle": "#D8BFD8", "chestnut": "#954535", "rose": "#ff1d8d",
    "brown": "#895129", "bronze": "#ce8946", "tangerine": "#ffa800", "claret": "#7f1734",
    "chartreuse": "#ccff00", "bright orange": "#ff991c", "silver": "#c4c4c4", "pewter": "#909eae",
    "peacock blue": "#096c6c", "khaki": "#d5c58a", "periwinkle": "#ccccff", "midnight blue": "#272757",
    "black": "#000000", "cinnamon": "#d47e30", "indigo": "#560591", "dark purple": "#341539",
    "army green": "#5d6532", "cyan": "#00ffff", "pastel yellow": "#ffee8c", "puce": "#e491a6",
    "electric blue": "#00f0ff", "ivory": "#ffffe3", "amber": "#ffbf00", "cream": "#fdfbd4",
    "taupe": "#54463a", "cool gray": "#cbcbcb", "seashell": "#fff1e7", "apricot": "#ffb27f",
    "fern green": "#4f7942", "hot pink": "#ff46a2", "pastel pink": "#ffc5d3", "maroon": "#550000",
    "neon blue": "#2323ff", "light green": "#88e788", "chocolate": "#713600", "tiffany blue": "#81d8d0",
    "peach": "#ffd3ac", "seafoam": "#8ddcdc", "rosewater": "#ffd6d1", "emerald green": "#00674f",
    "brass": "#b5a642", "crimson red": "#b22222", "royal purple": "#6c3baa", "teal": "#069494",
    "rose red": "#fa003f", "navy blue": "#000080", "viridian": "#40826d", "yellow-green": "#ccff00",
    "aquamarine": "#66f1c2", "blue-gray": "#6a89a7", "celadon": "#a8dcab", "dark red": "#950606",
    "light orange": "#ffdbbb", "buff": "#F0DC82", "rose quartz": "#AA98A9", "blue iris": "#5A4FCF",
    "russet": "#80461B", "pearl": "#EAE0C8", "velvet": "#750851", "lime": "#00FF00",
    "electric purple": "#BF00FF", "blue violet": "#8A2BE2", "dark turquoise": "#00CED1",
    "sunset orange": "#FD5E53", "turquoise blue": "#00FFEF", "redwood": "#A45A52",
    "grass green": "#7CFC00", "metallic gold": "#D3AF37", "honeysuckle": "#EAE86F",
    "light sea green": "#20B2AA", "dark blue": "#111184", "turquoise": "#40e0d0",
    "eggshell": "#F0EAD6", "jasmine": "#F8DE7E", "warm gray": "#A49A87", "denim": "#1560BD",
    "razzmatazz": "#E3256B", "red violet": "#C71585", "verdigris": "#43B3AE", "bright red": "#EE4B2B",
    "pear": "#D1E231", "dark violet": "#9400D3", "deep pink": "#FF1493", "neon magenta": "#FF0090",
    "zaffre": "#0014A8", "cerise": "#DE3163", "sapphire blue": "#0F52BA", "bordeaux": "#7B1B38",
    "raspberry": "#E30B5D", "pastel purple": "#B39EB5", "serenity": "#B3CEE5", "sea green": "#2E8B57",
    "byzantium": "#702963", "fawn": "#E5AA70", "chambray": "#A4C8E1", "sienna": "#882D17",
    "amethyst": "#9966CC", "lion": "#DECC9C", "eggplant": "#614051", "heliotrope": "#DF73FF",
    "alizarin": "#DB2D43", "linen": "#FAF0E6", "camel": "#C19A6B", "canary": "#FFFF99",
    "marsala": "#964F4C", "melon": "#FDBCB4", "vanilla": "#F3E5AB", "sand dollar": "#ECD540",
    "violet red": "#F75394", "ultramarine blue": "#4166F5", "azure": "#007FFF", "radical red": "#FF355E",
    "carmine": "#960018", "umber": "#635147", "purple plum": "#9C51B6", "celeste": "#B2FFFF",
    "lemon": "#FFF700", "coffee": "#6F4E37", "persimmon": "#EC5800", "mango": "#FDBE02",
    "goldenrod": "#DAA520", "carmine red": "#FF0038", "salmon pink": "#FF91A4", "watermelon": "#FC6C85",
    "oxblood": "#4A0404", "poppy": "#E35335", "parchment": "#F1E9D2", "xanadu": "#738678",
}

def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_lab(rgb):
    def linear(c):
        c = c / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    def f(t):
        return t ** (1/3) if t > 0.008856 else 7.787 * t + 16/116
    
    r, g, b = rgb
    r, g, b = linear(r), linear(g), linear(b)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    l = 116 * f(y) - 16
    a = 500 * (f(x) - f(y))
    b = 200 * (f(y) - f(z))
    return (l, a, b)

def closest_color(rgb):
    l, a, b = rgb_to_lab(rgb)
    min_distance = float('inf')
    closest_name = None
    for name, hex_color in COLORS.items():
        cr, cg, cb = rgb_to_lab(hex_to_rgb(hex_color))
        distance = (l - cr) ** 2 + (a - cg) ** 2 + (b - cb) ** 2
        if distance < min_distance:
            min_distance = distance
            closest_name = name
    return closest_name

def different_colors(rgb1, rgb2):
    hue1, saturation1, brightness1 = colorsys.rgb_to_hsv(*[c / 255 for c in hex_to_rgb(COLORS[rgb1])])
    hue2, saturation2, brightness2 = colorsys.rgb_to_hsv(*[c / 255 for c in hex_to_rgb(COLORS[rgb2])])
    neutral1 = saturation1 < 0.25 or brightness1 < 0.2
    neutral2 = saturation2 < 0.25 or brightness2 < 0.2
    darker, lighter = sorted([brightness1, brightness2])
    if darker < 0.25 and lighter < 0.4 and lighter - darker > 0.1:
        return False
    if neutral1 and neutral2:
        return abs(brightness1 - brightness2) > 0.5
    if neutral1 or neutral2:
        return True
    hue_diff = abs(hue1 - hue2) * 360
    return min(hue_diff, 360 - hue_diff) > 30

def make_mask(image_size, outline):
    mask = Image.new("L", image_size, 0)  # "L" mode for grayscale, 0 for black background
    points = [(x, y) for x, y in outline]
    if len(points) >= 3:
        ImageDraw.Draw(mask).polygon(points, fill=255)
    return mask

def find_color_of_clothes(crop, mask_crop):
    crop = crop.resize((50, 50))  # fewer pixels, so it's faster
    mask_crop = mask_crop.resize((50, 50), Image.Resampling.NEAREST)
    
    garment_pixels = []
    for y in range(50):
        for x in range(50):
            if mask_crop.getpixel((x, y)) > 0:
                garment_pixels.append(crop.getpixel((x, y)))

    if len(garment_pixels) == 0:
        middle = crop.crop((12, 12, 38, 38))
        garment_pixels = [middle.getpixel((x, y)) for y in range(26) for x in range(26)]

    strip = Image.new("RGB", (len(garment_pixels), 1))
    strip.putdata(garment_pixels)
    reduced = strip.quantize(colors=5)
    palette = reduced.getpalette()  # list of numbers: r, g, b, r, g, b, ...
    pixels_per_name = {}
    for count, color_index in reduced.getcolors():
        name = closest_color(tuple(palette[color_index * 3 : color_index * 3 + 3]))
        pixels_per_name[name] = pixels_per_name.get(name, 0) + count

    names = sorted(pixels_per_name, key=pixels_per_name.get, reverse=True)
    for name in names[1:]:
        if pixels_per_name[name] >= 0.3*len(garment_pixels) and different_colors(names[0], name):
            return names[0] + " and " + name
    return names[0]
    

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

def overlap(inner, outer):
    left, top = max(inner[0], outer[0]), max(inner[1], outer[1])
    right, bottom = min(inner[2], outer[2]), min(inner[3], outer[3])
    if right <= left or bottom <= top:
        return 0.0
    return (right - left) * (bottom - top) / ((inner[2] - inner[0]) * (inner[3] - inner[1]))

def same_garment(a, b):
    return overlap(a, b) > 0.8 and overlap(b, a) > 0.8

def read_detections(result, image, shift_x=0, shift_y=0):
    detections = []
    for i, box in enumerate(result.boxes):
        label = result.names[int(box.cls.item())]
        if label not in YOLO_TO_GARMENT:
            continue
        left, top, right, bottom = map(int, box.xyxy[0].tolist())
        bbox = (max(0, left + shift_x), max(0, top + shift_y),
                min(image.width, right + shift_x), min(image.height, bottom + shift_y))
        if bbox[2] - bbox[0] < 2 or bbox[3] - bbox[1] < 2:
            continue
        if result.masks is not None:
            outline = [(x + shift_x, y + shift_y) for x, y in result.masks.xy[i]] 
        else:
            outline = []
        detections.append({"bbox": bbox, "label": label, "confidence": float(box.conf.item()), "outline": outline})
    return detections

def find_inner_top(garments, image, detector, device):
    found = []
    for outer in garments:
        if outer["label"] not in UPPER_LABELS:
            continue
        left, top, right, bottom = outer["bbox"]
        zoomed = detector.predict(image.crop(outer["bbox"]), device=str(device), conf=ZOOM_CONFIDENCE, verbose=False)[0]
        for d in read_detections(zoomed, image, left, top):
            middle = (d["bbox"][0] + d["bbox"][2]) / 2
            in_the_middle = abs(middle - (left + right) / 2) < 0.15 * (right - left)
            already_found = any(same_garment(d["bbox"], g["bbox"]) for g in garments + found)
            if d["label"] in UPPER_LABELS and in_the_middle and not already_found:
                found.append(d)
    return found

def main_person_box(image, device, detector=None):
    from ultralytics import YOLO
    people = (detector if detector is not None else YOLO("yolov8n.pt")).predict(image, classes=[0], device=str(device), verbose=False)[0]
    if len(people.boxes) == 0:
        return None
    return max(people.boxes, key=lambda box: (box.xyxy[0][2] - box.xyxy[0][0]) * (box.xyxy[0][3] - box.xyxy[0][1]))

def garment_regions(image, weights, device, *, detector=None, person_detector=None):
    if weights is None:
        return [{"bbox": (0, 0, image.width, image.height), "label": None,
                 "confidence": 1.0, "outline": []}]

    if detector is None:
        from ultralytics import YOLO

        detector = YOLO(weights)
    result = detector.predict(image, device=str(device), conf=INNER_TOP_CONFIDENCE, verbose=False)[0]
    if not YOLO_TO_GARMENT.keys() & set(result.names.values()):
        raise ValueError("YOLO weights do not use any of the expected clothing labels.")

    """
    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        if label not in YOLO_TO_GARMENT:
            continue
        left, top, right, bottom = map(int, box.xyxy[0].tolist())
        bbox = (max(0, left), max(0, top), min(image.width, right), min(image.height, bottom))
        if bbox[2] - bbox[0] >= 2 and bbox[3] - bbox[1] >= 2:
            yield bbox, YOLO_TO_GARMENT[label]
    """
    detections = read_detections(result, image)
    for d in detections:
        print(d["label"], round(d["confidence"], 2), d["bbox"], file=sys.stderr)
        
    person = main_person_box(image, device, person_detector)
    if person is not None:
        person_bbox = person.xyxy[0].tolist()
        detections = [d for d in detections if overlap(d["bbox"], person_bbox) >= 0.5]
    kept = [d for d in detections if d["confidence"] >= MIN_CONFIDENCE]
    for d in detections:
        if d["label"] in UPPER_LABELS and d["confidence"] < MIN_CONFIDENCE:
            for outer in kept:
                if (outer["label"] in UPPER_LABELS and overlap(d["bbox"], outer["bbox"]) > 0.5
                        and not same_garment(d["bbox"], outer["bbox"])):
                    kept.append(d)
                    break
    if not any(d["label"] in BOTTOM_LABELS or d["label"] in DRESS_LABELS for d in kept):
        bottoms = [d for d in detections if d["label"] in BOTTOM_LABELS]
        if bottoms:
            kept.append(max(bottoms, key=lambda d: d["confidence"]))
    garments = []
    for d in kept:
        if d["label"] in DRESS_LABELS:
            covers_top = any(o["label"] in UPPER_LABELS and overlap(o["bbox"], d["bbox"]) > 0.5 for o in kept)
            covers_bottom = any(o["label"] in BOTTOM_LABELS and overlap(o["bbox"], d["bbox"]) > 0.5 for o in kept)
            if covers_top and covers_bottom:
                continue
        garments.append(d)

    
    garments += find_inner_top(garments, image, detector, device) 
    garments.sort(key=lambda d: d["bbox"][1])  
    return garments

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

    def predict(self, image_path, *, yolo_weights=None, threshold=0.5, person_detector=None):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        predictions = []
        with redirect_stdout(sys.stderr):
            if yolo_weights is not None and yolo_weights != self.detector_weights:
                from ultralytics import YOLO

                self.detector = YOLO(yolo_weights)
                self.detector_weights = yolo_weights
            regions = list(garment_regions(
                image, yolo_weights, self.device, detector=self.detector, person_detector=person_detector
            ))
        for region in regions:
            bbox = region["bbox"]
            allowed_categories = YOLO_TO_GARMENT.get(region["label"])
            candidates = [
                index for index, name in enumerate(self.category_names)
                if allowed_categories is None or name in allowed_categories
            ]
            if not candidates:
                continue

            crop = image.crop(bbox)
            mask_crop = make_mask(image.size, region["outline"]).crop(bbox)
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
                "outline": [[round(float(x)), round(float(y))] for x, y in region["outline"]],
                "category": self.category_names[best_index],
                "category_score": category_scores[best_index],
                "yolo_label": region["label"],
                "yolo_confidence": region["confidence"],
                "color": find_color_of_clothes(crop, mask_crop),
                "attributes": attributes,
            })

        for prediction in predictions:
            prediction["sentence"] = make_sentence(
                short_name(prediction["category"]), prediction["color"], prediction["attributes"]
            )
        return predictions

DRAW_MASK = [(230,25,75), (60,180,75), (255,225,25), (0,130,200), (245,130,48), (145,30,180), (70,240,240), (240,50,230), (210,245,60), (250,190,190), (0,128,128), (230,190,255), (170,110,40), (255,250,200), (128,0,0), (170,255,195), (128,128,0), (255,215,180), (0,0,128), (128,128,128)]

def draw_prediction(image_path, predictions, output_path):
    with Image.open(image_path) as image:
        image = image.convert("RGBA")
    overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    for i, prediction in enumerate(predictions):
        color = DRAW_MASK[i % len(DRAW_MASK)]
        points = [tuple(point) for point in prediction["outline"]]
        if len(points) >= 3:
            draw.polygon(points, outline=color, width=3)
        else:
            draw.rectangle(prediction["bbox"], outline=color, width=3)
        left, top = prediction["bbox"][:2]
        draw.text((left, top), prediction["sentence"], fill=color)
    combined = Image.alpha_composite(image, overlay).convert("RGB")
    combined.save(output_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--yolo-weights", help="Clothing detector weights for full outfit photos")
    parser.add_argument("--threshold", type=float, default=0.5, help="Minimum attribute score")
    parser.add_argument("--json", action="store_true", help="Output garment predictions as JSON")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--draw", help="Output path for drawing predictions")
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
        if args.draw:
            draw_prediction(args.image, predictions, args.draw)
    else:
        print("No supported garments detected.")


if __name__ == "__main__":
    main()
