import argparse
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from fashionvgg import VGGClassifier, make_transforms, pick_device
from ultralytics import YOLO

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
    crop_out_background = image.crop((width // 4, height // 4, 3 * width // 4, 3 * height // 4))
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = pick_device(args.cpu)
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    category_names = checkpoint["category_names"]
    attribute_names = checkpoint["attribute_names"]
    model = VGGClassifier(num_categories=len(category_names),
                          num_attributes=len(attribute_names),
                          variant=checkpoint["variant"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    transform = make_transforms(checkpoint["image_size"], training=False)
    batch = transform(image).unsqueeze(0).to(device)  # a batch of 1 image
    with torch.no_grad():
        category_logits, attribute_logits = model(batch)
        
    category_probabilities = torch.sigmoid(category_logits)[0].tolist()
    attribute_probabilities = torch.sigmoid(attribute_logits)[0].tolist()
    
    garments = []
    for name, probability in zip(category_names, category_probabilities):
        if name not in GARMENT_CLASSES:
            garments.append((probability, name))
    garments.sort(reverse=True)  # highest probability first
    best_probability, best_garment = garments[0]
    
    details = []
    for name, probability in zip(attribute_names, attribute_probabilities):
        if probability >= args.threshold and name not in BORING_CLASSES:
            details.append((probability, name))
    details.sort(reverse=True)  # most sure first

    detail_names = []
    for probability, name in details:
        detail_names.append(name)
    
    color = find_color_of_clothes(image)
    
    print(make_sentence(short_name(best_garment), color, detail_names))
    print()
    print("How sure the model is:")
    print(f"  garment: {best_garment} ({best_probability:.2f})")
    if best_probability < 0.5:
        print("  (the model is not very sure what garment this is)")
    print("  other possible garments:")
    for probability, name in garments[1:3]:
        print(f"    {name} ({probability:.2f})")
    print("  details:")
    for probability, name in details:
        print(f"    {name} ({probability:.2f})")

if __name__ == "__main__":
    main()