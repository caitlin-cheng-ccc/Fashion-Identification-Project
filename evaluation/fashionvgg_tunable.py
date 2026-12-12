import argparse
import json
import random
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.metrics import f1_score

GARMENT_PARTS = {
    "hood": "upper",
    "collar": "upper",
    "lapel": "upper",
    "epaulette": "upper",
    "sleeve": "upper",
    "pocket": "any",
    "neckline": "upper",
    "buckle": "any",
    "zipper": "any",
    "applique": "any",
    "bead": "any",
    "bow": "any",
    "flower": "any",
    "fringe": "any",
    "ribbon": "any",
    "rivet": "any",
    "ruffle": "any",
    "sequin": "any",
    "tassel": "any",
}

UPPER_BODY_GARMENTS = { "shirt, blouse", "top, t-shirt, sweatshirt", "sweater", "cardigan", "jacket", "vest", "coat", "dress", "jumpsuit", "cape"}
def read_records(annotations):
    "Read Fashionpedia json and take the images' category and attribute ids"
    with open(annotations, "r", encoding="utf-8") as f:
        data = json.load(f)
    category_to_index = {}
    category_names = []
    part_names = {}
    for category in data["categories"]:
        if category["name"].replace("_", " ").lower() in GARMENT_PARTS:
            part_names[int(category["id"])] = category["name"].replace("_", " ").lower()
        else:
            category_to_index[int(category["id"])] = len(category_names)
            category_names.append(category["name"].replace("_", " ").lower())

    attribute_to_index = {}
    attribute_names = []
    for index, attribute in enumerate(data["attributes"]):
        attribute_to_index[int(attribute["id"])] = index
        attribute_names.append(attribute["name"].replace("_", " ").lower())

    file_names = {}
    for image in data["images"]:
        file_names[int(image["id"])] = image["file_name"]
        
    garments_per_image = {}
    parts_per_image = {}
    for image_id in file_names:
        garments_per_image[image_id] = []
        parts_per_image[image_id] = []
    for annotation in data["annotations"]:
        image_id = int(annotation["image_id"])
        if int(annotation["category_id"]) in part_names:
            parts_per_image[image_id].append(annotation)
        else:
            garments_per_image[image_id].append(annotation)
        
    records = []
    for image_id, garments in garments_per_image.items():
        for garment in garments:
            x, y, width, height = garment["bbox"]
            if width < 16 or height < 16:
                continue
            attribute_ids = set()
            for attribute_id in garment.get("attribute_ids", []):
                attribute_ids.add(int(attribute_id))
                
            garment_name = category_names[category_to_index[int(garment["category_id"])]]
            for part in parts_per_image[image_id]:
                part_name = part_names[int(part["category_id"])]
                if GARMENT_PARTS[part_name] == "upper" and garment_name not in UPPER_BODY_GARMENTS:
                    continue
                part_x, part_y, part_width, part_height = part["bbox"]
                middle_x = part_x + part_width / 2
                middle_y = part_y + part_height / 2
                if x <= middle_x <= x + width and y <= middle_y <= y + height:
                    for attribute_id in part.get("attribute_ids", []):
                        attribute_ids.add(int(attribute_id))

            records.append({
                "file_name": file_names[image_id],
                "bbox": [x, y, width, height],
                "category_id": int(garment["category_id"]),
                "attribute_ids": attribute_ids,
            })

    return records, category_to_index, attribute_to_index, category_names, attribute_names

class FashionDataset(Dataset):
    def __init__(self, records: list[dict[str, set[int]]], images_dir: Path,
                 category_to_index: dict[int, int], attribute_to_index: dict[int, int],
                 transform, training):
        self.records = records
        self.images_dir = images_dir
        self.category_to_index = category_to_index
        self.attribute_to_index = attribute_to_index
        self.transform = transform
        self.training = training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image_path = self.images_dir / record["file_name"]
        x, y, width, height = record["bbox"]
        if self.training:
            padding = random.uniform(0.0, 0.10)
        else:
            padding = 0.05
        with Image.open(image_path) as source:
            image_width, image_height = source.size
            left = max(0, x - width * padding)
            top = max(0, y - height * padding)
            right = min(image_width, x + width * (1 + padding))
            bottom = min(image_height, y + height * (1 + padding))
            image = source.crop((int(left), int(top), int(right), int(bottom))).convert("RGB")
        image = self.transform(image)
        categories = torch.zeros(len(self.category_to_index))
        attributes = torch.zeros(len(self.attribute_to_index))
        categories[self.category_to_index[record["category_id"]]] = 1.0
        for attribute_id in record["attribute_ids"]:
            attributes[self.attribute_to_index[attribute_id]] = 1.0
        return image, categories, attributes
    
class VGGClassifier(nn.Module):
    CONFIGS = {
        "vgg11": (64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"),
        "vgg16": (64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
                  512, 512, 512, "M", 512, 512, 512, "M"),
    }
    def __init__(self, num_categories: int, num_attributes: int, variant: str = "vgg11", dropout: float = 0.4):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 3
        for v in self.CONFIGS[variant]:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                out_channels = int(v)
                layers.extend([
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                ])
                in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.shared = nn.Sequential(
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(True),
            nn.Dropout(dropout),
        )
        self.category_head = nn.Linear(512, num_categories)
        self.attribute_head = nn.Linear(512, num_attributes)
        self._initialize_weight()
        
    def _initialize_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.shared(x)
        category_logits = self.category_head(x)
        attribute_logits = self.attribute_head(x)
        return category_logits, attribute_logits
    
def make_transforms(image_size, training, color_jitter=0.0):
    steps = [transforms.Resize((image_size, image_size))]
    if training:
        steps.append(transforms.RandomHorizontalFlip())
        if color_jitter > 0:
            steps.append(transforms.ColorJitter(color_jitter, color_jitter, color_jitter))
    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    return transforms.Compose(steps)

def pick_device(use_cpu):
    if torch.cuda.is_available() and not use_cpu:
        return torch.device("cuda")
    else:
        return torch.device("cpu")
    
def compute_loss(model, images, categories, attributes, loss_function, device, attribute_loss=None):
    images = images.to(device)
    categories = categories.to(device)
    attributes = attributes.to(device)
    category_logits, attribute_logits = model(images)
    attribute_loss = attribute_loss or loss_function
    loss = loss_function(category_logits, categories) + attribute_loss(attribute_logits, attributes)
    return loss

def split_records(records, seed, validation_fraction):
    "Split garments by photo (same validation photos as before for the same seed)"
    file_names = sorted(set(record["file_name"] for record in records))
    random.Random(seed).shuffle(file_names)
    validation_count = max(1, int(len(file_names) * validation_fraction))
    validation_files = set(file_names[:validation_count])
    training_records = [r for r in records if r["file_name"] not in validation_files]
    validation_records = [r for r in records if r["file_name"] in validation_files]
    return training_records, validation_records

def rare_attribute_loss(training_records, attribute_map, cap, device):
    "BCE that counts a missed rare attribute as up to `cap` times more costly"
    counts = torch.zeros(len(attribute_map))
    for record in training_records:
        for attribute_id in record["attribute_ids"]:
            counts[attribute_map[attribute_id]] += 1
    pos_weight = ((len(training_records) - counts) / counts.clamp(min=1)).clamp(min=1, max=cap)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.cpu)
    print(f"Using device: {device}")
    records, category_map, attribute_map, category_names, attribute_names = read_records(args.annotations)
    print(f"{len(category_names)} garment categories, {len(attribute_names)} attributes")
    print("Garment categories:", "; ".join(category_names))
    
    training_records, validation_records = split_records(records, args.seed, args.validation_fraction)
    if len(training_records) == 0:
        raise ValueError("No training records available after split.")
    print(f"{len(training_records)} training garments, {len(validation_records)} validation garments")
    train_dataset = FashionDataset(training_records, args.images, category_map, attribute_map, transform=make_transforms(args.image_size, training=True, color_jitter=args.color_jitter), training=True)
    val_dataset = FashionDataset(validation_records, args.images, category_map, attribute_map, transform=make_transforms(args.image_size, training=False), training=False)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    model = VGGClassifier(num_categories=len(category_names), num_attributes=len(attribute_names), variant=args.variant, dropout=args.dropout).to(device)
    loss_function = nn.BCEWithLogitsLoss()
    attribute_loss = rare_attribute_loss(training_records, attribute_map, args.pos_weight_cap, device) if args.pos_weight_cap > 1 else None
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_loss = float('inf')
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, categories, attributes in train_loader:
            loss = compute_loss(model, images, categories, attributes, loss_function, device, attribute_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        total_loss /= len(train_loader)
        print(f"Epoch {epoch+1}/{args.epochs}, Training Loss: {total_loss:.4f}")
        model.eval()
        val_loss = 0.0
        cat_preds, cat_true, att_preds, att_true = [], [], [], []
        with torch.no_grad():
            for images, categories, attributes in val_loader:
                loss = compute_loss(model, images, categories, attributes, loss_function, device, attribute_loss)
                val_loss += loss.item()
                category_logits, attribute_logits = model(images.to(device))
                cat_preds.append((torch.sigmoid(category_logits) >= 0.5).int().cpu())
                att_preds.append((torch.sigmoid(attribute_logits) >= 0.5).int().cpu())
                cat_true.append(categories.int())
                att_true.append(attributes.int())
        val_loss /= len(val_loader)
        category_f1 = f1_score(torch.cat(cat_true), torch.cat(cat_preds), average="macro", zero_division=0)
        attribute_f1 = f1_score(torch.cat(att_true), torch.cat(att_preds), average="macro", zero_division=0)
        print(f"Epoch {epoch+1}/{args.epochs},Category macro-F1: {category_f1:.4f}, Attribute macro-F1: {attribute_f1:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "category_names": category_names,
                "attribute_names": attribute_names,
                "variant": args.variant,
                "image_size": args.image_size
            }, args.output)
        print(f"Epoch {epoch+1}/{args.epochs}, Validation Loss: {val_loss:.4f}, Best Loss: {best_loss:.4f}")
        
def print_top(probabilities, names, top_k, threshold):
    k = min(top_k, len(names))
    top = torch.topk(probabilities, k)
    for probability, index in zip(top.values, top.indices):
        if probability.item() >= threshold:
            print(f"  {names[index]}: {probability:.4f}")

def predict(args):
    device = pick_device(args.cpu)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    category_names = checkpoint["category_names"]
    attribute_names = checkpoint["attribute_names"]
    model = VGGClassifier(num_categories=len(category_names), num_attributes=len(attribute_names), variant=checkpoint["variant"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    transform = make_transforms(checkpoint["image_size"], training=False)
    with Image.open(args.image) as source:
        image = transform(source.convert("RGB"))
    image = image.unsqueeze(0).to(device)
    
    with torch.no_grad():
        category_logits, attribute_logits = model(image)
        
    category_probabilities = torch.sigmoid(category_logits)[0]
    attribute_probabilities = torch.sigmoid(attribute_logits)[0]
    print("Category Predictions:")
    print_top(category_probabilities, category_names, top_k=args.top_k, threshold=0.0)
    print("Attribute Predictions:")
    print_top(attribute_probabilities, attribute_names, top_k=args.top_k, threshold=args.threshold)
            
def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--images", type=Path, required=True)
    train_parser.add_argument("--annotations", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, default=Path("vgg_fashion.pt"))
    train_parser.add_argument("--variant", choices=("vgg11", "vgg16"), default="vgg11")
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--learning-rate", type=float, default=0.0001)
    train_parser.add_argument("--validation-fraction", type=float, default=0.1)
    train_parser.add_argument("--workers", type=int, default=0)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--cpu", action="store_true")
    train_parser.add_argument("--dropout", type=float, default=0.4)
    train_parser.add_argument("--weight-decay", type=float, default=0.0)
    train_parser.add_argument("--pos-weight-cap", type=float, default=1.0, help="1 = plain BCE for attributes")
    train_parser.add_argument("--color-jitter", type=float, default=0.0)
    train_parser.set_defaults(function=train)
    
    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--image", type=Path, required=True)
    predict_parser.add_argument("--threshold", type=float, default=0.5)
    predict_parser.add_argument("--top-k", type=int, default=5)
    predict_parser.add_argument("--cpu", action="store_true")
    predict_parser.set_defaults(function=predict)
    args = parser.parse_args()
    args.function(args)

if __name__ == "__main__":
    main()
