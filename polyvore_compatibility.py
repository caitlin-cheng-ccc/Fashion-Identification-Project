"""Inference for Vasileva et al., Learning Type-Aware Embeddings (ECCV 2018).

The image backbone and diagonal projection reproduce the authors' evaluation
path using torchvision and batched PyTorch operations.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

# Row indices from the nondisjoint Polyvore typespaces.p. Pairs are unordered.
TYPE_SPACES = {
    frozenset(("tops", "bottoms")): 9,
    frozenset(("all-body", "outerwear")): 14,
    frozenset(("tops", "outerwear")): 18,
}
GARMENT_TYPES = {
    "shirt, blouse": "tops", "top, t-shirt, sweatshirt": "tops", "sweater": "tops",
    "pants": "bottoms", "shorts": "bottoms", "skirt": "bottoms",
    "dress": "all-body",
    "cardigan": "outerwear", "jacket": "outerwear", "coat": "outerwear",
    "vest": "outerwear", "cape": "outerwear",
}


class PolyvoreCompatibility:
    def __init__(self, checkpoint, device):
        self.device = device
        self.transform = transforms.Compose([
            transforms.Resize(112), transforms.CenterCrop(112), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.backbone = models.resnet18(weights=None)
        self.backbone.layer4 = nn.Identity()
        self.backbone.avgpool = nn.AvgPool2d(7)
        self.backbone.fc = nn.Linear(256, 64)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        prefix = "embeddingnet.embeddingnet."
        backbone_state = {}
        for key, value in state.items():
            if key.startswith(prefix):
                local = key[len(prefix):].replace("fc_embed.", "fc.")
                backbone_state[local] = value
        self.backbone.load_state_dict(backbone_state)
        self.backbone.requires_grad_(False).to(device).eval()
        self.masks = state["embeddingnet.masks.weight"].to(device)
        if self.masks.shape != (66, 64):
            raise ValueError("Expected the 66 learned 64-dimensional Polyvore projections.")

    @torch.inference_mode()
    def embed(self, crops):
        return self.backbone(torch.stack([self.transform(crop) for crop in crops]).to(self.device)).cpu()

    def space(self, query, candidate):
        # Use the same category predictions available to the live recommender.
        pair = frozenset((GARMENT_TYPES.get(query["category"]), GARMENT_TYPES.get(candidate["category"])))
        return TYPE_SPACES.get(pair)

    @torch.inference_mode()
    def distances(self, anchor, targets, spaces):
        masks = self.masks[spaces]
        query, candidate = anchor.to(self.device) * masks, targets.to(self.device) * masks
        query = query / (query.norm(dim=-1, keepdim=True) + 1e-10)
        candidate = candidate / (candidate.norm(dim=-1, keepdim=True) + 1e-10)
        return F.pairwise_distance(query, candidate, p=2)

    def rank(self, query, candidates, embeddings):
        from recommend import rank_candidates

        scored, fallback = [], []
        for row in candidates:
            space = self.space(query, row)
            if space is None:
                fallback.append(row)
            else:
                scored.append((row, space))
        if not scored:
            return rank_candidates(query, fallback)
        anchor = embeddings[query["annotation_id"]]
        scores = []
        for start in range(0, len(scored), 512):
            batch = scored[start:start + 512]
            targets = torch.stack([embeddings[row["annotation_id"]] for row, _ in batch])
            spaces = [space for _, space in batch]
            scores.extend(self.distances(anchor, targets, spaces).cpu().tolist())
        ranked = sorted(zip(scores, scored), key=lambda pair: pair[0])
        return [row for _, (row, _) in ranked] + rank_candidates(query, fallback)


def convert_checkpoint(source, destination):
    """Extract image weights from the archived Python 2 training checkpoint."""
    from hashlib import file_digest
    import numpy as np

    with source.open("rb") as archive:
        checksum = file_digest(archive, "sha256").hexdigest()
    if checksum != "e7f7d280f9a559a55bba56e3c813243b542a0a81d793f538950e267f018ebe75":
        raise ValueError("Archive checksum does not match the documented checkpoint mirror.")
    # The obsolete checkpoint stores a NumPy double for best_prec1.
    allowed = [
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype, type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(source, weights_only=True, map_location="cpu", encoding="latin1")["state_dict"]
    torch.save({key: value for key, value in state.items() if key.startswith("embeddingnet.")}, destination)


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convert-archive", type=Path, help="Convert the documented legacy checkpoint archive")
    parser.add_argument("--model", type=Path, default=Path("polyvore_compatibility.pt"))
    parser.add_argument("--person-weights", type=Path)
    parser.add_argument("--vgg", type=Path, default=Path("vgg_garments.pt"))
    parser.add_argument("--rules", type=Path, default=Path("results/fashionpedia/outfit_rules.json"))
    parser.add_argument("--custom-models", type=Path, help="Include all four completed full-run checkpoints")
    parser.add_argument("--output", type=Path, default=Path("results/fashionpedia/polyvore_evaluation.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.convert_archive:
        convert_checkpoint(args.convert_archive, args.model)
        return
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not args.person_weights:
        parser.error("--person-weights is required for evaluation.")

    from ultralytics import YOLO
    from compatibility import MODES, MODELS, benchmark, extract, load_annotations, load_model
    from describe import GarmentPredictor
    from recommend import cache_crop_embeddings

    torch.set_num_threads(4)
    predictor = GarmentPredictor(args.vgg, cpu=args.cpu)
    polyvore = PolyvoreCompatibility(args.model, predictor.device)
    detector = YOLO(str(args.person_weights))
    # Reuse the full experiment's external split and exact candidate sampling.
    training = Path("data/train")
    test = Path("data/validate")
    _, train_names, train_records = load_annotations(training / "instances_attributes_train2020.json", training / "images/train")
    del train_records
    _, _, records = load_annotations(test / "instances_attributes_val2020.json", test / "images/test")
    filenames = sorted(name for name in records if name not in train_names)

    models = {}
    if args.custom_models:
        history = json.loads((args.custom_models / "training.json").read_text())
        if history["arguments"]["pilot_images"] is not None:
            parser.error("--custom-models must be from the full run.")
        for mode in MODES:
            for kind in MODELS:
                name = f"{kind}_{mode}"
                models[name] = load_model(args.custom_models / f"{name}.pt", args.vgg, predictor.device)

    print(f"Extracting held-out crops from {len(filenames)} photos on {predictor.device}", flush=True)
    rows, vectors = extract(records, filenames, detector, predictor, args.batch_size,
                            baselines=True, crop_modes=MODES if models else ("rectangular",))
    embeddings = cache_crop_embeddings(rows, polyvore.embed)

    def rank(query, candidates):
        return polyvore.rank(query, candidates, embeddings)

    rules = json.loads(args.rules.read_text())["rules"]
    result = benchmark(rows, vectors, models, rules, 44, 9, 0, 100,
                       extra_rankers={"polyvore_pretrained": rank})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
