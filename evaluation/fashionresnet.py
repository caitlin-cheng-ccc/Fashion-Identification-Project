"""Train a ResNet-50 garment classifier for comparison with VGG11.

It writes its own checkpoint, resnet50_garments.pt, and leaves fashionvgg.py and
vgg_garments.pt alone.
"""
import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import torch.nn as nn
from torchvision import models
import fashionvgg

class ResNetClassifier(nn.Module):
    def __init__(self, num_categories: int, num_attributes: int, dropout: float = 0.4, pretrained: bool = True):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.shared = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(True), nn.Dropout(dropout))
        self.category_head = nn.Linear(512, num_categories)
        self.attribute_head = nn.Linear(512, num_attributes)

    def forward(self, x):
        x = self.shared(self.backbone(x))
        return self.category_head(x), self.attribute_head(x)
WEIGHT_GRID = np.round(np.arange(0, 1.01, 0.1), 1)
CUTOFF_GRID = np.round(np.arange(0.05, 0.55, 0.05), 2)
MIN_VALIDATION_EXAMPLES = 20

def blend(vgg_probs, resnet_probs, w):
    "w is one number or one weight per label"
    return w * vgg_probs + (1 - w) * resnet_probs

def f1_per_label(true, pred):
    tp = (true * pred).sum(axis=0)
    fp = ((1 - true) * pred).sum(axis=0)
    fn = (true * (1 - pred)).sum(axis=0)
    return np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(true.shape[1]), where=(2 * tp + fp + fn) > 0)

def top_one(probs):
    pred = np.zeros_like(probs)
    pred[np.arange(len(probs)), probs.argmax(axis=1)] = 1
    return pred

def macro_f1(true, pred):
    keep = true.sum(axis=0) > 0
    return f1_per_label(true, pred)[keep].mean()

def category_weights(vgg_val, resnet_val, true_val):
    "Garment types (one per garment): an overall weight, then one weight per type"
    overall = max(WEIGHT_GRID, key=lambda w: macro_f1(true_val, top_one(blend(vgg_val, resnet_val, w))))
    weights = np.full(true_val.shape[1], overall)
    for j in np.flatnonzero(true_val.sum(axis=0) >= MIN_VALIDATION_EXAMPLES):
        def label_f1(w):
            trial = weights.copy()
            trial[j] = w
            return f1_per_label(true_val[:, j:j + 1], top_one(blend(vgg_val, resnet_val, trial))[:, j:j + 1])[0]
        scores = [label_f1(w) for w in WEIGHT_GRID]
        if max(scores) > label_f1(overall):
            weights[j] = WEIGHT_GRID[int(np.argmax(scores))]
    return overall, weights

def attribute_weights(vgg_val, resnet_val, true_val):
    "Attributes (yes/no each): an overall weight and cutoff, one weight per attribute, then the cutoff again"
    overall, cutoff = max(((w, t) for w in WEIGHT_GRID for t in CUTOFF_GRID),
                          key=lambda wt: macro_f1(true_val, blend(vgg_val, resnet_val, wt[0]) >= wt[1]))
    weights = np.full(true_val.shape[1], overall)
    common = true_val.sum(axis=0) >= MIN_VALIDATION_EXAMPLES
    per_w = np.stack([f1_per_label(true_val, blend(vgg_val, resnet_val, w) >= cutoff) for w in WEIGHT_GRID])
    overall_f1 = per_w[int(np.flatnonzero(WEIGHT_GRID == overall)[0])]
    better = common & (per_w.max(axis=0) > overall_f1)
    weights[better] = WEIGHT_GRID[per_w.argmax(axis=0)][better]
    cutoff = max(CUTOFF_GRID, key=lambda t: macro_f1(true_val, blend(vgg_val, resnet_val, weights) >= t))
    return overall, weights, cutoff

def resnet_for_train(num_categories, num_attributes, variant=None, dropout=0.4, **_):
    return ResNetClassifier(num_categories, num_attributes, dropout=dropout, pretrained=True)

def main():
    """Uses fashionvgg.py's own train options and defaults, so it works with any version of fashionvgg.py"""
    user_args = sys.argv[1:]
    if "--epochs" not in user_args:
        user_args += ["--epochs", "8"]
    vgg_train = fashionvgg.train

    def resnet_train(args):
        args.variant = "resnet50"
        if "--output" not in user_args:
            args.output = Path("resnet50_garments.pt")
        fashionvgg.VGGClassifier = resnet_for_train
        vgg_train(args)

    fashionvgg.train = resnet_train
    sys.argv = ["fashionvgg.py", "train", *user_args]
    fashionvgg.main()

if __name__ == "__main__":
    main()
