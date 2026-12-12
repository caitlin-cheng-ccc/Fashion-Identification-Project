"""Search training settings automatically with Optuna, scored on the validation split.
Run from the project folder: python evaluation/tune.py   (stop with Ctrl+C; rerun to continue)"""
import random
from pathlib import Path
import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from fashionvgg_tunable import (FashionDataset, VGGClassifier, make_transforms, pick_device, read_records,
                        compute_loss, split_records, rare_attribute_loss)

TRAIN_IMAGES = Path("data/train/images/train")
TRAIN_ANNOTATIONS = "data/train/instances_attributes_train2020.json"
SEED, VALIDATION_FRACTION = 42, 0.1  # same split as training
IMAGE_SIZE = 224
TRIAL_TRAIN_FRACTION = 0.2  # each trial trains on 20% of the training garments
TRIAL_VALIDATION_GARMENTS = 4000
EPOCHS_PER_TRIAL = 4
TRIALS = 25
WORKERS = 8

device = pick_device(False)
records, cat_map, att_map, cat_names, att_names = read_records(TRAIN_ANNOTATIONS)
training_records, validation_records = split_records(records, SEED, VALIDATION_FRACTION)
rng = random.Random(SEED)
trial_train = rng.sample(training_records, int(len(training_records) * TRIAL_TRAIN_FRACTION))
trial_val = rng.sample(validation_records, min(TRIAL_VALIDATION_GARMENTS, len(validation_records)))
val_dataset = FashionDataset(trial_val, TRAIN_IMAGES, cat_map, att_map, make_transforms(IMAGE_SIZE, training=False), training=False)
val_loader = DataLoader(val_dataset, batch_size=64, num_workers=WORKERS)

def macro(true, pred):
    present = true.sum(axis=0) > 0
    return f1_score(true[:, present], pred[:, present], average="macro", zero_division=0)

def validation_score(model):
    "Same scoring as eval.py's 'after' results: top category, best attribute cutoff"
    model.eval()
    cat_probs, cat_true, att_probs, att_true = [], [], [], []
    with torch.no_grad():
        for images, categories, attributes in val_loader:
            category_logits, attribute_logits = model(images.to(device))
            cat_probs.append(torch.sigmoid(category_logits).cpu()); cat_true.append(categories)
            att_probs.append(torch.sigmoid(attribute_logits).cpu()); att_true.append(attributes)
    cat_probs, cat_true, att_probs, att_true = [torch.cat(x).numpy() for x in (cat_probs, cat_true, att_probs, att_true)]
    cat_pred = np.zeros_like(cat_probs)
    cat_pred[np.arange(len(cat_probs)), cat_probs.argmax(axis=1)] = 1
    att_f1 = max(macro(att_true, att_probs >= t) for t in np.arange(0.05, 0.55, 0.05))
    return (macro(cat_true, cat_pred) + att_f1) / 2

def objective(trial):
    learning_rate = trial.suggest_float("learning_rate", 3e-5, 1e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    dropout = trial.suggest_float("dropout", 0.2, 0.6)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    pos_weight_cap = trial.suggest_categorical("pos_weight_cap", [1, 5, 10, 20, 50])
    color_jitter = trial.suggest_categorical("color_jitter", [0.0, 0.2, 0.4])

    torch.manual_seed(SEED)
    train_dataset = FashionDataset(trial_train, TRAIN_IMAGES, cat_map, att_map,
                                   make_transforms(IMAGE_SIZE, training=True, color_jitter=color_jitter), training=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=WORKERS)
    model = VGGClassifier(len(cat_names), len(att_names), dropout=dropout).to(device)
    loss_function = nn.BCEWithLogitsLoss()
    attribute_loss = rare_attribute_loss(trial_train, att_map, pos_weight_cap, device) if pos_weight_cap > 1 else None
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    score = 0.0
    for epoch in range(EPOCHS_PER_TRIAL):
        model.train()
        for images, categories, attributes in train_loader:
            loss = compute_loss(model, images, categories, attributes, loss_function, device, attribute_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = validation_score(model)
        print(f"trial {trial.number} epoch {epoch + 1}: validation score {score:.4f}", flush=True)
        trial.report(score, epoch)
        if trial.should_prune():  # clearly worse than earlier trials: stop early
            raise optuna.TrialPruned()
    return score

if __name__ == "__main__":
    Path("evaluation/results").mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="maximize", study_name="vgg_garments", storage="sqlite:///evaluation/results/tune.db",
                                load_if_exists=True, pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1))
    study.optimize(objective, n_trials=TRIALS)
    best = study.best_params
    print(f"\nBest validation score {study.best_value:.4f} with {best}")
    print("Train the final model with:")
    print(f"python evaluation/fashionvgg_tunable.py train --images {TRAIN_IMAGES} --annotations {TRAIN_ANNOTATIONS} "
          f"--output vgg_garments_tuned.pt --workers {WORKERS} --learning-rate {best['learning_rate']:.6f} "
          f"--batch-size {best['batch_size']} --dropout {best['dropout']:.3f} --weight-decay {best['weight_decay']:.6f} "
          f"--pos-weight-cap {best['pos_weight_cap']} --color-jitter {best['color_jitter']}")
