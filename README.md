# Fashion Identification Project

**Names:** Lindsey Turner, Caitlin Cheng, Keziah Keya

## Downloading the Dataset

To download the dataset, run the following command from the project's root directory:

```bash
bash get_data.sh
```

This will create a `data/` directory containing two subdirectories:

- `data/train/` — Contains the training images.
- `data/validate/` — Contains the validation and test images.

## Train model

To train the model, run:

```bash
python fashionvgg.py train \
    --images path/to/train/images \
    --annotations path/to/instances_attributes_train2020.json \
    --output path/to/model.pt
```

These are other Optional settings, with their defaults shown, that you can change for training:


| Option | Default | What it does |
|---|---|---|
| `--variant` | `vgg11` | `vgg11` or `vgg16` |
| `--image-size` | `224` | size each garment crop is resized to |
| `--batch-size` | `16` | garments per training step |
| `--epochs` | `20` | passes over the training data |
| `--learning-rate` | `0.0001` | Adam learning rate |
| `--validation-fraction` | `0.1` | share of training photos held out for validation |
| `--workers` | `0` | data-loading processes |
| `--seed` | `42` | random seed for the train/validation split |
| `--cpu` | off | train on the CPU even if a GPU is available |

## Evaluate model

To see the model's MacroF1 and generate a confusion matrix for each prediction, run:

```bash
python eval.py
```
The command will also generate other comparable model performance scores, and worst 3 performed categories.

## Describe predictions

To describe the clothes in a photo, run:

```bash
python describe.py \
  --checkpoint path/to/model/vgg_garments.pt \
  --image path/to/photo.jpg \
  --yolo-weights path/to/deepfashion2_yolov8s-seg.pt
```

The script finds each garment the main person in the photo is wearing, then
prints one sentence per garment found with its category, color, and details.
For example:

```
This jacket is pewter. Details: set-in sleeve, single breasted, shirt (collar) and wrist-length.
```

Garments are found with a YOLOv8 segmentation model trained on DeepFashion2
(deepfashion2_yolov8s-seg.pt from https://huggingface.co/Bingsu/adetailer/tree/main).
This model outlines each garment instead of only boxing it. The outline is used to
pick the garment's color from its own pixel, without broadly defining all the outfit as
one color and without the colors in the background. Garments worn by other people like audience or other models are ignored. The only one described is the model with the largest
area in the photo described. The person detector is from yolov8n.pt which will download automatically when the script is first ran.

Other optional settings include:

| Option | Default | What it does |
|---|---|---|
| `--yolo-weights` | none | garment detector weights; without them the whole photo is treated as one garment |
| `--threshold` | `0.5` | minimum score for a detail (attribute) to be included |
| `--draw` | off | save a copy of the photo with each garment's outline and sentence draw on it, e.g. `--draw result.png` |
| `--json` | off | print the predictions as JSON, including each garment's box and outline |
| `--cpu` | off | run on the CPU even if a GPU is available |

## Future work

Train the VGG classifier on garment shapes instead of boxes. The garment detector outlines
each garments but the classifier is still trained on rectangular crop of the image. `segmentation` field in the Fashionpedia annotations could be used to train on masked crops so the classifier only sees the garment itself.

Improve the detection of layering and unsual styling of garments (like holding up the skirt so it confuses between skirt or shorts). The current detector sometimes misses a top inside of the jacket. It treats both items as one item. Fine-tuning the model on runway images where people not just wear a shirt normally but also for example with the sleeves rolled up will hopefully solve this problem.

Make the main person check better. The current implementation is the biggest person that covers the area of the photo will be the one describe but it might cause some problems when the camera is positioned behind an audience member.

Train a garment compatibility model on curated outfits whose pieces work
well together. Evaluate it on held-out outfits to see whether it improves
on the current recommendation rules.

## Nowfashion evaluation references

[Wardrobe references](clothing_catalog/nowfashion_wardrobe.jsonl) contains one
JSON record per runway photo. Predictions map to `image_path`. The candidate `source_url` comes from
the photo filename, and available rows were checked against the look number
in the page caption.
Skip rows with `status: unverified` when scoring. I marked outfit photos with unverified that I couldn't easily get the information from in the Web Preview. I did not scrape the actual page becuase I didn't have enough time to set up the architecture, and this way worked just as well for most of the clothing on NowFashion.

Each wardrobe or accessory item stores the site's name, color, tags, and any
material terms found on the item. `look_material_terms` comes from the page's
Materials section and can describe multiple items. The Fashionpedia category
and attribute candidates are automatic mappings.

For outfit-level Key Piece recall, use looks with exactly one mapped Key
Piece. Count a category hit when any predicted crop has the mapped category.
Check each reference attribute on predictions with that category. This
comparison can also count a matching garment elsewhere in the photo. The Key
Piece score includes mapped categories even when the detector cannot find them.

All-garment category recall counts every described item whose mapped category
can be predicted by both the detector and classifier pipeline. It uses each
prediction at most once per photo and scores `jacket` and `coat` separately.
The per-photo results record hits, misses, and unmapped or unsupported items.
The references include shoes and bags, which the full-photo detector does not
propose to the classifier. Extra predictions do not affect recall.

Run the evaluation from the project root:

```bash
python eval_nowfashion.py --cpu --update-readme
```

Per-photo results go to `clothing_catalog/nowfashion_eval_results.jsonl`.
If multiple crops match the Key Piece category, attribute scoring uses the
crop with the highest category score.

### Now Fashion evaluation results

<!-- nowfashion-results:start -->
Checkpoint `vgg_garments.pt`, detector `deepfashion2_yolov8s-seg.pt`, attribute threshold `0.5`.

| Metric | Result |
| --- | --- |
| Described looks | 464 |
| Looks with one mapped Key Piece | 420 |
| Key Piece category recall | 60.2% (253/420) |
| All described garments category recall (supported categories) | 59.3% (535/902) |
| Reference items excluded from all-garment recall | 726 unsupported, 754 unmapped |
| Mapped attribute recall given a category hit | 16.1% (9/56) |
<!-- nowfashion-results:end -->

## Clothing recommendations

The Fashionpedia recommender pairs tops with bottoms and bottoms with tops.
Dresses pair with outerwear, and outerwear pairs with dresses or tops.
Annotated boxes supply the crops, and the annotations supply the garment
group. VGG scores the categories within that group and predicts the
attributes on both sides. Garment masks isolate the pixels used to estimate
color.

Run from the project root in the evaluation Python environment with OpenCV:

```bash
python recommend.py
```

The script uses the 12 top, bottom, dress, and outerwear queries in the
[query manifest](results/fashionpedia/recommendation_queries/queries.csv).
Each query excludes candidates from its own source photo. Color determines
the first ranking tier. Within the same color tier, a predicted plain garment
gets preference when the query is predicted to be patterned.

The [pairing sheet](results/fashionpedia/recommendations/pairings.png) places
each query next to its top matches for visual review. The same directory
contains the predicted catalog and pairing details as JSON.

### Learned outfit pairings

Train association rules from the Fashionpedia training annotations. Each
source image is one outfit transaction. FP-Growth finds common pairs and
the rule miner keeps pairs with lift of at least 1. The default minimum
support is 0.2% of training images. Add `--include-color` to also train
type-and-color rules using the same mask-based color estimator as the
recommender.

```bash
python -m pip install mlxtend
python outfit_rules.py train --include-color
python outfit_rules.py evaluate
python recommend.py --rules results/fashionpedia/outfit_rules.json \
    --rule-mode type --output results/fashionpedia/recommendations_learned
```

Use `--rule-mode type-color` to test rules that include color. Candidate eligibility
still follows the garment-group rules. Learned rules rank eligible
candidates by confidence, lift, and support, in that order. The original
ranking breaks ties and ranks candidates without a matching rule.

The evaluation uses the validation catalog generated by `recommend.py`.
It measures how often at least one of the top three recommendations
recovers the type or the type-and-color of an eligible garment worn with
the query in its held-out image. Candidates come from other photos.
Target types come from annotations and target colors are estimated from
garment masks. This measures recovery of observed pairings.

### Visual compatibility

Download the trained compatibility checkpoints from the
[Fashion compatibility release](https://github.com/caitlin-cheng-ccc/Fashion-Identification-Project/releases/tag/compatibility-v1).
Place the compatibility checkpoints in `results/fashionpedia/compatibility/`
and use the [published VGG checkpoint](https://github.com/caitlin-cheng-ccc/Fashion-Identification-Project/releases/download/modelv4/vgg_garments.pt)
as `vgg_garments.pt` in the project root. The three baseline weights and the
rectangular MLP weights are available alongside the selected checkpoint for
reproducing the head-to-head evaluation.

The visual ranker freezes VGG and fits an MLP and logistic regression on
paired embeddings from its 512-dimensional shared layer. Each model is
trained on both rectangular and mask-filled crops. Inference uses the
preprocessing stored with the selected checkpoint.

Install PyTorch, torchvision, OpenCV, scikit-learn, Pillow, and Ultralytics in
the project Python environment. Use local pretrained COCO weights for the
person detector. Run the pilot before the full experiment.

```bash
python compatibility.py --person-weights yolov8n.pt --pilot-images 450 \
  --epochs 3 --distractors 3 --output results/fashionpedia/compatibility_pilot

python compatibility.py --person-weights yolov8n.pt \
  --rules results/fashionpedia/outfit_rules.json \
  --output results/fashionpedia/compatibility
```

The pilot uses only the training download. The full run makes the original
VGG photo-level validation split before generating pairs. Checkpoint
selection uses validation BCE and early stopping. The external benchmark
opens after selection. `training.json` records per-epoch losses, selected
epochs, and the input checkpoint fingerprints.

Fashionpedia lacks wearer IDs. The pair builder selects the person with the
largest detected box. It keeps a garment when at least 90% of its mask is
inside that box and its overlap exceeds every other detected person's
overlap by at least 20 percentage points. Complementary garments assigned
to that person form positive pairs. Negatives replace the partner with a
same-category garment from another photo. Missed people, overlapping
boxes, unworn items, and compatible negatives can still affect the labels.

The benchmark gives every ranker the same shuffled candidates with one
observed partner and nine same-category distractors per task by default.
`evaluation.json` includes top-1 accuracy, MRR, catalog coverage, overlap,
and repeated ordered top-three recommendations. It also reports coverage
and overlap against the screened catalog. Results measure recovery of
observed pairings in detector-screened photos. A recommendation can look
compatible and still count as a miss.

```bash
python recommend.py \
  --compatibility-model results/fashionpedia/compatibility/compatibility_model.pt \
  --output results/fashionpedia/recommendations_compatibility
```

### Pretrained Polyvore comparison

This mode uses the frozen nondisjoint checkpoint associated with Vasileva,
Plummer, Dusad, Rajpal, Kumar, and Forsyth, [Learning Type-Aware Embeddings
for Fashion Compatibility](https://arxiv.org/abs/1803.09196), ECCV 2018.
The [original implementation](https://github.com/mvasil/fashion-compatibility)
is BSD-3-Clause. Its Drive link returned 404 during setup. The archived
checkpoint came from [a public fork's nondisjoint run](https://github.com/jindl465/fashion-compatibility/blob/master/runs/nondisjoint_l2norm/model_best.pth.tar).
The archive records epoch 5 and a score consistent with the authors'
reported AUC plus fill-in-the-blank accuracy. The archive conversion checks
its SHA-256. The upstream Drive bytes could not be independently compared.
The ordering of the type projections comes from the archived
[Polyvore typespaces.p](https://github.com/RobertoArayaDay/type-aware_model/blob/master/typespaces.p).

Download the archive and convert its frozen image weights from the legacy
Python 2 format with modern PyTorch.

```bash
curl -fL https://raw.githubusercontent.com/jindl465/fashion-compatibility/master/runs/nondisjoint_l2norm/model_best.pth.tar \
  -o polyvore-archive.pth.tar
python polyvore_compatibility.py --convert-archive polyvore-archive.pth.tar
```

The scorer uses the authors' 112-pixel resize and center crop, truncated
ResNet-18, learned diagonal projection for each pair of types, L2
normalization, and ascending Euclidean distance. Each image crop is
embedded in batches once per invocation and cached in memory for all
queries. Both scoring and the category mapping use the same predictions
available at recommendation time.

| Fashionpedia categories | Polyvore type |
| --- | --- |
| shirt/blouse, top/t-shirt/sweatshirt, sweater | tops |
| pants, shorts, skirt | bottoms |
| dress | all-body |
| cardigan, jacket, coat, vest, cape | outerwear |

The integrated mode scores top–bottom, dress–outerwear, and
top–outerwear comparisons permitted by the project's complementary-role
rules. Other Fashionpedia categories, including jumpsuits, accessories,
shoes, and garment parts, are outside the recommendation catalog.
For an unmapped eligible pair, handcrafted ranking orders those candidates
after scored candidates. If none can be scored, handcrafted ranks the
entire candidate list.

For Fashionpedia, run `python recommend.py --polyvore-model polyvore_compatibility.pt`.
For unannotated photos, pass the local person weights and photos. This mode
uses the project's garment segmentation and VGG predictor to build the
catalog. `--compare` displays the handcrafted and enabled learned rankers
in adjacent rows for each query.

```bash
python recommend.py --polyvore-model polyvore_compatibility.pt \
  --person-weights yolov8n.pt --photos nowfashion/Burberry/*.JPG \
  --rules results/fashionpedia/outfit_rules.json --compare \
  --output results/nowfashion/polyvore_comparison
```

Run the held-out benchmark with `python polyvore_compatibility.py
--person-weights yolov8n.pt`. Pass
`--custom-models results/fashionpedia/compatibility` once the full custom
run has checkpoints to include both custom MLPs and logistic baselines in
the same output. The benchmark uses seed 44 and nine same-category
distractors, consistent with the full Fashionpedia experiment.

We trained the VGG category and attribute classifier on Fashionpedia,
learned the FP-growth rules from its annotations, and trained the custom
compatibility heads on frozen VGG features. We reuse the YOLO person and
garment detectors and the archived Polyvore compatibility weights as
pretrained models. This comparison performs inference without updating
the Polyvore weights.

### Historical catalog workflow

The following examples document the previous recommender. To reproduce them,
use the code and catalog from commit `990feb8`.

From the project root, use the same Python environment as `describe.py`:

```bash
python recommend.py recommend --image clothing_catalog/images/blue-plaid-shirt.jpg --cpu
```

The CLI returns up to three complementary pieces with descriptions, image
paths, and reasons. It filters by garment category, then ranks preferred color
pairs above tonal or neutral pairings and uses the category preference to
break ties. Pass `--json` for structured output.

For a full outfit photo, use YOLO to list numbered garments, then select the
one you want. The numbers are ordered by box area. Omitting `--garment` selects
the first garment.

```bash
python recommend.py recommend --image outfit.jpg \
  --yolo-weights deepfashion2_yolov8s-seg.pt --list-garments --cpu
python recommend.py recommend --image outfit.jpg \
  --yolo-weights deepfashion2_yolov8s-seg.pt --garment 2 --cpu
```

### Catalog and review

# I deleted this section from the code becuase I didn't like it
 `clothing_catalog/catalog.csv` has 36 historic garments
from The Metropolitan Museum of Art, covering 10 categories and 14 reviewed
color labels. The packaged JPEGs are the original full-resolution files.
`clothing_catalog/sources.csv` records each object page, original
image URL, CC0 license, dimensions, checksum, and reviewed labels.

The review compared each prediction with the garment photograph and museum
record. It flagged 22 category disagreements and 22 dominant-color
disagreements, with 15 items flagged for both. For example, the model predicted
a bag for the striped jacket and a coat for the black long skirt. Some flags
reflect close categories or shades, such as jacket versus coat. In the CSV,
`category` and `color` are the reviewed labels used for ranking.
`predicted_category`, `category_score`, `predicted_color`, and
`predicted_attributes` preserve the raw pipeline output. `review_flags`
marks which labels differ. Descriptions omit predicted attributes when the
review changes the category. The remaining attributes are model suggestions.

To reproduce the included index or build your own:

```bash
python recommend.py build-catalog --images clothing_catalog/images \
  --catalog clothing_catalog/catalog.csv --review clothing_catalog/sources.csv --cpu

python recommend.py build-catalog --images path/to/garment_photos \
  --catalog my_catalog.csv --cpu
python recommend.py recommend --catalog my_catalog.csv --image query.jpg --cpu
```

A custom review CSV uses `image`, `category`, and `color` columns and
covers each catalog image once. Review image paths are relative to the review
CSV. The generated index stores paths relative to the catalog CSV. Both
commands default to `vgg_garments.pt` and accept `--checkpoint`.

### Saved CLI examples

The archived results in `clothing_catalog/examples/` include a shirt, trousers,
a dress, a coat, and two selections from the same outfit. The saved JSON uses
project-relative paths for the recommendations. To replay the outfit example,
extract its input from the project history into a local temporary directory:

```bash
git show f1d46cf:runway_images/runway_004.jpg > /tmp/fashion-recommend-outfit.jpg
python recommend.py recommend --image /tmp/fashion-recommend-outfit.jpg \
  --yolo-weights deepfashion2_yolov8s-seg.pt --list-garments --cpu
python recommend.py recommend --image /tmp/fashion-recommend-outfit.jpg \
  --yolo-weights deepfashion2_yolov8s-seg.pt --garment 2 --json --cpu
```
