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


## Future work

Use the `segmentation` field in the existing Fashionpedia annotations to
capture exact garment outlines and potentially improve the model. The current
VGG training pipeline leaves this field unused.

## Clothing recommendations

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

The [included catalog](clothing_catalog/catalog.csv) has 36 historic garments
from The Metropolitan Museum of Art, covering 10 categories and 14 reviewed
color labels. The packaged JPEGs are the original full-resolution files.
[sources.csv](clothing_catalog/sources.csv) records each object page, original
image URL, CC0 license, dimensions, checksum, and reviewed labels.
[The Met Open Access policy](https://www.metmuseum.org/hubs/open-access)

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

The [example results](clothing_catalog/examples/) include a shirt, trousers,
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
