# Plant Disease Prediction Using Deep Learning

A student project that classifies plant leaf images into 26 condition categories using **PyTorch, MobileNetV2 transfer learning, and Streamlit**.

## Live Demo

[Open Plant Disease Prediction](https://plant-disease-detection-project-monish.streamlit.app/)

## Supported Plants

The classifier covers five plant datasets:

- **Arabian Jasmine** — AJLCD-2025
- **Fig** — Fig Leaves Dataset
- **Mango** — MangoLeafBD
- **Moringa** — MoringaLeaf
- **Pudina (Mint)** — Pudina Leaf Dataset

The model predicts one of 26 classes covering the conditions represented in these datasets.

## Model Architecture and Training

**Architecture:** MobileNetV2 with a 26-class classification head.

**Pretraining:** ImageNet-pretrained MobileNetV2 weights.

**Transfer-learning process:**

1. Loaded MobileNetV2 with ImageNet-pretrained weights.
2. Replaced the original classification layer with a new 26-class output layer.
3. Froze the feature extractor and trained the classification head.
4. Partially unfroze the final feature blocks and fine-tuned them using a lower learning rate.
5. Selected the best checkpoint using validation macro-F1.

PlantVillage pretraining was not performed; the project uses ImageNet pretraining directly.

## Dataset Preparation and Splitting

The cleaned images are organized under `raw_data_clean/`.

A group-aware 70/15/15 split was generated using seed 42:

| Split | Images |
|---|---:|
| Training | 20,549 |
| Validation | 3,113 |
| Testing | 3,088 |
| **Total** | **26,750** |

The split uses exact-image duplicate grouping and keeps related Moringa augmented images together to prevent group overlap between splits. Moringa augmented variants are restricted to training.

Split manifests are stored in `split_manifests/`.

## Model Evaluation

The best checkpoint achieved the following results on the held-out test set:

| Metric | Result |
|---|---:|
| Test accuracy | **97.51%** |
| Macro precision | 97.92% |
| Macro recall | 97.80% |
| Macro F1-score | **97.84%** |
| Weighted F1-score | 97.50% |
| Test images | 3,088 |

Detailed evaluation outputs are available in `training_results/`:

- `test_metrics.json` — overall metrics and classification report.
- `confusion_matrix.csv` — class-wise confusion matrix.
- `training_history.csv` — training and validation history.

## Streamlit Application Features

- Upload plant leaf images for classification.
- View predicted class and top-5 predictions.
- Browse sample leaf images.
- View plant condition information and care recommendations.
- Apply confidence and prediction-margin checks.
- Optionally evaluate images from the test dataset.

## Image Preprocessing

Images are processed using:

- RGB conversion.
- Transparent-background compositing over white.
- Resizing to 224 × 224 pixels.
- ImageNet normalization.

## Project Structure

```text
plant-disease-detection/
├── app.py
├── train_transfer.py
├── checkpoints/
│   └── leafcheck_mobilenetv2_transfer_best.pth
├── split_manifests/
│   ├── leafcheck_split_seed42.csv
│   └── leafcheck_split_summary_seed42.csv
├── training_results/
│   ├── training_history.csv
│   ├── test_metrics.json
│   └── confusion_matrix.csv
├── raw_data_clean/
├── samples/
├── train/
├── test/
├── requirements.txt
└── README.md
```

## Running the Application Locally

Activate the project's existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies if needed:

```powershell
pip install -r requirements.txt
```

Run Streamlit:

```powershell
streamlit run app.py
```

The application loads the checkpoint from:

```text
checkpoints/leafcheck_mobilenetv2_transfer_best.pth
```

## Training the Model

Training was performed in a separate GPU-enabled Python environment with CUDA support.

Run:

```powershell
python train_transfer.py
```

The training script uses the cleaned dataset and saved split manifest. The best validation checkpoint and evaluation results are saved in their respective directories.

## Limitations

- The classifier predicts among a fixed set of 26 known classes.
- Unseen plant species and unfamiliar images may be incorrectly classified as a known class.
- Softmax confidence alone does not establish that an uploaded image belongs to a supported class.
- Some classes have limited training and test samples, so their individual metrics should be interpreted cautiously.
- Predictions from images downloaded from the internet may differ from results on the curated test dataset.

## Technologies Used

- Python
- PyTorch
- Torchvision
- MobileNetV2
- CUDA
- Scikit-learn
- NumPy
- Pandas
- Pillow
- Streamlit

## Project Repository

[GitHub – Plant Disease Detection](https://github.com/CalmOutlaws7/plant-disease-detection)