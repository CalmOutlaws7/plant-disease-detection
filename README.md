# Plant Disease Prediction

**Live Dashboard:** [Open Plant Disease Prediction](https://plant-disease-detection-project-monish.streamlit.app/)

## Project Overview

Plant Disease Prediction is a deep learning-based project that identifies plant leaf conditions from uploaded images. It uses a trained MobileNetV2 model to classify images into 26 categories covering five plants: Arabian Jasmine, Fig, Mango, Moringa, and Mint.

The application provides the predicted condition, confidence score, explanation, and suggestions for prevention and management.

## Features

- Upload a leaf image and predict its condition.
- Supports five plant types and 26 classification categories.
- Displays the predicted condition with its confidence score.
- Shows the top five prediction results.
- Provides information about causes, symptoms, and prevention.
- Includes sample images for testing.
- Displays model evaluation metrics and performance charts.
- Supports local testing using the test dataset.

## Plants Supported

| Plant | Classification Categories |
|---|---:|
| Arabian Jasmine | 8 |
| Fig | 2 |
| Mango | 8 |
| Moringa | 4 |
| Mint | 4 |
| **Total** | **26** |

## Technology Used

- **Python** – Main programming language.
- **PyTorch** – Deep learning framework.
- **MobileNetV2** – Pre-trained model used for image classification.
- **Streamlit** – Web application and dashboard.
- **Pandas and NumPy** – Data processing.
- **Matplotlib** – Charts and visualizations.
- **Pillow** – Image processing.

## Model Training

The project uses transfer learning with an ImageNet-pretrained MobileNetV2 model.

Training is performed in two stages:

1. The feature extraction layers are frozen, and the classifier is trained.
2. The final feature layers are fine-tuned along with the classifier to improve performance.

Images are resized to 224 × 224 pixels and normalized before being passed to the model.

## Dataset

The project uses image datasets covering five plants:

- Arabian Jasmine
- Fig
- Mango
- Moringa
- Mint (Pudina)

The combined dataset contains approximately 26,750 images. The data is divided into training, validation, and testing sets.

| Dataset | Number of Images |
|---|---:|
| Training | 20,549 |
| Validation | 3,113 |
| Testing | 3,088 |
| **Total** | **26,750** |

## Model Performance

The model was evaluated using the test dataset containing 3,088 images.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 97.51% |
| Macro Precision | 97.92% |
| Macro Recall | 97.80% |
| Macro F1-Score | 97.84% |
| Weighted F1-Score | 97.50% |

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/CalmOutlaws7/plant-disease-detection.git
cd plant-disease-detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard

```bash
streamlit run app.py
```

The application will open in your browser.

## Project Structure

```text
plant-disease-detection/
¦
+-- app.py
+-- train_transfer.py
+-- requirements.txt
+-- README.md
¦
+-- data/
¦   +-- train/
¦   +-- validation/
¦   +-- test/
¦
+-- models/
¦   +-- trained model files
¦
+-- training_results/
¦   +-- test_metrics.json
¦   +-- training_history.csv
¦
+-- screenshots/
    +-- home.png
    +-- prediction.png
    +-- disease-information.png
    +-- model-evaluation.png
```

## Limitations

- The model supports only the 26 categories included in its training dataset.
- Images of unsupported plants or conditions may be classified incorrectly.
- Prediction confidence does not guarantee that a result is correct.
- Some categories represent general leaf conditions rather than a specific confirmed disease.
- Mint categories focus on freshness and lighting conditions rather than plant diseases.

## Future Improvements

- Add support for more plant species.
- Include additional disease categories.
- Improve prediction performance using larger datasets.
- Add more detailed plant care recommendations.
- Explore deployment on additional platforms.

## Contributors

- **Monish M**
- **Mohammed Fahim**
- **Prajwal C V**

## Guide

**Prof. Sridevi A Desai**
Assistant Professor
Department of Machine Learning

---

**Academic Project – Plant Disease Prediction**
