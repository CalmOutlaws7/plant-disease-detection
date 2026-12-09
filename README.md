# Plant Leaf Classifier

Student project dashboard for classifying plant leaf images across 26 classes using PyTorch and MobileNetV2 with Streamlit.

## Live Demo
- Streamlit App: https://plant-disease-detection-project-monish.streamlit.app/

## Dataset and Split
- Organized across 26 class folders covering Arabian Jasmine (AJLCD-2025), Fig (Fig Leaves), Mango (MangoLeafBD), Moringa (MoringaLeaf), and Mint/Pudina (Pudina).
- Split 80% into train/ and 20% into test/ with a fixed random seed (42).
- Cleaned raw dataset folders are organized under raw_data_clean/ and quick sample test images are placed in samples/.

## Model and App Features
- Backbone: MobileNetV2 loaded from plant_disease_model.pth (model_state and classes).
- Input preprocessing: converts images to white-background RGB, resizes to 224x224, and normalizes with ImageNet mean and standard deviation.
- Prediction output: displays top-5 class probabilities, condition/group details, care notes, and confidence/margin filtering to avoid overconfident calls on low-margin or unfamiliar inputs.
- Evaluation: includes a cached test-set accuracy check and on-demand subset evaluation on the 20% test/ split.

## How to Run Locally
Run: .venv\Scripts\python.exe -m streamlit run app.py

## Notes
- Because the classifier operates over a fixed 26-class set, softmax probabilities always sum to 100%, so unseen plant species or out-of-distribution photos can still appear similar to known classes.
- Test accuracy depends on the saved checkpoint weights; training additional epochs on a GPU (such as Google Colab) is recommended if pushing accuracy higher.
