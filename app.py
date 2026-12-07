import time, pandas as pd, streamlit as st, torch, torch.nn as nn
from datetime import datetime
from pathlib import Path
from PIL import Image
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, Subset

IMG_SIZE = 224
CLASS_NAMES = [
    "Class1", "Class2", "..." # Replace with your actual list of 23 class names
]
model_loaded = True # Or set based on whether your model weights load successfully

MODEL_PATH, SAMPLES_DIR, IMG_SIZE, LOW_CONFIDENCE_THRESHOLD = Path("plant_disease_model.pth"), Path("samples"), 224, 60.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEAM = ["Monish M (1BM24AI090)", "Mohammed Fahim (1BM24AI088)", "Prajwal C V (1BM24AI113)"]
GUIDE = "Prof. Shridevi A Desai"

TREATMENTS = {
    "healthy": {"severity": "None", "about": "No visible disease symptoms detected.", "chemical": ["No chemical treatment required."], "organic": ["Continue routine care."], "prevention": ["Water at base.", "Maintain airflow.", "Weekly inspection."]},
    "anthracnose": {"severity": "Moderate to High", "about": "Fungal disease causing dark, sunken lesions.", "chemical": ["Spray copper oxychloride (0.3%) or mancozeb (0.25%).", "Carbendazim (0.1%)."], "organic": ["Neem oil spray (3-5 ml/L).", "Remove infected leaves."], "prevention": ["Prune canopy.", "Keep foliage dry."]},
    "powdery mildew": {"severity": "Moderate", "about": "White powdery coating on leaves.", "chemical": ["Wettable sulphur (0.2-0.3%).", "Hexaconazole (0.1%)."], "organic": ["Baking soda solution.", "Neem oil spray."], "prevention": ["Full sun.", "Avoid excess nitrogen."]},
    "leaf spot": {"severity": "Low to Moderate", "about": "Fungal/bacterial spots with yellow halos.", "chemical": ["Copper-based fungicide.", "Mancozeb (0.25%)."], "organic": ["Neem oil or garlic extract."], "prevention": ["Drip watering.", "Disinfect tools."]},
}
GENERIC_TREATMENT = {"severity": "Unknown", "about": "Detailed guidance logged in system.", "chemical": ["Consult local agricultural officer."], "organic": ["Neem oil spray."], "prevention": ["Keep foliage dry."]}

PREPROCESS = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
st.set_page_config(page_title="Plant Disease Detector", layout="wide")

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not MODEL_PATH.exists(): raise FileNotFoundError("Model missing")
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    class_names = checkpoint['classes']
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model.load_state_dict(checkpoint['model_state'])
    return model.to(DEVICE).eval(), class_names

def prepare_image(image):
    image = image.convert("RGBA")
    bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
    bg.alpha_composite(image)
    return bg.convert("RGB")

def predict(model, image, k=5):
    tensor = PREPROCESS(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): probs = torch.softmax(model(tensor), dim=1)[0]
    top_p, top_i = torch.topk(probs, k=min(k, len(CLASS_NAMES)))
    return [(CLASS_NAMES[i], p * 100) for p, i in zip(top_p.tolist(), top_i.tolist())]

def timed_predict(model, image, k=5):
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    start = time.perf_counter()
    results = predict(model, image, k)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    return results, (time.perf_counter() - start) * 1000

def get_treatment(d):
    key = d.lower().strip()
    if key in TREATMENTS: return TREATMENTS[key]
    for name, info in TREATMENTS.items():
        if name in key: return info
    return GENERIC_TREATMENT

@st.cache_data
def test_set_eval():
    if not model_loaded: return None
    data_dir = Path("dataset")
    if not data_dir.exists(): return None
    full = datasets.ImageFolder(data_dir, transform=PREPROCESS)
    n = len(full)
    test_size = int(0.2 * n)
    test_idx = list(range(n - test_size, n))
    loader = DataLoader(Subset(full, test_idx), batch_size=32, shuffle=False)
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(1)
            correct += int((pred == y).sum().item())
            total += y.size(0)
    return {"accuracy": correct / total * 100, "correct": correct, "total": total, "classes": full.classes}

with st.sidebar:
    st.subheader("Model")
    st.markdown(f"**Architecture:** MobileNetV2\n**Resolution:** {IMG_SIZE}x{IMG_SIZE}\n**Classes:** {len(CLASS_NAMES) if model_loaded else 26}")
    st.divider()
    st.subheader("Test Set (20%)")
    eval_result = test_set_eval()
    if eval_result:
        st.metric("Accuracy", f"{eval_result['accuracy']:.2f}%")
        st.markdown(f"{eval_result['correct']} / {eval_result['total']} images")
    st.divider()
    st.subheader("Team")
    for m in TEAM: st.markdown(f"- {m}")
    st.caption(f"Guide: {GUIDE}")

st.title("Plant Disease Detection")
if not model_loaded:
    st.error(f"Failed to load model: {load_error}")
    st.stop()

if "sample_path" not in st.session_state: st.session_state.sample_path = None
uploaded = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png", "webp"])

with st.expander("Sample images"):
    samples = sorted(SAMPLES_DIR.iterdir()) if SAMPLES_DIR.exists() else []
    for p in samples:
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and st.button(p.stem, key=f"s_{p.name}"):
            st.session_state.sample_path = str(p); st.rerun()

image = Image.open(uploaded) if uploaded else (Image.open(st.session_state.sample_path) if st.session_state.sample_path else None)
source_name = uploaded.name if uploaded else (f"Sample: {Path(st.session_state.sample_path).name}" if st.session_state.sample_path else None)

if not image: st.info("Please upload an image or select a sample to begin."); st.stop()

image = prepare_image(image)

try:
    model, CLASS_NAMES = load_model()
    model_loaded, load_error = True, None
except Exception as e:
    model_loaded, load_error = False, e
    CLASS_NAMES = []

with st.spinner("Analyzing..."): results, latency_ms = timed_predict(model, image, k=5)
pred_class, top_conf = results[0]
treatment = get_treatment(pred_class)

with st.container(border=True):
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"**Prediction:** {pred_class}")
    c2.markdown(f"**Confidence:** {top_conf:.2f}%")
    c3.markdown(f"**Latency:** {latency_ms:.1f} ms")
    st.markdown(f"**Severity:** {treatment['severity']}")
    if "healthy" not in pred_class.lower() and top_conf < LOW_CONFIDENCE_THRESHOLD:
        st.warning("Low confidence prediction.")

img_col, prob_col = st.columns([1, 1.3], gap="large")
with img_col:
    with st.container(border=True):
        st.image(image, caption=source_name, use_container_width=True)
with prob_col:
    with st.container(border=True):
        st.markdown("**Top-5 Predictions**")
        st.dataframe(pd.DataFrame(results, columns=["Class", "Confidence"]), hide_index=True, use_container_width=True, column_config={"Confidence": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})

with st.container(border=True):
    st.markdown("**Remediation Guide**")
    st.write(treatment["about"])
    for tab, key in zip(st.tabs(["Chemical", "Organic", "Prevention"]), ("chemical", "organic", "prevention")):
        with tab:
            for step in treatment[key]: st.markdown(f"- {step}")

with st.container(border=True):
    st.markdown("**Test Set Evaluation (20% split)**")
    eval_result = test_set_eval()
    if eval_result:
        m1, m2, m3 = st.columns(3)
        m1.metric("Test Accuracy", f"{eval_result['accuracy']:.2f}%")
        m2.metric("Correct", eval_result['correct'])
        m3.metric("Total", eval_result['total'])
        st.markdown("**Sample outputs from test set**")
        raw = datasets.ImageFolder(Path("dataset"), transform=None)
        test_idx = list(range(len(raw) - int(0.2 * len(raw)), len(raw)))
        cols = st.columns(3)
        for i, idx in enumerate(test_idx[:6]):
            img, label_idx = raw[idx]
            pred, conf = predict(model, prepare_image(img), k=1)[0]
            with cols[i % 3]:
                with st.container(border=True):
                    st.image(img, use_container_width=True)
                    st.caption(f"True: {raw.classes[label_idx]}\nPred: {pred} ({conf:.1f}%)")
    else:
        st.info("Dataset folder not found for test set evaluation.")

report = f"REPORT\nGenerated: {datetime.now():%Y-%m-%d %H:%M}\nImage: {source_name}\nPrediction: {pred_class} ({top_conf:.1f}%)\nLatency: {latency_ms:.1f}ms\n\nTop-5:\n" + "\n".join([f"- {l}: {c:.1f}%" for l, c in results])
st.download_button("Download Report", report, file_name="report.txt")
