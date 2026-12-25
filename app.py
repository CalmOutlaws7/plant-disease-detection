from pathlib import Path
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

st.set_page_config(page_title="Plant Disease Prediction", page_icon="🌿", layout="wide")

MODEL_PATH = Path("checkpoints/leafcheck_mobilenetv2_transfer_best.pth")
TEST_DIR = Path("test")
SAMPLES_DIR = Path("samples")
IMG_SIZE = 224
THRESHOLD = 88.0
MARGIN = 35.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TFM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.markdown("""
<style>
@keyframes cardEnter {
    0% { opacity: 0; transform: translateY(14px) scale(0.99); }
    100% { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes borderSweep {
    0%, 100% { border-color: rgba(134, 239, 172, 0.22); }
    50% { border-color: rgba(134, 239, 172, 0.55); }
}
.block-container {
    padding-top: 4.5rem;
    padding-bottom: 2.5rem;
}
.hero-box {
    padding: 18px 22px;
    border-radius: 18px;
    background: radial-gradient(circle at top left, rgba(34, 197, 94, 0.16), rgba(15, 23, 42, 0.55));
    border: 1px solid rgba(148, 163, 184, 0.2);
    animation: cardEnter 0.5s cubic-bezier(0.22, 1, 0.36, 1);
    margin-bottom: 14px;
}
.hero-title {
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
}
.hero-sub {
    color: #94a3b8;
    font-size: 0.92rem;
    margin-top: 4px;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
    background: rgba(17, 24, 39, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.18);
    animation: cardEnter 0.55s cubic-bezier(0.22, 1, 0.36, 1);
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-3px);
    border-color: rgba(74, 222, 128, 0.45);
    box-shadow: 0 12px 28px -12px rgba(0, 0, 0, 0.55);
}
.result-pill {
    padding: 13px 16px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(22, 101, 52, 0.35), rgba(20, 83, 45, 0.18));
    border: 1px solid rgba(74, 222, 128, 0.45);
    animation: cardEnter 0.35s cubic-bezier(0.22, 1, 0.36, 1), borderSweep 3s infinite ease-in-out;
    font-weight: 600;
    font-size: 1.05rem;
    margin-bottom: 12px;
}
.uncertain-pill {
    padding: 13px 16px;
    border-radius: 14px;
    background: rgba(133, 77, 14, 0.22);
    border: 1px solid rgba(250, 204, 21, 0.4);
    animation: cardEnter 0.35s cubic-bezier(0.22, 1, 0.36, 1);
    font-weight: 600;
    margin-bottom: 12px;
}
.stButton > button {
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.18s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    border-color: rgba(74, 222, 128, 0.6);
}
</style>
""", unsafe_allow_html=True)

GROUPS = {
    "Anthracnose (Disease)": {
        "folders": ["AJLCD-2025 Anthracnose", "MangoLeafBD Anthracnose"],
        "plants": "Arabian Jasmine, Mango",
        "info": "Fungal anthracnose causing dark spots, lesions, or blighted patches on leaves and shoots.",
        "fix": "Prune and remove infected leaves/twigs, avoid overhead watering, improve airflow, and apply an appropriate fungicide.",
    },
    "Leaf Yellowing / Chlorosis": {
        "folders": ["AJLCD-2025 Cholorosis", "MoringaLeaf Yellow"],
        "plants": "Arabian Jasmine, Moringa",
        "info": "Chlorosis / yellowing from lower chlorophyll due to iron, nitrogen, or magnesium deficiency, drainage issues, or root stress.",
        "fix": "Check soil drainage and pH, apply chelated iron or balanced feed, avoid overwatering, and trim heavily yellowed leaves.",
    },
    "Leaf Spot (Disease)": {
        "folders": ["AJLCD-2025 Leaf Spot", "MoringaLeaf Cercospora Leaf Spot"],
        "plants": "Arabian Jasmine, Moringa",
        "info": "Fungal or bacterial spots on leaves that reduce leaf area and can cause premature leaf drop.",
        "fix": "Remove spotted leaves, water at the soil base instead of spraying leaves, clear fallen debris, and treat if spreading.",
    },
    "Blight / Die Back (Disease)": {
        "folders": ["AJLCD-2025 Leaf Blight", "MangoLeafBD Die Back"],
        "plants": "Arabian Jasmine, Mango",
        "info": "Browning, drying, or dieback progressing through leaf tissue or shoots.",
        "fix": "Trim damaged shoots back into healthy tissue, sanitize pruning tools, keep drainage good, and apply suitable care.",
    },
    "Healthy Leaf": {
        "folders": ["AJLCD-2025 Healthy", "Fig Leaves healthy", "MangoLeafBD Healthy", "MoringaLeaf Healthy"],
        "plants": "Arabian Jasmine, Fig, Mango, Moringa",
        "info": "Healthy leaf with normal color and no visible disease symptoms.",
        "fix": "No disease treatment needed; keep regular watering, light nutrition, adequate light, and routine checks.",
    },
}

SINGLE_INFO = {
    "AJLCD-2025 Initial stage": (
        "Arabian Jasmine",
        "Early-stage leaf symptom or mild stress before full symptoms develop.",
        "Monitor closely, check watering and light, and remove early affected leaves.",
    ),
    "AJLCD-2025 Pest Damage": (
        "Arabian Jasmine",
        "Insect or mite feeding/mining damage on leaf tissue.",
        "Inspect leaf undersides, rinse or spray neem oil/mild soap, and remove badly damaged leaves.",
    ),
    "AJLCD-2025 Dried Leaf": (
        "Arabian Jasmine",
        "Dried leaf tissue from dehydration, heat/sun stress, or root/water issues.",
        "Keep watering steady, provide shade in harsh sun, and trim dry leaves.",
    ),
    "Fig Leaves infected": (
        "Fig",
        "Infected fig leaf showing disease or pathogen damage.",
        "Remove infected leaves, water at the base instead of overhead, improve airflow, and treat for the specific cause.",
    ),
    "MangoLeafBD Bacterial Canker": (
        "Mango",
        "Bacterial canker causing dark lesions or spots on leaves, stems, or twigs.",
        "Sanitize pruning tools between cuts, remove infected branches away from healthy trees, keep leaves dry, and use copper bactericide if advised.",
    ),
    "MangoLeafBD Cutting Weevil": (
        "Mango",
        "Weevil feeding and cutting on young leaves and shoots.",
        "Collect and destroy cut leaves/shoots, monitor new growth, and apply targeted pest control if needed.",
    ),
    "MangoLeafBD Gall Midge": (
        "Mango",
        "Gall midge infestation causing galls and small exit holes on leaves or buds.",
        "Remove galled leaves early, keep weeds controlled, and manage new shoots as recommended.",
    ),
    "MangoLeafBD Powdery Mildew": (
        "Mango",
        "White or gray powdery fungal growth on leaves and shoots.",
        "Increase sun and airflow, avoid excess nitrogen, thin crowded shoots, and apply sulfur or fungicide.",
    ),
    "MangoLeafBD Sooty Mould": (
        "Mango",
        "Dark fungal coating on honeydew secreted by sap-sucking insects.",
        "Control sap-sucking insects (scale, aphids, mealybugs) first with neem oil/soap, then clean or trim affected leaves.",
    ),
    "MoringaLeaf Bacterial Leaf": (
        "Moringa",
        "Bacterial leaf spot or infection on moringa foliage.",
        "Remove spotted leaves, keep foliage dry when watering, space plants for airflow, and keep tools clean.",
    ),
    "Pudina Fresh": (
        "Pudina (Mint)",
        "Mint freshness class (not a disease)—fresh mint leaf.",
        "Keep soil moist without waterlogging, give suitable light, and harvest regularly.",
    ),
    "Pudina Dried": (
        "Pudina (Mint)",
        "Mint freshness class (not a disease)—dried mint leaf.",
        "Rehydrate/check watering and shade if growing live plants, or store dry leaves properly.",
    ),
    "Pudina Spoiled": (
        "Pudina (Mint)",
        "Mint freshness class (not a disease)—spoiled/deteriorated mint leaf.",
        "Remove spoiled leaves, avoid excess moisture/humidity, and keep fresh shoots clean.",
    ),
    "Pudina in Sunlight": (
        "Pudina (Mint)",
        "Mint sun-exposure class (not a disease label)—leaf imaged under sunlight.",
        "If dark spots or halos appear on leaves, check for bacterial/fungal leaf spot rather than sunlight alone.",
    ),
}

TEST_MISSING_MSG = (
    "The local `test/` folder was not found (it is not included in this deployment, "
    "e.g. because it is in .gitignore), so the 20% test-split evaluation is unavailable here. "
    "Run the app locally with the `test/` folder present to use this feature."
)

def white_bg(img):
    rgba = img.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")

def test_dir_ready():
    """True only if test/ exists and contains at least one class sub-folder."""
    try:
        return TEST_DIR.is_dir() and any(p.is_dir() for p in TEST_DIR.iterdir())
    except OSError:
        return False

@st.cache_resource
def load_ckpt():
    if not MODEL_PATH.exists():
        return None, []
    ck = torch.load(MODEL_PATH, map_location=DEVICE)
    classes = ck.get("classes", [])
    m = models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, len(classes))
    state = ck.get("model_state", ck.get("model_state_dict", ck.get("state_dict", ck)))
    m.load_state_dict(state)
    return m.to(DEVICE).eval(), classes

def predict_top5(model, classes, rgb_img):
    x = TFM(rgb_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0)
    k = min(5, len(classes))
    vals, idxs = torch.topk(probs, k=k)
    return [(classes[i], float(v) * 100.0) for v, i in zip(vals.tolist(), idxs.tolist())]

def describe_folder(folder_name):
    for gname, gdata in GROUPS.items():
        if folder_name in gdata["folders"]:
            others = [f for f in gdata["folders"] if f != folder_name]
            return gname, gdata["plants"], gdata["info"], gdata["fix"], others
    if folder_name in SINGLE_INFO:
        plants, info, fix = SINGLE_INFO[folder_name]
        return folder_name, plants, info, fix, []
    return folder_name, folder_name, f"Leaf class '{folder_name}'.", "Check leaf health and keep care steady.", []

@st.cache_data(show_spinner=False)
def get_test_count():
    if not test_dir_ready():
        return 0
    try:
        return len(datasets.ImageFolder(TEST_DIR))
    except Exception:
        return 0

@st.cache_data(show_spinner=False)
def run_eval(max_imgs, n_classes):
    if not test_dir_ready() or n_classes == 0:
        return None
    model, classes = load_ckpt()
    if model is None:
        return None
    try:
        ds = datasets.ImageFolder(TEST_DIR, transform=TFM)
    except Exception:
        return None
    total_all = len(ds)
    if total_all == 0:
        return None
    step = max(1, total_all // max_imgs)
    idxs = list(range(0, total_all, step))[:max_imgs]
    loader = DataLoader(Subset(ds, idxs), batch_size=64, shuffle=False)
    correct = 0
    total = 0
    rows = []
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(DEVICE)
            preds = torch.argmax(torch.softmax(model(bx), dim=1), dim=1).cpu().tolist()
            truths = by.tolist()
            for t, p in zip(truths, preds):
                total += 1
                ok = t == p
                if ok:
                    correct += 1
                if len(rows) < 6:
                    rows.append({
                        "Actual": classes[t] if t < len(classes) else str(t),
                        "Predicted": classes[p] if p < len(classes) else str(p),
                        "Match": ok,
                    })
    acc = (correct / total * 100.0) if total else 0.0
    return acc, correct, total, total_all, rows

model, classes = load_ckpt()
sample_files = sorted([p for p in SAMPLES_DIR.iterdir() if p.is_file()]) if SAMPLES_DIR.exists() else []
live_eval = run_eval(120, len(classes)) if model and classes else None
live_acc_str = f"{live_eval[0]:.1f}%" if live_eval else "N/A"
test_count = get_test_count()

st.markdown(
    '<div class="hero-box"><div class="hero-title">Plant Disease Prediction</div>'
    '<div class="hero-sub">MobileNetV2 Transfer Learning (PyTorch) · 26 classes · 70/15/15 split</div></div>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    c1.metric("Classes", len(classes))
    c2.metric("Test Split Accuracy", live_acc_str)
    c3.metric("Test Images", test_count)

left, right = st.columns([1, 1.35])

with left:
    with st.container(border=True):
        st.subheader("Input Leaf")
        mode = st.radio("Source", ["Upload", "Sample leaves", "Test set"], horizontal=True, label_visibility="collapsed")
        img = None
        cap = ""
        if mode == "Upload":
            up = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png", "webp"])
            if up is not None:
                img = Image.open(up)
                cap = up.name
        elif mode == "Sample leaves":
            if sample_files:
                pick = st.selectbox("Quick sample", [p.name for p in sample_files])
                img = Image.open(SAMPLES_DIR / pick)
                cap = pick
            else:
                st.info("Add images to samples/ for quick testing.")
        else:
            if test_dir_ready() and classes:
                try:
                    test_ds = datasets.ImageFolder(TEST_DIR)
                except Exception:
                    test_ds = None
                    st.info(TEST_MISSING_MSG)
                if test_ds is not None and len(test_ds) > 0:
                    idx = st.number_input("Test index", 0, len(test_ds) - 1, 0)
                    img, lbl_i = test_ds[int(idx)]
                    cap = f"Test #{int(idx)} ({classes[lbl_i]})"
            else:
                st.info(TEST_MISSING_MSG)
        if img is not None:
            rgb_img = white_bg(img)
            st.image(rgb_img, caption=cap, width="stretch")

with right:
    with st.container(border=True):
        st.subheader("Diagnosis & Care")
        if img is None:
            st.info("Upload an image or pick a sample/test leaf to inspect.")
        elif model is None or not classes:
            st.error("plant_disease_model.pth not found.")
        else:
            rgb_img = white_bg(img)
            top5 = predict_top5(model, classes, rgb_img)
            best_name, best_conf = top5[0]
            second_conf = top5[1][1] if len(top5) > 1 else 0.0
            if best_conf < THRESHOLD or (best_conf - second_conf) < MARGIN:
                st.markdown(
                    '<div class="uncertain-pill">No confident match — image may be outside the 26 trained classes or an unseen leaf type.</div>',
                    unsafe_allow_html=True,
                )
            else:
                cond_title, plants_str, desc_str, care_str, others = describe_folder(best_name)
                st.markdown(f'<div class="result-pill">{best_name} · {best_conf:.1f}%</div>', unsafe_allow_html=True)
                st.write("**Category / Condition:**", cond_title)
                st.write("**Plants in group:**", plants_str)
                if others:
                    st.caption("Also appears in: " + ", ".join(others))
                st.write("**About:**", desc_str)
                st.write("**Care / measures:**", care_str)
            df = pd.DataFrame(top5, columns=["Folder", "Confidence (%)"])
            st.dataframe(
                df,
                hide_index=True,
                width="stretch",
                column_config={"Confidence (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%")},
            )

with st.container(border=True):
    st.subheader("20% Test Split Check")
    if st.button("Evaluate 250 Test Images"):
        if not test_dir_ready():
            st.info(TEST_MISSING_MSG)
        elif model is None or not classes:
            st.error("plant_disease_model.pth not found, so the evaluation cannot run.")
        else:
            with st.spinner("Running evaluation..."):
                res = run_eval(250, len(classes))
            if res is None:
                st.warning("Evaluation could not run: the `test/` folder has no readable images.")
            else:
                acc, ok_n, tot_n, tot_all, rows = res
                m1, m2, m3 = st.columns(3)
                m1.metric("Accuracy", f"{acc:.1f}%")
                m2.metric("Correct", f"{ok_n}/{tot_n}")
                m3.metric("Total Test Images", tot_all)
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        if test_dir_ready():
            st.caption("Evaluate 250 images from the 20% test folder on demand.")
        else:
            st.caption("Test folder not available in this deployment — evaluation is disabled here.")