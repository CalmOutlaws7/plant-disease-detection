import json
import pickle
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

st.set_page_config(page_title="Plant Disease Prediction",page_icon="🍃",layout="wide")

MODEL_PATH=Path("checkpoints/leafcheck_mobilenetv2_transfer_best.pth")
METRICS_PATH=Path("training_results/test_metrics.json")
HISTORY_PATH=Path("training_results/training_history.csv")
TEST_DIR,SAMPLES_DIR=Path("test"),Path("samples")
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIZE=224
MEAN,STD=[.485,.456,.406],[.229,.224,.225]
CONFIDENCE_THRESHOLD,MARGIN_THRESHOLD=88,35
TRANSFORM=transforms.Compose([transforms.Resize((SIZE,SIZE)),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

st.markdown("""
<style>
.block-container{max-width:1200px;padding-top:1.8rem}
.hero,.result,.warning,.info{padding:1.2rem;border-radius:9px;margin-bottom:1rem}
.hero{background:rgba(34,139,94,.07);border:1px solid rgba(34,139,94,.22)}
.hero h2{margin:0 0 .35rem;font-size:1.8rem}
.hero p{margin:0;opacity:.75}
.result{background:rgba(34,139,94,.09);border:1px solid rgba(34,139,94,.4)}
.warning{background:rgba(217,158,35,.09);border:1px solid rgba(217,158,35,.4)}
.info{background:rgba(128,128,128,.05);border:1px solid rgba(128,128,128,.2);line-height:1.65}
.result-label{font-size:.76rem;text-transform:uppercase;letter-spacing:.7px;opacity:.7}
.result-title{font-size:1.4rem;font-weight:700;margin:.3rem 0}
.stButton>button{border-radius:7px;transition:all .2s}
.stButton>button:hover{transform:translateY(-2px);border-color:#27875d}
[data-testid="stImage"] img{border-radius:9px;transition:transform .2s}
[data-testid="stImage"] img:hover{transform:scale(1.01)}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>
""",unsafe_allow_html=True)

# Each class has a plant name, full condition name and detailed explanation.
DETAILS={
"AJLCD-2025 Anthracnose":("Arabian Jasmine","Anthracnose Disease","Disease","Anthracnose is a fungal disease that can affect leaves, stems and flowers. It causes damaged tissue and may reduce flowering and plant growth.","Fungal pathogens belonging to the Colletotrichum group are commonly responsible. Warm, humid weather and prolonged leaf wetness favour infection.","Small brown or black spots, irregular dark lesions, drying leaf edges and damaged flowers may appear.","Fungal spores can spread through rain splash, infected plant material and contaminated tools.","Remove infected leaves and stems, improve air circulation, avoid overhead watering and use a locally recommended fungicide when necessary."),
"AJLCD-2025 Cholorosis":("Arabian Jasmine","Leaf Chlorosis (Yellowing)","Condition","Chlorosis is the loss of normal green colour in leaves because chlorophyll production is reduced. It can affect part or all of a leaf and may weaken plant growth.","Common causes include iron or nitrogen deficiency, unsuitable soil pH, waterlogged roots, poor drainage and root damage.","Leaves become pale green or yellow. In some nutrient deficiencies, the veins remain green while the tissue between them turns yellow.","It is not contagious. It develops when the plant cannot obtain or use nutrients properly or when roots are stressed.","Check soil drainage and pH, inspect roots, and correct nutrient deficiencies based on the plant's needs. Avoid adding fertiliser without identifying the likely cause."),
"AJLCD-2025 Dried Leaf":("Arabian Jasmine","Leaf Drying and Desiccation","Condition","Leaf drying occurs when leaf tissue loses moisture or is damaged and dies. It is a symptom rather than a specific infectious disease.","Possible causes include insufficient watering, excessive heat, strong sunlight, root damage, excess salts and some diseases.","Leaves become dry, brittle, brown or curled. The damage may begin at the edges or affect the entire leaf.","It is not contagious when caused by environmental stress. Infectious problems may also cause drying and need separate diagnosis.","Maintain consistent watering, ensure good drainage, protect plants from extreme heat and remove fully dead leaves. Check for pests and disease if drying continues."),
"AJLCD-2025 Healthy":("Arabian Jasmine","Healthy Arabian Jasmine Leaf","Healthy Condition","A healthy Arabian jasmine leaf has functioning green tissue and no obvious signs of disease or serious damage. Healthy foliage supports photosynthesis and plant growth.","No disease is indicated by this classification. Good growing conditions, suitable nutrition and proper watering support healthy leaves.","Leaves generally retain their natural green colour and structure without obvious expanding spots, mould, severe yellowing or unusual deformation.","This is not a disease and does not spread. It represents the healthy category learned by the model.","Continue suitable watering, provide adequate sunlight, maintain soil drainage and inspect the plant regularly for early signs of pests or disease."),
"AJLCD-2025 Initial stage":("Arabian Jasmine","Early-Stage Leaf Damage","Condition","This category represents early or mild visible leaf symptoms. It does not identify a particular disease or confirm its cause.","Possible causes include early fungal or bacterial infection, insect activity, nutrient imbalance or environmental stress.","Small discoloured areas, mild spots, slight yellowing or early tissue damage may be visible. Symptoms may be subtle.","Spread depends on the underlying cause. Infectious diseases may spread, while nutrient or environmental problems do not spread between plants.","Monitor affected leaves, inspect both sides of the foliage, check watering and soil conditions, and isolate the plant if an infectious disease is suspected."),
"AJLCD-2025 Leaf Blight":("Arabian Jasmine","Leaf Blight Disease","Disease","Leaf blight is a condition in which leaf tissue becomes damaged and dies, often over larger areas than ordinary leaf spots. Severe cases can reduce healthy foliage.","Several fungal or bacterial pathogens can cause blight. Humidity, prolonged leaf wetness and infected plant debris can favour some forms.","Brown or black patches expand across leaves. Affected areas may become dry, papery or irregular, and leaves may eventually fall.","Depending on the pathogen, infection can spread through spores, water splash or infected plant debris.","Remove badly affected leaves, avoid wetting foliage during watering, improve air circulation and seek local plant-disease advice for suitable treatment."),
"AJLCD-2025 Leaf Spot":("Arabian Jasmine","Leaf Spot Disease","Disease","Leaf spot is a general term for diseases that produce distinct damaged areas on leaves. Different fungi and bacteria can cause similar-looking spots.","Possible causes include fungal pathogens, bacterial pathogens and conditions that favour infection, such as high humidity and wet foliage.","Small circular or irregular brown, black or dark spots may appear. Some spots develop yellow borders or merge into larger damaged areas.","Some forms spread through rain splash, wind-driven water, infected leaves or contaminated tools.","Remove infected foliage, avoid overhead watering, improve air circulation and dispose of diseased plant debris. Use a treatment appropriate to the confirmed cause."),
"AJLCD-2025 Pest Damage":("Arabian Jasmine","Insect Pest Damage","Condition","Insect pest damage occurs when insects feed on leaves, shoots or other plant tissues. It is physical damage caused by pests rather than a leaf disease.","Possible pests include caterpillars, beetles, aphids, thrips and mites. The exact pest cannot be identified from this class alone.","Leaves may show holes, missing edges, scraped patches, curling, stippling, discolouration or visible insects and droppings.","Pests may move between plants by flying, crawling or through infested planting material.","Inspect leaf undersides and new shoots, remove heavily damaged leaves, identify the pest and use suitable integrated pest-management methods."),
"Fig Leaves healthy":("Fig","Healthy Fig Leaf","Healthy Condition","A healthy fig leaf has intact green tissue and supports photosynthesis and fruit development. This classification indicates no obvious infection in the photographed leaf.","No disease is indicated. Suitable watering, sunlight, nutrition and growing conditions help maintain healthy foliage.","The leaf generally has its normal green colour and shape without obvious lesions, extensive yellowing, mould or severe damage.","This is not a disease and does not spread.","Maintain appropriate watering and drainage, provide suitable sunlight and inspect leaves regularly for spots, pests or unusual changes."),
"Fig Leaves infected":("Fig","Infected Fig Leaf (Disease Not Identified)","Infection Suspected","This class indicates that the image resembles the dataset's infected fig-leaf category. It does not identify a specific pathogen or establish which disease is present.","The exact cause is not specified by the model. Fungal, bacterial or other forms of damage may produce visible leaf symptoms.","Possible signs include discolouration, spots, lesions, abnormal patches or damaged leaf tissue. The exact symptoms depend on the cause.","Spread cannot be determined without identifying the underlying problem. Some infections spread through spores, water splash or contaminated material.","Remove severely affected leaves, avoid wetting foliage, improve air circulation and obtain a more specific diagnosis if symptoms continue or spread."),
"MangoLeafBD Anthracnose":("Mango","Mango Anthracnose","Disease","Mango anthracnose is a fungal disease affecting leaves, young shoots, flowers and fruits. It can cause leaf damage, flower blight and fruit lesions, particularly in humid weather.","It is commonly associated with Colletotrichum species, including Colletotrichum gloeosporioides species complex. Warm temperatures and moisture favour infection.","Leaves may develop dark brown or black spots that can enlarge and merge. Flowers may turn brown and dry, while fruits can develop dark, sunken lesions.","Spores can spread through rain splash, wind-driven water and infected plant material. The fungus can survive on affected plant debris.","Prune infected parts, remove fallen debris, improve canopy airflow and avoid prolonged leaf wetness. Apply locally recommended fungicide treatments when appropriate."),
"MangoLeafBD Bacterial Canker":("Mango","Mango Bacterial Canker","Disease","Mango bacterial canker is a bacterial disease that can affect leaves, twigs, branches and fruits. It may cause lesions and damage to young growth.","It is commonly associated with Xanthomonas bacteria. Wounds, wet weather and infected planting material can contribute to infection.","Symptoms may include angular or water-soaked leaf spots, dark lesions, cracking or canker-like damage on twigs, and damaged fruit tissue.","Bacteria can spread through rain splash, contaminated tools, infected planting material and wounds in plant tissue.","Use healthy planting material, disinfect pruning tools, remove infected branches where appropriate and avoid working with wet plants. Follow local agricultural recommendations for management."),
"MangoLeafBD Cutting Weevil":("Mango","Mango Leaf-Cutting Weevil Damage","Pest Damage","Leaf-cutting weevils are insects that damage mango foliage by cutting or feeding on leaves and young shoots. This is insect damage, not a fungal or bacterial disease.","Adult weevils feed on plant tissue. The exact insect species should be confirmed before selecting a treatment.","Leaves may have cut edges, missing sections, notches or damaged young shoots. Fresh feeding marks may be visible.","Adult insects can move between nearby plants. Their activity may increase when suitable host plants are available.","Inspect new growth, remove badly damaged plant parts when practical and monitor for adult insects. Identify the pest before choosing a control method."),
"MangoLeafBD Die Back":("Mango","Mango Dieback Disease","Disease","Mango dieback is a disorder in which twigs and branches progressively dry and die from their tips. It can reduce canopy health and affect flowering and fruit production.","Several factors may contribute, including fungal pathogens, branch injuries, stress and poor plant health. The precise cause requires diagnosis.","Shoot tips may turn brown, leaves may dry and remain attached, and affected branches may progressively die backwards.","Spread depends on the cause. Some fungal agents can spread through spores or infected pruning material, while stress-related dieback is not contagious.","Prune affected branches back to healthy tissue, disinfect tools, remove diseased debris and maintain suitable irrigation and nutrition. Seek diagnosis if dieback continues."),
"MangoLeafBD Gall Midge":("Mango","Mango Gall Midge Damage","Pest Damage","Gall midges are small flies whose larvae can damage mango tissues. Feeding can cause abnormal growths called galls on leaves or other plant parts.","Larvae of gall midge insects feed within plant tissue and stimulate abnormal growth.","Small raised swellings, distorted leaf tissue, blisters, spots or abnormal growth may appear, depending on the affected plant part.","Adult insects can move between plants and lay eggs on suitable plant tissue. Infestation may recur when conditions favour the pest.","Remove and dispose of heavily affected plant parts where appropriate, monitor new growth and seek local advice on pest-management timing."),
"MangoLeafBD Healthy":("Mango","Healthy Mango Leaf","Healthy Condition","A healthy mango leaf is generally firm and intact, with normal foliage development. Healthy leaves produce energy needed for tree growth and fruit production.","No disease is indicated by this classification. Suitable water, nutrients, sunlight and pest management support healthy foliage.","Leaves generally have their normal shape and colour without obvious expanding lesions, mould, severe yellowing or major insect damage.","This is not a disease and does not spread.","Maintain balanced nutrition, suitable irrigation and good orchard hygiene. Inspect leaves and shoots regularly for early symptoms."),
"MangoLeafBD Powdery Mildew":("Mango","Mango Powdery Mildew","Disease","Powdery mildew is a fungal disease that affects mango flowers, young fruits, shoots and leaves. It is particularly damaging when it infects flowers and young fruit.","It is caused by the powdery mildew fungus Oidium mangiferae. The disease can develop under favourable humidity and mild weather conditions.","White or grey powder-like fungal growth may appear on affected surfaces. Flowers and young fruits may dry, become damaged or fall.","Fungal spores spread through air currents and can infect new susceptible plant tissue.","Monitor new growth and flowering, improve canopy ventilation and remove severely affected material where practical. Use locally recommended fungicides when necessary."),
"MangoLeafBD Sooty Mould":("Mango","Mango Sooty Mould Disease","Disease","Sooty mould is a dark fungal growth that develops on the honeydew deposited by sap-feeding insects. It coats leaf surfaces and can reduce the amount of light reaching the leaf.","It is commonly associated with sooty mould fungi growing on honeydew produced by insects such as scale insects, mealybugs and aphids.","A black, soot-like coating appears on leaves, twigs or fruit surfaces. The coating may be superficial and can sometimes be rubbed off.","The mould develops where honeydew is present. Managing the honeydew-producing insects is essential to preventing its recurrence.","Identify and control the sap-feeding insects, manage ant activity where relevant and clean or remove badly affected material when practical. Improve orchard hygiene."),
"MoringaLeaf Bacterial Leaf":("Moringa","Bacterial Leaf Disease of Moringa","Disease","Bacterial leaf disease damages moringa foliage and can cause spots or lesions. The exact bacterial species is not identified by this model class.","Bacterial pathogens may enter through natural openings or wounds. Wet foliage, rain splash and humid conditions can favour some bacterial diseases.","Possible symptoms include water-soaked spots, brown or dark lesions, yellowing around damaged areas and drying of affected tissue.","Bacteria may spread through rain splash, contaminated tools and infected plant material.","Remove affected leaves, avoid overhead irrigation, disinfect tools and improve air circulation. Obtain a specific diagnosis before applying disease-control products."),
"MoringaLeaf Cercospora Leaf Spot":("Moringa","Cercospora Leaf Spot of Moringa","Disease","Cercospora leaf spot is a fungal disease that produces spots on moringa leaves. Severe infection can cause premature leaf yellowing and leaf drop.","It is associated with Cercospora fungal species. High humidity, wet foliage and infected leaf debris can favour disease development.","Small circular or irregular spots may appear, often with pale or greyish centres and darker borders. Several spots can merge and cause larger damaged areas.","Fungal spores can spread through air movement, rain splash and infected leaf debris.","Remove infected fallen leaves, avoid wetting foliage, improve air circulation and use locally recommended fungicide measures if the disease is severe."),
"MoringaLeaf Healthy":("Moringa","Healthy Moringa Leaf","Healthy Condition","A healthy moringa leaf has normal green leaflets and supports photosynthesis and plant development. This class indicates no obvious disease symptoms in the image.","No disease is indicated. Suitable sunlight, water, drainage and balanced nutrients help maintain healthy growth.","Leaflets generally retain their normal colour and structure without obvious lesions, extensive yellowing or severe deformation.","This is not a disease and does not spread.","Maintain suitable watering, sunlight and soil drainage. Check regularly for pests and early leaf symptoms."),
"MoringaLeaf Yellow":("Moringa","Moringa Leaf Yellowing (Chlorosis)","Condition","Leaf yellowing, also called chlorosis, occurs when leaf tissue loses green chlorophyll. It may affect older or younger leaves depending on the underlying cause.","Possible causes include nutrient deficiencies, unsuitable soil pH, waterlogging, drought, root damage and natural leaf ageing.","Leaflets become pale green or yellow. The pattern may be uniform or may appear between veins, depending on the cause.","It is not contagious when caused by nutrition or environmental stress. Some infectious diseases can also cause yellowing.","Check soil moisture, drainage and nutrient availability. Correct the underlying problem rather than assuming all yellow leaves need fertiliser."),
"Pudina Fresh":("Mint","Fresh Mint Leaf","Freshness Condition","This category identifies mint leaves that appear fresh in the dataset. It describes leaf freshness and appearance rather than a plant disease.","Freshness is influenced by water content, harvesting, storage conditions and handling.","Leaves generally appear green and retain their normal structure without obvious wilting, drying or spoilage.","This is not a disease and does not spread.","For harvested mint, store leaves in suitable cool conditions and avoid excess moisture. For growing mint, maintain consistent soil moisture and adequate light."),
"Pudina Dried":("Mint","Dried Mint Leaf","Freshness Condition","This category represents mint leaves that appear dried or have lost much of their moisture. Drying may be intentional after harvesting or may result from plant stress.","Possible causes include natural drying after harvest, insufficient water, high temperature, strong sunlight and unsuitable storage.","Leaves may appear shrivelled, brittle, curled or brown and may have reduced moisture.","This is not a disease and does not spread. If drying occurs on a living plant, the cause may be environmental or related to root health.","For harvested leaves, use suitable drying and storage practices. For living plants, check soil moisture, drainage and exposure to excessive heat."),
"Pudina Spoiled":("Mint","Spoiled Mint Leaf","Freshness Condition","Spoilage describes deterioration of harvested mint leaves. It can involve loss of freshness, tissue breakdown and sometimes microbial decay.","Excess moisture, poor ventilation, warm storage, physical damage and microbial growth can contribute to spoilage.","Leaves may appear dark, slimy, soft, discoloured or decomposed and may develop an unpleasant smell.","Microorganisms can spread through contact and contaminated storage conditions. The image class does not identify a specific organism.","Remove spoiled leaves, keep storage containers clean and avoid trapping excess moisture. Do not consume leaves that show signs of spoilage."),
"Pudina in Sunlight":("Mint","Mint Leaf Photographed in Sunlight","Lighting Condition","This category represents mint leaves photographed under sunlight. It is an image or lighting category, not a disease or a diagnosis of sun damage.","Strong illumination changes the appearance of leaf colour and brightness in photographs. Actual sun injury can occur under excessive heat or sudden exposure, but this class alone does not confirm it.","The image may show bright highlights, shadows or altered leaf colour because of lighting. Actual sunburn may cause pale, bleached or brown patches.","Lighting itself is not contagious. Sun injury is an environmental response and does not spread between plants.","Judge the leaf under normal lighting before diagnosing symptoms. Provide suitable light and protect plants from extreme heat if genuine scorch symptoms are present.")
}

PREFIXES=[("AJLCD-2025 ","Arabian Jasmine"),("Fig Leaves ","Fig"),("MangoLeafBD ","Mango"),("MoringaLeaf ","Moringa"),("Pudina ","Mint")]

def parse_class(name):
    for prefix,plant in PREFIXES:
        if name.startswith(prefix):
            return plant,name[len(prefix):].strip()
    return "Unknown Plant",name

def details(name):
    return DETAILS.get(name,("Unknown Plant",name,"Unidentified Condition","The model class does not have a detailed description available.","The cause is unknown.","The visible symptoms cannot be established from this class alone.","Spread cannot be determined.","Seek advice from a qualified agricultural expert."))

def display_condition(name):
    return details(name)[1]

def preprocess_image(img):
    img=ImageOps.exif_transpose(img).convert("RGBA")
    bg=Image.new("RGBA",img.size,(255,255,255,255))
    return Image.alpha_composite(bg,img).convert("RGB")

def load_image(source):
    try:
        with Image.open(source) as img:
            img.load()
            return preprocess_image(img),None
    except (UnidentifiedImageError,OSError,ValueError) as exc:
        return None,f"Could not read image: {exc}"

def test_ready():
    try:
        return TEST_DIR.is_dir() and any(p.is_dir() for p in TEST_DIR.iterdir())
    except OSError:
        return False

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None,[] ,f"Checkpoint not found: {MODEL_PATH}"
    try:
        ckpt=torch.load(MODEL_PATH,map_location=DEVICE,weights_only=True)
        classes=ckpt.get("classes",[])
        if not classes:
            return None,[],"Checkpoint does not contain class labels."
        model=models.mobilenet_v2(weights=None)
        model.classifier[1]=nn.Linear(model.last_channel,len(classes))
        model.load_state_dict(ckpt.get("model_state",ckpt.get("model_state_dict",ckpt)))
        return model.to(DEVICE).eval(),classes,None
    except (
    OSError,
    RuntimeError,
    KeyError,
    TypeError,
    ValueError,
    EOFError,
    pickle.UnpicklingError,
) as exc:
        return None,[],f"Model loading failed: {exc}"

@st.cache_data(show_spinner=False)
def load_metrics():
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError):
        return None

@st.cache_data(show_spinner=False)
def load_history():
    try:
        return pd.read_csv(HISTORY_PATH)
    except (OSError, ValueError, pd.errors.ParserError):
        return None

def predict(model, classes, img):
    tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0)

    values, indices = torch.topk(probs, k=min(5, len(classes)))

    return [
        (classes[i], float(v) * 100)
        for v, i in zip(values.tolist(), indices.tolist())
    ]

@st.cache_data(show_spinner=False)
def local_test_eval(max_imgs,n_classes):
    if not test_ready() or not n_classes:
        return None
    model,classes,error=load_model()
    if model is None or error:
        return None
    try:
        ds=datasets.ImageFolder(TEST_DIR,transform=TRANSFORM)
        if ds.classes!=classes or not len(ds):
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    step=max(1,len(ds)//max_imgs)
    indices=list(range(0,len(ds),step))[:max_imgs]
    loader=DataLoader(Subset(ds,indices),batch_size=64,shuffle=False)
    correct,total,rows=0,0,[]
    with torch.no_grad():
        for images,labels in loader:
            preds=model(images.to(DEVICE)).argmax(1).cpu().tolist()
            for actual,pred in zip(labels.tolist(),preds):
                total+=1
                match=actual==pred
                correct+=int(match)
                if len(rows)<8:
                    rows.append({"Actual":display_condition(classes[actual]),"Predicted":display_condition(classes[pred]),"Correct":match})
    return correct/total*100,correct,total,len(ds),rows

def show_explanation(name):
    plant,_,kind,about,causes,symptoms,spread,care=details(name)
    st.markdown(f"**Classification:** {kind}")
    st.markdown(f"**Plant:** {plant}")
    st.markdown(f"**About:** {about}")
    st.markdown(f"**Causes:** {causes}")
    st.markdown(f"**Symptoms:** {symptoms}")
    st.markdown(f"**Spread / Development:** {spread}")
    st.markdown(f"**Prevention and Management:** {care}")

model,classes,model_error=load_model()
metrics,history=load_metrics(),load_history()
samples=sorted(p for p in SAMPLES_DIR.iterdir() if p.is_file()) if SAMPLES_DIR.exists() else []

required={"accuracy","macro_precision","macro_recall","macro_f1","weighted_f1","classification_report"}
valid_metrics=(isinstance(metrics,dict) and required.issubset(metrics) and isinstance(metrics["classification_report"],dict) and "macro avg" in metrics["classification_report"])

st.markdown("""
<div class="hero">
<h2>Plant Disease Prediction</h2>
<p>Deep learning-based leaf classification using MobileNetV2 across five plant species and 26 classes.</p>
</div>
""",unsafe_allow_html=True)

a,b,c,d=st.columns(4)
a.metric("Supported Classes",len(classes) if classes else 26)
b.metric("Plant Species",5)
c.metric("Test Accuracy",f"{metrics['accuracy']*100:.2f}%" if valid_metrics else "Unavailable")
d.metric("Test Macro F1",f"{metrics['macro_f1']*100:.2f}%" if valid_metrics else "Unavailable")

tab_predict,tab_plants,tab_eval=st.tabs(["Prediction","Diseases & Conditions","Model Evaluation"])

# Prediction
with tab_predict:
    left,right=st.columns([1,1.3],gap="large")
    with left, st.container(border=True):
            st.subheader("Select Leaf Image")
            options=["Upload Image","Sample Leaves"]
            if test_ready():
                options.append("Local Test Folder")
            source=st.radio("Image source",options,horizontal=True,label_visibility="collapsed")
            img,caption,error=None,"",None
            if source=="Upload Image":
                uploaded=st.file_uploader("Upload a leaf photo",type=["jpg","jpeg","png","webp"])
                if uploaded:
                    img,error=load_image(uploaded)
                    caption=uploaded.name
            elif source=="Sample Leaves":
                if samples:
                    selected=st.selectbox("Choose a sample",[p.name for p in samples])
                    img,error=load_image(SAMPLES_DIR/selected)
                    caption=selected
                else:
                    st.info("No sample images found in samples/.")
            else:
                try:
                    ds=datasets.ImageFolder(TEST_DIR)
                    if len(ds):
                        idx=st.number_input("Test image index",0,len(ds)-1,0)
                        raw,label=ds[int(idx)]
                        img=preprocess_image(raw)
                        caption=f"Test image {int(idx)}"
                    else:
                        st.info("Test folder is empty.")
                except (OSError, UnidentifiedImageError, ValueError) as exc:
                    st.warning(f"Could not read test folder: {exc}")
            if error:
                st.error(error)
            elif img is not None:
                st.image(img,caption=caption,width="stretch")
                st.caption(f"Image dimensions: {img.width} × {img.height} px")
            else:
                st.info("Upload or select an image to begin.")

    with right, st.container(border=True):
            st.subheader("Disease Detection Result")
            if model_error:
                st.error(model_error)
            elif img is None:
                st.info("Your prediction will appear here after selecting an image.")
            else:
                with st.spinner("Analyzing leaf image..."):
                    results=predict(model,classes,img)
                best,confidence=results[0]
                second=results[1][1] if len(results)>1 else 0
                margin=confidence-second
                confident=confidence>=CONFIDENCE_THRESHOLD and margin>=MARGIN_THRESHOLD

                if confident:
                    plant,condition,kind,*_=details(best)
                    st.markdown(f"""
                    <div class="result">
                    <div class="result-label">Possible {escape(kind)}</div>
                    <div class="result-title">{escape(condition)}</div>
                    <div><strong>Plant:</strong> {escape(plant)}</div>
                    <div><strong>Model score:</strong> {confidence:.2f}%</div>
                    </div>
                    """,unsafe_allow_html=True)
                    with st.expander("Condition Information",expanded=True):
                        show_explanation(best)
                else:
                    st.markdown("""
                    <div class="warning">
                    <div class="result-label">Unable to make a reliable prediction</div>
                    <div class="result-title">No confident result</div>
                    The image may be unfamiliar, unclear, or outside the 26 trained classes.
                    </div>
                    """,unsafe_allow_html=True)
                    st.info(
                        f"Best model score: {confidence:.2f}% | "
                        f"Difference from second class: {margin:.2f} percentage points. "
                        "Please try a clear, close-up image of one leaf."
                    )

                st.markdown("**Top Possible Classes (not a confirmed diagnosis)**")
                rows=[{"Plant":details(n)[0],"Possible Condition":display_condition(n),"Model Score":round(score,2)} for n,score in results]
                st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch",column_config={"Model Score":st.column_config.ProgressColumn(min_value=0,max_value=100,format="%.1f%%")})
                st.caption(
                    "Scores are relative to the 26 trained classes. Even a high score can be wrong, "
                    "so this application cannot reliably reject every unfamiliar image."
                )

# Disease and condition reference
with tab_plants:
    st.subheader("Plant Diseases and Conditions")
    st.write("Explore the diseases and conditions represented in the model. Each entry includes an explanation, possible causes, symptoms and management guidance.")
    plant_names=["Arabian Jasmine","Fig","Mango","Moringa","Mint"]
    for plant in plant_names:
        entries=[(name,data) for name,data in DETAILS.items() if data[0]==plant]
        with st.expander(f"{plant} — {len(entries)} classifications",expanded=True):
            for name,data in entries:
                st.markdown(f"### {data[1]}")
                show_explanation(name)
                st.divider()
    st.info("The model predicts only the 26 classes represented in its training dataset. A prediction is not a laboratory diagnosis. Some classes represent healthy leaves, pest damage, freshness or lighting rather than diseases.")

# Evaluation
with tab_eval:
    st.subheader("Held-Out Test Set Evaluation")
    if valid_metrics:
        report=metrics["classification_report"]
        support=int(report["macro avg"]["support"])
        st.caption(f"Evaluation based on {support:,} test images.")
        cols=st.columns(5)
        for col,label,key in zip(cols,["Accuracy","Macro Precision","Macro Recall","Macro F1","Weighted F1"],["accuracy","macro_precision","macro_recall","macro_f1","weighted_f1"]):
            col.metric(label,f"{metrics[key]*100:.2f}%")
    else:
        st.warning("Saved evaluation metrics are missing or incomplete.")

    if history is not None and not history.empty:
        needed={"stage","epoch","train_loss","val_loss","val_accuracy","val_macro_f1"}
        if needed.issubset(history.columns):
            st.markdown("**Training and Validation Progress**")
            chart=history.copy()
            chart["Step"]=[f"S{str(s).replace('Stage ','')}-E{e}" for s,e in zip(chart.stage,chart.epoch)]
            chart=chart.set_index("Step")
            x,y=st.columns(2)
            with x:
                st.caption("Validation Accuracy and Macro F1")
                st.line_chart(chart[["val_accuracy","val_macro_f1"]])
            with y:
                st.caption("Training and Validation Loss")
                st.line_chart(chart[["train_loss","val_loss"]])

    if valid_metrics:
        with st.expander("View Per-Class Test Metrics"):
            rows=[]
            for label,stats in metrics["classification_report"].items():
                if label in ("accuracy","macro avg","weighted avg") or not isinstance(stats,dict) or "precision" not in stats:
                    continue
                rows.append({"Plant":details(label)[0],"Condition":display_condition(label),"Precision":round(stats["precision"]*100,2),"Recall":round(stats["recall"]*100,2),"F1-Score":round(stats["f1-score"]*100,2),"Test Images":int(stats["support"])})
            st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")

    st.divider()
    st.markdown("**Local Test Folder Quick Check**")
    if test_ready():
        if st.button("Evaluate 250 Test Images",use_container_width=True):
            if model_error:
                st.error(model_error)
            else:
                with st.spinner("Running batch inference..."):
                    result=local_test_eval(250,len(classes))
                if result is None:
                    st.warning("Could not evaluate the local test images.")
                else:
                    accuracy,correct,total,all_images,rows=result
                    x,y,z=st.columns(3)
                    x.metric("Sample Accuracy",f"{accuracy:.1f}%")
                    y.metric("Correct",f"{correct}/{total}")
                    z.metric("Images in Test Folder",all_images)
                    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    else:
        st.caption("The local test folder is unavailable. Saved held-out test metrics are shown above.")
