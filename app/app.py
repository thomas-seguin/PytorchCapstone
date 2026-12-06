"""
Food-101 classifier - Streamlit app.

Uses the files written by the "Export model for the app" cell in FoodClassifier.ipynb:
    app/model.pt          TorchScript model (architecture + weights, no notebook code needed)
    app/model_meta.json   class names and preprocessing settings

Run from the project folder:
    streamlit run app/app.py
"""
import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

APP_DIR = Path(__file__).parent


@st.cache_resource
def load_model():
    """Load the exported model, its metadata and the matching preprocessing (once per app session)."""
    model = torch.jit.load(str(APP_DIR / "model.pt"), map_location="cpu")
    model.eval()
    meta = json.loads((APP_DIR / "model_meta.json").read_text())
    preprocess = transforms.Compose([                      # same as eval_tf in the notebook
        transforms.Resize(meta["resize"], interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(meta["img_size"]),
        transforms.ToTensor(),
        transforms.Normalize(meta["mean"], meta["std"]),
    ])
    return model, meta, preprocess


def pretty(class_name):
    return class_name.replace("_", " ").title()            # "filet_mignon" -> "Filet Mignon"


model, meta, preprocess = load_model()

st.title("Food-101 classifier")
st.caption(f"Model: {meta['label']} · {len(meta['class_names'])} classes · "
           f"test top-1 accuracy {meta['test_top1']:.1f}%")

uploaded = st.file_uploader("Upload a photo of food", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, width=400)

    with torch.no_grad():
        probs = model(preprocess(image).unsqueeze(0)).exp()[0]   # model outputs log_softmax
    top_probs, top_idx = probs.topk(5)

    best = int(top_idx[0])
    st.subheader(f"Prediction: {pretty(meta['class_names'][best])}")
    st.write(f"Confidence: {top_probs[0]:.0%}")

    st.write("Top 5 guesses:")
    for p, i in zip(top_probs.tolist(), top_idx.tolist()):
        st.progress(p, text=f"{pretty(meta['class_names'][i])}: {p:.1%}")
