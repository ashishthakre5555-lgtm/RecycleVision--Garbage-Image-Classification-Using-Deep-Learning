import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from pathlib import Path
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score

# ------------------------------
# DEVICE
# ------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.write("⚙️ Using device:", DEVICE)

# ------------------------------
# PATHS
# ------------------------------
BASE_DIR = Path("C:/Users/a/Documents/garbageprocessing")
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "resnet18_garbage.pth"

# ------------------------------
# CLASSES
# ------------------------------
CLASS_NAMES = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
NUM_CLASSES = len(CLASS_NAMES)
st.write(f"Detected {NUM_CLASSES} classes:", CLASS_NAMES)

# ------------------------------
# TRANSFORMS
# ------------------------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# ------------------------------
# DATASET
# ------------------------------
class GarbageDataset(Dataset):
    def __init__(self, data_dir, classes, transform=None, train=True, split=0.8, seed=42):
        self.data, self.labels = [], []
        self.transform = transform
        random.seed(seed)

        for idx, cls in enumerate(classes):
            imgs = list((data_dir / cls).glob("*"))
            random.shuffle(imgs)
            s = int(len(imgs) * split)
            selected = imgs[:s] if train else imgs[s:]
            self.data.extend(selected)
            self.labels.extend([idx] * len(selected))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = Image.open(self.data[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

# ------------------------------
# MODEL
# ------------------------------
@st.cache_resource
def get_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)

def train_model(model):
    st.info("🚀 Training model...")
    train_ds = GarbageDataset(DATA_DIR, CLASS_NAMES, train_transform, train=True)
    loader = DataLoader(train_ds, batch_size=16, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)

    for epoch in range(5):
        model.train()
        total_loss = 0
        bar = st.progress(0)

        for i, (imgs, labels) in enumerate(loader):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            bar.progress(int(100 * (i + 1) / len(loader)))

        st.write(f"Epoch {epoch+1}/5 | Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    st.success("✅ Model trained & saved")
    return model

@st.cache_resource
def load_or_train_model():
    model = get_model()
    if MODEL_PATH.exists():
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE), strict=False)
            st.success("✅ Loaded trained model")
        except:
            model = train_model(model)
    else:
        model = train_model(model)

    model.eval()
    return model

model = load_or_train_model()

# ------------------------------
# EVALUATION
# ------------------------------
def evaluate_model():
    ds = GarbageDataset(DATA_DIR, CLASS_NAMES, eval_transform, train=False)
    loader = DataLoader(ds, batch_size=16)

    preds, labels = [], []
    with torch.no_grad():
        for imgs, labs in loader:
            imgs = imgs.to(DEVICE)
            out = model(imgs)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(labs.numpy())

    return f1_score(labels, preds, average="macro"), confusion_matrix(labels, preds)

# ------------------------------
# PAGES
# ------------------------------
def page_intro():
    st.title("🗑️ Garbage Image Classification")
    st.markdown("""
    **AI-powered waste classification system**
    - ResNet18 (Transfer Learning)
    - Exploratory Data Analysis (EDA)
    - Top-3 prediction with confidence
    """)

def page_eda():
    st.title("📊 Exploratory Data Analysis")

    # Image count
    st.subheader("Images per Class")
    counts = {c: len(list((DATA_DIR / c).glob("*"))) for c in CLASS_NAMES}
    fig, ax = plt.subplots()
    ax.bar(counts.keys(), counts.values())
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # Samples
    st.subheader("Sample Images")
    cols = st.columns(3)
    for i, cls in enumerate(CLASS_NAMES):
        imgs = list((DATA_DIR / cls).glob("*"))
        if imgs:
            cols[i % 3].image(Image.open(random.choice(imgs)), caption=cls)

    # RGB distribution
    st.subheader("RGB Pixel Distribution")
    pixels = []
    for cls in CLASS_NAMES:
        for img_path in list((DATA_DIR / cls).glob("*"))[:20]:
            img = Image.open(img_path).resize((224,224))
            pixels.append(np.array(img).reshape(-1,3))
    pixels = np.vstack(pixels)

    fig, ax = plt.subplots(1,3, figsize=(12,4))
    for i, c in enumerate(["Red","Green","Blue"]):
        ax[i].hist(pixels[:,i], bins=50)
        ax[i].set_title(c)
    st.pyplot(fig)

def page_prediction():
    st.title("🧠 Prediction")

    if st.checkbox("Show Evaluation Metrics"):
        f1, cm = evaluate_model()
        st.write(f"**Macro F1-score:** {f1:.4f}")
        fig, ax = plt.subplots(figsize=(7,6))
        sns.heatmap(cm, annot=True, fmt="d",
                    xticklabels=CLASS_NAMES,
                    yticklabels=CLASS_NAMES,
                    cmap="Blues", ax=ax)
        st.pyplot(fig)

    uploaded = st.file_uploader("Upload Garbage Image", type=["jpg","png","jpeg"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, use_column_width=True)

        if st.button("Predict"):
            tensor = eval_transform(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)

            top_probs, top_idxs = torch.topk(probs, k=3)

            st.subheader("🔝 Top-3 Predictions")
            for i, (p, idx) in enumerate(zip(top_probs[0], top_idxs[0]), start=1):
                st.write(f"**{i}. {CLASS_NAMES[idx.item()]}** — {p.item()*100:.2f}%")

            if top_probs[0][0] < 0.5:
                st.warning("⚠️ Low confidence prediction")

# ------------------------------
# NAVIGATION
# ------------------------------
page = st.sidebar.radio("Menu", ["Introduction", "EDA", "Prediction"])

if page == "Introduction":
    page_intro()
elif page == "EDA":
    page_eda()
else:
    page_prediction()
