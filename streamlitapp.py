import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from pathlib import Path
import random
from sklearn.metrics import confusion_matrix, f1_score
import seaborn as sns
import matplotlib.pyplot as plt

# ------------------------------
# DEVICE CONFIG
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
MODEL_PATH = MODEL_DIR / "resnet_trained_cpu.pth"

# ------------------------------
# GET CLASSES
# ------------------------------
CLASS_NAMES = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
NUM_CLASSES = len(CLASS_NAMES)
st.write(f"Detected {NUM_CLASSES} classes:", CLASS_NAMES)

# ------------------------------
# IMAGE TRANSFORMS
# ------------------------------
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ------------------------------
# CUSTOM DATASET WITH SPLIT
# ------------------------------
class GarbageDataset(Dataset):
    def __init__(self, data_dir, classes, transform=None, train=True, split_ratio=0.8, seed=42):
        self.data = []
        self.labels = []
        self.transform = transform
        random.seed(seed)

        for idx, cls in enumerate(classes):
            cls_folder = data_dir / cls
            images = list(cls_folder.glob("*"))
            random.shuffle(images)
            split_idx = int(len(images) * split_ratio)
            selected = images[:split_idx] if train else images[split_idx:]
            self.data.extend(selected)
            self.labels.extend([idx]*len(selected))

        # Safety check: remove any label out of bounds
        self.labels = [min(l, len(classes)-1) for l in self.labels]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = Image.open(self.data[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

# ------------------------------
# MODEL FUNCTIONS
# ------------------------------
@st.cache_resource
def get_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)

def train_model(model):
    st.info("🚀 Training model…")
    train_ds = GarbageDataset(DATA_DIR, CLASS_NAMES, transform=train_transform, train=True)
    val_ds = GarbageDataset(DATA_DIR, CLASS_NAMES, transform=eval_transform, train=False)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)
    EPOCHS = 3

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        bar = st.progress(0)
        for i,(imgs,labels) in enumerate(train_loader):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            bar.progress(int(100*(i+1)/len(train_loader)))
        st.write(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    st.success("✅ Model trained and saved")
    return model

@st.cache_resource
def load_or_train_model():
    model = get_model()

    # If checkpoint exists
    if MODEL_PATH.exists():
        try:
            state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

            # If checkpoint classes mismatch, remove FC weights
            if state_dict["fc.weight"].shape[0] != NUM_CLASSES:
                st.warning(
                    f"⚠️ Checkpoint has {state_dict['fc.weight'].shape[0]} classes, "
                    f"but current dataset has {NUM_CLASSES}. Retraining final layer."
                )
                state_dict.pop("fc.weight", None)
                state_dict.pop("fc.bias", None)

            # Load remaining weights
            model.load_state_dict(state_dict, strict=False)
            st.success("✅ Loaded pretrained model (final layer reinitialized if needed)")
        except Exception as e:
            st.error(f"❌ Failed to load checkpoint: {e}")
            model = train_model(model)
    else:
        model = train_model(model)

    model.eval()
    return model

model = load_or_train_model()

# ------------------------------
# EVALUATION
# ------------------------------
@st.cache_data
def evaluate_model():
    test_ds = GarbageDataset(DATA_DIR, CLASS_NAMES, transform=eval_transform, train=False)
    loader = DataLoader(test_ds, batch_size=16)
    preds, labels = [], []
    for imgs, labs in loader:
        imgs = imgs.to(DEVICE)
        with torch.no_grad():
            outputs = model(imgs)
            _, p = torch.max(outputs,1)
        preds.extend(p.cpu().numpy())
        labels.extend(labs.numpy())
    f1 = f1_score(labels, preds, average="macro")
    cm = confusion_matrix(labels, preds)
    return f1, cm

# ------------------------------
# APP PAGES
# ------------------------------
def page_intro():
    st.title("🗑️ Garbage Image Classification")
    st.markdown("""
**AI-powered waste classification**
- CNN (ResNet18)
- Automatic train/test split from data folder
- Instant prediction of waste type
""")

def page_prediction():
    st.title("🧠 Prediction")
    if st.checkbox("Show Model Evaluation Metrics"):
        with st.spinner("Evaluating model…"):
            f1, cm = evaluate_model()
        st.write(f"**Macro F1-score:** {f1:.4f}")
        fig, ax = plt.subplots(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap="Blues", ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    uploaded = st.file_uploader("Upload Garbage Image", type=["jpg","png","jpeg"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, use_column_width=True)
        if st.button("Predict"):
            tensor = eval_transform(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = model(tensor)
                probs = torch.softmax(outputs,1)
                conf, idx = torch.max(probs,1)
            waste_class = CLASS_NAMES[idx.item()]
            st.success(f"**Waste Type:** {waste_class}")
            st.info(f"**Confidence:** {conf.item()*100:.2f}%")

# ------------------------------
# NAVIGATION
# ------------------------------
page = st.sidebar.radio("Menu", ["Introduction", "Prediction"])
if page == "Introduction":
    page_intro()
else:
    page_prediction()
