# =====================================================================
# NOTEBOOK 1 — Data + Embeddings (run in Google Colab, GPU runtime)
# Copy each block into a Colab CELL and run top to bottom.
# Output: embeddings.npz  (you download this and use it in Notebook 2)
# =====================================================================

# ---------- CELL 1: install ----------
!pip install -q open_clip_torch kaggle scikit-learn pandas pillow tqdm

# ---------- CELL 2: get HAM10000 ----------
# HAM10000 is on Kaggle. Easiest path:
#  1. Make a free Kaggle account -> Account -> "Create New API Token"
#     -> downloads kaggle.json
#  2. Run this cell, click "Choose Files", upload kaggle.json
from google.colab import files
files.upload()  # upload kaggle.json here

!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle datasets download -d kmader/skin-cancer-mnist-ham10000
!unzip -q skin-cancer-mnist-ham10000.zip -d ham10000
print("done downloading")

# ---------- CELL 3: load metadata, build file paths ----------
import pandas as pd, os, glob
meta = pd.read_csv('ham10000/HAM10000_metadata.csv')

# images live in two folders; build a lookup of image_id -> full path
paths = {}
for f in glob.glob('ham10000/**/*.jpg', recursive=True):
    paths[os.path.splitext(os.path.basename(f))[0]] = f
meta['path'] = meta['image_id'].map(paths)
meta = meta.dropna(subset=['path']).reset_index(drop=True)

# 7 diagnostic classes -> integer labels
classes = sorted(meta['dx'].unique())
cls2idx = {c:i for i,c in enumerate(classes)}
meta['label'] = meta['dx'].map(cls2idx)
print("classes:", classes)
print("total images:", len(meta))
print(meta['dx'].value_counts())

# ---------- CELL 4: load BiomedCLIP ----------
import torch, open_clip
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, _, preprocess = open_clip.create_model_and_transforms(
    'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
model = model.to(device).eval()
print("BiomedCLIP loaded on", device)

# ---------- CELL 5: extract image embeddings (the slow part ~30-60 min) ----------
import numpy as np
from PIL import Image
from tqdm import tqdm

embs = []
with torch.no_grad():
    for p in tqdm(meta['path'].tolist()):
        img = preprocess(Image.open(p).convert('RGB')).unsqueeze(0).to(device)
        e = model.encode_image(img)
        e = e / e.norm(dim=-1, keepdim=True)   # L2 normalize
        embs.append(e.cpu().numpy()[0])
embs = np.stack(embs).astype('float32')
labels = meta['label'].to_numpy()
print("embeddings shape:", embs.shape)   # (N, 512)

# ---------- CELL 6: save + download ----------
np.savez_compressed('embeddings.npz',
                    embs=embs, labels=labels,
                    image_ids=meta['image_id'].to_numpy(),
                    classes=np.array(classes))
from google.colab import files
files.download('embeddings.npz')   # save this file; Notebook 2 uses it
print("SAVED embeddings.npz — keep this file")
