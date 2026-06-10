# =====================================================================
# NOTEBOOK 2 — Experiments that produce your REAL paper tables.
# Upload embeddings.npz from Notebook 1, then run top to bottom.
# This is the scientific core. Every number it prints is a number you
# can put in the paper. NOTHING here is fabricated.
# =====================================================================

# ---------- CELL 1: load ----------
import numpy as np
from google.colab import files
files.upload()                       # upload embeddings.npz
d = np.load('embeddings.npz', allow_pickle=True)
X, y = d['embs'], d['labels']
classes = list(d['classes'])
print("loaded", X.shape, "labels", y.shape, "classes", classes)

# ---------- CELL 2: train/val/test split ----------
from sklearn.model_selection import train_test_split
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30,
                                            stratify=y, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50,
                                            stratify=y_tmp, random_state=42)
print("train", len(y_tr), "val", len(y_val), "test", len(y_te))

# =====================================================================
# AGENT 2 — RETRIEVAL.  For each test image, find K most similar
# TRAINING images (cosine similarity, since vectors are L2-normalized).
# Report Recall@K = fraction of test items whose true class appears
# among the K retrieved neighbours. This fills your Retrieval table.
# =====================================================================
# ---------- CELL 3: retrieval metrics ----------
def retrieve(qX, baseX, baseY, K):
    sims = qX @ baseX.T                       # (Nq, Nbase) cosine sims
    idx = np.argsort(-sims, axis=1)[:, :K]    # top-K indices
    return idx, baseY[idx]

def recall_at_k(qX, qY, baseX, baseY, K):
    _, lab = retrieve(qX, baseX, baseY, K)
    hit = (lab == qY[:, None]).any(axis=1)
    return hit.mean()

for K in [1, 5, 10, 50]:
    r = recall_at_k(X_te, y_te, X_tr, y_tr, K)
    print(f"Recall@{K}: {r*100:.1f}%")
# >>> PUT THESE NUMBERS IN YOUR RETRIEVAL TABLE (real Recall@K) <<<

# =====================================================================
# AGENT 2b/3 — CLASSIFY via retrieval (k-NN vote) AND via a trained
# logistic head. The logistic head + calibration is what enables
# proper confidence-based abstention.
# =====================================================================
# ---------- CELL 4: train classifier + temperature scaling ----------
import torch, torch.nn as nn, torch.nn.functional as F
Xtr = torch.tensor(X_tr); Ytr = torch.tensor(y_tr).long()
Xv  = torch.tensor(X_val); Yv = torch.tensor(y_val).long()
Xt  = torch.tensor(X_te);  Yt = torch.tensor(y_te).long()

clf = nn.Linear(X.shape[1], len(classes))
opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
for ep in range(300):
    opt.zero_grad()
    loss = F.cross_entropy(clf(Xtr), Ytr)
    loss.backward(); opt.step()
clf.eval()

with torch.no_grad():
    logits_te = clf(Xt)
acc = (logits_te.argmax(1) == Yt).float().mean().item()
print(f"Test accuracy (no abstention): {acc*100:.1f}%")
# >>> headline accuracy for your main table <<<

# Temperature scaling: fit one scalar T on val set to fix calibration
def ece(probs, labels, n_bins=15):
    conf, pred = probs.max(1)
    acc = (pred == labels).float()
    bins = torch.linspace(0,1,n_bins+1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i+1])
        if m.sum() > 0:
            e += (m.float().mean() * (acc[m].mean() - conf[m].mean()).abs())
    return e.item()

with torch.no_grad():
    logits_v = clf(Xv)
T = torch.nn.Parameter(torch.ones(1))
opt_t = torch.optim.LBFGS([T], lr=0.01, max_iter=50)
def closure():
    opt_t.zero_grad()
    l = F.cross_entropy(logits_v / T, Yv); l.backward(); return l
opt_t.step(closure)
T = T.item()
print(f"Learned temperature T = {T:.3f}")

probs_before = F.softmax(logits_te, 1)
probs_after  = F.softmax(logits_te / T, 1)
print(f"ECE before scaling: {ece(probs_before, Yt):.3f}")
print(f"ECE after  scaling: {ece(probs_after,  Yt):.3f}")
# >>> calibration numbers for your table (real ECE) <<<

# =====================================================================
# AGENT 4 — VERIFICATION-AWARE ABSTENTION.  This is your NOVEL claim.
# Sweep a confidence threshold; for each, report coverage (fraction
# answered) and accuracy on answered cases. This is a risk-coverage
# / selective-prediction analysis — the heart of the paper.
# =====================================================================
# ---------- CELL 5: abstention sweep (produces your key table+figure) ----------
import matplotlib.pyplot as plt
conf, pred = probs_after.max(1)
correct = (pred == Yt)

rows = []
for thr in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]:
    keep = conf >= thr
    cov = keep.float().mean().item()
    sel_acc = correct[keep].float().mean().item() if keep.sum() > 0 else float('nan')
    rows.append((thr, cov, sel_acc))
    print(f"thr={thr:.1f}  coverage={cov*100:5.1f}%  selective_acc={sel_acc*100:5.1f}%")
# >>> THIS IS YOUR MAIN ABSTENTION TABLE (all real) <<<

# risk-coverage curve figure for the paper
thrs = np.linspace(0,0.99,100)
covs, errs = [], []
for thr in thrs:
    keep = conf >= thr
    if keep.sum() > 0:
        covs.append(keep.float().mean().item())
        errs.append(1 - correct[keep].float().mean().item())
plt.figure(figsize=(5,4))
plt.plot(covs, errs, lw=2)
plt.xlabel('Coverage'); plt.ylabel('Selective Risk (error)')
plt.title('Risk–Coverage Curve (HAM10000)')
plt.grid(alpha=0.3); plt.gca().invert_xaxis()
plt.tight_layout(); plt.savefig('risk_coverage.png', dpi=200)
files.download('risk_coverage.png')   # Figure 2 in your paper
print("saved risk_coverage.png — this is a real paper figure")
