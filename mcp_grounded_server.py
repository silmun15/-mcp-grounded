import numpy as np
import torch, torch.nn.functional as F
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("MCP-Grounded")

_d = np.load("embeddings.npz", allow_pickle=True)
BASE_X = _d["embs"].astype("float32")
BASE_Y = _d["labels"]
CLASSES = list(_d["classes"])

_w = np.load("clf_weights.npz")
W = torch.tensor(_w["W"]); B = torch.tensor(_w["b"]); TEMP = float(_w["T"])

@mcp.tool()
def retrieve(query_embedding: list[float], k: int = 10) -> dict:
    """AGENT 2: return the k most similar knowledge-base items + their classes."""
    q = np.asarray(query_embedding, dtype="float32")
    q = q / (np.linalg.norm(q) + 1e-8)
    sims = BASE_X @ q
    idx = np.argsort(-sims)[:k]
    return {"indices": idx.tolist(),
            "classes": [CLASSES[BASE_Y[i]] for i in idx],
            "scores": sims[idx].tolist()}

@mcp.tool()
def rerank(query_embedding: list[float], candidate_indices: list[int]) -> dict:
    """AGENT 3: re-score candidates by exact cosine similarity."""
    q = np.asarray(query_embedding, dtype="float32")
    q = q / (np.linalg.norm(q) + 1e-8)
    scores = (BASE_X[candidate_indices] @ q)
    order = np.argsort(-scores)
    ranked = [candidate_indices[i] for i in order]
    return {"reranked_indices": ranked, "scores": scores[order].tolist()}

@mcp.tool()
def classify_and_verify(query_embedding: list[float],
                        threshold: float = 0.6) -> dict:
    """AGENT 4: calibrated classification + verification-aware abstention."""
    q = torch.tensor(np.asarray(query_embedding, dtype="float32"))
    logits = q @ W.T + B
    probs = F.softmax(logits / TEMP, dim=-1)
    conf, pred = probs.max(0)
    conf = conf.item(); pred = int(pred.item())
    if conf < threshold:
        return {"decision": "ABSTAIN",
                "reason": f"confidence {conf:.2f} < threshold {threshold}",
                "top_class": CLASSES[pred], "confidence": conf}
    return {"decision": "PREDICT",
            "prediction": CLASSES[pred], "confidence": conf}

if __name__ == "__main__":
    mcp.run()