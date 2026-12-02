"""Model code for the IS755 knee MRI demo (no Streamlit here, so it can be tested on its own).

The demo runs one model: the fusion from knee-fusion-eval v3.
  image  = ConvNeXt-Tiny (knee-image-baseline v8): 24 channels (12 sagittal + 12 coronal, 224x224),
           per-study z-score, average of plain + left-right flipped input, average of the 5 fold models.
  text   = TF-IDF (char 3-5 + word 1-2) + Linear SVM (C=0.2, balanced), average of 5 fold models.
  fusion = each score -> percentile rank among the out-of-fold scores of the training studies;
           fusion = 0.15 * image_rank + 0.85 * text_rank.
  yes/no = per-finding cutoffs picked on out-of-fold predictions (max F1 vs mined labels); gold never used.
"""
from __future__ import annotations
import io, json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
CFG = json.loads((MODELS / "config.json").read_text())
LABELS: list[str] = CFG["labels"]
W_IMAGE = float(CFG["w_image"])
THRESHOLDS = np.array(CFG["thresholds"], dtype=float)
N_SLICES = 12          # per plane
SIZE = 224

# ---------------- text ----------------
def _vectorizer(kind: str, terms, idf):
    """Rebuild a fitted TF-IDF vectorizer from its saved vocabulary and idf (same settings as the notebooks)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vocab = {str(t): i for i, t in enumerate(terms)}
    if kind == "char":
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, vocabulary=vocab)
    else:
        v = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                            token_pattern=r"(?u)\b\w+\b", vocabulary=vocab)
    v.idf_ = np.asarray(idf, dtype=np.float64)
    return v

def load_text_models():
    models = []
    for f in range(5):
        z = np.load(MODELS / f"text_fold{f}.npz", allow_pickle=False)
        models.append({"char": _vectorizer("char", z["char_terms"], z["char_idf"]),
                       "word": _vectorizer("word", z["word_terms"], z["word_idf"]),
                       "svm_coef": z["svm_coef"], "svm_b": z["svm_b"]})
    return models

def clean_report(text: str) -> str:
    """The regex step of the project's report scrub (the Qwen LLM step is not run in the demo)."""
    from report_filter import post_filter
    s = post_filter(text or "").strip()
    return s if s else " "

def predict_text(text_models, report: str):
    """Returns (SVM margins [12], text the models saw)."""
    from scipy.sparse import hstack
    model_text = clean_report(report)
    svm = np.zeros(12)
    for m in text_models:
        X = hstack([m["char"].transform([model_text]), m["word"].transform([model_text])]).tocsr()
        s = np.asarray(X @ m["svm_coef"].T.astype(np.float64) + m["svm_b"]).ravel()
        svm += s / len(text_models)
    return svm, model_text

# ---------------- image ----------------
def load_image_models():
    import torch, timm
    torch.set_grad_enabled(False)
    nets = []
    for f in range(5):
        net = timm.create_model("convnext_tiny", pretrained=False, in_chans=2 * N_SLICES, num_classes=12)
        sd = torch.load(MODELS / f"image_convnext_tiny_v8_fold{f}_fp16.pt", map_location="cpu")
        net.load_state_dict({k: v.float() for k, v in sd.items()})
        nets.append(net.eval())
    return nets

def predict_image(nets, vol: np.ndarray) -> np.ndarray:
    """vol: uint8 (24, 224, 224) = 12 sagittal then 12 coronal slices. Returns probabilities [12]."""
    import torch
    x = vol.astype(np.float32) / 255.0
    x = (x - x.mean()) / (x.std() + 1e-6)
    x = torch.from_numpy(np.ascontiguousarray(x))[None]
    p = np.zeros(12)
    with torch.no_grad():
        for net in nets:
            q = (torch.sigmoid(net(x)) + torch.sigmoid(net(torch.flip(x, [3])))) / 2
            p += q[0].numpy() / len(nets)
    return p

def _num(name: str) -> int:
    m = re.findall(r"\d+", Path(name).stem)
    return int(m[-1]) if m else 0

def volume_from_images(files: list[tuple[str, bytes]]) -> tuple[np.ndarray, str]:
    """Build the (24, 224, 224) input from 24 image files.
    Files with 'sag' / 'cor' in the name go to that plane (sorted by the number in the name);
    otherwise the first 12 (by name) are sagittal and the next 12 coronal."""
    from PIL import Image
    if len(files) != 2 * N_SLICES:
        raise ValueError(f"Need exactly 24 slice images (12 sagittal + 12 coronal); got {len(files)}.")
    sag = [f for f in files if "sag" in f[0].lower()]
    cor = [f for f in files if "cor" in f[0].lower()]
    if len(sag) == N_SLICES and len(cor) == N_SLICES:
        ordered = sorted(sag, key=lambda f: _num(f[0])) + sorted(cor, key=lambda f: _num(f[0]))
        note = "Planes taken from the file names (sagittal_*, coronal_*)."
    else:
        ordered = sorted(files, key=lambda f: f[0].lower())
        note = "File names do not say sagittal/coronal: the first 12 (by name) are used as sagittal, the next 12 as coronal."
    out = np.zeros((2 * N_SLICES, SIZE, SIZE), np.uint8)
    resized = False
    for i, (name, data) in enumerate(ordered):
        im = Image.open(io.BytesIO(data)).convert("L")
        if im.size != (SIZE, SIZE):
            im = im.resize((SIZE, SIZE), Image.BILINEAR); resized = True
        out[i] = np.asarray(im)
    if resized:
        note += " Some images were resized to 224x224."
    return out, note

def volume_from_npy(data: bytes) -> np.ndarray:
    a = np.load(io.BytesIO(data), allow_pickle=False)
    if a.shape != (2 * N_SLICES, SIZE, SIZE):
        raise ValueError(f"The .npy must have shape (24, 224, 224); got {a.shape}.")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return a

# ---------------- fusion ----------------
_REF = dict(np.load(MODELS / "oof_reference.npz"))   # sorted out-of-fold scores (image, svm) of the training studies

def pct_rank(model: str, scores: np.ndarray) -> np.ndarray:
    """Same formula as pct_ref in knee-fusion-eval (mid-rank percentile among the OOF scores)."""
    r = _REF[model]
    return np.array([(np.searchsorted(r[:, j], scores[j], "left") + np.searchsorted(r[:, j], scores[j], "right")) / (2 * len(r))
                     for j in range(12)])

def fuse(image_prob: np.ndarray, svm_score: np.ndarray) -> np.ndarray:
    return W_IMAGE * pct_rank("image", image_prob) + (1.0 - W_IMAGE) * pct_rank("svm", svm_score)

def decide(scores: np.ndarray) -> np.ndarray:
    return (scores >= THRESHOLDS).astype(int)

def run_fusion(image_prob: np.ndarray, svm_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = fuse(image_prob, svm_score)
    return scores, decide(scores)
