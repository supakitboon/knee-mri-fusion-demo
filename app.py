"""IS755 knee MRI demo: one study (24 MRI slices + report) -> fusion model predictions.
Run:  streamlit run app.py
"""
import json
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find knee_models.py next to this file
import knee_models as km

HERE = Path(__file__).resolve().parent
INPUT = HERE / "input"
L = km.LABELS

st.set_page_config(page_title="IS755 Knee MRI demo", layout="wide")

@st.cache_resource(show_spinner="Loading the fusion model...")
def load_models():
    return km.load_image_models(), km.load_text_models()

st.title("Knee MRI finding detection (IS755)")
st.write("Give one knee study (24 MRI slices + the radiology report). The app predicts 12 findings with the "
         "**fusion model** (image + text).")

with st.sidebar:
    st.header("Settings")
    source = st.radio("Study", ["Demo study (input folder)", "Upload my own study"])
    w = km.W_IMAGE
    st.caption(f"Fusion = {w:.2f} x image rank + {1 - w:.2f} x text rank. The weight {w:.2f} and every yes/no cutoff were "
               "chosen on out-of-fold training predictions; the 58 gold test studies were not used.")
    with st.expander("Model details"):
        for k, v in km.CFG["sources"].items():
            st.markdown(f"**{k}**: {v}")

vol, report, truth, note = None, "", None, ""
if source.startswith("Demo"):
    studies = sorted(p for p in INPUT.iterdir() if p.is_dir() and (p / "images").is_dir()) if INPUT.exists() else []
    if not studies:
        st.error(f"No study found in {INPUT}"); st.stop()
    d = studies[0]
    st.caption(f"Demo study: `{d.name}`")
    files = [(p.name, p.read_bytes()) for p in sorted((d / "images").iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    try:
        vol, note = km.volume_from_images(files)
    except ValueError as e:
        st.error(str(e)); st.stop()
    rep_file = d / "report_scrubbed.txt" if (d / "report_scrubbed.txt").exists() else d / "report.txt"
    report = rep_file.read_text(encoding="utf-8")
    with st.expander("Scrubbed report (what the model reads)" if rep_file.name == "report_scrubbed.txt" else "Report"):
        st.text(report)
    if (d / "labels.json").exists():
        truth = json.loads((d / "labels.json").read_text())["true_labels"]
else:
    c1, c2 = st.columns(2)
    with c1:
        up = st.file_uploader("MRI slices: 24 images (12 sagittal + 12 coronal, PNG/JPG) or one .npy of shape (24, 224, 224)",
                              type=["png", "jpg", "jpeg", "npy"], accept_multiple_files=True)
    with c2:
        txt = st.file_uploader("Report as .txt (optional)", type=["txt"])
        report = st.text_area("...or type / paste the report", txt.getvalue().decode("utf-8", "replace") if txt else "", height=200)
    if up:
        try:
            npy = [f for f in up if f.name.lower().endswith(".npy")]
            if npy:
                vol, note = km.volume_from_npy(npy[0].getvalue()), "Loaded from .npy."
            else:
                vol, note = km.volume_from_images([(f.name, f.getvalue()) for f in up])
        except ValueError as e:
            st.error(str(e))
    st.info("Images should be prepared like the project's cache: 12 slices from the middle of the sagittal series and 12 from the "
            "coronal series, each clipped to the 1st-99th intensity percentile, 224x224, right knees flipped. "
            "Raw DICOM files are not read by this app.")

if vol is not None:
    with st.expander("MRI slices used by the model", expanded=False):
        st.caption(note)
        st.write("Sagittal"); st.image([vol[i] for i in range(12)], width=110)
        st.write("Coronal"); st.image([vol[i] for i in range(12, 24)], width=110)

ready = vol is not None and report.strip() != ""
if not ready:
    st.warning("Add the 24 MRI slices and the report text to run the model.")
if not st.button("Run model", type="primary", disabled=not ready):
    st.stop()

with st.status("Running the fusion model...", expanded=True) as status:
    bar = st.progress(0, text="Loading model weights...")
    nets, text_models = load_models()
    bar.progress(25, text="Image model: reading the 24 MRI slices...")
    img_p = km.predict_image(nets, vol)
    bar.progress(60, text="Text model: reading the report...")
    svm_s, _ = km.predict_text(text_models, report)
    bar.progress(85, text="Fusing image and text scores...")
    scores, pred = km.run_fusion(img_p, svm_s)
    bar.progress(100, text="Done")
    status.update(label="Fusion model finished", state="complete", expanded=False)

st.header("Fusion result")
yes = [l for l, v in zip(L, pred) if v]
st.subheader("Predicted findings: " + (", ".join(yes) if yes else "none"))
if truth is not None:
    ok = sum(truth[l] == v for l, v in zip(L, pred))
    st.write(f"Agreement with the expert labels: **{ok} / 12** findings. "
             f"True findings: {', '.join(l for l in L if truth[l]) or 'none'}.")

rows = {"Finding": L, "Fusion score (0-1)": [f"{v:.3f}" for v in scores],
        "Cutoff": [f"{v:.3f}" for v in km.THRESHOLDS],
        "Prediction": ["YES" if v else "no" for v in pred]}
if truth is not None:
    rows["True label"] = ["YES" if truth[l] else "no" for l in L]
    rows["Correct"] = ["✓" if truth[l] == v else "✗" for l, v in zip(L, pred)]
df = pd.DataFrame(rows)
style = df.style.apply(lambda col: ["font-weight: bold; color: #b00020" if v == "YES" else "" for v in col],
                       subset=[c for c in ("Prediction", "True label") if c in df.columns])
st.dataframe(style, hide_index=True, width="stretch")
st.caption("Fusion score = weighted average of where this study's image and text scores rank among about 4,300 training "
           "studies (0 = lowest, 1 = highest). It is a ranking score, not a calibrated probability. YES when score >= cutoff.")
