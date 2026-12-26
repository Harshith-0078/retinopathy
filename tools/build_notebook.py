"""Build notebooks/01_baseline.ipynb.

The notebook carries a copy of src/ and configs/, so it is the only file to upload.
Never edit the notebook's code cells by hand: change src/ and run this again.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).parents[1]
OUT = ROOT / "notebooks" / "01_baseline.ipynb"

INTRO = """# Diabetic retinopathy screener: baseline

Trains a small, phone-sized model and scores it honestly. **Research prototype, not a diagnostic tool.**

**Before running on Kaggle**
1. *Add Input* → Competitions → **APTOS 2019 Blindness Detection** (accept its rules first).
2. Settings → Accelerator → **GPU T4 x2**, and Internet → **On**.
3. First look: run the cells one by one up to "Train".
4. Full run: **Save Version → Save & Run All**. It continues with the browser closed.

**If it stops at the time limit:** *Add Input* → your own notebook's output, then Save & Run All again. It continues where it stopped."""

SETTINGS = """# ---- The only cell you normally change ----
DATASET = "aptos"            # "aptos" first (small); "eyepacs" later (large)
CONFIG = "baseline"          # "baseline" or "main"
SHOW_FINAL_TEST = False      # Keep False while improving the model. Set True once, at the very end.
"""

SETUP = """import os, sys, urllib.request
from pathlib import Path

ON_COLAB = "google.colab" in sys.modules
SMOKE = os.environ.get("DRS_SMOKE") == "1"   # tiny automatic self-test, never set by hand

if SMOKE:
    INPUT, WORK = Path(os.environ["DRS_INPUT"]), Path(os.environ["DRS_WORK"])
elif ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = Path("/content/drive/MyDrive/dr-screener")
    import kagglehub
    if DATASET != "aptos":
        raise SystemExit("On Colab this notebook downloads APTOS only. Use Kaggle for EyePACS.")
    kagglehub.login()   # asks for your Kaggle API token
    INPUT = Path(kagglehub.competition_download("aptos2019-blindness-detection"))
else:
    INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
CACHE = WORK / "cache" if SMOKE else Path("/tmp/dr_cache")
CODE = Path("/tmp/dr_code") if not SMOKE else WORK / "code"
WORK.mkdir(parents=True, exist_ok=True)
for d in ("src/drscreen", "configs"):
    (CODE / d).mkdir(parents=True, exist_ok=True)
os.chdir(CODE)
sys.path.insert(0, str(CODE / "src"))

import torch
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("GPUs:", gpus or "NONE - switch the accelerator on before training")
if not SMOKE:
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=10)
    except OSError as e:
        raise SystemExit(f"No internet ({e}). Turn Internet on in the notebook settings.")
"""

LOAD = """import importlib.util, subprocess
if importlib.util.find_spec("timm") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from drscreen.audit import audit, summarise
from drscreen.config import Config
from drscreen.data import find_dataset
from drscreen.splits import make_split
from drscreen.train import evaluate, restore, train

extra = dict(pretrained=False, image_size=96, batch_size=16, epochs=2, workers=2) if SMOKE else {}
extra.setdefault("workers", os.cpu_count())
cfg = Config.load(f"configs/{CONFIG}.yaml", **extra)
RUN = WORK / "runs" / f"{cfg.name}_{DATASET}"
cfg"""

DATA = """table = find_dataset(INPUT, DATASET)
clean, dropped, pairs = audit(table, CACHE, size=round(cfg.image_size * 1.15), workers=os.cpu_count())
summarise(clean, dropped, pairs)
RUN.mkdir(parents=True, exist_ok=True)
dropped.drop(columns=["path"]).to_csv(RUN / "dropped_images.csv", index=False)"""

LOOK = """def show(paths, titles, cols=5):
    if not len(paths):
        return print("Nothing to show.")
    rows = -(-len(paths) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, p, t in zip(axes.flat, paths, titles):
        ax.imshow(Image.open(p)); ax.set_title(t, fontsize=10)
    plt.tight_layout(); plt.show()

sample = clean.sample(frac=1, random_state=0).groupby("grade").head(2).sort_values("grade", kind="stable")
show(sample["cached"].tolist(), [f"grade {g}" for g in sample["grade"]], cols=5)"""

PAIRS = """# The least similar pairs that were still called copies: if these are different eyes, tell Claude.
border = pairs.sort_values("similarity").head(5)
show([p for ab in zip(border["path_a"], border["path_b"]) for p in ab],
     [t for r in border.itertuples() for t in (f"A grade {r.grade_a}", f"B grade {r.grade_b} ({r.similarity:.3f})")], cols=2)
print(f"Largest group: {clean['group'].value_counts().iloc[0]} images")"""

SPLIT = """table = make_split(clean, cfg.seed)     # stops with an error if any patient is in two splits
table[["image_id", "source", "patient_id", "group", "grade", "split"]].to_csv(RUN / "split.csv", index=False)
print("Passed: no patient or near-copy appears in more than one split.")
pd.crosstab(table["split"], table["grade"], margins=True).loc[["train", "val", "test", "All"]]"""

TRAIN = """restore(INPUT, RUN)      # picks up earlier progress if you attached it
if not gpus and not SMOKE:
    raise SystemExit("No GPU. Settings -> Accelerator -> GPU T4 x2, then run again from the top.")
history = train(cfg, table, RUN)"""

CURVES = """fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
a.plot(history["epoch"], history["train_loss"], label="training")
a.plot(history["epoch"], history["val_loss"], label="validation")
a.set(title="Loss (lower is better)", xlabel="epoch"); a.legend()
b.plot(history["epoch"], history["val_kappa"], color="C2")
b.set(title="Validation kappa (higher is better)", xlabel="epoch")
plt.tight_layout(); plt.savefig(RUN / "curves.png", dpi=150); plt.show()"""

SCORE = """def print_report(report):
    s = report["scores"]
    print(f"{report['split'].upper()}: {report['images']} images, model from epoch {report['best_epoch']}")
    for key, label in [("kappa", "Kappa (0-4 grade)"), ("sensitivity", "Sensitivity (refer)"),
                       ("specificity", "Specificity (refer)"), ("auc", "AUC (refer)"), ("auc_pr", "AUC-PR (refer)")]:
        print(f"  {label:<22}{s[key]['value']:.3f}   95% range {s[key]['low']:.3f} to {s[key]['high']:.3f}")
    print("  For comparison, always answering 'healthy' has kappa 0 and sensitivity 0.")
    display(pd.DataFrame(report["confusion"], index=[f"true {i}" for i in range(5)],
                         columns=[f"said {i}" for i in range(5)]))

report, pred = evaluate(cfg, table, RUN, "val")
print_report(report)"""

MISTAKES = """# Worst mistakes: sick eyes the model was most sure were fine. The most useful pictures to look at.
pred["refer"] = pred[["p2", "p3", "p4"]].sum(axis=1)
missed = pred[(pred["grade"] >= 2) & (pred["refer"] < report["threshold"])].nsmallest(10, "refer")
show(missed["cached"].tolist(), [f"true grade {g}, score {r:.2f}" for g, r in zip(missed["grade"], missed["refer"])])"""

FINAL = """if SHOW_FINAL_TEST:
    print_report(evaluate(cfg, table, RUN, "test")[0])
else:
    print("Test set still locked. Checking it repeatedly while improving the model would make its score too optimistic.")"""


def source_cells():
    files = sorted((ROOT / "src" / "drscreen").glob("*.py")) + sorted((ROOT / "configs").glob("*.yaml"))
    for f in files:
        yield new_code_cell(f"%%writefile {f.relative_to(ROOT).as_posix()}\n{f.read_text(encoding='utf-8')}")


def build():
    md, code = new_markdown_cell, new_code_cell
    cells = [
        md(INTRO), md("## 1. Settings"), code(SETTINGS), code(SETUP),
        md("## 2. Project code\nCopied from the repository. No need to read or change it here."), *source_cells(),
        code(LOAD),
        md("## 3. Check the data\nFinds broken, black and copied images. Takes several minutes."), code(DATA),
        code(LOOK), code(PAIRS),
        md("## 4. Split by patient"), code(SPLIT),
        md("## 5. Train"), code(TRAIN), code(CURVES),
        md("## 6. Score on validation images\n**Sensitivity** is the share of eyes needing a doctor that were flagged. "
           "**Specificity** is the share of other eyes correctly left alone. The flagging threshold is chosen on "
           "these same images, so sensitivity here lands near its target by design."),
        code(SCORE), code(MISTAKES),
        md("## 7. Final test (locked)"), code(FINAL),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    return new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU"})


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    nbformat.write(build(), OUT)
    print(f"Wrote {OUT}")
