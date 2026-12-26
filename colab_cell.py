# ============== FULL PROJECT — ONE CELL, T4 GPU, RESUMABLE, EVERYTHING SAVED TO DRIVE ==============
# 1) Runtime > Change runtime type > T4 GPU     2) run this cell
# After ANY disconnect: open a new runtime and run THIS SAME CELL again -> continues from the last
# saved epoch (finished jobs are skipped). Nothing else to do.
# ================================================================================================
SMOKE = False   # True = 1-2 min synthetic self-test first (no downloads; numbers are NOT meaningful)
ZIP   = "/content/drive/MyDrive/spiking-denoising.zip"   # project zip uploaded to Google Drive
OUT   = "/content/drive/MyDrive/spiking_final"           # EVERYTHING is saved here (persistent)

import os, time, torch
assert torch.cuda.is_available() or SMOKE, "No GPU -> Runtime > Change runtime type > T4 GPU, then re-run"
from google.colab import drive
drive.mount('/content/drive')

if not os.path.exists("/content/spiking-denoising/run_all.py"):
    get_ipython().system(f'unzip -q -o "{ZIP}" -d /content')
os.chdir("/content/spiking-denoising")
get_ipython().system("pip install -q -r requirements.txt")

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (smoke mode)")
out = "/tmp/spiking_smoke_out" if SMOKE else OUT
os.makedirs(f"{OUT}/logs", exist_ok=True)
log = f"{OUT}/logs/run_{time.strftime('%Y%m%d_%H%M%S')}.log"
flags = "--smoke" if SMOKE else f'--out "{OUT}"'

# console output is mirrored to Drive too (full training log, ETA, results)
get_ipython().system(f'python -u run_all.py {flags} 2>&1 | tee -a "{log}"')

# show the key figures inline (they are already saved as PNG files in OUT/figures)
from IPython.display import Image, display
for name in ("loss_curves.png", "summary_bars.png", "audio_examples.png", "image_samples.png"):
    p = f"{out}/figures/{name}"
    if os.path.exists(p):
        print(name); display(Image(p))
print("\nSaved under:", out, "\n  results/SUMMARY.md  results/loss_history_all.csv  figures/  models/  logs/")
