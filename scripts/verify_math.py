"""Run the Poisson-diffusion self-checks (no dataset, no GPU needed; ~1-2 min on CPU)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.verification import run_all_checks

if __name__ == "__main__":
    res = run_all_checks("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["all_pass"] else 1)
