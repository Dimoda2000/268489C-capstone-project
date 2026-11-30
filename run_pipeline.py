"""End-to-end reproducible pipeline.

    python run_pipeline.py            # uses cached raw downloads if present
    python run_pipeline.py --refresh  # re-download JMP + WDI and rebuild everything
"""
import argparse
import time

from src import config as C
from src import explain, predict, train
from src.data_loader import load_jmp, load_wdi
from src.preprocessing import build_panel
from src.target import build_dataset, class_distribution


def main(refresh: bool):
    t0 = time.time()
    print("[1/6] Acquire data (JMP 2025 world file, World Bank WDI)")
    load_jmp(force=refresh)
    load_wdi(force=refresh)
    print("[2/6] Integrate, quality checks, causal forward-fill")
    build_panel(force=True)
    print("[3/6] Features + labels")
    ds = build_dataset(force=True)
    class_distribution(ds).to_csv(C.REPORTS_DIR / "class_distribution.csv", index=False)
    print("[4/6] Train, evaluate, ablation, robustness, extension")
    train.main()
    print("[5/6] Predict 2024 -> 2030 outlook")
    predict.main()
    print("[6/6] Explainability (SHAP, LR coefficients, LIME)")
    explain.main()
    print(f"Finished in {(time.time() - t0) / 60:.1f} min. Launch the app with:  streamlit run app/app.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download raw data")
    main(ap.parse_args().refresh)
