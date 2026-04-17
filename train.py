from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mfha.trainer import run_training
from mfha.utils import load_json, save_json, sha256_of_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the hierarchical attention MFHA reference model.")
    parser.add_argument(
        "--config",
        default="configs/synthetic_experiment.json",
        help="Path to a JSON config file.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    config_path = repo_root / args.config
    config = load_json(config_path)
    results = run_training(config, repo_root)

    manifest = {
        "config_path": str(config_path.relative_to(repo_root)),
        "config_sha256": sha256_of_file(config_path),
        "dataset_sizes": results["dataset_sizes"],
        "summary": results["summary"],
    }
    save_json(repo_root / config["output_dir"] / "run_manifest.json", manifest)

    summary = results["summary"]
    print(f"Epochs: {summary['epochs_ran']}")
    print(f"Best val loss: {summary['best_val_loss']:.4f}")
    print(f"Test loss: {summary['final_test_loss']:.4f}")
    print(f"Test accuracy: {summary['final_test_accuracy']:.4f}")


if __name__ == "__main__":
    main()

