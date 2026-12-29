from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.logging_config import configure_logging
from backend.app.ml.trainer import run_training_pipeline


def main() -> None:
    configure_logging("INFO")
    data_dir = PROJECT_ROOT / "data"
    model_dir = PROJECT_ROOT / "models"
    report = run_training_pipeline(data_dir=data_dir, model_dir=model_dir, seed=42, regenerate_data=True)
    print("\n=== PayGuard AI Model Training Summary ===")
    print(f"Dataset: {report['dataset_summary']['n_transactions']} synthetic tx ({report['dataset_summary']['fraud_count']} fraud, {report['dataset_summary']['fraud_rate']*100:.2f}%)")
    print(f"Best model by PR-AUC: {report['best_model_by_pr_auc']}")
    for name, info in report["models"].items():
        m = info["metrics_optimal_threshold"]
        print(
            f"- {name:20s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"F1={m['f1']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
            f"thr={info['optimal_threshold']:.3f} | lat={info['inference_latency_ms']:.4f} ms/tx"
        )
    sm = report["smote_ablation"]
    print(
        f"- {'lr_smote (ablation)':20s} | PR-AUC={sm['pr_auc']:.4f} | ROC-AUC={sm['roc_auc']:.4f} | "
        f"F1={sm['f1']:.4f} | P={sm['precision']:.4f} | R={sm['recall']:.4f}"
    )


if __name__ == "__main__":
    main()
