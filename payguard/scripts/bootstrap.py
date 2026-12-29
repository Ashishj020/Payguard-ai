from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.logging_config import configure_logging
from backend.app.database.session import get_db
from backend.app.ml.trainer import run_training_pipeline
from backend.app.rag.rag_engine import get_rag_engine
from backend.app.services.bootstrap_service import run_full_bootstrap


def main() -> None:
    configure_logging("INFO")
    model_dir = PROJECT_ROOT / "models"
    if not (model_dir / "evaluation_report.json").exists():
        print("Training ML models first...")
        run_training_pipeline(PROJECT_ROOT / "data", model_dir, seed=42, regenerate_data=True)

    print("Building/loading RAG index...")
    rag = get_rag_engine()
    eval_res = rag.evaluate(k=4)
    print(f"RAG ready ({rag.backend_mode}): Recall@4={eval_res['recall_at_k']:.3f}, Precision@4={eval_res['precision_at_k']:.3f}, MRR={eval_res['mrr']:.3f}")

    print("Bootstrapping database, graph mirror, and sample investigations...")
    db_gen = get_db()
    db = next(db_gen)
    try:
        run_full_bootstrap(db, build_rag=False)
    finally:
        db.close()
    print("PayGuard AI bootstrap complete.")


if __name__ == "__main__":
    main()
