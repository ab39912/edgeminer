"""
Embed every nuScenes keyframe with the trained dual encoder and build the FAISS index.

    python scripts/build_index.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import add_config_args, load_config  # noqa: E402
from src.retrieval.embedding_extractor import extract_embeddings  # noqa: E402
from src.retrieval.faiss_index import EdgeMinerIndex  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    d, paths = cfg["data"], cfg["paths"]

    extract_embeddings(
        checkpoint_path=str(Path(paths["checkpoint_dir"]) / "best.pt"),
        dataroot=d["dataroot"],
        output_path=paths["embeddings"],
        version=d["version"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
    )
    start = time.perf_counter()
    index = EdgeMinerIndex.from_embeddings_file(paths["embeddings"])
    print(f"Index built in {time.perf_counter() - start:.2f}s")
    index.save(paths["index_dir"])


if __name__ == "__main__":
    main()
