#!/usr/bin/env python3
"""
Validate a quantized model by measuring quality degradation.

Runs perplexity evaluation or benchmark accuracy tests to verify that
a quantized model maintains acceptable quality compared to the original.

Usage:
    python scripts/validate.py model-Q4_K_M.gguf wikitext-2-raw/wiki.test.raw
    python scripts/validate.py model-Q4_K_M.gguf hellaswag_val_full.txt --eval-type hellaswag
    python scripts/validate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validation.evaluator import ModelEvaluator
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "model",
        help="Path to the quantized GGUF model.",
    )
    parser.add_argument(
        "dataset",
        help="Path to the evaluation dataset file.",
    )
    parser.add_argument(
        "--eval-type",
        choices=["perplexity", "hellaswag", "winogrande"],
        default="perplexity",
        help="Evaluation method (default: perplexity).",
    )
    parser.add_argument(
        "--config",
        help="Path to a YAML configuration file.",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        help="Path to the llama.cpp build directory.",
    )
    parser.add_argument(
        "--ctx-size", type=int, default=512,
        help="Context window size (default: 512).",
    )
    parser.add_argument(
        "--chunks", type=int, default=-1,
        help="Number of chunks to evaluate (-1 = all).",
    )
    parser.add_argument(
        "--threads", type=int, default=0,
        help="Number of threads (0 = auto-detect).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    llama_cpp_dir = args.llama_cpp_dir or config.get("llama_cpp_dir")

    try:
        evaluator = ModelEvaluator(llama_cpp_dir=llama_cpp_dir)
        result = evaluator.evaluate(
            model_path=args.model,
            dataset_path=args.dataset,
            eval_type=args.eval_type,
            ctx_size=args.ctx_size,
            chunks=args.chunks,
            threads=args.threads,
        )
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return 1

    if result.success:
        if result.perplexity is not None:
            logger.info("Perplexity: %.4f", result.perplexity)
        if result.accuracy is not None:
            logger.info("Accuracy: %.2f%%", result.accuracy)
        if result.perplexity is None and result.accuracy is None:
            logger.warning("Evaluation completed but no metrics were parsed from output.")
        return 0
    else:
        logger.error("Evaluation failed: %s", result.error_message)
        return 1


if __name__ == "__main__":
    sys.exit(main())
