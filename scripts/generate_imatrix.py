#!/usr/bin/env python3
"""
Generate an importance matrix for improved quantization quality.

The importance matrix captures which weights are most critical for model
quality by running inference on a calibration dataset. This is essential
for sub-4-bit quantization types (IQ1_*, IQ2_*, Q2_K_S) and recommended
for all IQ-series formats.

Usage:
    python scripts/generate_imatrix.py model.gguf calibration.txt
    python scripts/generate_imatrix.py model.gguf calibration.txt -o imatrix.gguf --chunks 100
    python scripts/generate_imatrix.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.imatrix.generator import IMatrixGenerator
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
        help="Path to the GGUF model to generate the importance matrix for.",
    )
    parser.add_argument(
        "calibration_file",
        help="Path to a plain-text file with calibration data.",
    )
    parser.add_argument(
        "-o", "--output", default="imatrix.gguf",
        help="Output path for the importance matrix (default: imatrix.gguf).",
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
        "--chunks", type=int, default=-1,
        help="Number of data chunks to process (-1 = all).",
    )
    parser.add_argument(
        "--ctx-size", type=int, default=512,
        help="Context window size (default: 512).",
    )
    parser.add_argument(
        "--threads", type=int, default=0,
        help="Number of threads (0 = auto-detect).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    llama_cpp_dir = args.llama_cpp_dir or config.get("llama_cpp_dir")

    try:
        generator = IMatrixGenerator(llama_cpp_dir=llama_cpp_dir)
        result = generator.generate(
            model_path=args.model,
            calibration_file=args.calibration_file,
            output_path=args.output,
            chunks=args.chunks,
            ctx_size=args.ctx_size,
            threads=args.threads,
        )
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 1

    if result.success:
        logger.info("Importance matrix saved to %s", result.output_path)
        return 0
    else:
        logger.error("Failed: %s", result.error_message)
        return 1


if __name__ == "__main__":
    sys.exit(main())
