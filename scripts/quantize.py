#!/usr/bin/env python3
"""
Quantize a GGUF model to a lower-precision format.

This is the main entry point for the quantization workflow. It wraps
llama.cpp's ``llama-quantize`` tool with a convenient Python interface.

Usage:
    python scripts/quantize.py model.gguf Q4_K_M
    python scripts/quantize.py model.gguf Q4_K_M -o model-q4km.gguf --threads 8
    python scripts/quantize.py model.gguf IQ4_XS --imatrix imatrix.gguf
    python scripts/quantize.py --list-types
    python scripts/quantize.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the repo root without installing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.quantization.quantizer import Quantizer, QuantizeOptions, QUANT_TYPES
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def list_quant_types() -> None:
    """Print all available quantization types."""
    print("\nAvailable quantization types:\n")
    print(f"  {'Type':<12} {'Description'}")
    print(f"  {'----':<12} {'-----------'}")
    for name, desc in QUANT_TYPES.items():
        print(f"  {name:<12} {desc}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_model",
        nargs="?",
        help="Path to the input GGUF model file (FP16 or FP32).",
    )
    parser.add_argument(
        "quant_type",
        nargs="?",
        help="Quantization type (e.g. Q4_K_M, Q5_K_M, Q8_0). Use --list-types to see all.",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output model path. Auto-generated from input name and quant type if omitted.",
    )
    parser.add_argument(
        "--config",
        help="Path to a YAML configuration file.",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        help="Path to the llama.cpp build directory. Also reads LLAMA_CPP_DIR env var.",
    )
    parser.add_argument(
        "--threads", type=int, default=0,
        help="Number of threads for quantization (0 = auto-detect).",
    )
    parser.add_argument(
        "--imatrix",
        help="Path to an importance matrix file (.gguf).",
    )
    parser.add_argument(
        "--allow-requantize", action="store_true",
        help="Allow requantizing already-quantized tensors.",
    )
    parser.add_argument(
        "--pure", action="store_true",
        help="Disable k-quant mixtures; quantize all tensors uniformly.",
    )
    parser.add_argument(
        "--leave-output-tensor", action="store_true",
        help="Leave the output.weight tensor unquantized.",
    )
    parser.add_argument(
        "--keep-split", action="store_true",
        help="Preserve the shard structure of the input model.",
    )
    parser.add_argument(
        "--output-tensor-type",
        help="Override quantization type for the output tensor.",
    )
    parser.add_argument(
        "--token-embedding-type",
        help="Override quantization type for the token embeddings tensor.",
    )
    parser.add_argument(
        "--list-types", action="store_true",
        help="List all available quantization types and exit.",
    )
    args = parser.parse_args()

    if args.list_types:
        list_quant_types()
        return 0

    if not args.input_model or not args.quant_type:
        parser.print_help()
        print("\nError: input_model and quant_type are required (unless using --list-types).")
        return 1

    # Load config for defaults
    config = load_config(args.config)

    llama_cpp_dir = args.llama_cpp_dir or config.get("llama_cpp_dir")

    options = QuantizeOptions(
        allow_requantize=args.allow_requantize or config.get("allow_requantize", False),
        pure=args.pure or config.get("pure", False),
        leave_output_tensor=args.leave_output_tensor or config.get("leave_output_tensor", False),
        keep_split=args.keep_split or config.get("keep_split", False),
        output_tensor_type=args.output_tensor_type or config.get("output_tensor_type"),
        token_embedding_type=args.token_embedding_type or config.get("token_embedding_type"),
        imatrix_path=args.imatrix or config.get("imatrix_path"),
        threads=args.threads or config.get("threads", 0),
    )

    try:
        quantizer = Quantizer(llama_cpp_dir=llama_cpp_dir)
        result = quantizer.quantize(
            input_model=args.input_model,
            quant_type=args.quant_type,
            output_model=args.output,
            options=options,
        )
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return 1

    if result.success:
        size_str = ""
        if result.output_size_bytes:
            size_gb = result.output_size_bytes / (1024 ** 3)
            size_str = f" ({size_gb:.2f} GB)"
        time_str = ""
        if result.quantize_time_ms:
            time_str = f" in {result.quantize_time_ms:.0f} ms"

        logger.info("Success: %s%s%s", result.output_model, size_str, time_str)
        return 0
    else:
        logger.error("Quantization failed: %s", result.error_message)
        return 1


if __name__ == "__main__":
    sys.exit(main())
