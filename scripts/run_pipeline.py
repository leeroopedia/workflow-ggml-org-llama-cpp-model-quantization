#!/usr/bin/env python3
"""
Run the full model quantization pipeline.

Orchestrates the complete workflow:
  1. (Optional) Generate an importance matrix from a calibration dataset
  2. Quantize the GGUF model to the chosen format
  3. (Optional) Validate the quantized model with perplexity evaluation

Usage:
    # Basic quantization
    python scripts/run_pipeline.py model-f16.gguf Q4_K_M

    # Full pipeline with importance matrix and validation
    python scripts/run_pipeline.py model-f16.gguf IQ4_XS \\
        --calibration-file calibration.txt \\
        --validation-dataset wikitext-2-raw/wiki.test.raw

    # Using a config file
    python scripts/run_pipeline.py --config config/default.yaml

    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.imatrix.generator import IMatrixGenerator
from src.quantization.quantizer import Quantizer, QuantizeOptions, IMATRIX_REQUIRED_TYPES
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
        "input_model",
        nargs="?",
        help="Path to the input GGUF model (FP16/FP32).",
    )
    parser.add_argument(
        "quant_type",
        nargs="?",
        help="Quantization type (e.g. Q4_K_M).",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output quantized model path.",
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
        "--threads", type=int, default=0,
        help="Number of threads (0 = auto).",
    )

    # Importance matrix options
    imatrix_group = parser.add_argument_group("importance matrix")
    imatrix_group.add_argument(
        "--calibration-file",
        help="Calibration text file for importance matrix generation.",
    )
    imatrix_group.add_argument(
        "--imatrix",
        help="Path to a pre-computed importance matrix file.",
    )
    imatrix_group.add_argument(
        "--imatrix-output", default="imatrix.gguf",
        help="Output path for generated importance matrix.",
    )
    imatrix_group.add_argument(
        "--imatrix-chunks", type=int, default=-1,
        help="Chunks for importance matrix generation.",
    )

    # Quantization options
    quant_group = parser.add_argument_group("quantization")
    quant_group.add_argument("--allow-requantize", action="store_true")
    quant_group.add_argument("--pure", action="store_true")
    quant_group.add_argument("--leave-output-tensor", action="store_true")
    quant_group.add_argument("--keep-split", action="store_true")
    quant_group.add_argument("--output-tensor-type")
    quant_group.add_argument("--token-embedding-type")

    # Validation options
    val_group = parser.add_argument_group("validation")
    val_group.add_argument(
        "--validation-dataset",
        help="Dataset file for post-quantization validation.",
    )
    val_group.add_argument(
        "--eval-type",
        choices=["perplexity", "hellaswag", "winogrande"],
        default="perplexity",
    )
    val_group.add_argument(
        "--validation-ctx-size", type=int, default=512,
    )

    args = parser.parse_args()

    config = load_config(args.config)

    input_model = args.input_model or config.get("input_model")
    quant_type = args.quant_type or config.get("quant_type", "Q4_K_M")

    if not input_model:
        parser.print_help()
        print("\nError: input_model is required.")
        return 1

    llama_cpp_dir = args.llama_cpp_dir or config.get("llama_cpp_dir")
    threads = args.threads or config.get("threads", 0)

    # ------------------------------------------------------------------
    # Step 1: Importance matrix generation (if needed)
    # ------------------------------------------------------------------
    imatrix_path = args.imatrix or config.get("imatrix_path")
    calibration_file = args.calibration_file or config.get("imatrix_calibration_file")
    generate_imatrix = config.get("generate_imatrix", False)

    if calibration_file or (generate_imatrix and not imatrix_path):
        if not calibration_file:
            logger.error("Calibration file required for importance matrix generation.")
            return 1

        logger.info("=" * 60)
        logger.info("Step 1: Generating importance matrix")
        logger.info("=" * 60)

        try:
            generator = IMatrixGenerator(llama_cpp_dir=llama_cpp_dir)
        except FileNotFoundError as e:
            logger.error("%s", e)
            return 1

        imatrix_output = args.imatrix_output or config.get("imatrix_output", "imatrix.gguf")
        imatrix_result = generator.generate(
            model_path=input_model,
            calibration_file=calibration_file,
            output_path=imatrix_output,
            chunks=args.imatrix_chunks,
            threads=threads,
        )

        if not imatrix_result.success:
            logger.error("Importance matrix generation failed: %s", imatrix_result.error_message)
            return 1

        imatrix_path = imatrix_result.output_path
        logger.info("Importance matrix saved to %s", imatrix_path)
    elif quant_type.upper() in IMATRIX_REQUIRED_TYPES and not imatrix_path:
        logger.error(
            "Quantization type %s requires an importance matrix. "
            "Provide --imatrix or --calibration-file.",
            quant_type,
        )
        return 1

    # ------------------------------------------------------------------
    # Step 2: Quantization
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 2: Quantizing model to %s", quant_type)
    logger.info("=" * 60)

    options = QuantizeOptions(
        allow_requantize=args.allow_requantize or config.get("allow_requantize", False),
        pure=args.pure or config.get("pure", False),
        leave_output_tensor=args.leave_output_tensor or config.get("leave_output_tensor", False),
        keep_split=args.keep_split or config.get("keep_split", False),
        output_tensor_type=args.output_tensor_type or config.get("output_tensor_type"),
        token_embedding_type=args.token_embedding_type or config.get("token_embedding_type"),
        imatrix_path=imatrix_path,
        threads=threads,
    )

    try:
        quantizer = Quantizer(llama_cpp_dir=llama_cpp_dir)
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 1

    quant_result = quantizer.quantize(
        input_model=input_model,
        quant_type=quant_type,
        output_model=args.output or config.get("output_model"),
        options=options,
    )

    if not quant_result.success:
        logger.error("Quantization failed: %s", quant_result.error_message)
        return 1

    size_str = ""
    if quant_result.output_size_bytes:
        size_gb = quant_result.output_size_bytes / (1024 ** 3)
        size_str = f" ({size_gb:.2f} GB)"
    logger.info("Quantized model: %s%s", quant_result.output_model, size_str)

    # ------------------------------------------------------------------
    # Step 3: Validation (if dataset provided)
    # ------------------------------------------------------------------
    validation_dataset = args.validation_dataset or config.get("validation_dataset")
    should_validate = config.get("validate", False) or validation_dataset

    if should_validate and validation_dataset:
        logger.info("=" * 60)
        logger.info("Step 3: Validating quantized model")
        logger.info("=" * 60)

        try:
            evaluator = ModelEvaluator(llama_cpp_dir=llama_cpp_dir)
        except FileNotFoundError as e:
            logger.warning("Skipping validation: %s", e)
            return 0

        eval_result = evaluator.evaluate(
            model_path=quant_result.output_model,
            dataset_path=validation_dataset,
            eval_type=args.eval_type,
            ctx_size=args.validation_ctx_size,
            threads=threads,
        )

        if eval_result.success:
            if eval_result.perplexity is not None:
                logger.info("Perplexity: %.4f", eval_result.perplexity)
            if eval_result.accuracy is not None:
                logger.info("Accuracy: %.2f%%", eval_result.accuracy)
        else:
            logger.warning("Validation failed: %s", eval_result.error_message)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("  Input:  %s", input_model)
    logger.info("  Output: %s%s", quant_result.output_model, size_str)
    logger.info("  Type:   %s", quant_result.quant_type)
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
