"""Core quantization logic wrapping the llama-quantize binary.

This module drives the ``llama-quantize`` CLI tool, which converts GGUF model
files from high-precision formats (FP32 / FP16 / BF16) to lower-bit-width
quantized representations.

Reference: tools/quantize/quantize.cpp in the llama.cpp repository.
"""

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from src.utils.binary_finder import find_binary

logger = logging.getLogger(__name__)

# All quantization types supported by llama-quantize, ordered by bits-per-weight.
QUANT_TYPES: dict[str, str] = {
    "IQ1_S":    "1.56 bpw quantization",
    "IQ1_M":    "1.75 bpw quantization",
    "TQ1_0":    "1.69 bpw ternarization",
    "TQ2_0":    "2.06 bpw ternarization",
    "IQ2_XXS":  "2.06 bpw quantization",
    "IQ2_XS":   "2.31 bpw quantization",
    "IQ2_S":    "2.50 bpw quantization",
    "IQ2_M":    "2.70 bpw quantization",
    "Q2_K":     "~2.96G, +3.52 ppl @ Llama-3-8B",
    "Q2_K_S":   "~2.96G, +3.18 ppl @ Llama-3-8B",
    "IQ3_XXS":  "3.06 bpw quantization",
    "IQ3_XS":   "3.30 bpw quantization",
    "IQ3_S":    "3.44 bpw quantization",
    "IQ3_M":    "3.66 bpw quantization mix",
    "Q3_K_S":   "~3.41G, +1.63 ppl @ Llama-3-8B",
    "Q3_K_M":   "~3.74G, +0.66 ppl @ Llama-3-8B",
    "Q3_K_L":   "~4.03G, +0.56 ppl @ Llama-3-8B",
    "IQ4_NL":   "4.50 bpw non-linear quantization",
    "IQ4_XS":   "4.25 bpw non-linear quantization",
    "Q4_0":     "~4.34G, +0.47 ppl @ Llama-3-8B",
    "Q4_1":     "~4.78G, +0.45 ppl @ Llama-3-8B",
    "Q4_K_S":   "~4.37G, +0.27 ppl @ Llama-3-8B",
    "Q4_K_M":   "~4.58G, +0.18 ppl @ Llama-3-8B (recommended)",
    "Q5_0":     "~5.21G, +0.13 ppl @ Llama-3-8B",
    "Q5_1":     "~5.65G, +0.11 ppl @ Llama-3-8B",
    "Q5_K_S":   "~5.21G, +0.10 ppl @ Llama-3-8B",
    "Q5_K_M":   "~5.33G, +0.06 ppl @ Llama-3-8B",
    "Q6_K":     "~6.14G, +0.02 ppl @ Llama-3-8B",
    "Q8_0":     "~7.96G, +0.00 ppl @ Llama-3-8B",
    "F16":      "~14.00G, half-precision (no quality loss)",
    "BF16":     "~14.00G, bfloat16 (no quality loss)",
    "F32":      "~26.00G, full precision",
    "COPY":     "only copy tensors, no quantizing",
}

# Types that require an importance matrix.
IMATRIX_REQUIRED_TYPES = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K_S"}


@dataclass
class QuantizeOptions:
    """Options controlling the quantization process.

    Maps directly to the CLI flags of ``llama-quantize``.
    """

    allow_requantize: bool = False
    pure: bool = False
    leave_output_tensor: bool = False
    keep_split: bool = False
    output_tensor_type: str | None = None
    token_embedding_type: str | None = None
    imatrix_path: str | None = None
    threads: int = 0

    def to_cli_args(self) -> list[str]:
        """Convert options to CLI arguments for llama-quantize."""
        args: list[str] = []
        if self.allow_requantize:
            args.append("--allow-requantize")
        if self.pure:
            args.append("--pure")
        if self.leave_output_tensor:
            args.append("--leave-output-tensor")
        if self.keep_split:
            args.append("--keep-split")
        if self.output_tensor_type:
            args.extend(["--output-tensor-type", self.output_tensor_type])
        if self.token_embedding_type:
            args.extend(["--token-embedding-type", self.token_embedding_type])
        if self.imatrix_path:
            args.extend(["--imatrix", self.imatrix_path])
        return args


@dataclass
class QuantizeResult:
    """Result of a quantization run."""

    input_model: str
    output_model: str
    quant_type: str
    success: bool
    quantize_time_ms: float | None = None
    output_size_bytes: int | None = None
    error_message: str | None = None


class Quantizer:
    """Orchestrates model quantization using llama-quantize.

    Args:
        llama_cpp_dir: Path to the llama.cpp build directory.
    """

    def __init__(self, llama_cpp_dir: str | None = None) -> None:
        self.llama_cpp_dir = llama_cpp_dir
        self._binary = find_binary("quantize", llama_cpp_dir)
        logger.info("Using llama-quantize at %s", self._binary)

    def quantize(
        self,
        input_model: str,
        quant_type: str,
        output_model: str | None = None,
        options: QuantizeOptions | None = None,
    ) -> QuantizeResult:
        """Quantize a GGUF model file.

        Args:
            input_model: Path to the input GGUF model (FP16/FP32).
            quant_type: Quantization type string (e.g. ``Q4_K_M``).
            output_model: Path for the output file. Auto-generated if None.
            options: Additional quantization options.

        Returns:
            QuantizeResult with details of the operation.

        Raises:
            FileNotFoundError: If the input model does not exist.
            ValueError: If the quantization type is unknown or an importance
                matrix is required but not provided.
        """
        input_path = Path(input_model)
        if not input_path.exists():
            raise FileNotFoundError(f"Input model not found: {input_model}")

        quant_upper = quant_type.upper()
        if quant_upper not in QUANT_TYPES:
            raise ValueError(
                f"Unknown quantization type: {quant_type}. "
                f"Available types: {', '.join(sorted(QUANT_TYPES.keys()))}"
            )

        if options is None:
            options = QuantizeOptions()

        if quant_upper in IMATRIX_REQUIRED_TYPES and not options.imatrix_path:
            raise ValueError(
                f"Quantization type {quant_upper} requires an importance matrix. "
                f"Provide one via --imatrix or generate one with the imatrix step."
            )

        if output_model is None:
            output_model = str(
                input_path.parent / f"{input_path.stem}-{quant_upper}.gguf"
            )

        cmd = [str(self._binary)]
        cmd.extend(options.to_cli_args())
        cmd.extend([input_model, output_model, quant_upper])
        if options.threads > 0:
            cmd.append(str(options.threads))

        logger.info("Running: %s", " ".join(cmd))

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )

            if result.returncode != 0:
                logger.error("Quantization failed:\n%s", result.stderr)
                return QuantizeResult(
                    input_model=input_model,
                    output_model=output_model,
                    quant_type=quant_upper,
                    success=False,
                    error_message=result.stderr.strip(),
                )

            # Parse timing from output
            quantize_time: float | None = None
            for line in result.stdout.splitlines():
                if "quantize time" in line:
                    try:
                        quantize_time = float(line.split("=")[1].strip().split()[0])
                    except (IndexError, ValueError):
                        pass

            output_path = Path(output_model)
            output_size = output_path.stat().st_size if output_path.exists() else None

            logger.info(
                "Quantization complete: %s -> %s (%s)",
                input_model,
                output_model,
                quant_upper,
            )

            return QuantizeResult(
                input_model=input_model,
                output_model=output_model,
                quant_type=quant_upper,
                success=True,
                quantize_time_ms=quantize_time,
                output_size_bytes=output_size,
            )

        except OSError as e:
            return QuantizeResult(
                input_model=input_model,
                output_model=output_model,
                quant_type=quant_upper,
                success=False,
                error_message=str(e),
            )
