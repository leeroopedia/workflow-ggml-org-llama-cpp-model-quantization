"""Post-quantization model quality evaluation using llama-perplexity.

Supports three evaluation methods:
- **Perplexity**: Measures language modeling quality on WikiText-2.
  Lower perplexity = better quality.
- **HellaSwag**: Multiple-choice commonsense reasoning benchmark.
  Higher accuracy = better quality.
- **WinoGrande**: Coreference resolution benchmark.
  Higher accuracy = better quality.

Reference: tools/perplexity/perplexity.cpp
"""

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.utils.binary_finder import find_binary

logger = logging.getLogger(__name__)


@dataclass
class PerplexityResult:
    """Result of a perplexity evaluation."""

    model_path: str
    dataset_path: str
    eval_type: str
    success: bool
    perplexity: float | None = None
    accuracy: float | None = None
    error_message: str | None = None


class ModelEvaluator:
    """Evaluates quantized model quality using standard benchmarks.

    Args:
        llama_cpp_dir: Path to the llama.cpp build directory.
    """

    def __init__(self, llama_cpp_dir: str | None = None) -> None:
        self.llama_cpp_dir = llama_cpp_dir
        self._binary = find_binary("perplexity", llama_cpp_dir)
        logger.info("Using llama-perplexity at %s", self._binary)

    def evaluate(
        self,
        model_path: str,
        dataset_path: str,
        eval_type: str = "perplexity",
        ctx_size: int = 512,
        chunks: int = -1,
        threads: int = 0,
    ) -> PerplexityResult:
        """Evaluate a quantized model against a benchmark dataset.

        Args:
            model_path: Path to the quantized GGUF model.
            dataset_path: Path to the evaluation dataset file.
            eval_type: One of ``perplexity``, ``hellaswag``, ``winogrande``.
            ctx_size: Context window size for evaluation.
            chunks: Number of chunks to evaluate (-1 for all).
            threads: Number of threads (0 = auto).

        Returns:
            PerplexityResult with the evaluation metrics.

        Raises:
            FileNotFoundError: If the model or dataset file is missing.
            ValueError: If eval_type is not recognized.
        """
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        valid_types = {"perplexity", "hellaswag", "winogrande"}
        if eval_type not in valid_types:
            raise ValueError(f"Unknown eval type: {eval_type}. Choose from {valid_types}")

        cmd = [
            str(self._binary),
            "-m", model_path,
            "-f", dataset_path,
            "--ctx-size", str(ctx_size),
        ]

        if eval_type == "hellaswag":
            cmd.append("--hellaswag")
        elif eval_type == "winogrande":
            cmd.append("--winogrande")

        if chunks > 0:
            cmd.extend(["--chunks", str(chunks)])
        if threads > 0:
            cmd.extend(["--threads", str(threads)])

        logger.info("Running evaluation: %s", " ".join(cmd))

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )

            combined_output = result.stdout + "\n" + result.stderr

            if result.returncode != 0:
                logger.error("Evaluation failed:\n%s", result.stderr)
                return PerplexityResult(
                    model_path=model_path,
                    dataset_path=dataset_path,
                    eval_type=eval_type,
                    success=False,
                    error_message=result.stderr.strip(),
                )

            return self._parse_result(
                model_path, dataset_path, eval_type, combined_output
            )

        except OSError as e:
            return PerplexityResult(
                model_path=model_path,
                dataset_path=dataset_path,
                eval_type=eval_type,
                success=False,
                error_message=str(e),
            )

    def _parse_result(
        self,
        model_path: str,
        dataset_path: str,
        eval_type: str,
        output: str,
    ) -> PerplexityResult:
        """Parse evaluation output to extract metrics."""
        perplexity = None
        accuracy = None

        if eval_type == "perplexity":
            # Match patterns like: "Final estimate: PPL = 5.1234 +/- 0.012"
            match = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", output)
            if not match:
                # Also try: "[123]5.1234,..." (progressive output)
                matches = re.findall(r"PPL\s*=\s*([\d.]+)", output)
                if matches:
                    perplexity = float(matches[-1])
            else:
                perplexity = float(match.group(1))

        elif eval_type == "hellaswag":
            # Match: "hellaswag_score: 76.42%"
            match = re.search(r"hellaswag[_ ]score[:\s]+([\d.]+)%", output, re.IGNORECASE)
            if not match:
                match = re.search(r"accuracy[:\s]+([\d.]+)%", output, re.IGNORECASE)
            if match:
                accuracy = float(match.group(1))

        elif eval_type == "winogrande":
            match = re.search(r"score[:\s]+([\d.]+)%", output, re.IGNORECASE)
            if match:
                accuracy = float(match.group(1))

        return PerplexityResult(
            model_path=model_path,
            dataset_path=dataset_path,
            eval_type=eval_type,
            success=True,
            perplexity=perplexity,
            accuracy=accuracy,
        )
