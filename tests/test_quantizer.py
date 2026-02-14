"""Tests for quantizer module."""

import pytest

from src.quantization.quantizer import (
    QUANT_TYPES,
    IMATRIX_REQUIRED_TYPES,
    QuantizeOptions,
)


def test_quant_types_populated():
    """QUANT_TYPES dictionary has the expected entries."""
    assert len(QUANT_TYPES) > 20
    assert "Q4_K_M" in QUANT_TYPES
    assert "Q8_0" in QUANT_TYPES
    assert "F16" in QUANT_TYPES
    assert "IQ2_XXS" in QUANT_TYPES


def test_imatrix_required_types():
    """Imatrix-required types are a subset of all quant types."""
    for t in IMATRIX_REQUIRED_TYPES:
        assert t in QUANT_TYPES, f"{t} not in QUANT_TYPES"


def test_quantize_options_to_cli_args_empty():
    """Default options produce no CLI args."""
    opts = QuantizeOptions()
    assert opts.to_cli_args() == []


def test_quantize_options_to_cli_args():
    """Options correctly convert to CLI arguments."""
    opts = QuantizeOptions(
        allow_requantize=True,
        pure=True,
        leave_output_tensor=True,
        keep_split=True,
        output_tensor_type="q5_k",
        token_embedding_type="q3_k",
        imatrix_path="imatrix.gguf",
    )
    args = opts.to_cli_args()
    assert "--allow-requantize" in args
    assert "--pure" in args
    assert "--leave-output-tensor" in args
    assert "--keep-split" in args
    assert "--output-tensor-type" in args
    assert "q5_k" in args
    assert "--token-embedding-type" in args
    assert "q3_k" in args
    assert "--imatrix" in args
    assert "imatrix.gguf" in args


def test_quantize_missing_model():
    """Quantizer raises FileNotFoundError for missing input."""
    from unittest.mock import patch, MagicMock

    with patch("src.quantization.quantizer.find_binary", return_value=MagicMock()):
        from src.quantization.quantizer import Quantizer

        q = Quantizer.__new__(Quantizer)
        q.llama_cpp_dir = None
        q._binary = "/fake/llama-quantize"

        with pytest.raises(FileNotFoundError):
            q.quantize("/nonexistent/model.gguf", "Q4_K_M")


def test_quantize_unknown_type():
    """Quantizer raises ValueError for unknown quant type."""
    import tempfile
    from unittest.mock import patch, MagicMock

    # Create a temporary file so the existence check passes.
    with tempfile.NamedTemporaryFile(suffix=".gguf") as tmp:
        with patch("src.quantization.quantizer.find_binary", return_value=MagicMock()):
            from src.quantization.quantizer import Quantizer

            q = Quantizer.__new__(Quantizer)
            q.llama_cpp_dir = None
            q._binary = "/fake/llama-quantize"

            with pytest.raises(ValueError, match="Unknown quantization type"):
                q.quantize(tmp.name, "INVALID_TYPE")
