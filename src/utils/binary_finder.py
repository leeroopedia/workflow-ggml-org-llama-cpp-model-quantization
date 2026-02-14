"""Locate llama.cpp binaries on the system."""

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

# Binary names used by this workflow.
BINARIES = {
    "quantize": "llama-quantize",
    "imatrix": "llama-imatrix",
    "perplexity": "llama-perplexity",
}


def find_binary(name: str, llama_cpp_dir: str | None = None) -> Path:
    """Find a llama.cpp binary by its short name.

    Searches in order:
    1. ``llama_cpp_dir/build/bin/<binary>``
    2. ``llama_cpp_dir/bin/<binary>``
    3. ``llama_cpp_dir/<binary>``
    4. System PATH

    Args:
        name: Short name of the binary (``quantize``, ``imatrix``, ``perplexity``).
        llama_cpp_dir: Optional path to the llama.cpp installation directory.

    Returns:
        Resolved Path to the binary.

    Raises:
        FileNotFoundError: If the binary cannot be found.
    """
    binary_name = BINARIES.get(name, name)

    if llama_cpp_dir:
        base = Path(llama_cpp_dir)
        candidates = [
            base / "build" / "bin" / binary_name,
            base / "bin" / binary_name,
            base / binary_name,
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                logger.debug("Found %s at %s", name, candidate)
                return candidate

    # Fall back to system PATH
    system_path = shutil.which(binary_name)
    if system_path:
        logger.debug("Found %s on PATH at %s", name, system_path)
        return Path(system_path)

    search_locations = (
        f" in {llama_cpp_dir} or" if llama_cpp_dir else ""
    )
    raise FileNotFoundError(
        f"Could not find '{binary_name}'{search_locations} on system PATH. "
        f"Build llama.cpp first: cmake -B build && cmake --build build --target {binary_name}"
    )
