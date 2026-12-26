"""Pure output directory boundaries for desktop services and CLI adapters."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path


def output_parent(output_dir, inputs) -> Path:
    """Validate and prepare a parent directory separate from every source."""
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("output_dir must be a nonempty directory path")
    destination = Path(output_dir).expanduser().resolve()
    for value in inputs:
        source = Path(value).expanduser().resolve()
        if not source.is_file():
            raise ValueError(f"Input file does not exist: {source}")
        if destination == source.parent:
            raise ValueError("output_dir must differ from every input directory")
    destination.mkdir(parents=True, exist_ok=True)
    if not destination.is_dir():
        raise ValueError("output_dir is not a directory")
    return destination


def new_output_dir(output_dir, inputs, prefix) -> Path:
    """Create a unique timestamped child for a command that writes directly."""
    if not isinstance(prefix, str) or not prefix or prefix in {".", ".."} or any(
        char in prefix for char in ("/", "\\", ":")
    ):
        raise ValueError("Invalid output prefix")
    parent = output_parent(output_dir, inputs)
    for attempt in range(100):
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder = parent / f"{prefix}_{suffix}{f'_{attempt}' if attempt else ''}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise FileExistsError("Unable to create unique output directory")
