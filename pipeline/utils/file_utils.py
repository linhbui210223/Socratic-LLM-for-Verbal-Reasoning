"""File operation utilities."""
from pathlib import Path


def get_unique_filename(filename: str) -> Path:
    """Generate a unique filename by appending _N if file already exists."""
    path = Path(filename)
    if not path.exists():
        return path

    # Split filename and extension
    stem = path.stem
    suffix = path.suffix
    parent = path.parent

    # Find the first available number
    counter = 1
    while True:
        new_filename = parent / f"{stem}_{counter}{suffix}"
        if not new_filename.exists():
            return new_filename
        counter += 1
