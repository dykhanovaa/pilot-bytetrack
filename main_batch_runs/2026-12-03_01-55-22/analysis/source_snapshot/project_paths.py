"""Paths stored relative to this project, independent of the checkout location."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def project_path(value):
    """Resolve relative project paths; accept historical passports after a move."""
    path = Path(value)
    if path.is_absolute():
        try:
            path = path.relative_to(ROOT)
        except ValueError:
            # Old run records include the previous location of bytetrack_pilot.
            if 'bytetrack_pilot' not in path.parts:
                raise ValueError('Path is outside bytetrack_pilot') from None
            path = Path(*path.parts[path.parts.index('bytetrack_pilot') + 1:])
    elif path.parts and path.parts[0] == 'bytetrack_pilot':
        path = Path(*path.parts[1:])
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError('Path is outside bytetrack_pilot')
    return target

def relative_path(value):
    """Portable POSIX representation for JSON records and logs."""
    return project_path(value).relative_to(ROOT).as_posix()
