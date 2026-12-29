"""Score both generations of weights on the original archived CPU test streams."""

import hashlib
import subprocess
import sys
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from nmr_tracks.artifacts import digest

# The original Colab training inventory in learning/temporal/SOURCES.sha256
# covers both workers. The subsequent legacy switch changed the random draws.
REVISION = "5c7460209ec47f133ac405fbbda03853bae30fe2"
INVENTORY = "dbe7abcedcc7abb91dc14fb2fef77b9272a1d1ebe15759bd8d55697162fbf243"


@contextmanager
def original_workers(previous, work):
    """Import only pinned, verified repository sources under a separate name."""
    manifest = previous / "temporal/SOURCES.sha256"
    if digest(manifest) != INVENTORY:
        raise ValueError(f"Different historical source inventory in {manifest}")
    with TemporaryDirectory(dir=work) as tmp:
        package = Path(tmp) / "original_hsqc_workers"
        package.mkdir()
        for row in manifest.read_text().splitlines():
            expected, path = row.split()
            source = subprocess.check_output(["git", "show", f"{REVISION}:{path}"])
            if hashlib.sha256(source).hexdigest() != expected:
                raise ValueError(f"Different historical source for {path}")
            (package / Path(path).name).write_bytes(source)
        sys.path.insert(0, tmp)
        try:
            yield (
                import_module(package.name + ".train"),
                import_module(package.name + ".train_sequence"),
            )
        finally:
            sys.path.remove(tmp)
            for name in list(sys.modules):
                if name.split(".")[0] == package.name:
                    del sys.modules[name]
