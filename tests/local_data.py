"""Run measurement and neural checks when the optional inputs are installed."""

from pathlib import Path

import pytest


def requires(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    return pytest.mark.skipif(
        bool(missing), reason=f"Optional data absent in {', '.join(missing)}"
    )


detector = requires("learning/detector.npz")
networks = requires("learning/detector.npz", "learning/temporal/trajectory.npz")
