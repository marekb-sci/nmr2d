"""Replay each fit from checkpoint hashes and recorded numeric choices."""

import argparse
import shlex

import pytest

from benchmarks.robustness import fits, recipes
from nmr_tracks.artifacts import digest


@pytest.mark.parametrize("configured", (False, True))
def test_settings_are_exactly_replayable(tmp_path, configured):
    paths = []
    models = {}
    for network in ("detector", "temporal"):
        path = tmp_path / f"my {network}.npz"
        path.write_text(network)
        paths.append(path)
        models[network, digest(path)] = path
    method = fits.Fit(*paths)
    if configured:
        method = fits.Fit(
            *paths,
            threshold=0.46,
            residual_threshold=0.15,
            points=8,
            departure_ppm=(0, 0.0075),
            adaptive_departure=True,
            line_correction=0.06,
            refine_ramp=True,
        )
    command = recipes.arguments(method.settings(), models)
    parser = argparse.ArgumentParser()
    fits.parameters(parser)
    assert fits.chosen(parser.parse_args(shlex.split(command))) == method
    paths[0].write_text("new model")
    with pytest.raises(KeyError):
        recipes.arguments(method.settings(), models)
