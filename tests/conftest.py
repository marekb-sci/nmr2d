"""Build a small, reproducible example without using local spectra or weights."""

import pytest


@pytest.fixture(scope="session")
def gallery_run(tmp_path_factory):
    import evaluate
    import pair
    import predict
    from benchmarks.demo import write_example
    from nmr_viewer.galleries import render

    root = tmp_path_factory.mktemp("gallery")
    data = root / "input"
    write_example(data)
    raw, paired, scores = (root / name for name in ("raw", "paired", "evaluation"))
    predict.main(
        [str(data / "demo.ft1"), "--profile", "linear", "--physics", "--out", str(raw)]
    )
    pair.run(raw, paired, data / "start.list")
    evaluate.run(paired, scores, data / "hot.list")
    render(paired, scores, root / "galleries")
    return root
