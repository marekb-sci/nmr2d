"""Write a small simulated acquisition and incomplete annotations for the tutorial."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.trajectories import simulate
from nmr_tracks.artifacts import output_directory


def write_example(folder):
    """Serialize a 64-pair States-TPPI example in the NMRPipe FT1 convention."""
    example = simulate(
        "linear", 64, 1837, curved=True, missing=True, amplitude="variable"
    )
    spectrum = example.spectrum
    pairs, width = spectrum.signal.shape
    h_mhz, n_mhz = 600, 60
    header = np.zeros(512, dtype="<f4")
    header[[2, 9, 56, 66, 67, 99]] = [2.345, 2, 1, 4.77, spectrum.n_carrier, width]
    header[[100, 101, 119]] = [
        h_mhz * spectrum.h_step * width,
        h_mhz * spectrum.proton(width - 1),
        h_mhz,
    ]
    header[[218, 219, 220, 229]] = [n_mhz, pairs, 1, spectrum.n_sw]
    signal = spectrum.signal.copy()
    signal[::2] *= -1
    data = np.empty((pairs * 2, width), dtype="<f4")
    data[::2], data[1::2] = signal.real, signal.imag
    output_directory(folder)
    with (folder / "demo.ft1").open("wb") as stream:
        header.tofile(stream)
        data.tofile(stream)
    for name, j, omit in (("start", 0, 15), ("middle", 32, 0), ("hot", pairs - 1, 14)):
        with (folder / f"{name}.list").open("w", encoding="utf-8") as stream:
            stream.write("Assignment w1 w2\n")
            for i, (h, n) in enumerate(example.path[:, j], 1):
                if i != omit:
                    stream.write(f"S{i}N-H {n:.8f} {h:.8f}\n")
    return example


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/demo/input"))
    args = cli.parse_args()
    write_example(args.out)
    print(f"Simulated FT1 and three Sparky peak lists in {args.out}")
