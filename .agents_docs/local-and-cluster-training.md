# Local, cluster and Colab training plan

This is a proposal. The existing Colab training workflow remains the default.

## Environment strategy

Use one training implementation and a separate uv environment on each machine.
Start with the same pinned PyTorch release and CUDA 12.6 wheel on the workstation
and cluster if both GPUs and drivers support it. The workstation has CUDA 12.6
and the cluster has newer toolkits. Prebuilt PyTorch wheels bring their CUDA
runtime dependencies, so this code should need no additional system toolkit.
Compiling custom CUDA extensions would warrant revisiting that assumption.

| Environment | Initial choice |
| --- | --- |
| Workstation | PyTorch `cu126` |
| Cluster GPU node | `cu126` if supported, otherwise a compatible newer wheel |
| Colab | Preinstalled PyTorch, with versions recorded |
| CPU inference | PyTorch `cpu` when neural inference is needed |

Check `nvidia-smi` on the workstation and inside an allocated cluster GPU job.
Record the GPU model and driver. The CUDA version shown by `nvidia-smi` reports
driver capability. Use `torch.version.cuda` to identify the PyTorch build.

## Validate a separate GPU environment

Run from the project root on each GPU machine. Keep the existing CPU environment
intact. Use a machine-specific environment path if the checkout is shared.
PyTorch 2.14.0 is an example release with a published CUDA 12.6 wheel.

```bash
export UV_PROJECT_ENVIRONMENT=".venv-gpu-$(hostname)"
uv sync --locked --inexact
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --torch-backend cu126 torch==2.14.0
uv run --locked --no-sync python - <<'PY'
import torch

print(torch.__version__, torch.version.cuda)
assert torch.cuda.is_available(), "CUDA unavailable"
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability())
x = torch.ones((16, 16), device="cuda")
assert (x @ x).mean().item() == 16
PY
```

For exploration, uv also accepts `--torch-backend auto`. Select explicit versions
and wheel indexes for published runs. Keep GPU packages optional so the base
environment remains usable on CPU machines. If a newer cluster GPU requires
a different wheel, try to retain the same PyTorch release and record the change.

## Proposed implementation

1. In the project root, extend `train.py` with `--backend local|colab` and a
   local `--device cpu|cuda` option. Preserve the existing Colab CLI launcher,
   defaults and offline preparation mode. Fail clearly if CUDA was requested
   and is unavailable.
2. In `nmr_learning/`, share the existing detector and temporal workers,
   simulators, objectives, validation and checkpoint formats. Keep execution
   environment selection independent of trajectory geometry and amplitude.
3. On the cluster, run the local backend inside a SLURM GPU allocation. Use
   separate output directories and the same scenario flags and seeds.
4. Record the Git revision, training arguments, seeds, GPU model, driver,
   PyTorch version, CUDA runtime, package versions and checkpoint hashes.
   Update `docs/training.md` with the verified installation and launch commands.

The following commands illustrate the proposed interface from the project root.
They require the launcher changes above.

```bash
uv run --locked --no-sync python train.py --backend local --device cuda --network detector --trajectory linear --amplitude variable
uv run --locked --no-sync python train.py --backend colab --network temporal --trajectory curved --amplitude variable
```

## Acceptance checks

- Run short detector and temporal jobs on each target GPU. Cover linear and
  curved trajectories crossed with constant and variable heights.
- Load saved weights on CPU and verify finite predictions on fixed examples.
- Compare validation metrics across environments using identical samples and
  seeds. Allow for floating-point variation across GPU architectures.
- Confirm that CPU inference and existing Colab commands still work.
- Consider Apptainer if cluster dependency conflicts or stronger environment
  isolation justify maintaining a container.

## References

- [uv and PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)
- [Published PyTorch wheels](https://pytorch.org/get-started/previous-versions/)
- [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
