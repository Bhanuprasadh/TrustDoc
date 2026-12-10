import platform
import sys
from time import perf_counter

import numpy as np
import torch


def main():
    print("===== PYTORCH ENVIRONMENT =====")

    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Architecture: {platform.machine()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"CPU threads: {torch.get_num_threads()}")

    print("\n===== DEVICE AVAILABILITY =====")

    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"MPS built: {torch.backends.mps.is_built()}")
    print(f"MPS available: {torch.backends.mps.is_available()}")

    devices = ["cpu"]

    if torch.backends.mps.is_available():
        devices.append("mps")

    print("\n===== TENSOR OPERATIONS =====")

    for device in devices:
        torch.manual_seed(42)

        x = torch.randn(
            256,
            256,
            device=device,
            dtype=torch.float32,
        )

        start = perf_counter()

        result = x @ x.T

        if device == "mps":
            torch.mps.synchronize()

        elapsed = perf_counter() - start

        assert result.shape == (256, 256)
        assert torch.isfinite(result).all().item()

        print(
            f"{device.upper()}: "
            f"shape={tuple(result.shape)}, "
            f"finite=True, "
            f"runtime={elapsed:.6f}s"
        )

    print("\n===== AUTOGRAD VERIFICATION =====")

    x = torch.tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )

    loss = (x**2).sum()
    loss.backward()

    expected = torch.tensor([2.0, 4.0, 6.0])

    torch.testing.assert_close(x.grad, expected)

    print(f"Input: {x.detach().tolist()}")
    print(f"Loss: {loss.item()}")
    print(f"Gradient: {x.grad.tolist()}")
    print("Autograd verification passed.")

    print("\nPyTorch environment verification passed.")


if __name__ == "__main__":
    main()
