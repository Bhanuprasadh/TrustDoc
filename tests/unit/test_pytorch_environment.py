import numpy as np
import torch


def test_tensor_creation():
    x = torch.zeros(5, 20)

    assert x.shape == (5, 20)


def test_tensor_dtype():
    x = torch.ones(5, dtype=torch.float32)

    assert x.dtype == torch.float32


def test_numpy_conversion():
    x = np.array(
        [1.0, 2.0, 3.0],
        dtype=np.float32,
    )

    tensor = torch.from_numpy(x)

    np.testing.assert_array_equal(tensor.numpy(), x)


def test_matrix_multiplication():
    x = torch.ones(5, 20)
    weights = torch.ones(20, 64)

    result = x @ weights

    assert result.shape == (5, 64)

    torch.testing.assert_close(
        result,
        torch.full((5, 64), 20.0),
    )


def test_autograd():
    x = torch.tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )

    loss = (x**2).sum()
    loss.backward()

    torch.testing.assert_close(
        x.grad,
        torch.tensor([2.0, 4.0, 6.0]),
    )


def test_reproducibility():
    torch.manual_seed(42)
    first = torch.randn(10)

    torch.manual_seed(42)
    second = torch.randn(10)

    torch.testing.assert_close(first, second)


def test_cpu_device():
    x = torch.ones(5, device="cpu")

    assert x.device.type == "cpu"
