"""Run numerical controls on CUDA only."""
import pytest


@pytest.fixture(scope="session", autouse=True)
def gpu():
    import torch as t
    if not t.cuda.is_available():
        pytest.fail("CUDA is required")
    return t.device("cuda",t.cuda.current_device())


@pytest.fixture
def tensor(gpu):
    import torch as t
    return lambda x: t.tensor(x,dtype=t.float64,device=gpu)
