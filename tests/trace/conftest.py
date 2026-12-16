"""Keep the synthetic planner's small matrix operations local to one CPU thread."""
import pytest
import torch


@pytest.fixture(scope="module", autouse=True)
def trace_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
