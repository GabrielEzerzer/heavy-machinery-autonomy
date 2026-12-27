import importlib.util
import os

import pytest

TRAIN_EXTRA = all(importlib.util.find_spec(name) for name in ("gymnasium", "stable_baselines3"))
SKIPS = {
    "train_extra": (TRAIN_EXTRA, 'needs the training extra: pip install -e ".[train]"'),
    "cuda": (os.environ.get("HMA_TEST_CUDA") == "1", "set HMA_TEST_CUDA=1"),
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        for name, (available, reason) in SKIPS.items():
            if not available and item.get_closest_marker(name):
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    return request.param
