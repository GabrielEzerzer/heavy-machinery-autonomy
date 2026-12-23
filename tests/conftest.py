import importlib.util

import pytest

TRAIN_EXTRA = all(importlib.util.find_spec(name) for name in ("gymnasium", "stable_baselines3"))


def pytest_collection_modifyitems(config, items):
    if TRAIN_EXTRA:
        return
    skip = pytest.mark.skip(reason='needs the training extra: pip install -e ".[train]"')
    for item in items:
        if item.get_closest_marker("train_extra"):
            item.add_marker(skip)
