"""The simulator's entry points import together in a fresh process."""

import subprocess
import sys

import pytest

import hma


def test_package_imports():
    assert hma.__version__


def test_simulator_entry_points_import():
    pytest.importorskip("warp")
    code = """
from hma.world import __main__, cycle, dig, experiment, qualify, refinement, stability, verify

if not list(stability.chart()):
    raise RuntimeError("the lift chart is empty")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
