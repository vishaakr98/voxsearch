"""Shared eval fixtures.

`dataset` lived module-scoped in test_runner.py, which was fine until a second module needed it.
Lifted here rather than duplicated so both harness modes score against the same labelled
questions — two copies of a dataset fixture is how two harnesses quietly start measuring
different things.
"""

import pytest

from evaluation.dataset import DATASET_DIR, load_dataset


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(DATASET_DIR / "kessel_point.json")
