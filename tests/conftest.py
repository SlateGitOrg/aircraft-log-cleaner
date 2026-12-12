from __future__ import annotations

import pytest

from aircraft_log_cleaner import synth
from aircraft_log_cleaner.model import Model, train


@pytest.fixture(scope="session")
def dataset() -> synth.Dataset:
    return synth.generate()


@pytest.fixture(scope="session")
def model(dataset: synth.Dataset) -> Model:
    return train(dataset)


@pytest.fixture(scope="session")
def files(tmp_path_factory, dataset, model):
    root = tmp_path_factory.mktemp("run")
    synth.save(dataset, root / "data")
    model.save(root / "model.json")
    return root
