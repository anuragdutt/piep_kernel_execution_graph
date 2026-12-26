import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests import tiny  # noqa: E402


@pytest.fixture(scope="session", params=list(tiny.CONFIGS))
def tiny_model(request, tmp_path_factory):
    """(type, folder, the same model in transformers)"""
    folder = tmp_path_factory.mktemp(request.param)
    return request.param, str(folder), tiny.save(request.param, folder)
