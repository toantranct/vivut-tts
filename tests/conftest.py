"""What the tests of several folders share."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def tiny_pro(tmp_path_factory) -> Path:
    """A folder with a model of ViVút Pro as it is published, but tiny and with random weights: two voices that babble.

    It is real for ONNX Runtime and for the package, so nothing has to be fetched. It was made by the export of the
    training with a reader of 32 and a mouth of 48 numbers, all rounded to three bits so that they are small in a zip file."""
    folder = tmp_path_factory.mktemp("pro") / "mô hình"
    with zipfile.ZipFile(Path(__file__).with_name("tiny_pro.zip")) as z:
        z.extractall(folder)
    return folder


@pytest.fixture(scope="session")
def real_pro() -> Path:
    """The real one, where it is: in VIVUT_PRO_MODEL, or in the cache of this computer. It is never fetched for a test."""
    from vivut import editions

    folder = Path(os.environ.get("VIVUT_PRO_MODEL") or editions._place())
    if not (folder / "mouth.onnx").exists():
        pytest.skip("the model of ViVút Pro is not here: vivut download pro, or VIVUT_PRO_MODEL=FOLDER")
    return folder
