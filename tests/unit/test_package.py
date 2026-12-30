import re

import omni_vision


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", omni_vision.__version__)
