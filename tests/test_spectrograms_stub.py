"""The type stubs against their sources and against the built extension.

``audio_samples/spectrograms.pyi`` is generated from the spectrograms package's
own stub by ``scripts/sync_spectrograms_stub.py``. The first test fails if it was
edited by hand or the source stub changed. The source is the stub in the
``spectrograms`` crate that Cargo resolved (or ``$SPECTROGRAMS_STUB``); the test is
skipped when that crate has no stub, as in releases that did not ship one.

``mypy.stubtest`` imports the installed package and compares every class,
method, signature and attribute with the hand-written stubs, the spectrograms
stub included. Names it cannot check are listed, with reasons, in
``tests/typing/stubtest_allowlist.txt``.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = ROOT / "tests" / "typing" / "stubtest_allowlist.txt"


def _sync_module():
    spec = importlib.util.spec_from_file_location("sync_spectrograms_stub", ROOT / "scripts" / "sync_spectrograms_stub.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_spectrograms_stub_is_the_generated_copy():
    sync = _sync_module()
    source = sync.source_path()
    if source is None:
        pytest.skip("cargo metadata could not locate the spectrograms crate")
    if not source.is_file():
        pytest.skip(f"the resolved spectrograms crate has no stub at {source}")
    assert sync.TARGET.read_text(encoding="utf-8") == sync.render(source.read_text(encoding="utf-8")), (
        "audio_samples/spectrograms.pyi differs from the spectrograms stub; run scripts/sync_spectrograms_stub.py"
    )


def test_stubs_match_runtime(tmp_path):
    pytest.importorskip("mypy")
    import audio_samples

    package_dir = Path(audio_samples.__file__).resolve().parent.parent
    result = subprocess.run(
        [
            sys.executable,
            "-P",
            "-m",
            "mypy.stubtest",
            "audio_samples",
            "--concise",
            "--mypy-config-file",
            str(ROOT / "pyproject.toml"),
            "--allowlist",
            str(ALLOWLIST),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(package_dir)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
