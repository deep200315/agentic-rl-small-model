"""The startup hook that binds flashinfer's CUDA-runtime handle before tilelang's stub loads.

Runs in real interpreters: a `.pth` file processed by `site`, with stand-in `torch` and
`flashinfer` packages that record the order they were imported in.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from app.cli import app
from app.core.train.art_runtime_hook import HOOK_MODULE, HOOK_PTH, install_hook, site_packages_of

STAND_INS = {
    "torch/__init__.py": "import _order; _order.seen.append('torch')\n",
    "flashinfer/__init__.py": "",
    "flashinfer/comm/__init__.py": "",
    "flashinfer/comm/cuda_ipc.py": (
        "import os, types, _order\n"
        "_order.seen.append('flashinfer.comm.cuda_ipc')\n"
        "if os.environ.get('FAKE_CUDART') == 'raise':\n"
        "    raise AttributeError('undefined symbol: cudaDeviceReset')\n"
        "lib = types.SimpleNamespace(_name=os.environ.get('FAKE_CUDART', '/x/libcudart.so.13'))\n"
        "cudart = types.SimpleNamespace(lib=lib)\n"
    ),
    "_order.py": "seen = []\n",
}
REPORT = "import _order, json, sys; print(json.dumps([_order.seen, '{m}' in sys.modules]))"


def start(site: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """A fresh interpreter whose `site` processes `site` (and so its .pth files)."""
    code = f"import site; site.addsitedir({str(site)!r}); " + REPORT.format(m=HOOK_MODULE)
    return subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, check=True
    )


@pytest.fixture
def site(tmp_path: Path) -> Path:
    folder = tmp_path / "site-packages"
    for name, source in STAND_INS.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(source)
    written = install_hook(folder)
    assert written == [folder / f"{HOOK_MODULE}.py", folder / HOOK_PTH]
    return folder


def test_torch_then_flashinfer_are_imported_when_the_interpreter_starts(site: Path) -> None:
    result = start(site)
    seen, hook_loaded = json.loads(result.stdout)
    assert seen == ["torch", "flashinfer.comm.cuda_ipc"] and hook_loaded
    assert result.stderr == ""


def test_a_stub_binding_or_a_failing_import_is_reported_and_never_breaks_startup(
    site: Path,
) -> None:
    stub = start(site, FAKE_CUDART="/x/tilelang/lib/libcudart_stub.so")
    assert "arl_cudart_first: flashinfer bound /x/tilelang/lib/libcudart_stub.so" in stub.stderr
    failing = start(site, FAKE_CUDART="raise")
    assert "arl_cudart_first: AttributeError: undefined symbol: cudaDeviceReset" in failing.stderr
    assert json.loads(failing.stdout)[1] is True  # the interpreter still started


def test_the_hook_can_be_turned_off(site: Path) -> None:
    seen, hook_loaded = json.loads(start(site, ARL_CUDART_FIRST="0").stdout)
    assert seen == [] and hook_loaded


def test_the_command_installs_the_hook_into_a_runtime_venv(tmp_path: Path) -> None:
    venv = tmp_path / "runtime" / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    python = venv / "bin" / "python"

    result = CliRunner().invoke(app, ["art-runtime-hook", "--python", str(python)])

    assert result.exit_code == 0, result.output
    site = site_packages_of(python)
    assert site.is_relative_to(venv) and (site / HOOK_PTH).read_text() == f"import {HOOK_MODULE}\n"
    assert f"{HOOK_MODULE} loads at the start of {python}" in result.output
