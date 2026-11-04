"""Bind flashinfer's CUDA-runtime handle to the real libcudart in ART's vLLM runtime, first.

The ninth Kaggle smoke failed in vLLM's kernel warm-up with `libcudart_stub.so: undefined symbol:
cudaDeviceReset`. The chain (openpipe-art 0.5.23, vLLM 0.25.1, flashinfer 0.6.13, tilelang 0.1.9):
- ART registers its patches as a vLLM general plugin (art_vllm_runtime entry_points.txt:
  `vllm.general_plugins` -> `patches:apply_vllm_runtime_patches`), and vLLM runs it in every
  server process. Its DeepSeek-V4 step imports `vllm.models.deepseek_v4.nvidia.model`
  (dsv4_patches.py:39), which imports vLLM's tilelang kernels (nvidia/model.py:21). On any
  CUDA host tilelang's compiled libraries then bring in `tilelang/lib/libcudart_stub.so`.
- `flashinfer.comm.cuda_ipc` makes `cudart = CudaRTLibrary()` when it is imported (:194). It
  takes the first `/proc/self/maps` line naming "libcudart" (:43-67). The stub is loaded later,
  so it sits at a lower address, comes first, and passes the name check.
- vLLM reaches `flashinfer.comm` from its compile backend (the seventh smoke) and from its kernel
  warm-up, which imports MiniMax-M3 for every model (kernel_warmup.py:46-48; the ninth).
tilelang cannot be removed: ART's plugin needs it. So a `.pth` file in ART's runtime venv runs at
the start of every Python process there, before vLLM loads plugins. It imports torch, which
maps the real libcudart, and then `flashinfer.comm`, which binds to it. ART, vLLM and flashinfer
are untouched. ARL_CUDART_FIRST=0 turns it off.
"""

import subprocess
from pathlib import Path

HOOK_MODULE = "arl_cudart_first"
HOOK_PTH = "arl-cudart-first.pth"
HOOK_SOURCE = '''"""Installed by 08-agentic-rl-small-model (src/app/core/train/art_runtime_hook.py).

Binds flashinfer's CUDA-runtime handle to the real libcudart before tilelang's stub is loaded.
Never fails the interpreter; ARL_CUDART_FIRST=0 turns it off.
"""

import os
import sys

if os.environ.get("ARL_CUDART_FIRST", "1") != "0":
    try:
        import torch  # noqa: F401  (maps the real libcudart)
        import flashinfer.comm.cuda_ipc as _ipc

        _bound = getattr(getattr(_ipc.cudart, "lib", None), "_name", "") or ""
        if "stub" in os.path.basename(_bound):
            print(f"arl_cudart_first: flashinfer bound {_bound}", file=sys.stderr)
    except Exception as _exc:
        print(f"arl_cudart_first: {type(_exc).__name__}: {_exc}", file=sys.stderr)
'''


def install_hook(site_packages: Path) -> list[Path]:
    """Write the hook module and the `.pth` line that imports it at interpreter start."""
    module = site_packages / f"{HOOK_MODULE}.py"
    pth = site_packages / HOOK_PTH
    module.write_text(HOOK_SOURCE, encoding="utf-8")
    pth.write_text(f"import {HOOK_MODULE}\n", encoding="utf-8")
    return [module, pth]


def site_packages_of(python: Path) -> Path:
    """The purelib folder of the interpreter `python` (ART's runtime venv)."""
    out = subprocess.run(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
        env={"ARL_CUDART_FIRST": "0"},  # no torch import just to ask for a path
    )
    return Path(out.stdout.strip())
