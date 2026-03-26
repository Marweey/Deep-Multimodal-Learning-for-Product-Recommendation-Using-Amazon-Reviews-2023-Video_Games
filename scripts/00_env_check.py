from __future__ import annotations

import os
import platform
import sys
from pathlib import Path


def _try_import(name: str):
    try:
        module = __import__(name)
        return True, getattr(module, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover
        return False, str(exc)


def main() -> None:
    print("=" * 80)
    print("PAMSRec environment check")
    print("=" * 80)
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {platform.python_version()}")
    print(f"Platform          : {platform.platform()}")
    print(f"Working dir       : {Path.cwd()}")
    print("-" * 80)
    for pkg in ["numpy", "pandas", "pyarrow", "yaml", "torch", "transformers", "sentence_transformers", "open_clip"]:
        ok, info = _try_import(pkg)
        print(f"{pkg:22s}: {'OK' if ok else 'FAIL'} | {info}")
    print("-" * 80)
    try:
        import torch
        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(idx)
                print(f"GPU[{idx}] name      : {prop.name}")
                print(f"GPU[{idx}] total_mem : {prop.total_memory / 1024**3:.2f} GB")
        print(f"CUDA_VISIBLE_DEVICES : {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    except Exception as exc:
        print(f"torch runtime check failed: {exc}")
    print("=" * 80)


if __name__ == '__main__':
    main()
