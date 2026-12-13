from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


NODE_DIR = Path(__file__).resolve().parent
IS_WINDOWS = os.name == "nt"


def _run(command, env=None):
    print("[Mesh Quad Installer]", " ".join(map(str, command)), flush=True)
    subprocess.check_call([str(item) for item in command], env=env)


def _pip_install(*arguments, env=None):
    _run([sys.executable, "-m", "pip", "install", *arguments], env=env)


def _has_visualbruno_backend():
    try:
        module = importlib.import_module("cumesh")
        return callable(
            getattr(module.remeshing, "reconstruct_mesh_dc_quad", None)
        )
    except Exception:
        return False


def _torch_folder_name():
    import torch

    match = re.match(r"^(\d+)\.(\d+)", torch.__version__)
    if not match:
        return None
    major, minor = match.groups()
    return f"Torch{major}{minor}0"


def _matching_sibling_wheel():
    """Find the exact wheel already shipped by a sibling ComfyUI-Trellis2."""
    custom_nodes_dir = NODE_DIR.parent
    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    torch_folder = _torch_folder_name()
    system = platform.system().lower()
    platform_token = "win_amd64" if system == "windows" else "linux"

    candidates = []
    for sibling in custom_nodes_dir.iterdir():
        if not sibling.is_dir() or "trellis2" not in sibling.name.lower():
            continue
        wheels_dir = sibling / "wheels"
        if not wheels_dir.is_dir():
            continue
        for wheel in wheels_dir.rglob("cumesh-*.whl"):
            path_text = str(wheel)
            if python_tag not in wheel.name:
                continue
            if platform_token not in wheel.name.lower():
                continue
            if torch_folder and torch_folder.lower() not in path_text.lower():
                continue
            candidates.append(wheel)
    return sorted(candidates)[-1] if candidates else None


_CUB_SCAN_RE = re.compile(
    r"(cub::DeviceScan::(?:ExclusiveSum|InclusiveSum)\s*\()([^;]*?)(\)\s*;)",
    re.DOTALL,
)


def _split_top_level_args(arg_text: str) -> list[str]:
    args: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in arg_text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            args.append("".join(current))
            current = []
            continue
        current.append(ch)
    if current:
        args.append("".join(current))
    return args


def _patch_visualbruno_cumesh(source_dir: Path) -> None:
    """Apply cross-platform CUDA 13 / Eigen include compatibility fixes."""
    # 1. CUDA 13 (CCCL 3.x) removed the legacy 4-arg in-place DeviceScan overload
    #    (d_temp, temp_bytes, d_in_out, num_items). Rewrite to the standard 5-arg
    #    in-place form (d_temp, temp_bytes, d_in_out, d_in_out, num_items), which
    #    compiles cleanly on both CUDA 12.x and CUDA 13.x.
    src_dir = source_dir / "src"
    patched_cub = 0
    if src_dir.is_dir():
        for path in sorted(
            list(src_dir.rglob("*.cu"))
            + list(src_dir.rglob("*.cuh"))
            + list(src_dir.rglob("*.h"))
        ):
            original = path.read_text(encoding="utf-8", errors="ignore")

            def _rewrite(match: re.Match) -> str:
                nonlocal patched_cub
                prefix, inner, suffix = match.groups()
                # Check if inner has a trailing ')' from CUDA_CHECK(...).
                trailing = ""
                trimmed = inner
                if trimmed.rstrip().endswith(")"):
                    # Balance parentheses: if there is one unmatched closing paren,
                    # it belongs to the enclosing macro (e.g., CUDA_CHECK(...)).
                    opens = trimmed.count("(")
                    closes = trimmed.count(")")
                    if closes > opens:
                        idx = trimmed.rfind(")")
                        trailing = trimmed[idx:]
                        trimmed = trimmed[:idx]
                args = _split_top_level_args(trimmed)
                if len(args) != 4:
                    return match.group(0)
                patched_cub += 1
                a0, a1, a2, a3 = args
                return f"{prefix}{a0},{a1},{a2}, {a2.strip()},{a3}{trailing}{suffix}"

            updated = _CUB_SCAN_RE.sub(_rewrite, original)
            if updated != original:
                path.write_text(updated, encoding="utf-8")

    if patched_cub:
        print(
            f"[Mesh Quad Installer] Patched {patched_cub} in-place CUB scan call(s) "
            "for CUDA 12/13 compatibility.",
            flush=True,
        )

    # 2. visualbruno/CuMesh bundles Eigen/ at the repository root while setup.py
    #    points cubvh at third_party/cubvh/third_party/eigen (which may be absent).
    setup_py = source_dir / "setup.py"
    eigen_root = source_dir / "Eigen"
    cubvh_eigen = source_dir / "third_party" / "cubvh" / "third_party" / "eigen"
    if setup_py.is_file() and eigen_root.is_dir() and not cubvh_eigen.is_dir():
        setup_text = setup_py.read_text(encoding="utf-8")
        needle = 'os.path.join(ROOT, "third_party/cubvh/third_party/eigen"),'
        replacement = (
            'ROOT,\n                '
            'os.path.join(ROOT, "third_party/cubvh/third_party/eigen"),'
        )
        if needle in setup_text and "ROOT,\n" not in setup_text:
            setup_py.write_text(
                setup_text.replace(needle, replacement, 1), encoding="utf-8"
            )
            print(
                "[Mesh Quad Installer] Added CuMesh root Eigen directory to cubvh include_dirs.",
                flush=True,
            )


def _cuda_build_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("MAX_JOBS", str(min(6, os.cpu_count() or 1)))
    if not IS_WINDOWS:
        env.setdefault("CCACHE_DISABLE", "1")
        if not env.get("CUDA_HOME"):
            if Path("/usr/local/cuda/bin/nvcc").exists():
                env["CUDA_HOME"] = "/usr/local/cuda"
            else:
                nvcc = shutil.which("nvcc")
                if nvcc:
                    env["CUDA_HOME"] = str(Path(nvcc).resolve().parents[1])
        if env.get("CUDA_HOME"):
            env.setdefault("CUDA_PATH", env["CUDA_HOME"])
    if not env.get("TORCH_CUDA_ARCH_LIST"):
        try:
            import torch

            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                env["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        except Exception:
            pass
    return env


def _build_visualbruno_cumesh():
    source_dir = NODE_DIR / "_build" / "visualbruno-CuMesh"
    source_dir.parent.mkdir(parents=True, exist_ok=True)
    if not source_dir.exists():
        _run(
            [
                "git",
                "clone",
                "--recursive",
                "https://github.com/visualbruno/CuMesh.git",
                source_dir,
            ]
        )
    _patch_visualbruno_cumesh(source_dir)
    _pip_install(
        str(source_dir),
        "--no-build-isolation",
        "--no-cache-dir",
        env=_cuda_build_env(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--build-if-needed",
        action="store_true",
        help="Build VisualBruno/CuMesh if no installed backend or sibling wheel exists.",
    )
    args = parser.parse_args()

    _pip_install("-r", str(NODE_DIR / "requirements.txt"))

    if _has_visualbruno_backend():
        print("[Mesh Quad Installer] VisualBruno CuMesh backend is already ready.")
        return 0

    wheel = _matching_sibling_wheel()
    if wheel is not None:
        print(f"[Mesh Quad Installer] Installing matching sibling wheel: {wheel}")
        _pip_install(str(wheel), "--force-reinstall", "--no-deps")
        importlib.invalidate_caches()
        if _has_visualbruno_backend():
            print("[Mesh Quad Installer] CuMesh backend installed successfully.")
            return 0

    if args.build_if_needed:
        compiler_hint = (
            "Visual Studio C++ Build Tools"
            if IS_WINDOWS
            else "a C++ compiler (e.g. build-essential / g++)"
        )
        print(
            "[Mesh Quad Installer] No matching wheel found; building VisualBruno/CuMesh.\n"
            f"This requires {compiler_hint} and a CUDA Toolkit compatible "
            "with ComfyUI's PyTorch."
        )
        _build_visualbruno_cumesh()
        importlib.invalidate_caches()
        if _has_visualbruno_backend():
            print("[Mesh Quad Installer] CuMesh backend built successfully.")
            return 0

    build_hint = (
        "run Install-Windows.cmd"
        if IS_WINDOWS
        else "run bash install_linux.sh (or python install.py --build-if-needed)"
    )
    print(
        "\n[Mesh Quad Installer] The Python node is installed, but the required "
        "VisualBruno CuMesh backend was not found.\n"
        "Either keep ComfyUI-Trellis2 installed so its matching wheel is available, "
        f"or {build_hint} to build the backend."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
