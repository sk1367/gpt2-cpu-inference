"""Summary statistics and run metadata for benchmark results."""

import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch


def summarise(samples_ms: list[float]) -> dict[str, float]:
    """Median and interquartile range: not moved by the odd slow run caused by the OS."""
    if not samples_ms:
        raise ValueError("no timing samples")
    a = np.asarray(samples_ms, dtype=float)
    q1, median, q3 = np.percentile(a, [25, 50, 75])
    return {"n": len(a), "median": median, "q1": q1, "q3": q3, "iqr": q3 - q1}


def cpu_name() -> str:
    """Best-effort CPU model name on Linux, macOS and Windows."""
    system = platform.system()
    try:
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif system == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        elif system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            )
            if out.stdout.strip():
                return out.stdout.strip()
    except (OSError, ImportError):
        pass
    return platform.processor() or "unknown"


def os_name() -> str:
    """OS name and version. Windows 11 still reports release "10", so use the build number."""
    system, release = platform.system(), platform.release()
    if system == "Windows":
        build = int(platform.version().split(".")[-1] or 0)
        release = "11" if build >= 22000 else release
        return f"Windows {release} (build {build})"
    if system == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return f"{system} {release}"


def environment() -> dict[str, object]:
    """Everything needed to judge whether two results files are comparable."""
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "os": os_name(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }


def write_results(path: str | Path, rows: list[dict], env: dict | None = None) -> Path:
    """Write benchmark rows plus the environment to one JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"environment": env if env is not None else environment(), "rows": rows}
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path


def read_results(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def memory_mb() -> float:
    """Resident memory of this process right now, in MB."""
    import psutil

    return psutil.Process().memory_info().rss / 2**20
