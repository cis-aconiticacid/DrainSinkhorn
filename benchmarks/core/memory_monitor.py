"""Sample NVML process and whole-device memory in an untimed probe."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any


class NVMLMemoryReader:
    """Read this PID's CUDA context memory and the device's total used memory."""

    def __init__(self, gpu_uuid: str, *, pid: int | None = None, nvml: Any = None):
        if nvml is None:
            import pynvml as nvml

        self.nvml = nvml
        self.pid = os.getpid() if pid is None else pid
        nvml.nvmlInit()
        uuid = str(gpu_uuid)
        if not uuid.startswith(("GPU-", "MIG-")):
            uuid = "GPU-" + uuid
        self.handle = nvml.nvmlDeviceGetHandleByUUID(uuid)

    def read(self) -> tuple[int | None, int]:
        nvml = self.nvml
        device_used = int(nvml.nvmlDeviceGetMemoryInfo(self.handle).used)
        processes = nvml.nvmlDeviceGetComputeRunningProcesses(self.handle)
        # NVML's unsigned sentinel is not exported by nvidia-ml-py 13.580.82.
        unavailable = 2**64 - 1
        matching = [
            int(process.usedGpuMemory)
            for process in processes
            if process.pid == self.pid
            and process.usedGpuMemory is not None
            and int(process.usedGpuMemory) != unavailable
        ]
        # A missing PID is unknown, not evidence of zero GPU memory. A process
        # may not yet have a compute context, or the platform may hide usage.
        process_used = max(matching) if matching else None
        return process_used, device_used


class SampledMemoryPeak:
    """Poll around one solve+consumer interval; report sampled lower bounds."""

    def __init__(
        self,
        read: Callable[[], tuple[int | None, int]],
        *,
        interval_seconds: float = 0.01,
    ):
        self.read = read
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples = 0
        self.process_samples = 0
        self.process_start: int | None = None
        self.process_peak: int | None = None
        self.device_start: int | None = None
        self.device_peak: int | None = None
        self.error: str | None = None

    def sample(self) -> None:
        try:
            process_used, device_used = self.read()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self._stop.set()
            return
        self.samples += 1
        if self.device_start is None:
            self.device_start = device_used
        self.device_peak = max(self.device_peak or 0, device_used)
        if process_used is not None:
            self.process_samples += 1
            if self.process_start is None:
                self.process_start = process_used
            self.process_peak = max(self.process_peak or 0, process_used)

    def _poll(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.sample()

    def start(self) -> None:
        self.sample()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self.error is None:
            self.sample()
        return {
            "status": (
                "error" if self.error is not None
                else "process_unavailable" if self.process_peak is None
                else "ok"
            ),
            "error": self.error,
            "interval_ms": self.interval_seconds * 1000.0,
            "samples": self.samples,
            "process_samples": self.process_samples,
            "process_start_bytes": self.process_start,
            "process_sampled_peak_bytes": self.process_peak,
            "device_start_bytes": self.device_start,
            "device_sampled_peak_bytes": self.device_peak,
            "scope": "process bytes are this PID; device bytes include all users",
        }
