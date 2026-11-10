"""NVML memory records keep process attribution separate from device usage."""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from benchmarks.core.memory_monitor import NVMLMemoryReader, SampledMemoryPeak


class _FakeNVML:
    NVML_VALUE_NOT_AVAILABLE = 2**64 - 1

    def __init__(self) -> None:
        self.uuid = None
        self.processes = []

    def nvmlInit(self) -> None:
        pass

    def nvmlDeviceGetHandleByUUID(self, uuid: str) -> str:
        self.uuid = uuid
        return "gpu-handle"

    def nvmlDeviceGetMemoryInfo(self, handle: str) -> SimpleNamespace:
        assert handle == "gpu-handle"
        return SimpleNamespace(used=900)

    def nvmlDeviceGetComputeRunningProcesses(self, handle: str) -> list[SimpleNamespace]:
        assert handle == "gpu-handle"
        return self.processes


def test_nvml_reader_attributes_only_current_pid() -> None:
    fake = _FakeNVML()
    fake.processes = [
        SimpleNamespace(pid=7, usedGpuMemory=600),
        SimpleNamespace(pid=42, usedGpuMemory=200),
    ]
    reader = NVMLMemoryReader("1234", pid=42, nvml=fake)
    assert fake.uuid == "GPU-1234"
    assert reader.read() == (200, 900)
    fake.processes[1] = SimpleNamespace(pid=42, usedGpuMemory=fake.NVML_VALUE_NOT_AVAILABLE)
    assert reader.read() == (None, 900)


def test_sampled_peak_records_lower_bound_and_device_scope() -> None:
    values = iter([(100, 1000), (180, 1200), (150, 1100), (140, 1050)])
    monitor = SampledMemoryPeak(lambda: next(values))
    monitor.sample()
    monitor.sample()
    monitor.sample()
    result = monitor.stop()
    assert result["status"] == "ok"
    assert result["process_start_bytes"] == 100
    assert result["process_sampled_peak_bytes"] == 180
    assert result["device_sampled_peak_bytes"] == 1200
    assert result["samples"] == 4
    assert "all users" in result["scope"]


@pytest.mark.skipif(importlib.util.find_spec("pynvml") is None, reason="NVML binding optional")
@pytest.mark.skipif(not torch.cuda.is_available() or sys.platform == "win32", reason="Linux CUDA")
def test_nvml_local_cuda_process_smoke() -> None:
    reader = NVMLMemoryReader(str(torch.cuda.get_device_properties(0).uuid))
    monitor = SampledMemoryPeak(reader.read)
    monitor.start()
    allocation = torch.ones(1_000_000, device="cuda")
    torch.cuda.synchronize()
    monitor.sample()
    record = monitor.stop()
    assert record["status"] in {"ok", "process_unavailable"}, record
    assert record["device_sampled_peak_bytes"] > 0
    if record["status"] == "ok":
        assert record["process_sampled_peak_bytes"] > 0
        assert record["device_sampled_peak_bytes"] >= record["process_sampled_peak_bytes"]
    else:
        assert record["process_sampled_peak_bytes"] is None
    del allocation
