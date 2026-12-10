#!/usr/bin/env python
"""``device_total_bytes``, which the lazy loaders' size check compares a rank's share with: a CUDA device's total
memory, never its free memory, at the index this process gives it; None off CUDA. ``is_hopper_process``, which kernel
gates read on every call: one driver read per device once CUDA has initialized, none kept before."""

from types import SimpleNamespace

import pytest
import torch

from halo import hardware


@pytest.fixture
def fake_cuda(monkeypatch) -> list[int]:
    """Two visible devices of 80 and 140 GiB, 1 GiB free on each; records the indices asked for."""
    asked: list[int] = []
    totals = {0: 80 * 2**30, 1: 140 * 2**30}

    def properties(device):
        asked.append(torch.device(device).index)
        return SimpleNamespace(total_memory=totals[torch.device(device).index])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (2**30, totals[torch.device(device).index]))
    return asked


def test_a_cuda_device_reports_its_total_memory_not_its_free_memory(fake_cuda):
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30


def test_the_index_is_the_one_this_process_sees(fake_cuda, monkeypatch):
    """Under ``CUDA_VISIBLE_DEVICES`` remapping ``cuda:1`` is this process's second visible device, physical 5 here."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30
    assert fake_cuda == [1]


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_a_device_off_cuda_has_no_total(fake_cuda, device):
    assert hardware.device_total_bytes(device) is None
    assert not fake_cuda


def test_no_cuda_has_no_total(fake_cuda, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hardware.device_total_bytes("cuda:0") is None
    assert not fake_cuda


def _capability_reads(monkeypatch, *, initialized: bool, hopper_on: set[int]):
    """A host whose CUDA has (or has not) initialized, with two devices, Hopper on ``hopper_on``: the list of devices
    whose capability is read, and a function that makes a device current."""
    reads: list[int] = []
    current = {"device": 0}

    def capability(device=None):
        index = current["device"] if device is None else torch.device(device).index
        reads.append(index)
        return (9, 0) if index in hopper_on else (10, 0)

    monkeypatch.setattr(hardware, "_hopper_devices", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current["device"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    return reads, lambda index: current.__setitem__("device", index)


def test_hopper_is_read_once_per_device_after_cuda_initializes(monkeypatch):
    """Red if each call read the driver again, or one device's answer stood for another's."""
    reads, select = _capability_reads(monkeypatch, initialized=True, hopper_on={0})
    assert [hardware.is_hopper_process() for _ in range(3)] == [True] * 3
    select(1)
    assert [hardware.is_hopper_process() for _ in range(2)] == [False] * 2
    assert reads == [0, 1]


def test_nothing_is_kept_before_cuda_initializes(monkeypatch):
    """Before CUDA initializes every call asks again and keeps nothing, so a test that fakes CUDA leaves no answer
    behind. Red if the first answer were kept."""
    reads, _ = _capability_reads(monkeypatch, initialized=False, hopper_on={0})
    assert hardware.is_hopper_process() and hardware.is_hopper_process()
    assert reads == [0, 0] and hardware._hopper_devices == {}


def test_a_host_without_cuda_is_not_hopper(monkeypatch):
    monkeypatch.setattr(hardware, "_hopper_devices", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert not hardware.is_hopper_process() and hardware._hopper_devices == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
