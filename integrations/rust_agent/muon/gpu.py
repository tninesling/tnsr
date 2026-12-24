"""Exclusive physical GPU 0 turns for the opt-in CUDA gate and pilot."""
import fcntl
import os
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import monotonic, sleep

from ..contracts import require
from ..long_context.bench import device


def _compute():
    # An explicitly named, small desktop process may share a display GPU.
    desktop = os.environ.get("TNSR_DESKTOP_GPU_PID")
    active = set()
    for row in device.query("compute-apps=pid,used_gpu_memory").splitlines():
        pid, size = map(str.strip, row.split(","))
        if pid != desktop or int(size) >= 64:
            active.add(int(pid))
    return active


@contextmanager
def _queue(root, label):
    """Use the existing handoff lock, never create or replace its inode."""
    marker = root / "tnsr.waiting"
    with (root / "gpu.lock").open("r+") as lock:
        with marker.open("x") as f:
            print(os.getpid(), label, file=f)
        try:
            end = monotonic() + 60
            while (root / "forty-five.waiting").exists() and monotonic() < end:
                sleep(1)
            fcntl.flock(lock, fcntl.LOCK_EX)
        finally:
            marker.unlink(missing_ok=True)
        yield


@contextmanager
def turn(label):
    """Yield a device-memory sampler after acquiring locks and verifying idle."""
    with ExitStack() as locks:
        shared = os.environ.get("TNSR_GPU_QUEUE")
        if shared:
            locks.enter_context(_queue(Path(shared), label))
        local = locks.enter_context(Path(os.environ.get(
            "TNSR_GPU_LOCK", "/tmp/tnsr-bench.cuda0.lock")).open("a"))
        fcntl.flock(local, fcntl.LOCK_EX)
        for _ in range(12):
            point = device.snapshot()
            require(not _compute(), "uncoordinated GPU process")
            require(point["free_mib"] >= 12288, "under 12 GiB available")
            if point["percent"] < 20:
                break
            sleep(1)
        else:
            raise RuntimeError("GPU busy")
        uuid = point["uuid"]
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        require(previous in (None, "0", uuid), "CUDA_VISIBLE_DEVICES conflicts with physical GPU 0")

        def sample(pid=None):
            if pid is not None:
                require(not _compute() - {pid}, "concurrent GPU compute job")
            info = device.snapshot()
            require(info["uuid"] == uuid and info["free_mib"] >= 1024, "GPU identity or memory reserve")
            return info["used_mib"]

        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        try:
            yield sample
        finally:
            if previous is None:
                del os.environ["CUDA_VISIBLE_DEVICES"]
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous
            # Callers wait for their workers before exiting the context.
            end = monotonic() + 15
            while _compute() and monotonic() < end:
                sleep(1)
