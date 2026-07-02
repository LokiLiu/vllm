# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA Checkpoint/Restore API wrapper for vLLM."""

import ctypes
import os
from ctypes import POINTER, Structure, byref, c_int, c_uint, c_uint64
from enum import Enum

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

CUresult = c_int
CUDA_SUCCESS = 0
cuuint64_t = c_uint64
CUprocessState = c_int

_libcuda = None
_symbols_loaded = False
_symbols_available = False
_pfn_lock = None
_pfn_checkpoint = None
_pfn_restore = None
_pfn_unlock = None
_pfn_get_state = None


class CUcheckpointLockArgs(Structure):
    _fields_ = [
        ("timeoutMs", c_uint),
        ("reserved0", c_uint),
        ("reserved1", cuuint64_t * 7),
    ]


class CUcheckpointCheckpointArgs(Structure):
    _fields_ = [("reserved", cuuint64_t * 8)]


class CUcheckpointRestoreArgs(Structure):
    _fields_ = [
        ("gpuPairs", ctypes.c_void_p),
        ("gpuPairsCount", c_uint),
        ("reserved", ctypes.c_char * (52 - ctypes.sizeof(ctypes.c_void_p))),
        ("reserved1", cuuint64_t),
    ]


class CUcheckpointUnlockArgs(Structure):
    _fields_ = [("reserved", cuuint64_t * 8)]


def _load_symbols() -> bool:
    global _libcuda, _symbols_loaded, _symbols_available
    global _pfn_lock, _pfn_checkpoint, _pfn_restore, _pfn_unlock, _pfn_get_state

    if _symbols_loaded:
        return _symbols_available
    _symbols_loaded = True

    try:
        _libcuda = ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)
    except OSError:
        try:
            _libcuda = ctypes.CDLL("libcuda.so", mode=ctypes.RTLD_GLOBAL)
        except OSError:
            return False

    try:
        _pfn_lock = _libcuda.cuCheckpointProcessLock
        _pfn_lock.restype = CUresult
        _pfn_lock.argtypes = [c_int, POINTER(CUcheckpointLockArgs)]

        _pfn_checkpoint = _libcuda.cuCheckpointProcessCheckpoint
        _pfn_checkpoint.restype = CUresult
        _pfn_checkpoint.argtypes = [c_int, POINTER(CUcheckpointCheckpointArgs)]

        _pfn_restore = _libcuda.cuCheckpointProcessRestore
        _pfn_restore.restype = CUresult
        _pfn_restore.argtypes = [c_int, POINTER(CUcheckpointRestoreArgs)]

        _pfn_unlock = _libcuda.cuCheckpointProcessUnlock
        _pfn_unlock.restype = CUresult
        _pfn_unlock.argtypes = [c_int, POINTER(CUcheckpointUnlockArgs)]

        _pfn_get_state = _libcuda.cuCheckpointProcessGetState
        _pfn_get_state.restype = CUresult
        _pfn_get_state.argtypes = [c_int, POINTER(CUprocessState)]

        _symbols_available = True
    except AttributeError:
        _symbols_available = False

    return _symbols_available


def _lock(pid: int, timeout_ms: int) -> None:
    if not _load_symbols():
        raise RuntimeError("CUDA Checkpoint API not available")

    args = CUcheckpointLockArgs()
    args.timeoutMs = timeout_ms
    args.reserved0 = 0
    for i in range(7):
        args.reserved1[i] = 0

    result = _pfn_lock(c_int(pid), byref(args))
    if result != CUDA_SUCCESS:
        raise RuntimeError(f"cuCheckpointProcessLock failed with error code {result}")


def _checkpoint(pid: int) -> None:
    if not _load_symbols():
        raise RuntimeError("CUDA Checkpoint API not available")

    args = CUcheckpointCheckpointArgs()
    for i in range(8):
        args.reserved[i] = 0

    result = _pfn_checkpoint(c_int(pid), byref(args))
    if result != CUDA_SUCCESS:
        raise RuntimeError(
            f"cuCheckpointProcessCheckpoint failed with error code {result}"
        )


def _restore(pid: int) -> None:
    if not _load_symbols():
        raise RuntimeError("CUDA Checkpoint API not available")

    args = CUcheckpointRestoreArgs()
    args.gpuPairs = None
    args.gpuPairsCount = 0
    args.reserved1 = 0

    result = _pfn_restore(c_int(pid), byref(args))
    if result != CUDA_SUCCESS:
        raise RuntimeError(f"cuCheckpointProcessRestore failed with error code {result}")


def _unlock(pid: int) -> None:
    if not _load_symbols():
        raise RuntimeError("CUDA Checkpoint API not available")

    args = CUcheckpointUnlockArgs()
    for i in range(8):
        args.reserved[i] = 0

    result = _pfn_unlock(c_int(pid), byref(args))
    if result != CUDA_SUCCESS:
        raise RuntimeError(f"cuCheckpointProcessUnlock failed with error code {result}")


def _get_state(pid: int) -> int:
    if not _load_symbols():
        raise RuntimeError("CUDA Checkpoint API not available")

    state = CUprocessState(0)
    result = _pfn_get_state(c_int(pid), byref(state))
    if result != CUDA_SUCCESS:
        raise RuntimeError(
            f"cuCheckpointProcessGetState failed with error code {result}"
        )
    return state.value


class CUProcessState(Enum):
    """CUDA process checkpoint state."""

    RUNNING = 0
    LOCKED = 1
    CHECKPOINTED = 2


class CudaCheckpointer:
    """Wrapper for NVIDIA cuCheckpointProcess* APIs."""

    def __init__(self):
        self._pid = os.getpid()
        self._state = CUProcessState.RUNNING

    @staticmethod
    def is_supported() -> bool:
        return _load_symbols()

    def suspend(self, timeout_ms: int = 30000) -> None:
        if self._state != CUProcessState.RUNNING:
            raise RuntimeError(
                f"Cannot suspend: process is in state {self._state.name}, "
                "expected RUNNING"
            )

        torch.cuda.synchronize()
        logger.info("Suspending GPU state (pid=%d)...", self._pid)

        _lock(self._pid, timeout_ms)
        self._state = CUProcessState.LOCKED

        try:
            _checkpoint(self._pid)
        except Exception as e:
            logger.error("Checkpoint failed, attempting unlock: %s", e)
            try:
                _unlock(self._pid)
                self._state = CUProcessState.RUNNING
            except Exception:
                pass
            raise RuntimeError(f"CUDA checkpoint failed: {e}") from e

        self._state = CUProcessState.CHECKPOINTED
        logger.info("GPU state suspended successfully (pid=%d)", self._pid)

    def resume(self) -> None:
        if self._state != CUProcessState.CHECKPOINTED:
            raise RuntimeError(
                f"Cannot resume: process is in state {self._state.name}, "
                "expected CHECKPOINTED"
            )

        logger.info("Resuming GPU state (pid=%d)...", self._pid)

        _restore(self._pid)
        self._state = CUProcessState.LOCKED
        _unlock(self._pid)
        self._state = CUProcessState.RUNNING
        logger.info("GPU state resumed successfully (pid=%d)", self._pid)

    def get_state(self) -> CUProcessState:
        try:
            state_int = _get_state(self._pid)
            self._state = CUProcessState(state_int)
        except Exception:
            pass
        return self._state

    @property
    def is_checkpointed(self) -> bool:
        return self._state == CUProcessState.CHECKPOINTED
