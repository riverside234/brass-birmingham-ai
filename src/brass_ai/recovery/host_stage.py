"""g6969: host-to-device staging of row arrays through two page-locked buffers kept for the process's life.

PPO's device rows (6.5 GB actor, 1.7 GB critic at g6968) and the teacher term's staged rows (1.2 GB) were built by
concatenating rows into fresh host arrays and copying them from pageable memory. On the lab that copy ran in two
modes for weeks, under the g6120 code as under g6547's: about 5 GB/s, or about 0.6 GB/s for a run of iterations
(actor build 1.5 s against 11-14 s, PPO 20 s against 33-35 s), while the value phase's 3.2 GB of pinned transfers
per iteration took 0.19 s in both. Here each chunk of rows is concatenated straight into one of two pinned buffers
and copied asynchronously while the next chunk is packed; a buffer is refilled only after its previous copy has
finished (a CUDA event). The device tensor holds exactly the bytes the pageable path wrote: zeros in the `lead`
rows, then the pieces in order, each cast to the tensor's dtype as `np.concatenate` casts.

Cost: 2 x CHUNK_BYTES (256 MiB) of page-locked host memory from the first CUDA staging until the process exits.
"""
import threading

import numpy as np
import torch

from brass_ai.learning.contracts import require

CHUNK_BYTES = 128 * 1024 ** 2
_NUMPY = {}
_LOCK = threading.Lock()


class _Buffers:
    """Two reusable host chunks and the event of each chunk's last copy."""

    def __init__(self, pinned):
        self.pinned = pinned
        self.host = [torch.empty(CHUNK_BYTES, dtype=torch.uint8, pin_memory=pinned) for _ in range(2)]
        self.events = [None, None]
        self.turn = 0

    def take(self):
        k = self.turn; self.turn ^= 1
        if self.events[k] is not None: self.events[k].synchronize()
        self.events[k] = None
        return k

    def copied(self, k):
        if self.pinned:
            event = torch.cuda.Event(); event.record(); self.events[k] = event

    def drain(self):
        for k, event in enumerate(self.events):
            if event is not None: event.synchronize(); self.events[k] = None


_BUFFERS = {}
# Tests run the buffered path on the CPU with ordinary (unpinned) buffers.
on_cpu = False


def _buffers(device):
    if device.type == 'cuda':
        if 'cuda' not in _BUFFERS: _BUFFERS['cuda'] = _Buffers(True)
        return _BUFFERS['cuda']
    if on_cpu:
        if 'cpu' not in _BUFFERS: _BUFFERS['cpu'] = _Buffers(False)
        return _BUFFERS['cpu']
    return None


def numpy_dtype(dtype):
    if dtype not in _NUMPY: _NUMPY[dtype] = torch.empty(0, dtype=dtype).numpy().dtype
    return _NUMPY[dtype]


def fill(pieces, rows, tail, dtype, device, lead=0):
    """One device tensor [lead + rows, *tail]: `lead` zero rows, then the arrays `pieces` ([k, *tail] each) in order."""
    device = torch.device(device); tail = tuple(tail)
    out = torch.zeros((lead + rows, *tail), dtype=dtype, device=device)
    with _LOCK:
        buffers = _buffers(device)
        width = int(np.prod(tail, dtype=np.int64)) * out.element_size()
        capacity = CHUNK_BYTES // width if width else 0
        np_dtype = numpy_dtype(dtype)
        cursor = lead; chunk = []; count = 0

        def flush():
            nonlocal cursor, chunk, count
            if not chunk: return
            require(cursor + count <= lead + rows, 'Staged row count differs')
            if buffers is not None and count <= capacity:
                k = buffers.take()
                host = buffers.host[k][:count * width].view(dtype).view(count, *tail)
                np.concatenate(chunk, out=host.numpy())
                out[cursor:cursor + count].copy_(host, non_blocking=buffers.pinned)
                buffers.copied(k)
            else:
                # Without buffers (CPU), or one piece wider than a buffer: the original pageable copy.
                out[cursor:cursor + count].copy_(torch.from_numpy(np.ascontiguousarray(np.concatenate(chunk).astype(np_dtype, copy=False))))
            cursor += count; chunk = []; count = 0

        try:
            for piece in pieces:
                rows_in = len(piece)
                if chunk and count + rows_in > max(capacity, 1): flush()
                chunk.append(piece); count += rows_in
                if count >= capacity: flush()
            flush()
        finally:
            # The buffers are reused by the next fill; every copy out of them has finished before they are.
            if buffers is not None: buffers.drain()
        require(cursor == lead + rows, 'Staged row count differs')
    return out
