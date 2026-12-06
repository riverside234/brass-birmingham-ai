"""g6547: the trainer's GPU memory per iteration phase.

`torch.cuda.max_memory_allocated` was the process's peak since start, so the reports could not say which phase set
it (39.5 GB at g6546 against 11.5 GB held after PPO). At each phase boundary `Phases.mark` records the phase's own
peak allocated and reserved bytes and what stays allocated, then restarts the peak counters. After this the `memory`
reports' peak fields (telemetry.memory) are peaks since the previous boundary, not since the process started.

g6969: measurement only. The g6547 release of the allocator's free blocks after each phase (`empty_cache`) is gone:
the next phase reuses the cached blocks instead of allocating from the driver again, and a stopped trainer frees
the GPU by exiting (step5.exit_guard).

g8994: an optional cap on the trainer's reserved GPU memory (step5 train --gpu-memory-cap-gib; doc
ai-research/G8994_POOL_READMIT_ENTROPY_GPU_CAP.md). Without it nothing here changes. With it:
- `set_cap` limits the process's CUDA caching allocator to the cap (torch.cuda.set_per_process_memory_fraction).
  A block that would take the reserved bytes past the cap first makes the allocator return its free cached blocks
  to the driver and retry; only live tensors past the cap raise out-of-memory.
- The cap is never below FLOOR_GIB, the least the training needs with every optional GPU store off: at g8988-g8993
  the largest phase peak without the PPO device rows was 5.9 GiB (the value phase: 13.6 GiB peak less 7.7 GiB of
  rows), so 8 GiB leaves 2 GiB for fragmentation. A smaller request is raised to the floor.
- The optional GPU stores fit themselves under the cap: PPO's device rows (updates.DeviceRows) and the teacher term's
  staged rows (teacher_term.StagedRows) are staged only when `room` holds them with HEADROOM_BYTES left for the rest
  of the iteration (otherwise the host path, as when they are over their own limits), and the caches sized from the
  device's free memory (PPG policy inputs, calibration, probe) read `free_bytes`, which the cap bounds.
"""
import copy
import math

import torch

from brass_ai.learning.contracts import require

GIB = 2 ** 30
FLOOR_GIB = 8.
# What an iteration allocates beside the optional stores once they are staged at PPO: about 1.5 GiB more during PPO
# that stays through the value phase, and the value phase's own 4.3 GiB (g8988-g8993), with .7 GiB to spare.
HEADROOM_BYTES = int(6.5 * GIB)
_CAP = None


def set_cap(device, gib):
    """Cap this process's reserved memory on `device` at `gib` GiB (at least FLOOR_GIB). Returns its receipt; None for
    no cap."""
    global _CAP
    if gib is None: return None
    require(type(gib) in (int, float) and math.isfinite(gib) and gib > 0, 'The GPU memory cap is a positive GiB value')
    d = torch.device(device)
    require(d.type == 'cuda' and torch.cuda.is_available(), 'The GPU memory cap applies to a CUDA trainer')
    d = torch.device('cuda', torch.cuda.current_device() if d.index is None else d.index)
    total = torch.cuda.get_device_properties(d).total_memory
    cap = int(max(float(gib), FLOOR_GIB) * GIB)
    require(cap <= total, f'The GPU memory cap {cap / GIB:g} GiB is above the device\'s {total / GIB:.1f} GiB')
    torch.cuda.set_per_process_memory_fraction(cap / total, d)
    _CAP = dict(requested_gib=float(gib), cap_bytes=cap, floor_gib=FLOOR_GIB, raised_to_floor=float(gib) < FLOOR_GIB,
                device=str(d), total_bytes=total, fraction=cap / total, headroom_bytes=HEADROOM_BYTES)
    return copy.deepcopy(_CAP)


def cap():
    """The cap's receipt, or None without one."""
    return copy.deepcopy(_CAP)


def room(device, headroom=HEADROOM_BYTES):
    """The bytes an optional GPU store on `device` may take now under the cap, keeping `headroom` for the rest of the
    iteration; None without a cap (or off CUDA), when only the store's own limit applies."""
    if _CAP is None or torch.device(device).type != 'cuda': return None
    return max(0, _CAP['cap_bytes'] - torch.cuda.memory_allocated(device) - headroom)


def free_bytes(device):
    """The device's free bytes (torch.cuda.mem_get_info); under the cap, at most the cap less what is allocated now
    (this process's free cached blocks count as free, since the allocator returns them before failing)."""
    free = torch.cuda.mem_get_info(device)[0]
    if _CAP is None: return free
    allocated = torch.cuda.memory_allocated(device)
    return max(0, min(free + torch.cuda.memory_reserved(device) - allocated, _CAP['cap_bytes'] - allocated))


class Phases:
    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == 'cuda' and torch.cuda.is_available()
        self.phases = {}
        self.retries = self._retries()

    def _retries(self):
        """Under the cap: the allocator's cumulative (cache-release retries, out-of-memory errors); else None."""
        if _CAP is None or not self.cuda: return None
        stats = torch.cuda.memory_stats(self.device)
        return stats.get('num_alloc_retries', 0), stats.get('num_ooms', 0)

    def mark(self, name):
        """The phase that just ended: its peaks since the previous mark and what it leaves allocated and reserved."""
        if not self.cuda: return
        d = self.device
        self.phases[name] = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(d),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(d),
                                 allocated_bytes=torch.cuda.memory_allocated(d), reserved_bytes=torch.cuda.memory_reserved(d))
        retries = self._retries()
        if retries is not None:
            # g8994: how often the cap made the allocator return cached blocks and retry in this phase.
            before = self.retries or (0, 0)
            self.phases[name].update(alloc_retries=retries[0] - before[0], ooms=retries[1] - before[1])
            self.retries = retries
        torch.cuda.reset_peak_memory_stats(d)

    def take(self):
        """This iteration's phases (then cleared), or None off CUDA."""
        if not self.cuda: return None
        phases, self.phases = self.phases, {}
        result = dict(phases=phases, scope='Per phase since the previous boundary: peak allocated/reserved bytes and the '
                      'bytes still allocated and reserved at its end; cached blocks stay with the trainer')
        if _CAP is not None:
            result['cap'] = cap()
            result['scope'] += ('; under the cap the allocator returns cached blocks before it would pass it '
                                '(alloc_retries) and the optional device stores are staged only with room left')
        return result
