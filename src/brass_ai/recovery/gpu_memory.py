"""g6547: the trainer's GPU memory per iteration phase.

`torch.cuda.max_memory_allocated` was the process's peak since start, so the reports could not say which phase set
it (39.5 GB at g6546 against 11.5 GB held after PPO). At each phase boundary `Phases.mark` records the phase's own
peak allocated and reserved bytes and what stays allocated, then restarts the peak counters. After this the `memory`
reports' peak fields (telemetry.memory) are peaks since the previous boundary, not since the process started.

g6969: measurement only. The g6547 release of the allocator's free blocks after each phase (`empty_cache`) is gone:
the next phase reuses the cached blocks instead of allocating from the driver again, and a stopped trainer frees
the GPU by exiting (step5.exit_guard).
"""
import torch


class Phases:
    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == 'cuda' and torch.cuda.is_available()
        self.phases = {}

    def mark(self, name):
        """The phase that just ended: its peaks since the previous mark and what it leaves allocated and reserved."""
        if not self.cuda: return
        d = self.device
        self.phases[name] = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(d),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(d),
                                 allocated_bytes=torch.cuda.memory_allocated(d), reserved_bytes=torch.cuda.memory_reserved(d))
        torch.cuda.reset_peak_memory_stats(d)

    def take(self):
        """This iteration's phases (then cleared), or None off CUDA."""
        if not self.cuda: return None
        phases, self.phases = self.phases, {}
        return dict(phases=phases, scope='Per phase since the previous boundary: peak allocated/reserved bytes and the '
                    'bytes still allocated and reserved at its end; cached blocks stay with the trainer')
