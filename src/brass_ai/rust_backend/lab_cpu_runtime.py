"""Selected CPU binaries, ONNX Runtime pin and worker placement.

Nothing here changes a frozen job, checkpoint, reward or optimizer. Absent or
unselected, every lane keeps today's GPU path and its original binaries.
"""
import copy
from itertools import zip_longest
import os
from pathlib import Path
import threading

from brass_ai.learning.contracts import require
from .lab_contract import pin

CONTRACT = 'brass-lab-cpu-inference/1.0.0'
BUILD = 'brass-lab-cpu-build/1.0.0'
SELECTOR = 'artifacts/rust-backend/cpu-inference/build.json'
COUNT_CAP_PER_TRAJECTORY_NS = 60_000_000  # Must equal the constant in lab-native-cpu/src/cpu_eval.rs.


def selector(root):
    return Path(root)/SELECTOR


def predecessor_builds(value):
    previous = value.get('previous_collectors', [])
    require(type(previous) is list and
            all(type(key) is str and len(key)==64 and all(c in '0123456789abcdef' for c in key) for key in previous) and
            len(set(previous))==len(previous),
            'Invalid CPU collector predecessor receipts')
    return tuple(previous)


def resolve(root, *, teacher_core=None):
    """Load the prepared build and re-pin every file it depends on."""
    from .lab_backend import checked_pin
    from .lab_cpu_overlay import fingerprint
    path = selector(root)
    require(path.is_file(), 'Prepare CPU inference first: python scripts/prepare-rust-cpu-inference.py')
    receipt = pin(path)
    value = checked_pin(receipt)
    require(value['contract'] == BUILD and value['inference'] == CONTRACT and value['overlay_source'] == fingerprint(root),
            'CPU inference build/source differs; rerun scripts/prepare-rust-cpu-inference.py')
    for key in ('runtime', 'collector', 'teacher', 'tests', 'build_log'):
        require(pin(value[key]['path']) == value[key], 'CPU inference runtime changed: '+key)
    require(teacher_core is None or value['teacher_core'] == teacher_core,
            'CPU teacher was built for a different search core; rerun scripts/prepare-rust-cpu-inference.py')
    require(isinstance(value.get('teacher_execution_core'),str) and len(value['teacher_execution_core'])==64,
            'CPU teacher coverage core is missing; rerun scripts/prepare-rust-cpu-inference.py')
    predecessor_builds(value)
    return dict(value, receipt=receipt)


def ordinary_build(root, gpu):
    """Same producer shape as the GPU build, with its own runtime identity."""
    value = resolve(root)
    previous = gpu.get('_previous_build_sha256s', ())
    allowed = tuple(dict.fromkeys((gpu['_receipt_sha256'], *previous, *predecessor_builds(value))))
    result = dict(copy.deepcopy({k: v for k, v in gpu.items() if not k.startswith('_')}),
                  collector=value['collector'], _receipt_sha256=value['receipt']['sha256'])
    result['_previous_build_sha256s'] = allowed
    return result, value


def accept_cached_cpu_work(root, build):
    """A GPU rollback may reuse families published by the CPU collector.

    Each cached family is still fully re-validated by a publisher before use.
    Without a prepared CPU build the GPU path is returned untouched.
    """
    path = selector(root)
    if not path.is_file():
        return build
    from .lab_backend import checked_pin
    receipt = pin(path)
    value = checked_pin(receipt)
    require(value.get('contract')==BUILD and value.get('inference')==CONTRACT,
            'Unknown CPU collector receipt')
    previous = build.get('_previous_build_sha256s',
                         (build['_previous_build_sha256'],) if '_previous_build_sha256' in build else ())
    return dict(build, _previous_build_sha256s=tuple(dict.fromkeys(
        (*previous, receipt['sha256'], *predecessor_builds(value)))))


def core_allocation(count, *, held=None):
    """Spread workers across sockets, preferring one CPU per physical core."""
    if not hasattr(os, 'sched_getaffinity'):
        return []
    cpus = sorted(os.sched_getaffinity(0))
    sockets = {}
    siblings = {}
    for cpu in cpus:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:
            socket = (topology/'physical_package_id').read_text().strip()
        except OSError:
            socket = '0'
        try:
            core = (topology/'thread_siblings_list').read_text().strip()
        except OSError:
            core = str(cpu)
        key = (socket, core)
        rank = siblings.get(key, 0)
        siblings[key] = rank+1
        sockets.setdefault(socket, {}).setdefault(rank, []).append(cpu)
    ordered = []
    for rank in range(max(siblings.values(), default=0)):
        pools = [sockets[key].get(rank, ()) for key in sorted(sockets)]
        ordered.extend(cpu for wave in zip_longest(*pools) for cpu in wave if cpu is not None)
    if held is not None:
        # Small retries should use available CPUs even when the first cores
        # in topology order are all running teacher tables.
        ordered.sort(key=held)
    return [ordered[i % len(ordered)] for i in range(count)]


class CorePlan:
    """The logical CPUs that teacher tables hold while ordinary games run beside them.

    Start the longer teacher games first. Ordinary lanes use the remaining
    CPUs and can claim a teacher CPU after its final search has stopped.
    """
    def __init__(self, cores):
        self.cores = frozenset(cores)
        self.lock = threading.Lock()
        self.freed = []
        self.released = None
        self.failed = None
        self.error = None

    def holds(self, core):
        with self.lock:
            return core in self.cores and core not in self.freed

    def release(self, core):
        with self.lock:
            if core not in self.cores or core in self.freed:
                return
            self.freed.append(core)
            listener = self.released
        if listener is not None:
            listener(core)

    def attach(self, released, failed):
        """Connect the ordinary pool; a table may already have finished or failed."""
        with self.lock:
            self.released, self.failed = released, failed
            freed, error = list(self.freed), self.error
        for core in freed:
            released(core)
        if error is not None:
            failed(error)

    def detach(self):
        with self.lock:
            self.released = self.failed = None

    def fail(self, error):
        with self.lock:
            if self.error is not None:return
            self.error = error
            failed = self.failed
        if failed is not None:
            failed(error)


def count_search_limits(inference):
    """The worker's fixed-count caps, so verified turns are not refused; None if timed."""
    if inference is None or inference['budget'].get('mode') != 'count':
        return None
    budget = inference['budget']
    return dict(full=max(4_000_000_000, budget['full']*COUNT_CAP_PER_TRAJECTORY_NS),
                fast=max(800_000_000, budget['fast']*COUNT_CAP_PER_TRAJECTORY_NS))


def raise_open_file_limit(target=65536):
    """64 lanes need more pipes than a default soft limit comfortably allows."""
    try:
        import resource
    except ImportError:
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def pin_process(cpu):
    """Children inherit this, so a lane and its Rust worker share one core."""
    if cpu is not None and hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {cpu})


def pin_child(pid, cpu):
    if cpu is not None and hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(pid, {cpu})


NODES = Path('/sys/devices/system/node')


def _cpulist(text):
    """The CPUs of a sysfs cpulist such as '0-15,32-47'."""
    cpus = set()
    for part in text.strip().split(','):
        if part:
            low, _, high = part.partition('-')
            cpus.update(range(int(low), int(high or low)+1))
    return cpus


def numa_masks(cpus, root=NODES):
    """g7765: {cpu: (node, mask)}, the NUMA node of each CPU and that node's CPUs this process may run on.

    (None, None) for an unpinned lane (None), a CPU in no node, or where there is no node topology (Windows, no
    sysfs); callers then keep their unconfined behavior."""
    nodes = {}
    if hasattr(os, 'sched_getaffinity'):
        allowed = os.sched_getaffinity(0)
        try:
            for path in Path(root).glob('node[0-9]*'):
                mask = frozenset(_cpulist((path/'cpulist').read_text()) & allowed)
                if mask: nodes[int(path.name[4:])] = mask
        except (OSError, ValueError):
            nodes = {}
    masks = {}
    for cpu in cpus:
        node = next((n for n, mask in sorted(nodes.items()) if cpu in mask), None)
        masks[cpu] = (node, nodes[node]) if node is not None else (None, None)
    return masks


def confine(pid, cpus):
    """g7765: every current thread of process ``pid`` (Linux) to ``cpus``; the threads it creates later inherit it."""
    if not cpus or not hasattr(os, 'sched_setaffinity'):
        return
    try:
        threads = [int(tid) for tid in os.listdir(f'/proc/{pid}/task')]
    except OSError:
        threads = [pid]
    for tid in threads:
        try:
            os.sched_setaffinity(tid, cpus)
        except ProcessLookupError:
            pass  # A thread that already ended; a process that ended fails at its first read.


def worker_settings(root, block, service, identities, value, *, search_delta=False):
    """Runtime pin plus bundles for the models one collection will use (head-less unless a blend reads the head)."""
    from .lab_cpu_models import ensure
    bundles, exported = ensure(root, service.models, identities, materialize=getattr(service, 'materialize', None),
                               search_delta=search_delta)
    return dict(contract=CONTRACT, runtime=dict(path=value['runtime']['path'], sha256=value['runtime']['sha256']),
                bundles=bundles, exported_bundles=exported, model_cache=block['model_cache'], pinning=block['pinning'])


def ordinary_plan(root, gpu_build, service, jobs, block):
    identities = [p['model_id'] for job in jobs for p in job['policies'] if p['kind'] == 'neural']
    build, value = ordinary_build(root, gpu_build)
    return build, worker_settings(root, block, service, identities, value)


def teacher_plan(root, build, service, jobs, block):
    from .lab_cpu_models import needs_search_delta
    value = resolve(root, teacher_core=build['core_source'])
    # g4551: the search head runs only for tables that blend it (w > 0); at w = 0 the head-less bundle.
    settings = worker_settings(root, block, service, [jobs[0]['expected']['model_id']], value,
                               search_delta=needs_search_delta(jobs))
    bundle = settings['bundles'][jobs[0]['expected']['model_id']]
    inference = dict(contract=CONTRACT, runtime=settings['runtime'], bundle=bundle, budget=copy.deepcopy(block['teacher_budget']))
    return dict(binary=value['teacher']['path'], core_source=value['teacher_execution_core'], inference=inference, receipt=value['receipt'], exported_bundles=settings['exported_bundles'],
                pinning=block['pinning'])


def rating_settings(root, block, service, identities):
    from .lab_cpu_models import ensure
    bundles, exported = ensure(root, service.models, identities, materialize=getattr(service, 'materialize', None))
    return dict(contract=CONTRACT, bundles=bundles, exported_bundles=exported)
