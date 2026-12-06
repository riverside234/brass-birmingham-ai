"""g8994 revision (the user's request of 2026-12-06; doc ai-research/G8994_POOL_READMIT_ENTROPY_GPU_CAP.md).
Adopted once with --readmit-top3-entropy-00064 at a committed generation after the g8564 revision, then kept.

Pool         the history pool's strength route (pool_distinctness.finish) no longer refuses a top-3 checkpoint of the
             latest PL fit because it was evicted from the pool before (status evicted_before). The rest of the route
             is unchanged: only when the boundary admitted nothing by the distinct route, at most one per admission
             boundary, its weights still kept, its divergence to the nearest member at least half the threshold, room
             made by the unchanged eviction rule (PL top-3 members protected), the PFSP prior. The pool's own config
             and state are unchanged: the recipe holds the switch and league passes it to the admission.
Entropy      the PPO entropy weight of every group .0008 -> .00064 from the first iteration after the adoption: a
             second step of entropy_schedule's coefficient_change (the 2.0.0 list; g8564's step from g8565 kept). The
             completed anneal, its progress and its reward steps are kept.
Unchanged    PPG clip 3.0 and its Adam, the PPG floor and beta, the PPO clip, the soft head, the teacher, the pool's
             capacity, admission threshold and eviction, every rate; the rest of the recipe.
The GPU memory cap (--gpu-memory-cap-gib, recovery.gpu_memory) is an execution setting of each call, not part of it.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g8994_revision'
CONTRACT = 'training-revision-g8994/1.0.0'
ENTROPY_WEIGHT = .00064
BASE_ENTROPY_WEIGHT = .0008  # g8564
SETTINGS = dict(contract=CONTRACT, pool_strength=dict(readmit_evicted=True), entropy_weight=ENTROPY_WEIGHT)
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g8994 revision')
    return block


def applied(config): return KEY in (config or {})


def _g8564_change(config):
    from . import training_revision_g8564 as g8564
    return g8564.entropy_change(config[g8564.KEY])


def entropy_change(config, block):
    """The entropy schedule field with the block: g8564's step (.0008 from g8565), then every group at .00064 from the
    generation after the adoption."""
    from .entropy_schedule import later_change
    return later_change(_g8564_change(config), block['from_generation'] + 1, block['entropy_weight'])


def _base(config):
    """The g8564 revision's recipe: its one entropy step (.0008) in force, a self-play distinctness pool."""
    from . import entropy_schedule as S
    from . import training_revision_g8564 as g8564
    from .pool_distinctness import configured
    if not g8564.applied(config): return False
    schedule = ((config or {}).get('update') or {}).get(S.KEY) or {}
    return (schedule.get('mode') == 'on' and S.RAISE not in schedule
            and schedule.get(S.CHANGE) == _g8564_change(config)
            and config[g8564.KEY]['entropy_weight'] == BASE_ENTROPY_WEIGHT
            and configured(config.get('opponent_pool')))


def _adopt(config, block):
    from . import entropy_schedule as S
    result = copy.deepcopy(config)
    result['update'][S.KEY][S.CHANGE] = entropy_change(config, block)
    result[KEY] = copy.deepcopy(block)
    return result


def configure(config, state):
    """`config` with the revision adopted at the committed generation of `state`; kept unchanged afterwards. The entropy
    schedule must take the new step at the next resume (its anneal complete, no reward step waiting)."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g8994 revision follows the g8564 revision (PPO entropy weight .0008) on a distinctness '
                           'history pool')
    generation = state['iteration']
    require(type(generation) is int and generation >= 0, 'Invalid adoption point')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    from .entropy_schedule import restore_run
    restore_run(result, state)  # the committed schedule takes the new step at this resume (checked, not written)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): g8564's one entropy step; the pool rule is in the block."""
    if not applied(config): return config
    from . import entropy_schedule as S
    result = copy.deepcopy(config)
    result['update'][S.KEY][S.CHANGE] = _g8564_change(result)
    result.pop(KEY)
    return result


def project(old, new):
    """`old` with `new`'s revision when it is adopted or kept; None when it is removed or changed."""
    a, b = (old or {}).get(KEY), (new or {}).get(KEY)
    if a == b: return old
    if a is not None: return None
    try:
        validate(b)
        if not _base(old): return None
    except (ValueError, KeyError, TypeError):
        return None
    return _adopt(old, b)


# ---- settings read by the training code --------------------------------------------------------

def readmit_evicted(config):
    """Whether the history pool's strength route may admit a top-3 checkpoint evicted before (pool_distinctness)."""
    return applied(config) and config[KEY]['pool_strength']['readmit_evicted'] is True


def tag(config):
    return 'top3readmit-entropy000064' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
