"""g8564 revision (the user's request of 2026-12-04; doc ai-research/G8564_PPG_CLIP_AND_ENTROPY.md).
Adopted once with --ppg-clip-30-entropy-0008 at a committed generation after the g8136 restart, then kept.

PPG clip     the PPG value phase clips its total gradient norm at 3.0 (3.1 from the g8136 restart). The PPG Adam is
             kept as it is, without a moment rescale: g5466's fit of the last 30 committed PPG phases at g8564 gives
             factors .99975 (exp_avg) and .99903 (exp_avg_sq), because 7 of their 1,000 steps clipped at 3.1.
Entropy      the PPO entropy weight of every group .001 -> .0008, from the first iteration after the adoption
             (entropy_schedule's coefficient_change field, start generation = adoption + 1). The completed anneal, its
             progress and its reward steps are kept; the anneal's own final .001 stays recorded.
Unchanged    the PPG floor (.25) and beta, both Adams, RNG and replay, the PPO clip (5.9), the soft head (weight 3), the
             teacher, the pool, every rate; the rest of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g8564_revision'
CONTRACT = 'training-revision-g8564/1.0.0'
PPG_GRAD_CLIP = 3.
BASE_PPG_GRAD_CLIP = 3.1  # g8136
ENTROPY_WEIGHT = .0008
BASE_ENTROPY_WEIGHT = .001  # the completed anneal's final
SETTINGS = dict(contract=CONTRACT, ppg_grad_clip=PPG_GRAD_CLIP, entropy_weight=ENTROPY_WEIGHT,
                ppg_adam='kept, no moment rescale')
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g8564 revision')
    return block


def applied(config): return KEY in (config or {})


def entropy_change(block):
    """The entropy schedule field the block sets: every group at .0008 from the generation after the adoption."""
    from .entropy_schedule import coefficient_change
    return coefficient_change(block['from_generation'] + 1, block['entropy_weight'])


def _base(config):
    """The g8136 restart's recipe: PPG clip 3.1 and the completed anneal's PPO entropy weight .001, unchanged."""
    from . import entropy_schedule as S
    from . import training_revision_g8136 as g8136
    schedule = ((config or {}).get('update') or {}).get(S.KEY) or {}
    return (g8136.applied(config) and g8136.ppg_grad_clip(config) == BASE_PPG_GRAD_CLIP
            and schedule.get('mode') == 'on' and S.CHANGE not in schedule and S.RAISE not in schedule
            and schedule.get('final') == dict.fromkeys(S.GROUPS, BASE_ENTROPY_WEIGHT))


def _adopt(config, block):
    from . import entropy_schedule as S
    result = copy.deepcopy(config)
    result['update'][S.KEY][S.CHANGE] = entropy_change(block)
    result[KEY] = copy.deepcopy(block)
    return result


def configure(config, state):
    """`config` with the revision adopted at the committed generation of `state`; kept unchanged afterwards. The entropy
    schedule must adopt it at the next resume (its anneal complete, no reward step waiting)."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g8564 revision follows the g8136 restart at PPG clip 3.1 and PPO entropy weight .001')
    generation = state['iteration']
    require(type(generation) is int and generation >= 0, 'Invalid adoption point')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    from .entropy_schedule import restore_run
    restore_run(result, state)  # the committed schedule takes the change at this resume (checked, not written)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): no entropy change; the block holds the clip."""
    if not applied(config): return config
    from .entropy_schedule import without_change
    result = without_change(config); result.pop(KEY)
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

def ppg_grad_clip(config):
    """The PPG value phase's own clip: 3.0 with the revision, else the g8136 restart's (3.1, ...)."""
    if applied(config): return config[KEY]['ppg_grad_clip']
    from .training_revision_g8136 import ppg_grad_clip as before
    return before(config)


def tag(config):
    return 'ppgclip30-entropy00008' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
