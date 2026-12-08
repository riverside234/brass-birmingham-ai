"""g9403 revision (the user's request of 2026-12-08; doc ai-research/G9403_ENTROPY_AND_SOFT_WEIGHT.md).
Adopted once with --entropy-0005 at a committed generation after the g8994 revision, then kept.

Entropy      the PPO entropy weight of every group .00064 -> .0005 from the first iteration after the adoption: a
             third step of entropy_schedule's coefficient_change (the 2.0.0 list; g8564's step from g8565 and g8994's
             from g8995 kept). The completed anneal, its progress and its reward steps are kept.
Unchanged    the g8994 pool readmission, PPG clip 3.0 and its Adam, the PPG floor and beta, the PPO clip, the teacher,
             the pool, every rate; the rest of the recipe.
The same request's soft head weight 3 -> 4.5 x beta (the user's revision of it from 5) is the soft block's own reviewed
weight change (training_revision_g3423.set_weight with --soft-policy-weight 4.5; 4.5 added to the reviewed weights), not
part of this block.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g9403_revision'
CONTRACT = 'training-revision-g9403/1.0.0'
ENTROPY_WEIGHT = .0005
BASE_ENTROPY_WEIGHT = .00064  # g8994
SETTINGS = dict(contract=CONTRACT, entropy_weight=ENTROPY_WEIGHT)
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g9403 revision')
    return block


def applied(config): return KEY in (config or {})


def _g8994_change(config):
    from . import training_revision_g8994 as g8994
    return g8994.entropy_change(config, config[g8994.KEY])


def entropy_change(config, block):
    """The entropy schedule field with the block: g8994's two steps (.0008 from g8565, .00064 from g8995), then every
    group at .0005 from the generation after the adoption."""
    from .entropy_schedule import later_change
    return later_change(_g8994_change(config), block['from_generation'] + 1, block['entropy_weight'])


def _base(config):
    """The g8994 revision's recipe: its two entropy steps (.00064 last) in force."""
    from . import entropy_schedule as S
    from . import training_revision_g8994 as g8994
    if not g8994.applied(config): return False
    schedule = ((config or {}).get('update') or {}).get(S.KEY) or {}
    return (schedule.get('mode') == 'on' and S.RAISE not in schedule
            and schedule.get(S.CHANGE) == _g8994_change(config)
            and config[g8994.KEY]['entropy_weight'] == BASE_ENTROPY_WEIGHT)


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
    require(_base(config), 'The g9403 revision follows the g8994 revision (PPO entropy weight .00064)')
    generation = state['iteration']
    require(type(generation) is int and generation >= 0, 'Invalid adoption point')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    from .entropy_schedule import restore_run
    restore_run(result, state)  # the committed schedule takes the new step at this resume (checked, not written)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): g8994's two entropy steps."""
    if not applied(config): return config
    from . import entropy_schedule as S
    result = copy.deepcopy(config)
    result['update'][S.KEY][S.CHANGE] = _g8994_change(result)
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


def tag(config):
    return 'entropy00005' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
