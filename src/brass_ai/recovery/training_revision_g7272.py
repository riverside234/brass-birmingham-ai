"""g7272 teacher cotton off (the user's request of 2026-12-02; doc ai-research/G7272_TEACHER_COTTON_OFF.md).
Adopted once with --teacher-cotton-off at a committed generation on top of the g7119 restart, then kept.

Cotton tables  none: no training table and no held-out table of the teacher's search games plays with cotton
               exploration (the g7119 restart had 1 in 10 of each at .15). Every table plays as the other 9 in 10
               did: its job carries no cotton block, so the CPU workers need no change.
Kept           the g7119 block with its (now unused) cotton settings, and with it the teacher buffer's identity: the
               labels already in the buffer (those of the last cotton tables included, which age out within its 4
               iterations) and the teacher beta with its adaptive state stay.
Unchanged      the PPO self-play (no cotton tables since g4551) and the rest of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g7272_teacher_cotton_off'
CONTRACT = 'training-revision-g7272/1.0.0'
SETTINGS = dict(contract=CONTRACT, teacher_cotton_tables=dict(train=0, heldout=0))
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0,
            'Invalid g7272 teacher cotton revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    from . import training_revision_g7119 as g7119
    return g7119.applied(config) and g7119.teacher_cotton(config) is not None


def configure(config, generation):
    """`config` with the revision adopted at committed generation `generation`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), "The g7272 revision turns off the g7119 restart's teacher cotton tables")
    require(type(generation) is int and generation >= 0, 'Invalid adoption point')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    return result


def _adopt(config, block):
    result = copy.deepcopy(config)
    result[KEY] = copy.deepcopy(block)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): the g7119 restart's 1 in 10 cotton tables."""
    if not applied(config): return config
    result = copy.deepcopy(config); result.pop(KEY)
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


def no_cotton_tables(config):
    """True when no teacher table, training or held-out, plays with cotton exploration."""
    return applied(config)


def tag(config):
    return 'teachercotton0' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
