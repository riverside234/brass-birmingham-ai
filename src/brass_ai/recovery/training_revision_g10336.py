"""g10336 revision (the user's request of 2026-12-10; doc
ai-research/training/generation-notes/g8000-g9999/G9966_TEACHER_BETA_ETA.md, section g10336).
Adopted once with --teacher-beta-rho-095 at a committed generation after the g9966 revision, then kept.

Teacher beta  the adaptive teacher beta's norm averages keep .95 of their last value per iteration (was .9), from the
              iteration after the adoption (adaptive_teacher_beta.advance), on top of g9966's step eta .05. Beta's
              iteration-to-iteration changes fall by about another third (the user's replay of 260 iterations: average
              1.94e-5 -> 1.33e-5); beta follows real drift in the norm ratio about 38 iterations behind (was 28).
Unchanged     eta (.05, g9966); teacher_phase.adaptive_beta (the reviewed controller, contract 1.0.0) and the saved
              controller state (beta, norm EMAs, update count); the share target, the beta bounds, the remeasurement
              rule; the rest of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g10336_revision'
CONTRACT = 'training-revision-g10336/1.0.0'
TEACHER_BETA_RHO = .95
BASE_TEACHER_BETA_RHO = .9  # adaptive_teacher_beta.RHO
SETTINGS = dict(contract=CONTRACT, teacher_beta_rho=TEACHER_BETA_RHO)
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g10336 revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    """The g9966 revision's recipe: the teacher on under the reviewed adaptive controller with the step eta .05."""
    from . import adaptive_teacher_beta as adaptive
    from . import training_revision_g9966 as g9966
    if not g9966.applied(config): return False
    phase = (config or {}).get('teacher_phase') or {}
    return (phase.get('mode') == 'on' and phase.get(adaptive.KEY) == adaptive.settings()
            and adaptive.RHO == BASE_TEACHER_BETA_RHO)


def _adopt(config, block):
    result = copy.deepcopy(config)
    result[KEY] = copy.deepcopy(block)
    return result


def configure(config, state):
    """`config` with the revision adopted at the committed generation of `state`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g10336 revision follows the g9966 revision (adaptive teacher beta eta .05)')
    generation = state['iteration']
    require(type(generation) is int and generation >= 0, 'Invalid adoption point')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition)."""
    if not applied(config): return config
    result = copy.deepcopy(config)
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


def teacher_beta_rho(config):
    """The adaptive teacher beta's norm-average weight: .95 with the revision, else the reviewed controller's (.9)."""
    if applied(config): return config[KEY]['teacher_beta_rho']
    from . import adaptive_teacher_beta as adaptive
    return adaptive.RHO


def tag(config):
    return 'betarho095' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
