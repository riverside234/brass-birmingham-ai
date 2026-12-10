"""g9966 revision (the user's request of 2026-12-10; doc
ai-research/training/generation-notes/g8000-g9999/G9966_TEACHER_BETA_ETA.md).
Adopted once with --teacher-beta-eta-005 at a committed generation after the g9680 revision, then kept.

Teacher beta  the adaptive teacher beta's step toward its desired value .1 -> .05 per iteration
              (adaptive_teacher_beta.advance: beta = (1 - eta) beta + eta desired), from the iteration after the
              adoption. Beta's iteration-to-iteration changes fall by about a third (the user's replay of 260
              iterations: average -36%, P95 -40%, max -48%); beta follows real drift in the norm ratio and share-target
              edits about twice as slowly (half the gap closes in about 14 iterations, was 7).
Unchanged     teacher_phase.adaptive_beta (the reviewed controller: rho .9, epsilon, contract 1.0.0) and the saved
              controller state (beta, norm EMAs, update count), the share target (.065), the beta bounds, the
              remeasurement rule; the rest of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g9966_revision'
CONTRACT = 'training-revision-g9966/1.0.0'
TEACHER_BETA_ETA = .05
BASE_TEACHER_BETA_ETA = .1  # adaptive_teacher_beta.ETA
SETTINGS = dict(contract=CONTRACT, teacher_beta_eta=TEACHER_BETA_ETA)
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g9966 revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    """The g9680 revision's recipe with the teacher on under the reviewed adaptive controller (eta .1)."""
    from . import adaptive_teacher_beta as adaptive
    from . import training_revision_g9680 as g9680
    if not g9680.applied(config): return False
    phase = (config or {}).get('teacher_phase') or {}
    return (phase.get('mode') == 'on' and phase.get(adaptive.KEY) == adaptive.settings()
            and adaptive.ETA == BASE_TEACHER_BETA_ETA)


def _adopt(config, block):
    result = copy.deepcopy(config)
    result[KEY] = copy.deepcopy(block)
    return result


def configure(config, state):
    """`config` with the revision adopted at the committed generation of `state`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g9966 revision follows the g9680 revision with the teacher on under the adaptive '
                           'teacher beta (eta .1)')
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


def teacher_beta_eta(config):
    """The adaptive teacher beta's step: .05 with the revision, else the reviewed controller's (.1)."""
    if applied(config): return config[KEY]['teacher_beta_eta']
    from . import adaptive_teacher_beta as adaptive
    return adaptive.ETA


def tag(config):
    return 'betaeta005' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
