"""g7979 PPG floor revision (the user's request of 2026-12-03; doc ai-research/G7979_PPG_FLOOR_THREE_SIXTEENTHS.md).
Adopted once with --ppg-floor-1875 at a committed generation on top of the g7770 PPG revision, then kept.

PPG floor   value_phase.beta_clone_min .125 -> .1875 (g7770 had lowered it from g7010's .25).
Hot fix     the restored PPG beta is set to .1875 once at the first resume (ppg_g210.initialize, migration
            FLOOR_MIGRATION); the KL trip history, both Adams and RNG, the cached replay and the PPG cadence are kept.
            Afterwards beta moves by the unchanged rule (x2 on a new trip in 3 of 5, x1.5 on an early trip, /2 on a
            clean phase below half the KL cap), down to .1875.
Lineage     g3658's floor lineage stays on (training_revision_g3658.applied), so the recipe projections and
            transitions read the same history as at .125 and .25.
Unchanged   the PPG clip (2.4, g7770) and both Adams, the KL cap (.003), beta's maximum (32), every rate; the rest of
            the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g7979_ppg_floor_revision'
CONTRACT = 'training-revision-g7979/1.0.0'
PPG_BETA_FLOOR = .1875
BASE_PPG_BETA_FLOOR = .125  # g7770
SETTINGS = dict(contract=CONTRACT, ppg_beta_floor=PPG_BETA_FLOOR, beta_at_adoption=PPG_BETA_FLOOR)
VARIABLE = ('from_generation',)
FLOOR_MIGRATION = 'ppg-beta-floor-three-sixteenths-g7979/1.0.0'


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g7979 PPG floor revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    from . import training_revision_g7770 as g7770
    return g7770.lowers_ppg_floor(config) and (config.get('value_phase') or {}).get('beta_clone_min') == BASE_PPG_BETA_FLOOR


def configure(config, generation):
    """`config` with the revision adopted at committed generation `generation`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g7979 revision raises the .125 PPG floor of the g7770 revision')
    require(type(generation) is int and generation >= 0, 'Invalid adoption point')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    return result


def _adopt(config, block):
    result = copy.deepcopy(config)
    result['value_phase']['beta_clone_min'] = block['ppg_beta_floor']
    result[KEY] = copy.deepcopy(block)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): g7770's .125 PPG floor."""
    if not applied(config): return config
    result = copy.deepcopy(config); result.pop(KEY)
    result['value_phase']['beta_clone_min'] = BASE_PPG_BETA_FLOOR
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


def raises_ppg_floor(config):
    """True when the PPG floor is .1875 by this revision (the first resume sets beta to .1875 once)."""
    return applied(config) and (config.get('value_phase') or {}).get('beta_clone_min') == PPG_BETA_FLOOR


def tag(config):
    return 'ppgfloor01875' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
