"""g7010 PPG floor revision (the user's request of 2026-11-30; doc ai-research/G7010_PPG_FLOOR_QUARTER.md).
Adopted once with --ppg-floor-25 at a committed generation on top of the g6806 PPG floor revision, then kept.

PPG floor   value_phase.beta_clone_min .125 -> .25 (g6806 had lowered it from g6670's .25).
Hot fix     the restored PPG beta is set to .25 once at the first resume (ppg_g210.initialize, migration
            FLOOR_MIGRATION); the KL trip history, both Adams and RNG, the cached replay and the PPG cadence are kept.
            Afterwards beta moves by the unchanged rule (x2 on a new trip in 3 of 5, x1.5 on an early trip, /2 on a
            clean phase below half the KL cap), down to .25.
Unchanged   the PPG clip (3.0), the KL cap (.003), beta's maximum (32), every rate; the rest of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g7010_ppg_floor_revision'
CONTRACT = 'training-revision-g7010/1.0.0'
PPG_BETA_FLOOR = .25
BASE_PPG_BETA_FLOOR = .125  # g6806
SETTINGS = dict(contract=CONTRACT, ppg_beta_floor=PPG_BETA_FLOOR, beta_at_adoption=PPG_BETA_FLOOR)
VARIABLE = ('from_generation',)
FLOOR_MIGRATION = 'ppg-beta-floor-quarter-g7010/1.0.0'


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g7010 PPG floor revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    from . import training_revision_g6806 as g6806
    return g6806.applied(config) and (config.get('value_phase') or {}).get('beta_clone_min') == BASE_PPG_BETA_FLOOR


def configure(config, generation):
    """`config` with the revision adopted at committed generation `generation`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g7010 revision raises the .125 PPG floor of the g6806 revision')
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
    """The recipe without the revision (recipe recognition): g6806's .125 PPG floor."""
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
    """True when the PPG floor is .25 by this revision (the first resume sets beta to .25 once)."""
    return applied(config) and (config.get('value_phase') or {}).get('beta_clone_min') == PPG_BETA_FLOOR


def tag(config):
    return 'ppgfloor025' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
