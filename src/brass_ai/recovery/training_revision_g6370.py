"""g6370 pool revision (the user's request of 2026-11-29; doc ai-research/G6370_POOL_DISTINCTNESS.md).
Adopted once with --pool-revision at a committed admission boundary, then kept.

Distinctness  a new checkpoint enters the history pool by its symmetric KL to its nearest member on a rolling probe
              of about 2048 learner decisions from the run's own games (4 chunks; every 25 iterations the
              draws of the last 5 admission boundaries replace the oldest chunk; no cotton-exploration tables),
              not by the KL on the fixed IL validation positions. The threshold is recalibrated at every refresh
              to 10 iterations of the pool's own measured drift (pool_distinctness).
Strength      when a boundary admits nothing, a top-3 checkpoint of the latest Plackett-Luce fit that is not in
              the pool (and was never evicted) enters if it is at least half as distinct.
IL            the IL member leaves the history pool (it drew .8% of history seats at the uniform floor); its place
              goes to a 25th scored member (opponent_pool.max_scored_members 24 -> 25, population unchanged: 25).
              IL stays the PL reference, the evaluation anchor and the fixed IL-KL health probe.
Unchanged     PFSP weighting, uniform floor, eviction, health window, cadence (every 5 iterations); every other
              setting of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require
from .pool_distinctness import SETTINGS as DISTINCTNESS

KEY = 'g6370_pool_revision'
CONTRACT = 'training-revision-g6370/1.0.0'
POOL_SCORED = 25
BASE_POOL_SCORED = 24  # the g6190 hot fix
BASE_MIN_KL = .02
SETTINGS = dict(contract=CONTRACT, distinctness=DISTINCTNESS, il_member='removed', max_scored_members=POOL_SCORED)
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0
            and block['from_generation'] % 5 == 0, 'Invalid g6370 pool revision')
    return block


def applied(config): return KEY in (config or {})


def _base(pool):
    from .quality_config import pfsp
    return (pfsp(pool) and pool['pinned'] == ['generation-0'] and 'distinctness' not in pool
            and pool['admit_min_kl'] == BASE_MIN_KL and pool['max_scored_members'][-1]['max'] == BASE_POOL_SCORED)


def configure(config, generation):
    """`config` with the revision adopted at committed admission boundary `generation`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config.get('opponent_pool') or {}),
            'The g6370 pool revision replaces the IL-probe admission of the 24-member PFSP pool with its pinned IL member')
    require(type(generation) is int and generation % config['opponent_pool']['admit_every_iterations'] == 0,
            'Adopt the g6370 pool revision at an admission boundary (a committed generation divisible by 5)')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    return result


def _adopt(config, block):
    result = copy.deepcopy(config); pool = result['opponent_pool']
    pool['pinned'] = []
    pool.pop('admit_min_kl')
    pool['distinctness'] = copy.deepcopy(block['distinctness'])
    pool['max_scored_members'][-1]['max'] = block['max_scored_members']
    result[KEY] = copy.deepcopy(block)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): the IL-pinned 24-member pool with the .02 IL-probe KL."""
    if not applied(config): return config
    result = copy.deepcopy(config); result.pop(KEY); pool = result['opponent_pool']
    pool.pop('distinctness', None)
    pool['pinned'] = ['generation-0']
    pool['admit_min_kl'] = BASE_MIN_KL
    pool['max_scored_members'][-1]['max'] = BASE_POOL_SCORED
    return result


def project(old, new):
    """`old` with `new`'s revision when it is adopted or kept; None when it is removed or changed."""
    a, b = (old or {}).get(KEY), (new or {}).get(KEY)
    if a == b: return old
    if a is not None: return None
    try:
        validate(b)
        if not _base(old['opponent_pool']): return None
    except (ValueError, KeyError, TypeError):
        return None
    return _adopt(old, b)


def tag(config):
    return 'pool-selfplay-kl-pl-top3-no-il' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
