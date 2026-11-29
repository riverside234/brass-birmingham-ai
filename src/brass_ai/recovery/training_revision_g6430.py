"""g6430 pool revision (the user's request of 2026-11-29; doc ai-research/G6430_POOL_TRIM.md).
Adopted once with --pool-trim at a committed admission boundary on a g6370 pool, then kept.

v4          the frozen v4 rule-bot member leaves the history pool (the learner outranked it in 99.9% of its
            comparisons, so it drew only the uniform floor's .77% of history seats). Its ordinary tables stay
            retired (v4_history stays activated); v4 stays a fixed PL reference.
Capacity    opponent_pool.max_scored_members 25 -> 18; population anchors 23 -> 16 (2 recent + 16 = 18).
Trim        at adoption the pool's own eviction rule runs until 18 scored members remain (7 at g6430), one member
            at a time on the current probe; the removed members count as evicted (the strength route never
            re-admits them).
Protection  members among the top 3 of the latest Plackett-Luce fit are never evicted (opponent_pool.evict
            .protect_top_rated 3), at the trim and at every later admission. The strength route admits top-3
            checkpoints and never re-admits an evicted one, so an eviction of a top-3 member was final: g6370
            (now PL 4th) left at g6400 at age 30.
Unchanged   admission (distinctness threshold, rolling probe, strength route), PFSP weighting, uniform floor, the
            rest of the eviction rule; every other setting of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g6430_pool_revision'
CONTRACT = 'training-revision-g6430/1.0.0'
POOL_SCORED = 18
BASE_POOL_SCORED = 25  # the g6370 revision
ANCHORS = 16
BASE_ANCHORS = 23
PROTECT_TOP_RATED = 3
SETTINGS = dict(contract=CONTRACT, v4_member='removed', max_scored_members=POOL_SCORED,
                population=dict(recent=2, anchors=ANCHORS), protect_top_rated=PROTECT_TOP_RATED,
                trim='pfsp-eviction-rule')
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0
            and block['from_generation'] % 5 == 0, 'Invalid g6430 pool revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    from . import training_revision_g6370 as g6370
    pool = config.get('opponent_pool') or {}
    return (g6370.applied(config) and 'distinctness' in pool and pool['pinned'] == []
            and pool['max_scored_members'][-1]['max'] == BASE_POOL_SCORED and 'protect_top_rated' not in pool['evict']
            and config.get('population') == dict(recent=2, anchors=BASE_ANCHORS) and 'v4_history' in config)


def configure(config, generation):
    """`config` with the revision adopted at committed admission boundary `generation`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g6430 pool revision trims the 25-member g6370 pool (with its v4 member) to 18')
    require(type(generation) is int and generation % config['opponent_pool']['admit_every_iterations'] == 0,
            'Adopt the g6430 pool revision at an admission boundary (a committed generation divisible by 5)')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    return result


def _adopt(config, block):
    result = copy.deepcopy(config); pool = result['opponent_pool']
    pool['max_scored_members'][-1]['max'] = block['max_scored_members']
    pool['evict']['protect_top_rated'] = block['protect_top_rated']
    result['population'] = copy.deepcopy(block['population'])
    result[KEY] = copy.deepcopy(block)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): the g6370 pool of 25 with its v4 member."""
    if not applied(config): return config
    result = copy.deepcopy(config); result.pop(KEY); pool = result['opponent_pool']
    pool['max_scored_members'][-1]['max'] = BASE_POOL_SCORED
    pool['evict'].pop('protect_top_rated', None)
    result['population'] = dict(recent=2, anchors=BASE_ANCHORS)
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
    return 'pool18-no-v4-pl-protect' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
