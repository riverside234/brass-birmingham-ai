"""g6690 pool revision (the user's request of 2026-11-30; doc ai-research/G6690_POOL_CAP_24.md).
Adopted once with --pool-cap-24 at a committed admission boundary on a g6430 pool, then kept.

Capacity    opponent_pool.max_scored_members 18 -> 24; population anchors 16 -> 22 (2 recent + 22 = 24).
Growth      no member is added or removed at adoption: the pool fills by its own admissions, which evict nothing
            while it is below 24 (about one per 10 iterations, so full near g6750), then the unchanged eviction
            rule (PL top-3 members protected) resumes. The pool takes the new config by a reviewed source
            transition (pool_distinctness.resize).
Unchanged   v4 stays out of the pool; admission (distinctness threshold, rolling probe, strength route), PFSP
            weighting, uniform floor, eviction and its PL protection; every other setting of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g6690_pool_revision'
CONTRACT = 'training-revision-g6690/1.0.0'
POOL_SCORED = 24
BASE_POOL_SCORED = 18  # the g6430 revision
ANCHORS = 22
BASE_ANCHORS = 16
SETTINGS = dict(contract=CONTRACT, max_scored_members=POOL_SCORED, population=dict(recent=2, anchors=ANCHORS),
                adoption='grow-by-admission')
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0
            and block['from_generation'] % 5 == 0, 'Invalid g6690 pool revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    from . import training_revision_g6430 as g6430
    pool = config.get('opponent_pool') or {}
    return (g6430.applied(config) and [r['max'] for r in pool['max_scored_members']] == [BASE_POOL_SCORED] * 2
            and config.get('population') == dict(recent=2, anchors=BASE_ANCHORS))


def configure(config, generation):
    """`config` with the revision adopted at committed admission boundary `generation`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g6690 pool revision raises the 18-member g6430 pool to 24')
    require(type(generation) is int and generation % config['opponent_pool']['admit_every_iterations'] == 0,
            'Adopt the g6690 pool revision at an admission boundary (a committed generation divisible by 5)')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    return result


def _adopt(config, block):
    result = copy.deepcopy(config)
    result['opponent_pool']['max_scored_members'][-1]['max'] = block['max_scored_members']
    result['population'] = copy.deepcopy(block['population'])
    result[KEY] = copy.deepcopy(block)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): the 18-member g6430 pool."""
    if not applied(config): return config
    result = copy.deepcopy(config); result.pop(KEY)
    result['opponent_pool']['max_scored_members'][-1]['max'] = BASE_POOL_SCORED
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
    return 'pool24' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
