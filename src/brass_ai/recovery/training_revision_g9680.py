"""g9680 revision (the user's request of 2026-12-08; doc ai-research/G9680_PL_CHECKPOINTS_80.md).
Adopted once with --pl-checkpoints-80 at a committed generation after the g9403 revision, then kept.

PL rating    the strength rating keeps and uses the latest 80 rated history checkpoints (was 64 from g6670) in
             state.ratings.agents; the references generation-0, v4 and the trained-start baseline stay as before. The
             rule is g6670's (ratings.retire_checkpoints), only its count changes: nothing retires until 80 are kept,
             so the window grows by one checkpoint per rating slot (every 20 iterations) and is full 16 slots after the
             adoption. Checkpoints retired before the adoption stay retired: their weights were left to the run's
             scheduled cleanup, which deleted them.
Readers      ratings.schedule (the trim at startup and after every slot) and restart_g6190.restart_points read the
             window through g6670.rating_window. Every reader of the kept checkpoints then sees up to 80: a rating
             slot's 8 nearest-theta opponents (rating_coverage.lineups), the history pool's strength route (top 3 of
             the latest PL fit among the kept checkpoints, pool_distinctness._rated) and its eviction protection
             (protect_top_rated 3), the policy anchor's candidates, pool readmission by name, and retention's pins.
Unchanged    the PL fit's game window (the latest 40,960 rated games, 320 slots; every agent in them is a fit
             parameter, kept or retired), 128 main games per slot, 8 nearest opponents, the cadence (20), the
             strength route's top 3 and its half-threshold distinctness, the pool and its cap (16); the training recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g9680_revision'
CONTRACT = 'training-revision-g9680/1.0.0'
RATING_CHECKPOINTS = 80
BASE_RATING_CHECKPOINTS = 64  # g6670
SETTINGS = dict(contract=CONTRACT, rating_checkpoints=RATING_CHECKPOINTS)
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g9680 revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    """The g9403 revision's recipe with g6670's PL window of 64 checkpoints and an enabled rating."""
    from . import training_revision_g6670 as g6670
    from . import training_revision_g9403 as g9403
    if not (g9403.applied(config) and g6670.applied(config)): return False
    return (config[g6670.KEY]['rating']['checkpoints'] == BASE_RATING_CHECKPOINTS
            and bool((config.get('rating') or {}).get('enabled')))


def _adopt(config, block):
    result = copy.deepcopy(config)
    result[KEY] = copy.deepcopy(block)
    return result


def configure(config, state):
    """`config` with the revision adopted at the committed generation of `state`; kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g9680 revision follows the g9403 revision, with the g6670 PL window of 64 '
                           'checkpoints and the rating enabled')
    generation = state['iteration']
    require(type(generation) is int and generation >= 0, 'Invalid adoption point')
    result = _adopt(config, validate(dict(copy.deepcopy(SETTINGS), from_generation=generation)))
    from .config import validate_config
    validate_config(result)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): the block holds the whole change."""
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


# ---- settings read by the training code --------------------------------------------------------

def rating_checkpoints(config):
    """The number of rated history checkpoints the PL rating keeps: 80 with the revision, else g6670's (64)."""
    if applied(config): return config[KEY]['rating_checkpoints']
    from . import training_revision_g6670 as g6670
    return config[g6670.KEY]['rating']['checkpoints']


def tag(config):
    return 'pl80' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
