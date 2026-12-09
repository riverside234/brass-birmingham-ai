"""g9680 revision (the user's requests of 2026-12-08; doc
ai-research/training/generation-notes/g8000-g9999/G9680_PL_CHECKPOINTS_80.md).
Adopted once with --pl-80-checkpoints-192-games at a committed generation after the g9403 revision, then kept.

PL rating    the strength rating keeps and uses the latest 80 rated history checkpoints (was 64 from g6670) in
             state.ratings.agents; the references generation-0, v4 and the trained-start baseline stay as before. The
             rule is g6670's (ratings.retire_checkpoints), only its count changes: nothing retires until 80 are kept,
             so the window grows by one checkpoint per rating slot (every 20 iterations) and is full 16 slots after the
             adoption. Checkpoints retired before the adoption stay retired: their weights were left to the run's
             scheduled cleanup, which deleted them.
Slot games   192 main games per rating slot (was 128): 48 setups x 4 seat rotations. The first 32 setups are the
             reviewed ones (state.ratings.seeds); the 16 added ones are the next validation-partition seeds of the same
             rating seed (step5.league.seeds_for(seed, 48)). The trained-start baseline (g1290) keeps its 8 setups,
             32 games; the 64 added games are all history games: 40 of the 48 setups seat the candidate with three
             history opponents (was 24 of 32). Each slot plays the 12 nearest-theta kept checkpoints (was 8), chosen
             and balanced as before (rating_coverage.lineups), so each opponent appears in 11 or 12 setups (was 11 of
             32).
PL fit       the latest 61,440 rated games (was 40,960): 320 slots of 192 once the window holds only such slots.
             Every agent in those games is still a fit parameter, kept or retired.
Readers      ratings.schedule (the trim at startup and after every slot, and the fit window) and
             restart_g6190.restart_points read the window through g6670.rating_window; ratings.slot_spec reads the
             setups and the opponent count here. Every reader of the kept checkpoints then sees up to 80: the slot's
             opponents, the history pool's strength route (top 3 of the latest PL fit among the kept checkpoints,
             pool_distinctness._rated) and its eviction protection (protect_top_rated 3), the policy anchor's
             candidates, pool readmission by name, and retention's pins.
Unchanged    config['rating'] (the reviewed 32-setup protocol and its seeds in the state), the coverage contract and
             the baseline's 8 setups, the cadence (20), the strength route's top 3 and its half-threshold
             distinctness, the pool and its cap (16); the training recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g9680_revision'
CONTRACT = 'training-revision-g9680/1.0.0'
RATING_CHECKPOINTS = 80
BASE_RATING_CHECKPOINTS = 64  # g6670
RATING_SETUPS = 48  # 192 main games per slot at 4 seat rotations
BASE_RATING_SETUPS = 32  # config['rating']['setups']: 128 main games
NEAREST_OPPONENTS = 12
BASE_NEAREST_OPPONENTS = 8  # config['rating']['nearest_opponents']
RATING_GAMES = 61440  # 320 slots of 192 main games
BASE_RATING_GAMES = 40960  # g6670: 320 slots of 128
BASELINE_SETUPS = 8  # the trained-start baseline's setups (rating_coverage.G1290_BASELINE): 32 games, unchanged
SETTINGS = dict(contract=CONTRACT, rating_checkpoints=RATING_CHECKPOINTS, rating_setups=RATING_SETUPS,
                nearest_opponents=NEAREST_OPPONENTS, rating_games=RATING_GAMES)
VARIABLE = ('from_generation',)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g9680 revision')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    """The g9403 revision's recipe with g6670's PL window (64 checkpoints, 40,960 games) and the enabled g1290-baseline
    rating of 32 setups x 4 seat rotations and 8 nearest opponents."""
    from . import training_revision_g6670 as g6670
    from . import training_revision_g9403 as g9403
    from .rating_coverage import G1290_BASELINE
    if not (g9403.applied(config) and g6670.applied(config)): return False
    rating = config.get('rating') or {}
    return (config[g6670.KEY]['rating']['checkpoints'] == BASE_RATING_CHECKPOINTS
            and config[g6670.KEY]['rating']['games'] == BASE_RATING_GAMES
            and bool(rating.get('enabled')) and rating.get('setups') == BASE_RATING_SETUPS
            and rating.get('seat_rotations') == 4 and rating.get('nearest_opponents') == BASE_NEAREST_OPPONENTS
            and config.get('rating_coverage') == G1290_BASELINE
            and G1290_BASELINE['seed_reference']['setups'] == BASELINE_SETUPS)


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
                           'checkpoints and 40,960 games and the g1290-baseline rating of 32 setups and 8 opponents')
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


def rating_games(config):
    """The PL fit's window of latest rated games: 61,440 with the revision, else g6670's (40,960)."""
    if applied(config): return config[KEY]['rating_games']
    from . import training_revision_g6670 as g6670
    return config[g6670.KEY]['rating']['games']


def rating_seeds(config, rating):
    """The setup seeds of a rating slot: the reviewed ones (rating['seeds']), then with the revision the next
    validation-partition seeds of the same rating seed, up to 48."""
    if not applied(config): return rating['seeds']
    from brass_ai.step5.league import seeds_for
    c = rating['config']
    seeds, _ = seeds_for(c['seed'], config[KEY]['rating_setups'], 'validation')
    require(seeds[:c['setups']] == rating['seeds'], 'The g9680 rating setups extend the reviewed ones')
    return seeds


def nearest_opponents(config):
    """History opponents per rating slot: 12 with the revision, else config['rating']['nearest_opponents'] (8)."""
    if applied(config): return config[KEY]['nearest_opponents']
    return config['rating']['nearest_opponents']


def tag(config):
    return 'pl80-192games-12opp-61440' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
