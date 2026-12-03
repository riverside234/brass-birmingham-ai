"""g7770 PPG revision (the user's request of 2026-12-03; doc ai-research/G7770_PPG_FLOOR_AND_CLIP.md).
Adopted once with --ppg-floor-125-clip-24 at a committed generation on top of the g7010 PPG floor revision, then kept.

PPG floor   value_phase.beta_clone_min .25 -> .125 (g7010 had raised it from g6806's .125).
Hot fix     the restored PPG beta is set to .125 once at the first resume (ppg_g210.initialize, migration
            FLOOR_MIGRATION); the KL trip history, both Adams and RNG, the cached replay and the PPG cadence are kept.
            Afterwards beta moves by the unchanged rule (x2 on a new trip in 3 of 5, x1.5 on an early trip, /2 on a
            clean phase below half the KL cap), down to .125.
PPG clip    the PPG value phase clips its total gradient norm at 2.4 (it was 3.0 from g6670). Its Adam moments were
            built on gradients clipped at 3.0 (the PPG Adam is new since the g7119 restart): once, on the adoption
            generation's checkpoint, exp_avg is multiplied by E[min(n, 2.4)] / E[min(n, 3.0)] and exp_avg_sq by
            E[min(n, 2.4)^2] / E[min(n, 3.0)^2] (n: the pre-clip norm), from g5466's normal fit of the last 30
            committed PPG phases' logged mean and P98 (both factors below 1: the clip goes down). The receipt is kept
            in the PPG Adam group (PPG_GROUP_KEY), so a later checkpoint is not rescaled again.
Unchanged   the PPO clip (5.9) and PPO Adam, the KL cap (.003), beta's maximum (32), every rate; the rest of the recipe.
"""
import copy

from brass_ai.learning.contracts import keys, require
from . import training_revision_g5466 as g5466
from . import training_revision_g5685 as g5685
from . import training_revision_g6670 as g6670
from . import training_revision_g7010 as g7010

KEY = 'g7770_ppg_revision'
CONTRACT = 'training-revision-g7770/1.0.0'
PPG_BETA_FLOOR = .125
BASE_PPG_BETA_FLOOR = .25  # g7010
PPG_GRAD_CLIP = 2.4
BASE_PPG_GRAD_CLIP = 3.  # g6670
WINDOW = 30
SEARCH = 40
CLIP_RATE_TOLERANCE = 10.
SETTINGS = dict(contract=CONTRACT, ppg_beta_floor=PPG_BETA_FLOOR, beta_at_adoption=PPG_BETA_FLOOR,
                ppg_grad_clip=PPG_GRAD_CLIP, window_iterations=WINDOW)
VARIABLE = ('from_generation', 'ppg_adam_rescale')
PPG_GROUP_KEY = 'brass_ppg_adam_rescale_g7770'
FLOOR_MIGRATION = 'ppg-beta-floor-eighth-g7770/1.0.0'


def committed_ppg_norms(run, state, window=WINDOW):
    """The PPG pre-clip norm summaries (mean and P98) of the latest `window` committed iterations with PPG steps,
    among the latest SEARCH (g5685.committed_rows); every one must have clipped at 3.0."""
    found = {}
    for iteration, row in g5685.committed_rows(run, state, SEARCH).items():
        record = g5466._record(iteration, (row.get('value_phase') or {}).get('gradient_clipping'))
        if record is not None: found[iteration] = record
    latest = sorted(found, reverse=True)[:window]
    require(len(latest) == window, f'The g7770 PPG Adam rescale needs {window} committed iterations of PPG norm '
            f'statistics among the latest {SEARCH}; found {len(latest)}')
    require(all(found[i][1] == BASE_PPG_GRAD_CLIP for i in latest),
            'The g7770 PPG Adam rescale reads iterations that clipped PPG at 3.0')
    return [found[i][0] for i in sorted(latest)]


def ppg_adam_rescale(norms):
    """g5466's PPG fit (mean and P98 per iteration), from the 3.0 clip to 2.4."""
    return g5466.adam_rescale(norms, old_clip=BASE_PPG_GRAD_CLIP, new_clip=PPG_GRAD_CLIP)


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g7770 PPG revision')
    rescale = block['ppg_adam_rescale']
    require(type(rescale) is dict and type(rescale.get('norms')) is list and len(rescale['norms']) == WINDOW
            and rescale == ppg_adam_rescale(rescale['norms']) and 0 < rescale['first_moment'] < 1
            and 0 < rescale['second_moment'] < 1
            and abs(rescale['predicted_clipped_percent'] - rescale['logged_clipped_percent']) <= CLIP_RATE_TOLERANCE,
            'Invalid g7770 PPG Adam rescale')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    return (g7010.raises_ppg_floor(config) and g6670.ppg_grad_clip(config) == BASE_PPG_GRAD_CLIP
            and (config.get('value_phase') or {}).get('beta_clone_min') == BASE_PPG_BETA_FLOOR)


def _trained_since(config):
    """The first generation trained by the PPG Adam the rescale moves: the g7119 restart's new Adam, else g6670's."""
    from . import training_revision_g7119 as g7119
    return config[g7119.KEY]['from_generation'] if g7119.applied(config) else config[g6670.KEY]['from_generation']


def configure(config, generation, *, gradient_norms):
    """`config` with the revision adopted at committed generation `generation`, where the latest committed PPG phases
    logged `gradient_norms` (committed_ppg_norms); kept unchanged afterwards."""
    if applied(config):
        validate(config[KEY])
        return copy.deepcopy(config)
    require(_base(config), 'The g7770 revision follows the g7010 PPG floor revision (.25) with the g6670 PPG clip 3.0')
    require(type(generation) is int and generation >= 0, 'Invalid adoption point')
    require(all(_trained_since(config) <= r['iteration'] < generation for r in gradient_norms),
            'The g7770 PPG Adam rescale reads committed iterations trained by the current PPG Adam at clip 3.0')
    block = dict(copy.deepcopy(SETTINGS), from_generation=generation, ppg_adam_rescale=ppg_adam_rescale(gradient_norms))
    result = _adopt(config, validate(block))
    from .config import validate_config
    validate_config(result)
    return result


def _adopt(config, block):
    result = copy.deepcopy(config)
    result['value_phase']['beta_clone_min'] = block['ppg_beta_floor']
    result[KEY] = copy.deepcopy(block)
    return result


def previous(config):
    """The recipe without the revision (recipe recognition): g7010's .25 PPG floor; the block holds the clip."""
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


# ---- settings read by the training code --------------------------------------------------------

def ppg_grad_clip(config):
    """The PPG value phase's own clip: 2.4 with the revision, else g6670's (3.0, ...)."""
    if applied(config): return config[KEY]['ppg_grad_clip']
    return g6670.ppg_grad_clip(config)


def lowers_ppg_floor(config):
    """True when the PPG floor is .125 by this revision (the first resume sets beta to .125 once)."""
    return applied(config) and (config.get('value_phase') or {}).get('beta_clone_min') == PPG_BETA_FLOOR


def rescale_ppg(optimizer, config, generation):
    """Once, on the committed checkpoint of the adoption generation: every PPG Adam exp_avg and exp_avg_sq multiplied
    by the recorded factors (3.0 -> 2.4), the receipt kept in the Adam group. Returns the receipt, or None."""
    if not applied(config): return None
    return g5685._rescale(optimizer, config[KEY], generation, name='PPG', group_key=PPG_GROUP_KEY,
                          rescale_key='ppg_adam_rescale', contract=CONTRACT, revision='g7770')


def tag(config):
    return 'ppgfloor0125-ppgclip24' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
