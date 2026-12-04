"""g8136 restart (the user's request of 2026-12-04; doc ai-research/G8136_RESTART.md).

The g6190 run restarts in place again from its own rated checkpoint generation-007570, as its next generation g8136
after the committed g8135 (restart_g8136.prepare): new PPO and PPG Adam, every replay and label buffer emptied and its
files deleted. The recipe is the run's g8135 recipe (the g8031 restart's, whose block stays) with this block and:

PPG clip     the PPG value phase clips its total gradient norm at 3.1 (2.4 from g7770). The PPG Adam is new at the
             restart, so no moment rescale.
Soft weight  the soft head's weight 4 -> 3 x beta, recorded as the soft block's latest weight change at g8136
             (training_revision_g3423.set_weight); the g7570 soft head, stamped under weight 4, is taken at that change.
Teacher beta a warm-up: .024 in the first restart iteration (iteration g8136) and .030 in the second (g8137), both
             written over the adaptive controller's value at the start of that iteration (teacher_phase.prepare, as at
             g8031). From the third iteration the controller moves beta from .030 by its unchanged rule toward the share
             target (.05 at g8135, unchanged).
Pool         generation-007570 joins the history pool and generation-008110 leaves it (the user's choice; no gate and
             no eviction rule: pool_distinctness.restart_swap). PFSP rates restart from the prior, and later own
             checkpoints form a new line for the admission threshold.

Everything else is the g8135 recipe: the PPG floor .25 (g8031), the soft head on visited actions, no teacher cotton
tables (g7272), PPO clip 5.9, the 16-member pool at PFSP power 3, the share target .05 and every rate.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g8136_restart'
CONTRACT = 'restart-g8136/1.0.0'
SOURCE_NAME = 'generation-007570'
SOURCE_GENERATION = 7570
POOL_REMOVED = 'generation-008110'
PPG_GRAD_CLIP = 3.1
BASE_PPG_GRAD_CLIP = 2.4  # g7770
SOFT_WEIGHT = 3.
BASE_SOFT_WEIGHT = 4.  # g7119
TEACHER_BETA_WARMUP = (.024, .03)  # the first and second restart iterations
SETTINGS = dict(
    contract=CONTRACT,
    ppg_grad_clip=PPG_GRAD_CLIP,
    soft_weight=SOFT_WEIGHT,
    teacher_beta_warmup=list(TEACHER_BETA_WARMUP),
    teacher_beta_after='the adaptive controller from .030, share target unchanged',
    optimizers='new PPO Adam (warm-up, the committed LR multiplier) and new PPG Adam (beta at the .25 floor, clip 3.1)',
    buffers='emptied at the restart and their files deleted; rebuilt from this run',
    opponent_pool=dict(admitted=SOURCE_NAME, removed=POOL_REMOVED,
                       rest='PFSP rates from the prior, later own checkpoints a new line'),
)
VARIABLE = ('from_generation', 'source')
SOURCE_KEYS = ('name', 'generation', 'model_id', 'checkpoint')


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] > SOURCE_GENERATION,
            'Invalid g8136 restart')
    source = block['source']
    keys(source, SOURCE_KEYS)
    require(source['name'] == SOURCE_NAME and source['generation'] == SOURCE_GENERATION
            and type(source['model_id']) is str and len(source['model_id']) == 64
            and type(source['checkpoint']) is str, 'Invalid g8136 restart source')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    """The g8135 recipe: the g8031 restart on g7770's PPG clip 2.4, with the soft head at weight 4."""
    from . import training_revision_g7770 as g7770
    from . import training_revision_g8031 as g8031
    return (g8031.applied(config) and g7770.ppg_grad_clip(config) == BASE_PPG_GRAD_CLIP
            and (config.get('soft_policy') or {}).get('weight') == BASE_SOFT_WEIGHT)


def configure(config, generation, *, source):
    """The run's committed recipe `config` (g8135) for the restart committed as generation `generation`."""
    from . import training_revision_g3423 as g3423
    require(not applied(config), 'The recipe is already the g8136 restart')
    require(_base(config), 'The g8136 restart follows the g8031 restart at PPG clip 2.4 and soft weight 4')
    require(type(generation) is int and generation > SOURCE_GENERATION, 'Invalid restart generation')
    result = g3423.set_weight(config, SOFT_WEIGHT, generation)
    result[KEY] = validate(dict(copy.deepcopy(SETTINGS), from_generation=generation, source=copy.deepcopy(source)))
    from .config import validate_config
    validate_config(result)
    return result


def previous(config):
    """The recipe without the block (recipe recognition): the g8135 soft block (weight 4); the block holds the clip."""
    if not applied(config): return config
    from .training_revision_g6190 import soft_block_at
    result = copy.deepcopy(config); block = result.pop(KEY)
    result['soft_policy'] = soft_block_at(result['soft_policy'], block['from_generation'] - 1)
    return result


def project(old, new):
    """The restart writes its recipe with its own commit (restart_g8136): kept unchanged afterwards, never adopted or
    dropped by a source transition."""
    a, b = (old or {}).get(KEY), (new or {}).get(KEY)
    return old if a == b else None


# ---- settings read by the training code --------------------------------------------------------

def ppg_grad_clip(config):
    """The PPG value phase's own clip: 3.1 with the block, else g7770's (2.4, ...)."""
    if applied(config): return config[KEY]['ppg_grad_clip']
    from .training_revision_g7770 import ppg_grad_clip as before
    return before(config)


def teacher_beta(config, generation):
    """The warm-up teacher beta of iteration `generation` (the committed generation it trains from): .024 at the
    restart generation, .030 at the next one; None otherwise and without the block."""
    if not applied(config): return None
    block = config[KEY]
    index = generation - block['from_generation']
    return block['teacher_beta_warmup'][index] if 0 <= index < len(block['teacher_beta_warmup']) else None


def restart_teacher_beta(config, generation):
    """The teacher beta warm-up of either in-place restart from generation-007570 (g8136, else g8031), or None."""
    from .training_revision_g8031 import teacher_beta as after_g8031
    value = teacher_beta(config, generation)
    return value if value is not None else after_g8031(config, generation)


def tag(config):
    return 'restart8136-g7570-ppgclip31-soft3' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
