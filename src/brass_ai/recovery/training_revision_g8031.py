"""g8031 restart (the user's request of 2026-12-03; doc ai-research/G8031_RESTART.md).

The g6190 run restarts in place from its own rated checkpoint generation-007570 (g7570 of the g7119 line), as its
next generation g8031 after the committed g8030 (restart_g8031.prepare): new PPO and PPG Adam, every replay and label
buffer emptied and its files deleted. The recipe is the run's g8030 recipe with this block and one change:

PPG floor    value_phase.beta_clone_min .1875 -> .25 (g7979 had .1875). The new PPG phase starts at beta .25, so no
             floor migration runs at the first resume; afterwards beta moves by the unchanged rule, down to .25.
Teacher beta a warm-up: .010 in the first restart iteration (iteration g8031) and .015 in the second (g8032), both
             written over the adaptive controller's value at the start of that iteration (teacher_phase.prepare). The
             controller's norm averages keep updating, and from the third iteration it moves beta from .015 by its
             unchanged rule toward the share target (.065 unchanged).

Everything else is the g8030 recipe: soft weight 4 on visited actions, no teacher cotton tables (g7272), PPO clip 5.9,
PPG clip 2.4, the 16-member pool at PFSP power 3, the share target and every rate.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g8031_restart'
CONTRACT = 'restart-g8031/1.0.0'
SOURCE_NAME = 'generation-007570'
SOURCE_GENERATION = 7570
PPG_BETA_FLOOR = .25
BASE_PPG_BETA_FLOOR = .1875  # g7979
TEACHER_BETA_WARMUP = (.01, .015)  # the first and second restart iterations
SETTINGS = dict(
    contract=CONTRACT,
    ppg_beta_floor=PPG_BETA_FLOOR,
    teacher_beta_warmup=list(TEACHER_BETA_WARMUP),
    teacher_beta_after='the adaptive controller from .015, share target unchanged',
    optimizers='new PPO Adam (warm-up, the committed LR multiplier) and new PPG Adam (beta at the .25 floor)',
    buffers='emptied at the restart and their files deleted; rebuilt from this run',
    opponent_pool='the source checkpoint removed, PFSP rates from the prior, later own checkpoints a new line',
)
VARIABLE = ('from_generation', 'source')
SOURCE_KEYS = ('name', 'generation', 'model_id', 'checkpoint')


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] > SOURCE_GENERATION,
            'Invalid g8031 restart')
    source = block['source']
    keys(source, SOURCE_KEYS)
    require(source['name'] == SOURCE_NAME and source['generation'] == SOURCE_GENERATION
            and type(source['model_id']) is str and len(source['model_id']) == 64
            and type(source['checkpoint']) is str, 'Invalid g8031 restart source')
    return block


def applied(config): return KEY in (config or {})


def _base(config):
    """The g8030 recipe: the g7119 restart line with g7979's .1875 PPG floor."""
    from . import training_revision_g7119 as g7119
    from . import training_revision_g7979 as g7979
    return g7119.applied(config) and g7979.raises_ppg_floor(config)


def configure(config, generation, *, source):
    """The run's committed recipe `config` (g8030) for the restart committed as generation `generation`."""
    require(not applied(config), 'The recipe is already the g8031 restart')
    require(_base(config), "The g8031 restart follows the g7119 restart line at g7979's .1875 PPG floor")
    require(type(generation) is int and generation > SOURCE_GENERATION, 'Invalid restart generation')
    result = copy.deepcopy(config)
    result['value_phase']['beta_clone_min'] = PPG_BETA_FLOOR
    result[KEY] = validate(dict(copy.deepcopy(SETTINGS), from_generation=generation, source=copy.deepcopy(source)))
    from .config import validate_config
    validate_config(result)
    return result


def previous(config):
    """The recipe without the block (recipe recognition): g7979's .1875 PPG floor."""
    if not applied(config): return config
    result = copy.deepcopy(config); result.pop(KEY)
    result['value_phase']['beta_clone_min'] = BASE_PPG_BETA_FLOOR
    return result


def project(old, new):
    """The restart writes its recipe with its own commit (restart_g8031): kept unchanged afterwards, never adopted or
    dropped by a source transition."""
    a, b = (old or {}).get(KEY), (new or {}).get(KEY)
    return old if a == b else None


# ---- settings read by the training code --------------------------------------------------------

def ppg_beta_floor(config):
    """The PPG floor this block holds, or None."""
    return config[KEY]['ppg_beta_floor'] if applied(config) else None


def teacher_beta(config, generation):
    """The warm-up teacher beta of iteration `generation` (the committed generation it trains from): .010 at the
    restart generation, .015 at the next one; None otherwise and without the block."""
    if not applied(config): return None
    block = config[KEY]
    index = generation - block['from_generation']
    return block['teacher_beta_warmup'][index] if 0 <= index < len(block['teacher_beta_warmup']) else None


def tag(config):
    return 'restart8031-g7570-ppgfloor025' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
