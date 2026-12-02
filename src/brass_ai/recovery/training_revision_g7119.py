"""g7119 restart (the user's request of 2026-12-01; doc ai-research/G7119_RESTART.md).

The g6190 run restarts in place from its imported rated checkpoint source-generation-006890 (g6890 of the g4970 run,
which was also a history-pool member), as the run's next generation g7119 (restart_g7119.prepare): new PPO and PPG
Adam, every replay and label buffer emptied and its files deleted, the teacher beta set to 0.020 with its adaptive
state kept. The recipe is the run's g7118 recipe with this block and these changes:

Soft head    the source generation's own settings. Weight 4: the g3423 block as the source run committed it, with
             its 8 -> 4 change at g6547, so the g6890 head's settings stamp matches. Visited-only training again
             (g6230 items 1 and 2, which the g6190 restart rolled back): the target and the head's output are both
             normalized over the legal actions with visits > 0, and a row with at most one visited action has weight
             0 and no loss. The soft rate stays the PPO step rate; the held-out check stays the visited-only one.
Cotton       the teacher's cotton-exploration tables: 1 in 10 of the training tables (was 3 in 20) and 1 in 10 of
             the held-out tables over consecutive iterations (was 1 of the 4 every iteration), at exploration rate
             .15 instead of .3 (contract teacher-cotton-exploration/11.0.0, otherwise the g3528 recipe; a new CPU
             teacher mode). The g1491 marker keeps the g3528 recipe, so recipe recognition and the earlier revisions
             are unchanged; the teacher reads this block for its jobs (teacher_cotton, cotton_table).
PPO clip     update.grad_clip 6.5 -> 5.9. The new PPO Adam starts under it: no rescale.
Pool         16 scored members (population 2 recent + 14) and PFSP hard weighting (1 - x)^3 (power 2 before). At
             the restart the learner's own source checkpoint leaves the pool first, the pool's eviction rule then
             trims it to 16, and every PFSP rate restarts from the prior (pool_distinctness.restart).
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g7119_restart'
CONTRACT = 'restart-g7119/1.0.0'
SOURCE_NAME = 'source-generation-006890'
SOURCE_GENERATION = 6890
SOURCE_SOFT_CHANGE = 6547  # the source run's soft weight change 8 -> 4
SOFT_WEIGHT = 4.
BASE_SOFT_WEIGHT = 8.
PPO_GRAD_CLIP = 5.9
BASE_PPO_GRAD_CLIP = 6.5
POOL_SCORED = 16
BASE_POOL_CAPS = (18, 24)  # g6430's first row, g6690's cap
POOL_POWER = 3
BASE_POOL_POWER = 2
POPULATION = dict(recent=2, anchors=14)
BASE_POPULATION = dict(recent=2, anchors=22)
TEACHER_BETA = .02
COTTON_TABLES = 10  # 1 cotton table in every 10, training and held-out
COTTON_FRACTION = .1
SETTINGS = dict(
    contract=CONTRACT,
    soft_policy=dict(weight=SOFT_WEIGHT, block="the source run's committed g3423 block (its g6547 change 8 -> 4)",
                     target_support='legal actions with visits > 0', weight_zero_rows='at most one visited action',
                     learning_rate='ppo-step-rate', heldout='visited-only targets, before and after PPO'),
    teacher_cotton=dict(contract='teacher-cotton-exploration/11.0.0', probability=.15,
                        train_tables='1 in 10 consecutive training tables',
                        heldout_tables='1 in 10 consecutive held-out tables'),
    ppo_grad_clip=PPO_GRAD_CLIP,
    opponent_pool=dict(max_scored_members=POOL_SCORED, weighting_power=POOL_POWER, population=POPULATION,
                       restart='the source checkpoint removed, the eviction rule trims to the capacity, PFSP rates '
                               'from the prior'),
    teacher_beta=TEACHER_BETA,
    optimizers='new PPO and PPG Adam at the restart',
    buffers='emptied at the restart and their files deleted; rebuilt from this run',
)
VARIABLE = ('from_generation', 'source')
SOURCE_KEYS = ('run', 'name', 'generation', 'model_id', 'checkpoint')


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] > SOURCE_GENERATION,
            'Invalid g7119 restart')
    source = block['source']
    keys(source, SOURCE_KEYS)
    require(type(source['run']) is str and source['run'].startswith('artifacts/step5/') and source['name'] == SOURCE_NAME
            and source['generation'] == SOURCE_GENERATION and type(source['model_id']) is str
            and len(source['model_id']) == 64 and type(source['checkpoint']) is str, 'Invalid g7119 restart source')
    return block


def applied(config): return KEY in (config or {})


def _pool_parts(config):
    pool = config['opponent_pool']
    return (tuple(r['max'] for r in pool['max_scored_members']), pool['weighting']['power'], config['population'])


def configure(config, generation, *, source):
    """The run's committed recipe `config` (g7118) for the restart committed as generation `generation`."""
    from . import training_revision_g3423 as g3423
    from . import training_revision_g6190 as g6190
    from . import training_revision_g6230 as g6230
    from . import training_revision_g6690 as g6690
    from .teacher_cotton import RETIMED_NETWORK_CONTRACT
    from .training_revision_g1491 import cotton_settings
    require(not applied(config), 'The recipe is already the g7119 restart')
    require(g6190.applied(config) and g6230.applied(config) and g6690.applied(config),
            'The g7119 restart follows the g6190 run with its g6230 soft head and g6690 pool')
    require(type(generation) is int and generation > SOURCE_GENERATION, 'Invalid restart generation')
    soft = g3423.validate(copy.deepcopy(config[g3423.KEY]))
    require(soft['weight'] == BASE_SOFT_WEIGHT and soft.get('weight_change', {}).get('generation', 0) < SOURCE_SOFT_CHANGE,
            'The g7119 restart takes the soft block of weight 8 the source run changed at g6547')
    require(config['update']['grad_clip'] == BASE_PPO_GRAD_CLIP, 'The g7119 restart moves the PPO clip from 6.5')
    require(_pool_parts(config) == (BASE_POOL_CAPS, BASE_POOL_POWER, BASE_POPULATION),
            'The g7119 restart trims the 24-member g6690 pool')
    cotton = cotton_settings(config)
    require(cotton.get('contract') == RETIMED_NETWORK_CONTRACT and cotton.get('table_fraction') == .15,
            'The g7119 restart changes the g3528 teacher cotton tables')
    result = g3423.set_weight(config, SOFT_WEIGHT, SOURCE_SOFT_CHANGE)  # exactly the source run's block
    result['update']['grad_clip'] = PPO_GRAD_CLIP
    pool = result['opponent_pool']
    for row in pool['max_scored_members']: row['max'] = POOL_SCORED
    pool['weighting']['power'] = POOL_POWER
    result['population'] = copy.deepcopy(POPULATION)
    result[KEY] = validate(dict(copy.deepcopy(SETTINGS), from_generation=generation, source=copy.deepcopy(source)))
    from .config import validate_config
    validate_config(result)
    return result


def previous(config):
    """The recipe without the block (recipe recognition): the g7118 soft block, clip, pool and population."""
    if not applied(config): return config
    from .training_revision_g6190 import soft_block_at
    result = copy.deepcopy(config); result.pop(KEY)
    result['soft_policy'] = soft_block_at(result['soft_policy'], SOURCE_SOFT_CHANGE - 1)
    result['update']['grad_clip'] = BASE_PPO_GRAD_CLIP
    pool = result['opponent_pool']
    for row, cap in zip(pool['max_scored_members'], BASE_POOL_CAPS): row['max'] = cap
    pool['weighting']['power'] = BASE_POOL_POWER
    result['population'] = copy.deepcopy(BASE_POPULATION)
    return result


def project(old, new):
    """The restart writes its recipe with its own commit (restart_g7119): kept unchanged afterwards, never adopted or
    dropped by a source transition."""
    a, b = (old or {}).get(KEY), (new or {}).get(KEY)
    return old if a == b else None


# ---- settings read by the training code --------------------------------------------------------

def masked_soft_head(config):
    """True when the g6230 visited-only soft target and weight-0 rows are on again after the g6190 restart."""
    return applied(config)


def ppo_grad_clip(config):
    """The PPO clip this block holds, or None."""
    return config[KEY]['ppo_grad_clip'] if applied(config) else None


def teacher_cotton(config):
    """The teacher's cotton settings for its jobs (the g1491 marker's shape, with its table fraction), or None."""
    if not applied(config): return None
    from .teacher_cotton import RETIMED_15_NETWORK_CONTRACT, settings
    return dict(settings(contract=RETIMED_15_NETWORK_CONTRACT), table_fraction=COTTON_FRACTION)


def cotton_table(config, split, generation, index, count):
    """Whether teacher table `index` of `count` in `split` at `generation` is a cotton table: exactly 1 in 10 of the
    consecutive tables of its split over iterations (training: 5 of 50 every iteration; held-out: 2 of every 20,
    that is 2 of the 4 in every 5 iterations). None without the block."""
    if not applied(config): return None
    require(split in ('train', 'heldout') and 0 <= index < count, 'Invalid teacher table position')
    ordinal = generation * count + index
    return (ordinal + 1) // COTTON_TABLES > ordinal // COTTON_TABLES


def tag(config):
    return 'restart7119-g6890-soft4-masked-cotton15-pool16' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
