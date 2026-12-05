"""g6190 restart (the user's request of 2026-11-28; doc ai-research/G6190_RESTART.md).

A separate lab run starts from the g6190 rating snapshot of joint7-v11-2-g4970-rail025-soft8-beta0.02, like the g4970
restart: new PPO and PPG Adam, every replay and label buffer empty and rebuilt by the new run. Its recipe is the source
run's recipe at the restart (every revision through g6670 as adopted there), with this block and these soft-head
settings rolled back:

Soft weight  8 x beta, the weight in force at g6190 (the g3423 block as it was there: the 8 -> 4 change of g6547
             undone, so the committed soft head's settings stamp still matches).
Soft target  over all legal actions again: softmax((current logits + search bonus) / T), as from g3423 to g6229. The
             g6230 visited-only mask of the target and of the head's output is off, and no row gets weight 0 for
             having at most one visited action.
Soft rate    the PPO step rate (g5402's link), as at the source's latest commit; g6230's 1e-4 window does not run.
Held-out     the soft held-out check stays the one of g6230-g6969 (the user's choice, for a comparable measure):
             before and after PPO, against visited-only targets from the current logits.
Opponents    the source's current opponent pool (25) and its 64 rated checkpoints are kept (restart_g6190); the latest-64
             rule goes on.
Pool hot fix the g6630 rating snapshot joins the pool too (the user's hot fix; it was refused at g6630 for KL
             distinctness 0.0198 < 0.02). That is one member over the cap, so opponent_pool.max_scored_members goes
             23 -> 24 (25 neural members with generation-0) and population anchors 22 -> 23 to match.

The g6230 block stays for its other settings (its PPG clip 2.5 is superseded by g6670's 3.0). The revisions' one-time
Adam rescales are moot for the new Adams, which start under the current clips: each one's receipt is written into the
new Adam group at preparation (fresh_adam_receipts), so the rescale code finds it and does nothing.
"""
import copy

from brass_ai.learning.contracts import keys, require

KEY = 'g6190_restart'
CONTRACT = 'restart-g6190/1.0.0'
FRESH_CONTRACT = 'fresh-adam-at-restart-g6190/1.0.0'
SOFT_WEIGHT = 8.
POOL_ADDED = 6630
POOL_SCORED = 24
BASE_POOL_SCORED = 23
SETTINGS = dict(
    contract=CONTRACT,
    soft_policy=dict(weight=SOFT_WEIGHT, target_support='all legal actions', weight_zero_rows='none',
                     learning_rate='ppo-step-rate',
                     heldout='as g6230-g6969: before and after PPO, visited-only targets from the current logits'),
    rolled_back='g6230 visited-only soft target and output, weight-0 rows, soft rate window; g6547 soft weight 4',
    optimizers='new PPO and PPG Adam at the restart',
    buffers="empty at the restart, rebuilt from this run; the source run's own replay buffers deleted",
    opponents="the source's current pool and rated checkpoints kept; later ones imported",
    pool_hotfix=dict(add_generation=POOL_ADDED, max_scored_members=POOL_SCORED),
    teacher_beta='kept from the restart checkpoint',
)
VARIABLE = ('from_generation', 'source')
SOURCE_KEYS = ('run', 'generation', 'model_id', 'checkpoint')


def validate(block):
    keys(block, (*SETTINGS, *VARIABLE))
    require({k: v for k, v in block.items() if k not in VARIABLE} == SETTINGS
            and type(block['from_generation']) is int and block['from_generation'] >= 0, 'Invalid g6190 restart')
    source = block['source']
    keys(source, SOURCE_KEYS)
    require(type(source['run']) is str and source['run'].startswith('artifacts/step5/')
            and source['generation'] == block['from_generation'] and type(source['model_id']) is str
            and len(source['model_id']) == 64 and type(source['checkpoint']) is str, 'Invalid g6190 restart source')
    return block


def applied(config): return KEY in (config or {})


def soft_block_at(block, generation):
    """The g3423 block in force for the iterations after committed generation `generation`: its later weight changes
    undone (g3423.previous_settings), so the head committed there keeps its settings stamp."""
    from .training_revision_g3423 import previous_settings, validate as validate_soft
    block = validate_soft(copy.deepcopy(block))
    while 'weight_change' in block and block['weight_change']['generation'] > generation:
        block = validate_soft(previous_settings(block))
    return block


def configure(config, generation, *, source):
    """The source run's committed recipe `config` for a new run restarted from its committed generation `generation`
    (`source`: run, generation, model_id, checkpoint path): the soft head as it was there and this block."""
    from . import training_revision_g3423 as g3423
    from . import training_revision_g6230 as g6230
    from . import training_revision_g6670 as g6670
    require(not applied(config), 'The source recipe is already a g6190 restart')
    require(g3423.applied(config) and g6230.applied(config) and g6670.applied(config),
            'The g6190 restart rolls back the g6230 soft head on a recipe through the g6670 revision')
    require(type(generation) is int and config[g3423.KEY]['from_generation'] <= generation, 'Invalid restart generation')
    soft = soft_block_at(config[g3423.KEY], generation)
    require(soft['weight'] == SOFT_WEIGHT, 'The soft head was not at weight 8 at the restart generation')
    caps = config['opponent_pool']['max_scored_members']
    require(caps[-1]['max'] == BASE_POOL_SCORED and sum(config['population'].values()) == BASE_POOL_SCORED + 1,
            'The g6190 pool hot fix adds one member to the 23-member PFSP pool')
    result = copy.deepcopy(config)
    result[g3423.KEY] = soft
    result['opponent_pool']['max_scored_members'][-1]['max'] = POOL_SCORED
    result['population']['anchors'] += 1
    result[KEY] = validate(dict(copy.deepcopy(SETTINGS), from_generation=generation, source=copy.deepcopy(source)))
    from .config import validate_config
    validate_config(result)
    return result


def previous(config):
    """The recipe without the block (recipe recognition): the 23-member pool; the soft block is recognized by g3423."""
    if not applied(config): return config
    result = copy.deepcopy(config); result.pop(KEY)
    result['opponent_pool']['max_scored_members'][-1]['max'] = BASE_POOL_SCORED
    result['population']['anchors'] -= 1
    return result


def project(old, new):
    """A restart's recipe carries the block from its first commit: kept unchanged, never adopted or dropped later."""
    a, b = (old or {}).get(KEY), (new or {}).get(KEY)
    return old if a == b else None


# ---- settings read by the training code --------------------------------------------------------

def unmasked_soft_head(config):
    """True when the g6230 visited-only soft target, its weight-0 rows and its soft rate window are rolled back
    (not after the g7119 restart, which turns the visited-only target and weight-0 rows on again)."""
    from .training_revision_g7119 import masked_soft_head
    return applied(config) and not masked_soft_head(config)


def fresh_adam_receipts(config, generation):
    """The receipt of every one-time Adam rescale in the recipe, for a new Adam made at restart generation
    `generation` under the current clips: {'ppo': {group key: receipt}, 'ppg': {...}}. Each one carries its
    revision's adoption generation (what the rescale code checks) and moment factors 1."""
    from . import training_revision_g5466 as g5466
    from . import training_revision_g5685 as g5685
    from . import training_revision_g6230 as g6230
    from . import training_revision_g6670 as g6670
    from . import training_revision_g7770 as g7770
    from .training_revision_g8564 import ppg_grad_clip

    def receipt(phase, revision, block, clip):
        return dict(contract=FRESH_CONTRACT, phase=phase, revision=revision, generation=block['from_generation'],
                    restart_generation=generation, clip=clip, first_moment=1., second_moment=1., parameters=0,
                    kept='a new Adam made at the restart under this clip: nothing to rescale')
    ppg_clip = ppg_grad_clip(config)  # g8136: 3.1; g8564: 3.0 (no rescale of its own)
    ppo = {}
    if g5685.applied(config):
        ppo[g5685.PPO_GROUP_KEY] = receipt('ppo', 'g5685', config[g5685.KEY], config['update']['grad_clip'])
    ppg = {}
    for name, module, key in (('g5466', g5466, g5466.GROUP_KEY), ('g5685', g5685, g5685.PPG_GROUP_KEY),
                              ('g6230', g6230, g6230.PPG_GROUP_KEY), ('g6670', g6670, g6670.PPG_GROUP_KEY),
                              ('g7770', g7770, g7770.PPG_GROUP_KEY)):
        if module.applied(config): ppg[key] = receipt('ppg', name, config[module.KEY], ppg_clip)
    return dict(ppo=ppo, ppg=ppg)


def tag(config):
    return 'restart6190-soft8-unmasked' if applied(config) else 'none'


def summary(config):
    return copy.deepcopy(config.get(KEY))
