"""Prepare the g8136 restart in place (scripts/continue-rust-g6190.py --restart-g8136; doc ai-research/G8136_RESTART.md).

The user's request of 2026-12-04: the g6190 run continues again from its own rated checkpoint generation-007570, as
its next generation g8136 after the committed g8135. One call at committed g8135 writes generation-8136.pt and
state.json (the old state kept as state-before-restart-g8136.json), then deletes the old buffers' files
(clean_buffers). It is the g8031 restart's preparation (restart_g8031._prepare) with these differences:

* the recipe of training_revision_g8136: the g8135 recipe with the PPG clip 3.1 and the soft weight 3 (a weight change
  at g8136, so the g7570 soft head, stamped under weight 4, is taken at that change);
* the teacher beta .024 for the first restart iteration (.030 for the second: teacher_phase.prepare);
* the history pool: generation-007570 joins it and generation-008110 leaves it (the user's choice,
  pool_distinctness.restart_swap); g7570's probabilities on the committed probe are computed first when they are not
  stored (pool_readmission.store_values: one load and forward pass; the files stay if a later check stops the call).
  PFSP rates restart from the prior, and later own checkpoints form a new line (label g8136).

Unchanged from the g8031 preparation: new PPO Adam with the committed PPO LR multiplier and the PPO warm-up, new PPG
Adam at the .25 floor, the GAE table activations kept, every buffer empty and rebuilt, the era heads moved from g7570,
and the run's own state for the rest moved to g8136, with the backend record rebound to the new recipe.
"""
from types import SimpleNamespace

CONTRACT = 'restart-g8136-preparation/1.0.0'
CLEANUP_CONTRACT = 'restart-buffer-cleanup-g8136/1.0.0'
CLEANUP_RECEIPT = 'buffers-removed-g8136.json'
STATE_KEY = 'g8136_restart'


def _swap_pool(root, run, state, config, new, target, source, device=None):
    """The user's swap: generation-007570 in (its probe probabilities computed once if missing), generation-008110 out."""
    from brass_ai.learning.contracts import require
    from . import training_revision_g8136 as g8136
    from .pool_distinctness import restart_swap
    from .pool_readmission import store_values
    agent = state['ratings']['agents'][g8136.SOURCE_NAME]
    require(agent['checkpoint']['model_id'] == source, 'The admitted checkpoint is not the restart source')
    store_values(root, state['quality_pool'], agent['checkpoint'], config['update'], device)
    return restart_swap(root, run, state['quality_pool'], target, state['games_done'], state['ratings'],
                        admit=g8136.SOURCE_NAME, remove=g8136.POOL_REMOVED, label='g8136',
                        reason=f'The learner restarts from {g8136.SOURCE_NAME} at g{target}; the user puts it in the pool '
                               f'in place of {g8136.POOL_REMOVED} (user request of 2026-12-04)')


def _extra(config, new):
    from . import training_revision_g8136 as g8136
    return dict(ppg_grad_clip=dict(before=g8136.ppg_grad_clip(config), after=g8136.ppg_grad_clip(new)),
                soft_weight=dict(before=config['soft_policy']['weight'], after=new['soft_policy']['weight']))


def _spec(device=None):
    from . import training_revision_g8136 as g8136
    pool = lambda *args: _swap_pool(*args, device=device)
    return SimpleNamespace(revision=g8136, name='g8136', contract=CONTRACT, state_key=STATE_KEY, pool=pool, extra=_extra)


def prepare(root, run, generation, device=None):
    """Write generation-(generation+1).pt and the new state.json at committed `generation`. Returns (state, summary)."""
    from .restart_g8031 import _prepare
    return _prepare(root, run, generation, _spec(device))


def clean_buffers(root, run):
    """The user's request: the run's own replay buffers (teacher labels, search-value games, PPG replay and value
    caches) go once the g8136 restart state is written, which references none of them; only before the first
    iteration after the restart (restart_g7119.clean_restart_buffers). Returns a summary, or None."""
    from . import training_revision_g8136 as g8136
    from .restart_g7119 import clean_restart_buffers
    return clean_restart_buffers(root, run, g8136, CLEANUP_CONTRACT, CLEANUP_RECEIPT)
