# Training research

Use the [generation index](generation-notes/README.md) for continuation commands
and reports tied to a committed generation. The
[g9680 note](generation-notes/g8000-g9999/G9680_PL_CHECKPOINTS_80.md) covers the
80-checkpoint PL window.

| Topic | Documents |
| --- | --- |
| PPO and PPG | [Policy and value updates, reward, entropy, and beta](ppo-ppg/) |
| Search teacher | [Teacher schedules, auxiliary values, soft targets, and buffer diagnostics](teacher/) |
| Self-play | [Exploration, health metrics, and policy reviews](self-play/) |
| Strategy diversity | [DOMiNO training and context evaluation](strategy-diversity/) |
| Opponents and ratings | [History pools, PFSP, reference policies, and ratings](opponents-and-ratings/) |
| Performance | [Collection, encoding, caching, and value-phase performance](performance/) |
| Recovery | [Checkpoint recovery and machine transfer](recovery/) |

Cross-cutting designs include the [g2910 review and improvement plan](TRAINING_IMPROVEMENT_PLAN_G2910.md),
the [training 1.1 revisions](TRAINING_REVISION_1_1_PLAN.md), and the
[Transformer imitation-learning and self-play plan](TRANSFORMER_IL_SELFPLAY_REVISION_PLAN.md).

For runnable paths, see the [script workflow index](../../scripts/README.md).
