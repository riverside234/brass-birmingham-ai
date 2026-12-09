# AI research

Browse by topic or use the [generation index](training/generation-notes/README.md)
to find the note for a particular training revision.

| Topic | Documents |
| --- | --- |
| Design | [Feasibility review, four-player design, and reference integration](design/) |
| Models and features | [MLP and scorer architecture](models/architecture/) · [Feature engineering and hand matching](models/features/) · [Ownership and VP heads](models/auxiliary-heads/) |
| Training | [Training index](training/README.md) · [Generation notes and continuation commands](training/generation-notes/README.md) |
| Search | [Search design and Gumbel reference](search/) · [Masked ISMCTS](search/masked-ismcts/) · [search_v2 and V205 evaluations](search/search-v2/) |
| Rust backend | [CPU inference and local and lab qualification](rust-backend/README.md) |
| Local game | [Patch and release notes](local-game/releases/) · [Search and delivery performance](local-game/performance/) · [Opponents and difficulty](local-game/opponents/) |
| Experiments | [Search settings, value-head ablations, and PFSP](experiments/README.md) |
| Migrations | [Script and backend migration plans](migration-plans/README.md) |

The [VP backfill](vp-history/joint7-v11-2-g1290-trained-restart/README.md) documents
the cache used by the report backfill command. The [initial headless probe](headless-smoke.ps1)
and its local outputs accompany the [feasibility review](design/REVIEW.md).

Report filenames are retained for lookup. Frozen receipts and archived lab bundles
cite paths from their original checkout. Use the matching revision when verifying
those artifacts.
