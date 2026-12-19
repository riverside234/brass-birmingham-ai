//! Part 1 local transport. Research inputs, scripted inference and full states
//! are deliberately absent from this protocol. 1.4.65: one owner searches one
//! tree on a thread per performance core (`shared_owner.rs`), for a fixed
//! number of simulations with a time cap. 1.4.69: a request may instead name
//! the 1.4.64 search, two separate trees (`pair.rs`), when the policy offers it (1.4.69), and a Q-weight cap.
use crate::pair::{Decision as PairDecision, Pair};
use crate::shared_owner::{Decision, Owner, Slot};
use brass_ai_core::{
    evaluation::BatchPolicy,
    framing::{read_frame, write_frame},
    protocol::BuildIdentity,
    search::{
        self,
        brass::Input,
        session::{
            cooperative,
            shared::{self as tree, Layout, Policy, VirtualLoss},
            Identity, Mode, TurnKey,
        },
        Config,
    },
    CoreError,
};
use brass_ai_inference::{
    manifest::{self, Bundle, Manifest},
    runtime::{CpuEvaluator, Prepared},
};
use crossbeam_channel::{bounded, Select, TryRecvError};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

pub const PROTOCOL: &str = "brass-local-native/2.0.0";
pub use crate::local_model::{BACKEND, MODEL, EXPORT, CHECKPOINT, PROFILE, PROFILE_PREFIX, INDUSTRY_FOCUSES};
pub use crate::local_model::REWARD;
// The cap (milliseconds per simulation) is entirely search work. A single
// additional second covers retirement, legal completion and host delivery on
// the original clock.
const DELIVERY_GRACE_MS: u64 = 1_000;
const DELIVERY_GRACE_NS: u64 = DELIVERY_GRACE_MS * 1_000_000;
type Result<T> = std::result::Result<T, CoreError>;
/// Simulations per turn: Easy, Mid, Hard (the default), Max (1.4.65), Ultra (1.4.67).
pub const SIMULATIONS: [u64; 5] = [3000, 5000, 7000, 9000, 11000];
/// First moves compared at the root.
pub const K_CHOICES: [usize; 3] = [8, 16, 32];

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Acceptance {
    pub version: String,
    pub scope: String,
    pub decision: String,
    pub model_id: String,
    pub export_sha256: String,
    pub checkpoint_sha256: String,
    #[serde(deserialize_with = "required_calibration")]
    pub utility_calibration: Option<Value>,
    pub final_model: bool,
}
fn required_calibration<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<Value>, D::Error> {
    Option::<Value>::deserialize(d)
}
impl Acceptance {
    pub fn validate(&self, model: &Manifest) -> Result<()> {
        search::check(
            self.version == "brass-local-utility-acceptance/1.0.0"
                && self.scope == crate::local_model::SCOPE
                && self.decision == crate::local_model::DECISION
                && self.model_id == MODEL
                && self.export_sha256 == EXPORT
                && self.checkpoint_sha256 == CHECKPOINT
                && model.model_id == self.model_id
                && model.export_sha256 == self.export_sha256
                && model.checkpoint_sha256 == self.checkpoint_sha256
                && !self.final_model
                && self.utility_calibration == model.utility_calibration
                && if crate::local_model::BETA {
                    !model.mechanical_only && self.utility_calibration.as_ref().is_some_and(|r|
                        r["request_id"] == crate::local_model::CALIBRATION_REQUEST
                        && r["source_checkpoint_sha256"] == crate::local_model::SOURCE_CHECKPOINT
                        && r["source_model_id"] == MODEL && r["reward_id"] == REWARD
                        && r["mode"] == "read-only-validation" && r["ready"] == true
                        && r["completed"] == true && r["weights_unchanged"] == true
                        && r["steps"].as_u64() == Some(0))
                } else { model.mechanical_only && self.utility_calibration.is_none() },
            "model lacks exact local utility acceptance",
        )
    }
}
/// 1.4.65: the local search method, the shared tree. 1.4.69: a request may name the 1.4.64 search instead.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// One tree searched by a thread per performance core (1.4.65).
    SharedTreeV1,
    /// Two separate trees, one per performance core, pooled at the root; the turn's plan comes from the tree that
    /// backed the chosen first move most (1.4.64, `pair.rs`).
    SeparateTreesV1,
}
/// 1.4.69: the 1.4.64 search, offered beside the shared tree.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SeparateTrees {
    /// The simulations each of the two trees searches, by the difficulty's count. 1.4.69 lists half of it, so a
    /// difficulty is the same number of simulations (the same work) in either search.
    pub simulations_per_tree: BTreeMap<u64, u64>,
    /// 1.4.64's leaf batches: waves of up to four leaves under distinct root moves.
    pub batch: BatchPolicy,
}
/// Search threads: one per performance core when the worker is pinned to them.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Threads {
    /// At most this many, however many performance cores there are.
    pub most: usize,
    /// When the worker is not pinned (one efficiency class, another platform).
    pub unpinned: usize,
}
/// 1.4.68: where a turn's search noise comes from (the Gumbel draws at the root and the hidden-card samples).
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Seeds {
    /// 1.4.65-1.4.67: the policy's `config.seed` and the game's `sample_seed`, so a position always got the same noise.
    Fixed,
    /// Like training (lab-native teacher.rs: the job's random sampling seed plus the decision row): a fresh random seed
    /// for each turn's Gumbel draws, and that seed plus the request's place in the turn for its hidden-card samples.
    Random,
}
impl Seeds {
    /// The turn's seed: `None` when fixed.
    fn draw(self) -> Option<u64> {
        (self == Seeds::Random).then(fresh_seed)
    }
}
/// 64 random bits without a new dependency: std seeds `RandomState` from the operating system's random source (new keys
/// for every call), and the clock is mixed in as well.
fn fresh_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    hasher.finish()
}
/// Where the network calls run, and how long a joint call waits for leaves.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct NetworkBatch {
    pub layout: Layout,
    pub flush_us: u64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    pub protocol: String,
    pub backend: String,
    pub model_manifest_sha256: String,
    pub acceptance: Acceptance,
    /// The base search settings; each request sets K, simulations and c2.
    pub config: Config,
    pub warmup_sha256: String,
    pub method: Method,
    #[serde(default = "default_temperature")]
    pub policy_temperature: f64,
    /// First moves compared at the root (table-wide).
    pub k: usize,
    /// Simulations per turn by difficulty: Easy, Mid, Hard, Max, Ultra.
    pub simulations: Vec<u64>,
    /// The search's c_scale (c2) for each simulation count, read from the policy: 1.4.65-1.4.67 held the Q weight near
    /// the 1.4.64 8 s weight; 1.4.68 lists 0.1 for every count, as training searches.
    pub c2_by_simulations: BTreeMap<u64, f64>,
    /// 1.4.69: the c2 for each Q-weight cap the game offers, by simulation count. A cap keeps the final root pick's
    /// Q weight, c2·(c1 + max N), near it: c2 = min(c_scale, cap / (c1 + f·S)), f = (K-1)/(K log2 K) the finalist's
    /// share of S under sequential halving (the 1.4.65 hold rule, which used 123). The 1.4.69 game always names a cap;
    /// a request without one uses `c2_by_simulations` (c_scale at every count).
    pub c2_by_q_weight_cap: BTreeMap<u64, BTreeMap<u64, f64>>,
    /// 1.4.69: the separate-trees search's settings. 1.4.70: optional; without them the worker offers the shared tree
    /// only and builds no second search (no network copies or warm-up for it).
    #[serde(default)]
    pub separate_trees: Option<SeparateTrees>,
    /// 1.4.68: fixed or random search noise.
    pub seeds: Seeds,
    /// The search's cap: this many milliseconds per simulation.
    pub deadline_ms_per_simulation: u64,
    pub threads: Threads,
    pub in_flight_per_thread: usize,
    pub virtual_loss: VirtualLoss,
    pub batch: NetworkBatch,
}
fn default_temperature() -> f64 {
    1.0
}
/// A c2 for every simulation count, each in (0, 0.1].
fn c2_map_valid(map: &BTreeMap<u64, f64>) -> bool {
    map.keys().copied().eq(SIMULATIONS) && map.values().all(|c2| c2.is_finite() && *c2 > 0. && *c2 <= 0.1)
}
impl Package {
    pub fn load(path: &Path, digest: &str) -> Result<(Self, PathBuf)> {
        search::check(
            std::fs::metadata(path)
                .map_err(|e| search::invalid(e.to_string()))?
                .len()
                <= 65536,
            "package size",
        )?;
        let bytes = std::fs::read(path).map_err(|e| search::invalid(e.to_string()))?;
        search::check(
            bytes.len() <= 65536 && manifest::hash(&bytes) == digest,
            "package identity",
        )?;
        let p: Self = serde_json::from_slice(&bytes).map_err(|e| search::invalid(e.to_string()))?;
        p.validate()?;
        let model = path
            .parent()
            .ok_or_else(|| search::invalid("package directory"))?
            .join("model/manifest.json");
        p.acceptance
            .validate(&Bundle::load(&model, &p.model_manifest_sha256)?.manifest)?;
        Ok((p, model))
    }
    fn validate(&self) -> Result<()> {
        crate::local_temperature::validate(self.policy_temperature)?;
        search::check(
            self.protocol == PROTOCOL
                && self.backend == BACKEND
                && self.method == Method::SharedTreeV1
                && !self.config.trace
                && self.config.simulations == 64
                && self.config.k == 8
                && K_CHOICES.contains(&self.k)
                && self.simulations == SIMULATIONS
                && c2_map_valid(&self.c2_by_simulations)
                && !self.c2_by_q_weight_cap.is_empty()
                && self.c2_by_q_weight_cap.len() <= 8
                && self
                    .c2_by_q_weight_cap
                    .iter()
                    .all(|(cap, map)| (1..=1000).contains(cap) && c2_map_valid(map))
                && self.separate_trees.as_ref().map_or(true, |trees| {
                    trees.simulations_per_tree.keys().copied().eq(SIMULATIONS)
                        && trees.simulations_per_tree.iter().all(|(s, per_tree)| (1..=*s).contains(per_tree))
                })
                && (1..=10).contains(&self.deadline_ms_per_simulation)
                && (1..=tree::MAX_THREADS).contains(&self.threads.most)
                && (1..=self.threads.most).contains(&self.threads.unpinned)
                && self.in_flight_per_thread >= 1
                && self.threads.most * self.in_flight_per_thread <= tree::MAX_IN_FLIGHT,
            "unsupported local search settings",
        )?;
        self.config.validate()?;
        for threads in 1..=self.threads.most {
            self.policy(threads).validate()?;
        }
        if let Some(trees) = &self.separate_trees {
            cooperative::validate_policy(trees.batch)?;
        }
        for &simulations in &self.simulations {
            for cap in std::iter::once(None).chain(self.c2_by_q_weight_cap.keys().copied().map(Some)) {
                for &method in self.methods() {
                    self.search_config(simulations, method, cap)?.validate()?;
                }
            }
        }
        Ok(())
    }
    /// The searches this package offers: the shared tree, and separate trees when the policy lists their settings.
    pub fn methods(&self) -> &'static [Method] {
        if self.separate_trees.is_some() {
            &[Method::SharedTreeV1, Method::SeparateTreesV1]
        } else {
            &[Method::SharedTreeV1]
        }
    }
    /// One search thread per performance core (at most `threads.most`) when
    /// the worker runs pinned to them; otherwise `threads.unpinned`.
    pub fn threads_for(&self, placement: &crate::local_cpu::Placement) -> usize {
        if placement.pinned && placement.performance_cores > 0 {
            (placement.performance_cores as usize).min(self.threads.most)
        } else {
            self.threads.unpinned
        }
    }
    pub fn policy(&self, threads: usize) -> Policy {
        Policy {
            threads,
            max_in_flight: threads * self.in_flight_per_thread,
            virtual_loss: self.virtual_loss,
            layout: self.batch.layout,
            flush_us: self.batch.flush_us,
        }
    }
    /// The whole turn's settings for a difficulty's simulation count, search and Q-weight cap. Separate trees each
    /// search their share of the count; c2 is the same either way (pooled at the root, the two trees' visits add up to
    /// the count, so the final pick's max N is the shared tree's).
    fn search_config(&self, simulations: u64, method: Method, cap: Option<u64>) -> Result<Config> {
        let mut config = self.config.clone();
        config.k = self.k;
        config.simulations = match method {
            Method::SharedTreeV1 => simulations,
            Method::SeparateTreesV1 => *self
                .separate_trees
                .as_ref()
                .ok_or_else(|| search::invalid("separate trees are not offered"))?
                .simulations_per_tree
                .get(&simulations)
                .ok_or_else(|| search::invalid("unsupported simulation count"))?,
        };
        let map = match cap {
            None => &self.c2_by_simulations,
            Some(cap) => self
                .c2_by_q_weight_cap
                .get(&cap)
                .ok_or_else(|| search::invalid("unsupported Q-weight cap"))?,
        };
        config.c2 = *map
            .get(&simulations)
            .ok_or_else(|| search::invalid("unsupported simulation count"))?;
        Ok(config)
    }
    /// The turn's cap, then the delivery grace: the turn clock.
    fn turn_ms(&self, simulations: u64) -> u64 {
        simulations * self.deadline_ms_per_simulation + DELIVERY_GRACE_MS
    }
}
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Ticket {
    pub game_instance: String,
    pub game_id: String,
    pub generation: u64,
    pub revision: u32,
    pub actor: u8,
    pub profile: String,
    pub root_sha256: String,
    pub source_sha256: String,
}
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    Health,
    Search {
        ticket: Ticket,
        /// The difficulty's simulations for this turn.
        simulations: u64,
        /// What remains of the turn clock (cap plus delivery grace).
        deadline_ms: u64,
        input_json: String,
        #[serde(default)]
        policy_temperature: Option<f64>,
        /// 1.4.69: the search; absent, the package's (the shared tree).
        #[serde(default)]
        method: Option<Method>,
        /// 1.4.69: one of the policy's Q-weight caps; absent, `c2_by_simulations`.
        #[serde(default)]
        q_weight_cap: Option<u64>,
    },
    Cancel {
        target: u64,
    },
    Shutdown,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub protocol: String,
    pub id: u64,
    pub request: Operation,
}
fn emit(id: u64, status: &str, data: Value) -> io::Result<()> {
    crate::local_profile::event(id, "reply_serialize_begin", crate::local_profile::now(), 0);
    let payload =
        serde_json::to_vec(&json!({"protocol":PROTOCOL,"id":id,"status":status,"data":data}))?;
    crate::local_profile::event(
        id,
        "reply_write_begin",
        crate::local_profile::now(),
        payload.len(),
    );
    let result = write_frame(&mut io::stdout().lock(), &payload);
    crate::local_profile::event(
        id,
        "reply_write_end",
        crate::local_profile::now(),
        payload.len(),
    );
    result
}
fn focus_context(profile: &str) -> Option<([f64; 4], [f64; 8])> {
    let name = profile
        .strip_prefix(PROFILE_PREFIX)?
        .strip_suffix("/1.0.0")?;
    let index = INDUSTRY_FOCUSES.iter().position(|f| *f == name)?;
    let mut style = [0.; 4];
    let mut intent = [0.; 8];
    if index > 0 {
        style[if index <= 3 { 0 } else { 2 }] = 1.;
        intent[index - 1] = 1.;
    }
    Some((style, intent))
}
fn validate_input(
    ticket: &Ticket,
    input: &Input,
    simulations: u64,
    deadline_ms: u64,
    turn_ms: u64,
) -> Result<()> {
    search::check(
        manifest::label(&ticket.game_instance)
            && manifest::label(&ticket.game_id)
            && ticket.generation > 0
            && ticket.revision == input.view.context.revision
            && ticket.actor == u8::from(input.view.seat)
            && ticket.actor < 4
            && ticket.profile == input.context.profile_id
            && manifest::digest(&ticket.root_sha256)
            && ticket.source_sha256 == BuildIdentity::current().source_sha256
            && SIMULATIONS.contains(&simulations)
            && deadline_ms > 0
            && deadline_ms <= turn_ms,
        "request identity/simulations/deadline mismatch",
    )?;
    search::check(
        input.context.model_id == MODEL
            && input.context.reward_id == REWARD
            && input.context.max_cost == crate::local_model::MAX_COST
            && focus_context(&input.context.profile_id)
                == Some((input.context.style, input.context.intent))
            && input.context.stable_descriptors.is_none()
            && input.shuffle_tape.is_none(),
        "unaccepted local model/profile or research input",
    )?;
    input.context.validate()?;
    search::check(
        input.reward.identity()? == input.context.reward_id,
        "reward identity",
    )
}
/// The engine searching a request: the shared-tree owner or the two-tree pair, by their own request ids.
#[derive(Clone, Copy)]
enum Running {
    Shared(u64),
    Separate(u64),
}
struct Active {
    id: u64,
    running: Running,
    ticket: Ticket,
    deadline: Instant,
    requested_k: usize,
    simulations: u64,
    temperature: f64,
    /// The turn's Gumbel seed and this request's sample seed, when random.
    seeds: Option<(u64, u64)>,
    /// 1.4.69: the request's Q-weight cap and the c2 it searched with.
    q_weight_cap: Option<u64>,
    c2: f64,
    /// 1.4.69: each separate tree's simulations (separate trees only).
    per_tree: u64,
}
/// What a turn is admitted with and cannot change: simulations, temperature, search and Q-weight cap.
type Admitted = (u64, u64, Method, Option<u64>);
/// The turn the worker is admitted for (in the owner or the pair, by its method).
struct Binding {
    identity: Identity,
    turn: TurnKey,
    admitted: Admitted,
    /// The turn's random seed (`None` when fixed) and how many requests followed the first.
    seed: Option<u64>,
    requests: u64,
}
fn seeds_json(seeds: Option<(u64, u64)>) -> Value {
    match seeds {
        Some((search, sample)) => json!({"mode":Seeds::Random,"search_seed":search,"sample_seed":sample}),
        None => json!({"mode":Seeds::Fixed}),
    }
}
fn compact(d: Decision, a: &Active) -> Value {
    let r = &d.result;
    let m = r.shared.as_ref();
    let mut value = json!({"ticket":a.ticket,"backend":BACKEND,"model_id":MODEL,"export_sha256":EXPORT,
        "actions":r.action_ids,"provenance":r.provenance,
        "method":Method::SharedTreeV1,"search_identity":d.identity,
        "simulations":a.simulations,"completed":r.completed,
        "cap_stopped":m.is_some_and(|m| m.deadline_stop),
        "sessions":1,"threads":d.threads,"policy_max_in_flight":d.policy.max_in_flight,
        "max_in_flight":m.map_or(0, |m| m.max_in_flight),
        "batch_layout":d.policy.layout,"batch_sizes":m.map(|m| m.batch_sizes.clone()).unwrap_or_default(),
        "virtual_loss":d.policy.virtual_loss,"virtual_visits":m.map_or(0, |m| m.virtual_visits),
        "collisions":m.map_or(0, |m| m.collisions),
        "retired":true,"requested_k":a.requested_k,
        "policy_temperature":a.temperature,"temperature_scope":"all_nn_policy_evaluations",
        "seeds":seeds_json(a.seeds),
        "industry_focus":a.ticket.profile.strip_prefix(PROFILE_PREFIX).and_then(|s| s.strip_suffix("/1.0.0")),
        "replay":{
            "version":"brass-local-replay/2.0.0",
            "root_epoch":r.root_epoch,
            "supporting_root_epoch":r.supporting_root_epoch,
            "root_gumbels":r.gumbels,
            "completed":r.completed,"attempted":r.attempted,
            "partial_completed":r.partial_completed,"quota":r.quota,
            "effective_k":r.effective_k,"snapshot":r.snapshot,
            "work_stopped_ns":r.work_stopped_ns,"last_completion_ns":r.last_completion_ns,
            "retired_pending":r.retired_pending},
        "timing":{"started_ns":d.started_ns,"root_ns":d.root_ns,"neural":d.neural,"polls":d.polls},
        "response_ready_ns":d.response_ready_ns,"deadline_ns":r.budget.deadline_ns});
    if let Some(m) = m {
        value["shared"] = json!(m);
    }
    value["q_weight_cap"] = json!(a.q_weight_cap);
    value["c2"] = json!(a.c2);
    value
}
/// 1.4.69: a separate-trees reply, in the shared tree's terms where they apply ("completed" adds the two trees) and
/// with each tree's own counts under "replay" (the 1.4.64 replay).
fn compact_pair(d: PairDecision, a: &Active) -> Value {
    let lanes = &d.lanes;
    let short = |l: &crate::pair::Lane| {
        l.outcome.quota.as_ref().is_some_and(|q| l.outcome.completed < q.simulations)
    };
    let mut value = json!({"ticket":a.ticket,"backend":BACKEND,"model_id":MODEL,"export_sha256":EXPORT,
        "actions":d.result.action_ids,"provenance":d.result.provenance,
        "method":Method::SeparateTreesV1,"search_identity":d.identity,
        "simulations":a.simulations,"simulations_per_tree":a.per_tree,
        "completed":lanes.iter().map(|l| l.outcome.completed).sum::<u64>(),
        "cap_stopped":lanes.iter().any(short),
        "sessions":2,"threads":2,"retired":true,"requested_k":a.requested_k,
        "policy_temperature":a.temperature,"temperature_scope":"all_nn_policy_evaluations",
        "seeds":seeds_json(a.seeds),
        "industry_focus":a.ticket.profile.strip_prefix(PROFILE_PREFIX).and_then(|s| s.strip_suffix("/1.0.0")),
        "response_ready_ns":d.response_ready_ns,"deadline_ns":d.result.budget.deadline_ns});
    value["q_weight_cap"] = json!(a.q_weight_cap);
    value["c2"] = json!(a.c2);
    // On the turn's clock, as the shared tree's "timing" and "replay.work_stopped_ns".
    value["timing"] = json!({"started_ns":lanes.iter().map(|l| l.started_ns).min(),
        "work_stopped_ns":lanes.iter().map(|l| l.outcome.work_stopped_ns).max(),
        "trees":lanes.iter().map(|l| json!({"started_ns":l.started_ns,"retired_ns":l.retired_ns,
            "root_wait_ns":l.root_wait_ns,"neural":l.neural})).collect::<Vec<_>>()});
    value["selection"] = json!({"provenance":d.selection.provenance,"source_tree":d.selection.source_session,
        "pooled_visits":d.selection.pool.as_ref().map(|p| p.stats.count.iter().sum::<u64>())});
    value["replay"] = json!({
            "version":"brass-local-replay/1.0.0",
            "root_epoch":d.result.root_epoch,
            "supporting_root_epoch":d.result.supporting_root_epoch,
            "root_gumbels":d.result.gumbels,
            "owners":lanes.iter().enumerate().map(|(owner,lane)|json!({
                "owner":owner,"root_epoch":lane.outcome.root_epoch,
                "completed":lane.outcome.completed,"attempted":lane.outcome.attempted,
                "partial_completed":lane.outcome.partial_completed,"quota":lane.outcome.quota,
                "effective_k":lane.outcome.effective_k,
                "work_stopped_ns":lane.outcome.work_stopped_ns,
                "last_completion_ns":lane.outcome.last_completion_ns,
                "retired_pending":lane.outcome.retired_pending,
                "positions":lane.neural.positions,
                "seed_xor":if owner==0 {0} else {0xd1b54a32d192ed03_u64},
                "sample_seed_xor":if owner==0 {0} else {0x9e3779b97f4a7c15_u64}
            })).collect::<Vec<_>>()});
    value
}
fn admission(simulations: u64, temperature: f64, method: Method, cap: Option<u64>) -> Admitted {
    (simulations, temperature.to_bits(), method, cap)
}
/// The separate-trees pair, when the policy offers it.
fn separate_pair(pair: &mut Option<Pair>) -> Result<&mut Pair> {
    pair.as_mut().ok_or_else(|| search::invalid("separate trees are not offered"))
}
fn pair_busy(pair: &Option<Pair>) -> bool {
    pair.as_ref().map_or(false, |p| p.busy())
}

pub fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: brass-ai-local PACKAGE.json SHA256".into());
    }
    // 1.4.64: on the performance cores at High QoS before any search thread starts (local_cpu.rs).
    let placement = crate::local_cpu::place();
    let package_path = PathBuf::from(&args[0]);
    let (package, model_path) = Package::load(&package_path, &args[1].to_string_lossy())?;
    let digest = package.model_manifest_sha256.clone();
    let package_temperature = package.policy_temperature;
    let evaluation_temperature = Arc::new(AtomicU32::new((package_temperature as f32).to_bits()));
    let owner_temperature = evaluation_temperature.clone();
    let threads = package.threads_for(&placement);
    let policy = package.policy(threads);
    let (onnx_sessions, compute_threads) = match policy.layout {
        Layout::PerThread => (threads, 1),
        Layout::Joint => (1, threads),
    };
    // 1.4.69: the 1.4.64 pair, two owner threads with a network copy each, beside the shared tree. Only one of the
    // two searches at a time; the idle one waits on its channel. 1.4.70: only when the policy offers separate trees.
    let separate = package.separate_trees.clone();
    let mut pair = match &separate {
        Some(_) => {
            let (pair_model, pair_digest, pair_temperature) =
                (model_path.clone(), digest.clone(), evaluation_temperature.clone());
            Some(Pair::new(move |_| {
                Ok(crate::local_temperature::Tempered::new(
                    CpuEvaluator::load(Bundle::load(&pair_model, &pair_digest)?)?,
                    pair_temperature.clone(),
                ))
            })?)
        }
        None => None,
    };
    let mut owner = Owner::new(policy, EXPORT, move || {
        // Built together on this thread so they share one prepacked weight copy.
        let bundle = Bundle::load(&model_path, &digest)?;
        Prepared::build(&bundle, onnx_sessions, compute_threads, false, true)?
            .into_iter()
            .map(|prepared| {
                Ok(Slot::new(crate::local_temperature::Tempered::new(
                    CpuEvaluator::from_prepared(prepared)?,
                    owner_temperature.clone(),
                )))
            })
            .collect()
    })?;
    // Exercise real features, every search thread and the pinned export before
    // exposing readiness. This public fixture has no trusted full-state material.
    let warm_path = package_path.parent().unwrap().join("warmup.json");
    search::check(
        std::fs::metadata(&warm_path)?.len() <= 1024 * 1024,
        "warmup size",
    )?;
    let warm = std::fs::read(warm_path)?;
    search::check(
        manifest::hash(&warm) == package.warmup_sha256,
        "warmup identity",
    )?;
    let warm: Input = serde_json::from_slice(&warm)?;
    // Both trees of the pair must search with the network too.
    let pair_warmup = match (pair.as_mut(), &separate) {
        (Some(pair), Some(trees)) => {
            pair.admit(
                Identity {
                    game_instance: "startup-separate".into(),
                    generation: 1,
                    export_sha256: EXPORT.into(),
                },
                &warm,
                package.config.clone(),
                60_000_000_000,
            )?;
            let pair_id = pair.start(warm.clone(), Mode::Count, trees.batch, 60_000_000_000, [None, None])?;
            let d = loop {
                if let Some(d) = pair.poll(pair_id)? {
                    break d;
                }
                let _ = pair.wakeup().recv_timeout(Duration::from_millis(1));
            };
            search::check(
                d.lanes
                    .iter()
                    .all(|l| l.neural.positions > 0 && l.outcome.completed == package.config.simulations),
                "the warmup must search both separate trees with the network",
            )?;
            Some(d)
        }
        _ => None,
    };
    owner.admit(
        Identity {
            game_instance: "startup".into(),
            generation: 1,
            export_sha256: EXPORT.into(),
        },
        &warm,
        package.config.clone(),
        60_000_000_000,
        DELIVERY_GRACE_NS,
    )?;
    let id = owner.start(warm, 60_000_000_000)?;
    let warmup = loop {
        if let Some(d) = owner.poll(id)? {
            break d;
        }
        let _ = owner.wakeup().recv_timeout(Duration::from_millis(1));
    };
    search::check(
        warmup.neural.positions > 0 && warmup.result.completed == package.config.simulations,
        "the warmup must search with the network",
    )?;
    let mut ready = json!({"backend":BACKEND,"build":BuildIdentity::current(),"model_id":MODEL,
        "export_sha256":EXPORT,"method":Method::SharedTreeV1,"search_identity":tree::IDENTITY,
        "methods":package.methods(),
        "c2_by_q_weight_cap":package.c2_by_q_weight_cap,
        "sessions":1,"threads":threads,"max_in_flight":policy.max_in_flight,
        "virtual_loss":policy.virtual_loss,"batch":package.batch,
        "onnx_sessions":onnx_sessions,"compute_threads_per_session":compute_threads,
        "shared_prepacked_weights":true,
        "provider":"CPUExecutionProvider","utility_acceptance":package.acceptance,
        "k":package.k,"simulations":package.simulations,
        "c2_by_simulations":package.c2_by_simulations,
        "seeds":package.seeds,
        "deadline_ms_per_simulation":package.deadline_ms_per_simulation,
        "host_delivery_reserve_policy":"simulations-plus-delivery/1.0.0",
        "delivery_grace_ms":DELIVERY_GRACE_MS,
        "policy_temperature":package_temperature,"temperature_scope":"all_nn_policy_evaluations",
        "request_policy_temperature":true,
        "industry_focuses":INDUSTRY_FOCUSES,
        "cpu":placement,
        "measured_readiness":{"warmup_passed":true,"native_nn_positions":warmup.neural.positions,
            "warmup_completed":warmup.result.completed},
        "max_frame_bytes":brass_ai_core::framing::MAX_FRAME_BYTES});
    if let (Some(d), Some(trees)) = (&pair_warmup, &separate) {
        ready["separate_trees"] = json!({"sessions":2,"threads":2,"search_identity":d.identity,
            "simulations_per_tree":trees.simulations_per_tree,"batch":trees.batch});
        ready["measured_readiness"]["separate_trees_nn_positions"] =
            json!(d.lanes.iter().map(|l| l.neural.positions).sum::<usize>());
        ready["measured_readiness"]["separate_trees_completed"] =
            json!(d.lanes.iter().map(|l| l.outcome.completed).collect::<Vec<_>>());
    }
    emit(0, "ready", ready)?;
    drop(warmup);
    drop(pair_warmup);
    let (tx, rx) = bounded(4);
    std::thread::Builder::new()
        .name("brass-control-reader".into())
        .spawn(move || {
            let mut reader = io::stdin().lock();
            while let Ok(Some(bytes)) = read_frame(&mut reader) {
                if tx.send((bytes, crate::local_profile::now())).is_err() {
                    break;
                }
            }
        })?;
    let mut active: Option<Active> = None;
    let mut binding: Option<Binding> = None;
    let mut last_id = 0;
    let mut shutdown = None;
    loop {
        if let Some(a) = &active {
            if Instant::now() >= a.deadline {
                let _ = match a.running {
                    Running::Shared(id) => owner.cancel(id),
                    Running::Separate(id) => separate_pair(&mut pair).and_then(|p| p.cancel(id)),
                };
            }
            // The reply, or None while the search runs.
            let reply: Option<Result<Option<Value>>> = match a.running {
                Running::Shared(id) => match owner.poll(id) {
                    Ok(None) => None,
                    result => Some(result.map(|d| d.map(|d| compact(d, a)))),
                },
                Running::Separate(id) => match separate_pair(&mut pair).and_then(|p| p.poll(id)) {
                    Ok(None) => None,
                    result => Some(result.map(|d| d.map(|d| compact_pair(d, a)))),
                },
            };
            if let Some(result) = reply {
                let a = active.take().unwrap();
                crate::local_profile::event(
                    a.id,
                    "search_retired",
                    crate::local_profile::now(),
                    0,
                );
                match result {
                    Ok(Some(value)) if Instant::now() < a.deadline => emit(a.id, "ok", value)?,
                    Ok(_) => emit(a.id, "error", json!({"error":"expired","retired":true}))?,
                    Err(e) => emit(
                        a.id,
                        "error",
                        json!({"error":e.to_string(),"retired":!owner.busy() && !pair_busy(&pair)}),
                    )?,
                }
            }
        }
        if let Some(id) = shutdown.filter(|_| active.is_none()) {
            drop(owner);
            drop(pair);
            emit(id, "stopped", json!({"retired":true}))?;
            return Ok(());
        }
        // 1.4.64: wake on a control frame or a search's reply, whichever comes
        // first; the 1 ms timeout paces the deadline check.
        let control = {
            let mut select = Select::new();
            let control = select.recv(&rx);
            select.recv(owner.wakeup());
            if let Some(pair) = &pair {
                select.recv(pair.wakeup());
            }
            matches!(select.ready_timeout(Duration::from_millis(1)), Ok(i) if i == control)
        };
        if !control {
            let _ = owner.wakeup().try_recv();
            if let Some(pair) = &pair {
                let _ = pair.wakeup().try_recv();
            }
            continue;
        }
        let (bytes, read_at) = match rx.try_recv() {
            Ok(b) => b,
            Err(TryRecvError::Empty) => continue,
            Err(TryRecvError::Disconnected) => break,
        };
        // The caller's remaining clock includes its serialization and scheduler
        // queue. Receiving/parsing also consumes, rather than resets, that clock.
        let received = Instant::now();
        let dequeued_at = crate::local_profile::now();
        let request: Request = match serde_json::from_slice(&bytes) {
            Ok(r) => r,
            Err(_) => {
                emit(0, "error", json!({"error":"invalid request"}))?;
                continue;
            }
        };
        crate::local_profile::event(request.id, "pipe_read_complete", read_at, bytes.len());
        crate::local_profile::event(request.id, "dequeued", dequeued_at, 0);
        crate::local_profile::event(request.id, "parsed", crate::local_profile::now(), 0);
        if request.protocol != PROTOCOL || request.id <= last_id || shutdown.is_some() {
            emit(
                request.id,
                "error",
                json!({"error":"protocol/stale request"}),
            )?;
            continue;
        }
        last_id = request.id;
        let result: Result<()> = (|| match request.request {
            Operation::Health => emit(
                request.id,
                "health",
                json!({"busy":owner.busy() || pair_busy(&pair),"backend":BACKEND}),
            )
            .map_err(|e| search::invalid(e.to_string())),
            Operation::Cancel { target } => {
                let a = active
                    .as_ref()
                    .filter(|a| a.id == target)
                    .ok_or_else(|| search::invalid("stale cancel"))?;
                match a.running {
                    Running::Shared(id) => owner.cancel(id)?,
                    Running::Separate(id) => separate_pair(&mut pair)?.cancel(id)?,
                }
                emit(
                    request.id,
                    "cancelling",
                    json!({"target":target,"retired":false}),
                )
                .map_err(|e| search::invalid(e.to_string()))
            }
            Operation::Shutdown => {
                if let Some(a) = &active {
                    match a.running {
                        Running::Shared(id) => owner.cancel(id)?,
                        Running::Separate(id) => separate_pair(&mut pair)?.cancel(id)?,
                    }
                }
                shutdown = Some(request.id);
                Ok(())
            }
            Operation::Search {
                ticket,
                simulations,
                deadline_ms,
                input_json,
                policy_temperature,
                method,
                q_weight_cap,
            } => {
                search::check(active.is_none(), "owner busy")?;
                let temperature = policy_temperature.unwrap_or(package_temperature);
                crate::local_temperature::validate(temperature)?;
                search::check(
                    manifest::hash(input_json.as_bytes()) == ticket.root_sha256,
                    "detached root fingerprint",
                )?;
                let mut input: Input = serde_json::from_str(&input_json)
                    .map_err(|e| search::invalid(e.to_string()))?;
                let turn_ms = SIMULATIONS
                    .contains(&simulations)
                    .then(|| package.turn_ms(simulations))
                    .unwrap_or(0);
                validate_input(&ticket, &input, simulations, deadline_ms, turn_ms)?;
                crate::local_profile::event(
                    request.id,
                    "input_validated",
                    crate::local_profile::now(),
                    0,
                );
                let identity = Identity {
                    game_instance: ticket.game_instance.clone(),
                    generation: ticket.generation,
                    export_sha256: EXPORT.into(),
                };
                let turn = TurnKey::from_context(&input.view.context, ticket.actor as usize);
                let method = method.unwrap_or(package.method);
                let mut config = package.search_config(simulations, method, q_weight_cap)?;
                let (requested_k, c2, per_tree) = (config.k, config.c2, config.simulations);
                let admitted = admission(simulations, temperature, method, q_weight_cap);
                let continuing = binding.as_ref().filter(|b| b.identity == identity && b.turn == turn);
                let (seed, request_in_turn) = if let Some(bound) = continuing {
                    // A replan keeps the turn's count within what remains of its cap.
                    search::check(bound.admitted.0 == admitted.0, "turn simulations changed")?;
                    search::check(bound.admitted.1 == admitted.1, "turn policy temperature changed")?;
                    search::check(bound.admitted.2 == admitted.2, "turn search changed")?;
                    search::check(bound.admitted.3 == admitted.3, "turn Q-weight cap changed")?;
                    (bound.seed, bound.requests + 1)
                } else {
                    (package.seeds.draw(), 0)
                };
                if let Some(seed) = seed {
                    // As in training: the turn's seed drives the Gumbel draws (plus the session's request count), and
                    // the seed plus the request's place in the turn drives its hidden-card samples. Separate trees:
                    // the second tree XORs both with its own constants (pair.rs), so it samples other worlds.
                    config.seed = seed;
                    input.sample_seed = seed.wrapping_add(request_in_turn);
                }
                let seeds = seed.map(|seed| (seed, input.sample_seed));
                if let Some(bound) = binding.as_mut().filter(|_| request_in_turn > 0) {
                    bound.requests = request_in_turn;
                } else {
                    // Work deadline = the cap. Retirement and legal completion
                    // may use the additional second, not NN search. Retrying
                    // cannot repeat this fresh admission.
                    match method {
                        Method::SharedTreeV1 => owner.admit(
                            identity.clone(),
                            &input,
                            config,
                            turn_ms * 1_000_000,
                            DELIVERY_GRACE_NS,
                        )?,
                        Method::SeparateTreesV1 => {
                            search::check(!owner.busy(), "shared tree busy")?;
                            let pair = separate_pair(&mut pair)?;
                            pair.admit(identity.clone(), &input, config, turn_ms * 1_000_000)?;
                            pair.configure_host_delivery(DELIVERY_GRACE_NS)?;
                            pair.method(search::session::focus::Method::SearchV1)?;
                        }
                    }
                    // Admission resets the session. Set the temperature before
                    // dispatch, after earlier work retired.
                    evaluation_temperature.store((temperature as f32).to_bits(), Ordering::Relaxed);
                    binding = Some(Binding { identity, turn, admitted, seed, requests: 0 });
                }
                let deadline = received + Duration::from_millis(deadline_ms);
                let remaining = deadline
                    .saturating_duration_since(Instant::now())
                    .as_nanos() as u64;
                let running = match method {
                    Method::SharedTreeV1 => Running::Shared(owner.start(input, remaining)?),
                    Method::SeparateTreesV1 => Running::Separate(separate_pair(&mut pair)?.start(
                        input,
                        Mode::Count,
                        separate.as_ref().ok_or_else(|| search::invalid("separate trees are not offered"))?.batch,
                        remaining,
                        [None, None],
                    )?),
                };
                crate::local_profile::event(
                    request.id,
                    "search_started",
                    crate::local_profile::now(),
                    0,
                );
                active = Some(Active {
                    id: request.id,
                    running,
                    ticket,
                    deadline,
                    requested_k,
                    simulations,
                    temperature,
                    seeds,
                    q_weight_cap,
                    c2,
                    per_tree,
                });
                Ok(())
            }
        })();
        if let Err(e) = result {
            emit(
                request.id,
                "error",
                json!({"error":e.to_string(),"retired":!owner.busy() && !pair_busy(&pair)}),
            )?;
        }
    }
    // EOF/broken transport retires every search thread synchronously before process exit.
    drop(owner);
    drop(pair);
    Ok(())
}

#[cfg(test)]
mod industry_focus_tests {
    use super::*;
    #[test]
    fn seven_exact_context_encodings() {
        for (i, name) in INDUSTRY_FOCUSES.iter().enumerate() {
            let (style, intent) = focus_context(&format!("{PROFILE_PREFIX}{name}/1.0.0")).unwrap();
            assert_eq!(
                style,
                [
                    if (1..=3).contains(&i) { 1. } else { 0. },
                    0.,
                    if i >= 4 { 1. } else { 0. },
                    0.
                ]
            );
            for (j, value) in intent.iter().enumerate() {
                assert_eq!(*value, if i > 0 && j == i - 1 { 1. } else { 0. });
            }
        }
        assert_eq!(focus_context(PROFILE), Some(([0.; 4], [0.; 8])));
    }
    #[test]
    fn c2_choices_and_caps() {
        // The c2 map comes from the policy: 1.4.68 lists 0.1 at every count; the 1.4.67 K16 map stays admissible.
        let flat: BTreeMap<u64, f64> = SIMULATIONS.into_iter().map(|s| (s, 0.1)).collect();
        let held: BTreeMap<u64, f64> = [(3000, 0.1), (5000, 0.1), (7000, 0.073), (9000, 0.057), (11000, 0.047)].into();
        for map in [flat, held] {
            assert!(map.keys().copied().eq(SIMULATIONS));
            assert!(map.values().all(|c2| *c2 > 0. && *c2 <= 0.1));
        }
        for (simulations, cap_s) in SIMULATIONS.into_iter().zip([12, 20, 28, 36, 44]) {
            assert_eq!(simulations * 4, cap_s * 1000);
        }
    }
    #[test]
    fn random_seeds_differ_and_fixed_seeds_stay() {
        assert_eq!(Seeds::Fixed.draw(), None);
        let drawn: std::collections::BTreeSet<u64> = (0..64).map(|_| Seeds::Random.draw().unwrap()).collect();
        assert_eq!(drawn.len(), 64);
        assert_eq!(serde_json::to_value(Seeds::Random).unwrap(), "random");
        assert_eq!(serde_json::from_str::<Seeds>("\"fixed\"").unwrap(), Seeds::Fixed);
        assert_eq!(seeds_json(None), json!({"mode":"fixed"}));
        assert_eq!(seeds_json(Some((5, 6))), json!({"mode":"random","search_seed":5,"sample_seed":6}));
    }
    /// The 1.4.65 hold rule at a weight: c2 = min(0.1, cap / (50 + f·S)), f = (K-1)/(K log2 K), to three places.
    fn hold(cap: f64, k: f64, simulations: f64) -> f64 {
        let share = (k - 1.) / (k * k.log2());
        ((0.1f64).min(cap / (50. + share * simulations)) * 1000.).round() / 1000.
    }
    fn package(caps: &[u64], per_tree: impl Fn(u64) -> u64) -> std::result::Result<Package, CoreError> {
        package_with(caps, Some(per_tree))
    }
    fn package_with(caps: &[u64], per_tree: Option<impl Fn(u64) -> u64>) -> std::result::Result<Package, CoreError> {
        let map = |cap: Option<u64>| -> BTreeMap<String, f64> {
            SIMULATIONS
                .into_iter()
                .map(|s| (s.to_string(), cap.map_or(0.1, |c| hold(c as f64, 16., s as f64))))
                .collect()
        };
        let caps: BTreeMap<String, BTreeMap<String, f64>> =
            caps.iter().map(|c| (c.to_string(), map(Some(*c)))).collect();
        let separate = per_tree.map(|per_tree| {
            let per_tree: BTreeMap<String, u64> = SIMULATIONS.into_iter().map(|s| (s.to_string(), per_tree(s))).collect();
            json!({"simulations_per_tree": per_tree,
                "batch": {"cap": 4, "pending_limit": 4, "max_candidate_cells": 8192, "flush_us": 2000, "distinct_roots": true}})
        });
        let mut value = json!({
            "protocol": PROTOCOL, "backend": BACKEND, "model_manifest_sha256": "0".repeat(64),
            "acceptance": {"version": "brass-local-utility-acceptance/1.0.0", "scope": "s", "decision": "d",
                "model_id": MODEL, "export_sha256": EXPORT, "checkpoint_sha256": CHECKPOINT,
                "utility_calibration": null, "final_model": false},
            "config": {"simulations": 64, "k": 8, "seed": 7, "c1": 50.0, "c2": 0.1, "max_depth": 256,
                "max_nodes": 16384, "max_edges": 6000000, "trace": false},
            "warmup_sha256": "0".repeat(64), "method": "shared_tree_v1", "k": 16, "simulations": SIMULATIONS,
            "c2_by_simulations": map(None), "c2_by_q_weight_cap": caps,
            "seeds": "random", "deadline_ms_per_simulation": 4, "threads": {"most": 8, "unpinned": 2},
            "in_flight_per_thread": 8, "virtual_loss": "visit", "batch": {"layout": "per_thread", "flush_us": 2000}
        });
        if let Some(separate) = separate {
            value["separate_trees"] = separate;
        }
        let p: Package = serde_json::from_value(value).map_err(|e| search::invalid(e.to_string()))?;
        p.validate().map(|_| p)
    }
    #[test]
    fn q_weight_caps_and_separate_trees() {
        // Cap 123 is the 1.4.65-1.4.67 held map (K16); 50, 64 and 96 hold lower weights.
        assert_eq!(SIMULATIONS.map(|s| hold(123., 16., s as f64)), [0.1, 0.1, 0.073, 0.057, 0.047]);
        assert_eq!(SIMULATIONS.map(|s| hold(64., 16., s as f64)), [0.085, 0.052, 0.038, 0.03, 0.024]);
        assert_eq!(SIMULATIONS.map(|s| hold(50., 16., s as f64)), [0.066, 0.041, 0.03, 0.023, 0.019]);
        let p = package(&[50, 64, 96, 123], |s| s / 2).unwrap();
        assert_eq!(p.search_config(3000, Method::SharedTreeV1, Some(50)).unwrap().c2, 0.066);
        let shared = p.search_config(7000, Method::SharedTreeV1, None).unwrap();
        assert_eq!((shared.simulations, shared.c2, shared.k), (7000, 0.1, 16));
        let capped = p.search_config(7000, Method::SeparateTreesV1, Some(123)).unwrap();
        assert_eq!((capped.simulations, capped.c2, capped.k), (3500, 0.073, 16));
        assert_eq!(p.search_config(11000, Method::SharedTreeV1, Some(64)).unwrap().c2, 0.024);
        assert!(p.search_config(7000, Method::SharedTreeV1, Some(100)).is_err());
        assert!(p.search_config(6000, Method::SeparateTreesV1, None).is_err());
        // A tree cannot search more than the difficulty's count or nothing; a cap needs a c2 in (0, 0.1].
        assert!(package(&[64], |s| s + 1).is_err());
        assert!(package(&[64], |_| 0).is_err());
        assert!(package(&[], |s| s / 2).is_err());
        assert!(package(&[2000], |s| s / 2).is_err());
        assert_eq!(serde_json::to_value(Method::SeparateTreesV1).unwrap(), "separate_trees_v1");
        assert_eq!(admission(7000, 1.0, Method::SeparateTreesV1, Some(96)), (7000, 1f64.to_bits(), Method::SeparateTreesV1, Some(96)));
        assert_eq!(p.methods(), [Method::SharedTreeV1, Method::SeparateTreesV1]);
        // 1.4.70: a policy without separate trees offers the shared tree only.
        let shared_only = package_with(&[50, 64, 96, 123], None::<fn(u64) -> u64>).unwrap();
        assert_eq!(shared_only.methods(), [Method::SharedTreeV1]);
        assert_eq!(shared_only.search_config(7000, Method::SharedTreeV1, Some(50)).unwrap().c2, 0.03);
        assert!(shared_only.search_config(7000, Method::SeparateTreesV1, Some(50)).is_err());
    }
    #[test]
    fn unknown_profiles_and_versions_are_rejected() {
        for profile in [
            "alpha-test-g890-unknown/1.0.0",
            "alpha-test-g890-cotton/2.0.0",
            "alpha-test-g1340-cotton/1.0.0",
            "neutral",
            "",
        ] {
            assert!(focus_context(profile).is_none());
        }
    }
}
