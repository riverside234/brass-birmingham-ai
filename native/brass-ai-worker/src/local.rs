//! Part 1 local transport. Research inputs, scripted inference and full states
//! are deliberately absent from this protocol. 1.4.65: one owner searches one
//! tree on a thread per performance core (`shared_owner.rs`), for a fixed
//! number of simulations with a time cap.
use crate::shared_owner::{Decision, Owner, Slot};
use brass_ai_core::{
    framing::{read_frame, write_frame},
    protocol::BuildIdentity,
    search::{
        self,
        brass::Input,
        session::{
            shared::{self as tree, Layout, Policy, VirtualLoss},
            Identity, TurnKey,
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
/// 1.4.65 simulations per turn: Easy, Mid, Hard (the default), Max.
pub const SIMULATIONS: [u64; 4] = [3000, 5000, 7000, 9000];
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
/// 1.4.65: the local search method. Only the shared tree is admitted.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    SharedTreeV1,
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
    /// Simulations per turn by difficulty: Easy, Mid, Hard, Max.
    pub simulations: Vec<u64>,
    /// The Q weight for each simulation count (held near the 1.4.64 8 s weight).
    pub c2_by_simulations: BTreeMap<u64, f64>,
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
                && self.c2_by_simulations.keys().copied().eq(SIMULATIONS)
                && self
                    .c2_by_simulations
                    .values()
                    .all(|c2| c2.is_finite() && *c2 > 0. && *c2 <= 0.1)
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
        for &simulations in &self.simulations {
            self.search_config(simulations)?.validate()?;
        }
        Ok(())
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
    /// The whole turn's settings for a difficulty's simulation count.
    fn search_config(&self, simulations: u64) -> Result<Config> {
        let mut config = self.config.clone();
        config.k = self.k;
        config.simulations = simulations;
        config.c2 = *self
            .c2_by_simulations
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
struct Active {
    id: u64,
    owner_id: u64,
    ticket: Ticket,
    deadline: Instant,
    requested_k: usize,
    simulations: u64,
    temperature: f64,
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
    value
}
fn admission(simulations: u64, temperature: f64) -> (u64, u64) {
    (simulations, temperature.to_bits())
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
    emit(
        0,
        "ready",
        json!({"backend":BACKEND,"build":BuildIdentity::current(),"model_id":MODEL,
        "export_sha256":EXPORT,"method":Method::SharedTreeV1,"search_identity":tree::IDENTITY,
        "sessions":1,"threads":threads,"max_in_flight":policy.max_in_flight,
        "virtual_loss":policy.virtual_loss,"batch":package.batch,
        "onnx_sessions":onnx_sessions,"compute_threads_per_session":compute_threads,
        "shared_prepacked_weights":true,
        "provider":"CPUExecutionProvider","utility_acceptance":package.acceptance,
        "k":package.k,"simulations":package.simulations,
        "c2_by_simulations":package.c2_by_simulations,
        "deadline_ms_per_simulation":package.deadline_ms_per_simulation,
        "host_delivery_reserve_policy":"simulations-plus-delivery/1.0.0",
        "delivery_grace_ms":DELIVERY_GRACE_MS,
        "policy_temperature":package_temperature,"temperature_scope":"all_nn_policy_evaluations",
        "request_policy_temperature":true,
        "industry_focuses":INDUSTRY_FOCUSES,
        "cpu":placement,
        "measured_readiness":{"warmup_passed":true,"native_nn_positions":warmup.neural.positions,
            "warmup_completed":warmup.result.completed},
        "max_frame_bytes":brass_ai_core::framing::MAX_FRAME_BYTES}),
    )?;
    drop(warmup);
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
    let mut binding: Option<(Identity, TurnKey, (u64, u64))> = None;
    let mut last_id = 0;
    let mut shutdown = None;
    loop {
        if let Some(a) = &active {
            if Instant::now() >= a.deadline {
                let _ = owner.cancel(a.owner_id);
            }
            match owner.poll(a.owner_id) {
                Ok(None) => (),
                result => {
                    let a = active.take().unwrap();
                    crate::local_profile::event(
                        a.id,
                        "search_retired",
                        crate::local_profile::now(),
                        0,
                    );
                    match result {
                        Ok(Some(d)) if Instant::now() < a.deadline => {
                            emit(a.id, "ok", compact(d, &a))?
                        }
                        Ok(_) => emit(a.id, "error", json!({"error":"expired","retired":true}))?,
                        Err(e) => emit(
                            a.id,
                            "error",
                            json!({"error":e.to_string(),"retired":!owner.busy()}),
                        )?,
                    }
                }
            }
        }
        if let Some(id) = shutdown.filter(|_| active.is_none()) {
            drop(owner);
            emit(id, "stopped", json!({"retired":true}))?;
            return Ok(());
        }
        // 1.4.64: wake on a control frame or the owner's reply, whichever comes
        // first; the 1 ms timeout paces the deadline check.
        let control = {
            let mut select = Select::new();
            let control = select.recv(&rx);
            select.recv(owner.wakeup());
            matches!(select.ready_timeout(Duration::from_millis(1)), Ok(i) if i == control)
        };
        if !control {
            let _ = owner.wakeup().try_recv();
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
                json!({"busy":owner.busy(),"backend":BACKEND}),
            )
            .map_err(|e| search::invalid(e.to_string())),
            Operation::Cancel { target } => {
                let a = active
                    .as_ref()
                    .filter(|a| a.id == target)
                    .ok_or_else(|| search::invalid("stale cancel"))?;
                owner.cancel(a.owner_id)?;
                emit(
                    request.id,
                    "cancelling",
                    json!({"target":target,"retired":false}),
                )
                .map_err(|e| search::invalid(e.to_string()))
            }
            Operation::Shutdown => {
                if let Some(a) = &active {
                    owner.cancel(a.owner_id)?;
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
            } => {
                search::check(active.is_none(), "owner busy")?;
                let temperature = policy_temperature.unwrap_or(package_temperature);
                crate::local_temperature::validate(temperature)?;
                search::check(
                    manifest::hash(input_json.as_bytes()) == ticket.root_sha256,
                    "detached root fingerprint",
                )?;
                let input: Input = serde_json::from_str(&input_json)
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
                let config = package.search_config(simulations)?;
                let requested_k = config.k;
                let admitted = admission(simulations, temperature);
                if let Some((_, _, bound)) = binding.as_ref().filter(
                    |(bound_identity, bound_turn, _)| bound_identity == &identity && bound_turn == &turn,
                ) {
                    // A replan keeps the turn's count within what remains of its cap.
                    search::check(bound.0 == admitted.0, "turn simulations changed")?;
                    search::check(bound.1 == admitted.1, "turn policy temperature changed")?;
                } else {
                    // Work deadline = the cap. Retirement and legal completion
                    // may use the additional second, not NN search. Retrying
                    // cannot repeat this fresh admission.
                    owner.admit(
                        identity.clone(),
                        &input,
                        config,
                        turn_ms * 1_000_000,
                        DELIVERY_GRACE_NS,
                    )?;
                    // Admission resets the session. Set the temperature before
                    // dispatch, after earlier work retired.
                    evaluation_temperature.store((temperature as f32).to_bits(), Ordering::Relaxed);
                    binding = Some((identity, turn, admitted));
                }
                let deadline = received + Duration::from_millis(deadline_ms);
                let remaining = deadline
                    .saturating_duration_since(Instant::now())
                    .as_nanos() as u64;
                let owner_id = owner.start(input, remaining)?;
                crate::local_profile::event(
                    request.id,
                    "search_started",
                    crate::local_profile::now(),
                    0,
                );
                active = Some(Active {
                    id: request.id,
                    owner_id,
                    ticket,
                    deadline,
                    requested_k,
                    simulations,
                    temperature,
                });
                Ok(())
            }
        })();
        if let Err(e) = result {
            emit(
                request.id,
                "error",
                json!({"error":e.to_string(),"retired":!owner.busy()}),
            )?;
        }
    }
    // EOF/broken transport retires every search thread synchronously before process exit.
    drop(owner);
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
    fn hold_weight_c2_choices_and_caps() {
        // The installed K16 map: the 8 s weight held at 9000 simulations.
        let k16: BTreeMap<u64, f64> = [(3000, 0.1), (5000, 0.1), (7000, 0.073), (9000, 0.057)].into();
        assert!(k16.keys().copied().eq(SIMULATIONS));
        assert!(k16.values().all(|c2| *c2 > 0. && *c2 <= 0.1));
        for (simulations, cap_s) in SIMULATIONS.into_iter().zip([12, 20, 28, 36]) {
            assert_eq!(simulations * 4, cap_s * 1000);
        }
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
