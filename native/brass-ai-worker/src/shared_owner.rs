//! 1.4.65 local search (`shared_tree_v1`): one owner thread holds the turn's
//! session, and each search runs on T threads over one tree
//! (brass-ai-core `search/session/shared.rs`). The two-lane `pair.rs` owners,
//! their pooled merge and their second tree are not used.
//!
//! The ONNX sessions share one prepacked copy of the weights. The per-thread
//! layout gives each search thread its own single-thread session; the joint
//! layout has one session with T compute threads that scores every thread's
//! leaves. A finished search's tree and cache are freed on the reclaimer thread
//! after the reply, as in 1.4.64.
use crate::local_temperature::Tempered;
use brass_ai_core::{
    evaluation::{EvaluationId, EvaluationStats},
    features::FeatureEncoder,
    search::{
        self,
        brass::{Input, Key},
        math::Statistics,
        session::{
            self,
            clock::{Budget, Clock, MonotonicClock},
            cooperative::SharedRoot,
            shared::{self as tree, Layout, Policy},
            Identity, Outcome, Session, Settings, TurnKey,
        },
        Config, Draws, Info,
    },
    work::{self, checkpoint, PollStats, Stage},
    CoreError,
};
use brass_ai_inference::{runtime::CpuEvaluator, Control, Evaluator};
use crossbeam_channel::{bounded, Receiver, Sender, TryRecvError};
use serde::Serialize;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, PoisonError,
    },
    thread::{self, JoinHandle},
};
type Result<T> = std::result::Result<T, CoreError>;

/// Most padded candidate cells in one ORT call (as the 1.4.64 batches): a
/// longer call is split in order, so one wide leaf does not pad the others.
/// A call also holds at most `service::MAX_BATCH` positions.
pub const MAX_CELLS: usize = 8192;

/// One ONNX session and what it did in the current search.
pub struct Slot {
    evaluator: Tempered<CpuEvaluator>,
    stats: EvaluationStats,
}
impl Slot {
    pub(crate) fn new(evaluator: Tempered<CpuEvaluator>) -> Self {
        Self {
            evaluator,
            stats: EvaluationStats::default(),
        }
    }
}
/// An encoded leaf, owned by the search until its network call returns.
pub struct Leaf {
    encoder: FeatureEncoder,
    id: EvaluationId,
    key: Arc<Key>,
}
/// The search's view of the ONNX sessions for one request.
struct Onnx<'a> {
    slots: &'a [Mutex<Slot>],
    layout: Layout,
    control: Control,
    generation: u64,
    request: u64,
    export: &'a str,
    sequence: AtomicU64,
}
fn add(total: &mut EvaluationStats, b: &EvaluationStats) {
    total.encoding_ns += b.encoding_ns;
    total.packing_ns += b.packing_ns;
    total.binding_ns += b.binding_ns;
    total.inference_ns += b.inference_ns;
    total.output_copy_ns += b.output_copy_ns;
    total.postprocess_ns += b.postprocess_ns;
    total.input_copy_bytes += b.input_copy_bytes;
    total.output_copy_bytes += b.output_copy_bytes;
    total.batches += b.batches;
    total.positions += b.positions;
    total.valid_cells += b.valid_cells;
    total.padded_cells += b.padded_cells;
    total.max_batch = total.max_batch.max(b.max_batch);
}
impl Onnx<'_> {
    fn slot(&self, thread: usize) -> &Mutex<Slot> {
        match self.layout {
            Layout::PerThread => &self.slots[thread % self.slots.len()],
            Layout::Joint => &self.slots[0],
        }
    }
    fn score(&self, thread: usize, leaves: &[Leaf]) -> Result<Vec<Statistics>> {
        checkpoint(Stage::Inference)?;
        self.control.check()?;
        let mut slot = self
            .slot(thread)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut out = Vec::with_capacity(leaves.len());
        let mut start = 0;
        while start < leaves.len() {
            let mut width = leaves[start].key.choices.len();
            let mut end = start + 1;
            while end < leaves.len() && end - start < brass_ai_inference::service::MAX_BATCH {
                let wider = width.max(leaves[end].key.choices.len());
                if wider * (end + 1 - start) > MAX_CELLS {
                    break;
                }
                width = wider;
                end += 1;
            }
            let inputs = leaves[start..end]
                .iter()
                .map(|leaf| {
                    Ok(brass_ai_inference::Input {
                        id: &leaf.id,
                        context: &leaf.key.context,
                        choices: &leaf.key.choices,
                        tensors: leaf
                            .encoder
                            .tensors()
                            .ok_or_else(|| search::invalid("unencoded leaf"))?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let output = slot.evaluator.evaluate_leaves(&inputs, &self.control)?;
            search::check(output.rows.len() == inputs.len(), "leaf reply count")?;
            add(&mut slot.stats, &output.stats);
            for row in output.rows {
                out.push(Statistics::new(
                    row.logits.into_iter().map(f64::from).collect(),
                    row.utility.map(f64::from),
                )?);
            }
            start = end;
        }
        Ok(out)
    }
}
impl tree::Network for Onnx<'_> {
    type Leaf = Leaf;
    fn encode(&self, _: usize, info: &Info<Key, String>, spare: Option<Leaf>) -> Result<Leaf> {
        let k = &info.key;
        let view = k
            .information
            .observation
            .view
            .as_ref()
            .ok_or_else(|| search::invalid("leaf view"))?;
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed) + 1;
        let id = EvaluationId {
            request_id: format!(
                "shared-leaf-{}-{}-{}",
                self.generation, self.request, sequence
            ),
            generation: self.generation,
            model_id: k.context.model_id.clone(),
            export_sha256: self.export.into(),
            reward_id: k.context.reward_id.clone(),
            profile_id: k.context.profile_id.clone(),
            revision: view.context.revision,
            observer: info.actor as u8,
        };
        let mut encoder = spare.map(|leaf| leaf.encoder).unwrap_or_default();
        encoder.encode(view, &k.choices, &k.context, &mut || self.control.check())?;
        Ok(Leaf {
            encoder,
            id,
            key: k.clone(),
        })
    }
    fn evaluate(&self, thread: usize, leaves: Vec<Leaf>) -> (Vec<Leaf>, Result<Vec<Statistics>>) {
        let result = self.score(thread, &leaves);
        (leaves, result)
    }
}

#[derive(Clone)]
struct Binding {
    identity: Identity,
    turn: TurnKey,
    config: Config,
    budget: Budget,
    clock: MonotonicClock,
    reset: bool,
    policy: Policy,
}
struct Run {
    binding: Binding,
    request: u64,
    input: Input,
    remaining_deadline: u64,
}
enum Command {
    Run(Box<Run>),
    Stop,
}
#[derive(Serialize)]
pub struct Decision {
    pub identity: &'static str,
    pub request_id: u64,
    pub threads: usize,
    pub policy: Policy,
    pub result: Outcome,
    /// Every ONNX session's work in this search, the root's included
    /// (encoding time is in `result.shared`).
    pub neural: EvaluationStats,
    pub polls: PollStats,
    pub started_ns: u64,
    pub root_ns: u64,
    pub retired_ns: u64,
    pub response_ready_ns: u64,
}
/// Engine state an owner has finished with, freed by the reclaimer thread.
type Spent = Vec<Box<dyn Send>>;
/// The local search service: one owner thread and its reclaimer.
pub struct Owner {
    tx: Sender<Command>,
    rx: Receiver<Result<Decision>>,
    join: Option<JoinHandle<()>>,
    binding: Option<Binding>,
    active: Option<u64>,
    sequence: u64,
    policy: Policy,
    reclaim: Option<Sender<Spent>>,
    reclaimer: Option<JoinHandle<()>>,
    // A reply signals here, so a waiting caller polls at once (1.4.64).
    wake: (Sender<()>, Receiver<()>),
}
impl Owner {
    /// `factory` runs on the owner thread and returns the ONNX sessions: one
    /// per search thread for `Layout::PerThread`, one for `Layout::Joint`.
    pub fn new<F>(policy: Policy, export: &'static str, factory: F) -> Result<Self>
    where
        F: FnOnce() -> Result<Vec<Slot>> + Send + 'static,
    {
        policy.validate()?;
        let (reclaim, garbage) = crossbeam_channel::unbounded::<Spent>();
        let reclaimer = thread::Builder::new()
            .name("brass-reclaim".into())
            .spawn(move || {
                while let Ok(spent) = garbage.recv() {
                    drop(spent);
                }
            })
            .map_err(|e| search::invalid(e.to_string()))?;
        let wake = bounded::<()>(1);
        let (tx, commands) = bounded::<Command>(1);
        let (replies, rx) = bounded::<Result<Decision>>(1);
        let (ready, initial) = bounded::<Result<()>>(1);
        let owner_reclaim = reclaim.clone();
        let owner_wake = wake.0.clone();
        let join = thread::Builder::new()
            .name("brass-search-0".into())
            .spawn(move || {
                let slots: Vec<Mutex<Slot>> = match factory().and_then(|slots| {
                    let expected = match policy.layout {
                        Layout::PerThread => policy.threads,
                        Layout::Joint => 1,
                    };
                    search::check(slots.len() == expected, "ONNX sessions for the layout")?;
                    Ok(slots)
                }) {
                    Ok(slots) => {
                        let _ = ready.send(Ok(()));
                        slots.into_iter().map(Mutex::new).collect()
                    }
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let mut session: Option<Session> = None;
                while let Ok(command) = commands.recv() {
                    let run = match command {
                        Command::Stop => break,
                        Command::Run(run) => run,
                    };
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        search_turn(*run, &mut session, &slots, export, &owner_reclaim)
                    }));
                    let fatal = result.is_err();
                    let reply = result.unwrap_or(Err(CoreError::SessionFailed));
                    let sent = replies.send(reply).is_ok();
                    let _ = owner_wake.try_send(());
                    if !sent || fatal {
                        break;
                    }
                    // Delivered: free the search's tree, ledger and game elsewhere.
                    if let Some(s) = session.as_mut() {
                        let spent = s.take_spent();
                        if !spent.is_empty() {
                            let _ = owner_reclaim.send(spent);
                        }
                    }
                }
                drop(session);
                drop(slots);
            })
            .map_err(|e| search::invalid(e.to_string()))?;
        let owner = Self {
            tx,
            rx,
            join: Some(join),
            binding: None,
            active: None,
            sequence: 0,
            policy,
            reclaim: Some(reclaim),
            reclaimer: Some(reclaimer),
            wake,
        };
        initial.recv().unwrap_or(Err(CoreError::SessionFailed))?;
        Ok(owner)
    }
    pub fn wakeup(&self) -> &Receiver<()> {
        &self.wake.1
    }
    pub fn busy(&self) -> bool {
        self.active.is_some()
    }
    pub fn policy(&self) -> Policy {
        self.policy
    }
    /// A new turn: a fresh session and clock. The same turn cannot be admitted
    /// twice, so a replan never replenishes its clock.
    pub fn admit(
        &mut self,
        identity: Identity,
        input: &Input,
        config: Config,
        total_ns: u64,
        reserve_ns: u64,
    ) -> Result<()> {
        search::check(!self.busy(), "owner busy until its search retires")?;
        config.validate()?;
        let turn = TurnKey::from_context(&input.view.context, u8::from(input.view.seat) as usize);
        if let Some(old) = &self.binding {
            search::check(
                old.identity != identity || old.turn != turn,
                "same turn cannot replenish its clock",
            )?;
            search::check(
                identity.generation >= old.identity.generation,
                "stale generation admission",
            )?;
        }
        let mut budget = Budget::new(0, total_ns)?;
        search::check(
            reserve_ns > 0 && reserve_ns < total_ns,
            "fixed host reserve bounds",
        )?;
        // The work deadline is the cap; the reserve is delivery only.
        budget.reserve_ns = reserve_ns;
        budget.work_deadline_ns = budget.deadline_ns - reserve_ns;
        self.binding = Some(Binding {
            identity,
            turn,
            config,
            budget,
            clock: MonotonicClock::new(Arc::new(AtomicBool::new(false))),
            reset: true,
            policy: self.policy,
        });
        Ok(())
    }
    pub fn start(&mut self, input: Input, remaining_ns: u64) -> Result<u64> {
        search::check(!self.busy(), "owner backpressure: wait for the reply")?;
        let binding = self.binding.as_mut().ok_or(CoreError::NoGame)?;
        search::check(
            TurnKey::from_context(&input.view.context, u8::from(input.view.seat) as usize)
                == binding.turn,
            "different turn requires admission",
        )?;
        search::check(!binding.clock.cancelled(), "retired turn")?;
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| search::invalid("request exhausted"))?;
        let remaining_deadline = binding
            .budget
            .deadline_ns
            .min(binding.clock.now_ns().saturating_add(remaining_ns));
        let run = Run {
            binding: binding.clone(),
            request: self.sequence,
            input,
            remaining_deadline,
        };
        binding.reset = false;
        if self.tx.send(Command::Run(Box::new(run))).is_err() {
            binding.clock.cancelled.store(true, Ordering::Release);
            return Err(CoreError::SessionFailed);
        }
        self.active = Some(self.sequence);
        Ok(self.sequence)
    }
    pub fn cancel(&self, ticket: u64) -> Result<()> {
        search::check(self.active == Some(ticket), "stale owner ticket")?;
        self.binding
            .as_ref()
            .expect("active binding")
            .clock
            .cancelled
            .store(true, Ordering::Release);
        Ok(())
    }
    pub fn poll(&mut self, ticket: u64) -> Result<Option<Decision>> {
        search::check(self.active == Some(ticket), "stale owner ticket")?;
        let reply = match self.rx.try_recv() {
            Ok(reply) => reply,
            Err(TryRecvError::Empty) => return Ok(None),
            Err(TryRecvError::Disconnected) => Err(CoreError::SessionFailed),
        };
        self.active = None;
        let b = self.binding.as_ref().expect("active binding");
        let decision = reply?;
        if b.clock.cancelled() || !b.budget.delivery_open(&b.clock) {
            return Err(search::invalid("cancelled/expired search retired"));
        }
        search::check(
            decision.request_id == ticket && decision.result.request_id == ticket,
            "stale owner reply",
        )?;
        Ok(Some(decision))
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        if let Some(b) = &self.binding {
            b.clock.cancelled.store(true, Ordering::Release);
        }
        let _ = self.tx.send(Command::Stop);
        // The owner joins its search threads before it reads the next command.
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
        self.reclaim.take();
        if let Some(join) = self.reclaimer.take() {
            let _ = join.join();
        }
    }
}

fn search_turn(
    run: Run,
    session: &mut Option<Session>,
    slots: &[Mutex<Slot>],
    export: &str,
    reclaim: &Sender<Spent>,
) -> Result<Decision> {
    let b = &run.binding;
    let clock = &b.clock;
    let started_ns = clock.now_ns();
    let scope = work::Scope::enter(work::Control {
        deadline: clock.instant(b.budget.deadline_ns),
        cancelled: clock.cancelled.clone(),
        probe: None,
    });
    if b.reset {
        let fresh = Session::new(
            b.identity.clone(),
            &run.input,
            Settings {
                search: b.config.clone(),
                ..Default::default()
            },
            b.budget,
        )?;
        // The previous turn's session (its NN cache) is freed off this turn's clock.
        if let Some(old) = session.replace(fresh) {
            let _ = reclaim.send(vec![Box::new(old)]);
        }
    }
    let s = session.as_mut().ok_or(CoreError::SessionFailed)?;
    let mut effective = s.budget();
    effective.narrow(0, run.remaining_deadline);
    let _remaining =
        work::Scope::narrow_remaining(effective.deadline_ns.saturating_sub(clock.now_ns()));
    for slot in slots {
        slot.lock().unwrap_or_else(PoisonError::into_inner).stats = EvaluationStats::default();
    }
    let network = Onnx {
        slots,
        layout: b.policy.layout,
        control: Control {
            deadline: clock.instant(effective.work_deadline_ns),
            cancelled: clock.cancelled.clone(),
        },
        generation: b.identity.generation,
        request: run.request,
        export,
        sequence: AtomicU64::new(0),
    };
    // The root, as the producing lane prepared it: its evaluation (unless the
    // turn continues a plan, is forced, or pays debt) and the common draws.
    let (_, info) = s.preview(run.input.clone())?;
    let stats = if info.actions.len() > 1
        && session::plans::phase(&info)? != brass_ai_core::types::Phase::Debt
        && !s.continuation_matches(&info)
        && effective.work_open(clock)
    {
        let _root = work::Scope::narrow_remaining(effective.remaining_work(clock.now_ns()));
        let evaluated = tree::Network::encode(&network, 0, &info, None).and_then(|leaf| {
            let (_, scored) = tree::Network::evaluate(&network, 0, vec![leaf]);
            scored?
                .pop()
                .ok_or_else(|| search::invalid("missing root evaluation"))
        });
        match evaluated {
            Ok(stats) => Some(stats),
            Err(e) => {
                if effective.work_open(clock) {
                    return Err(e);
                }
                None
            }
        }
    } else {
        None
    };
    let mut draws = Draws::new(s.next_root_seed(), None, false);
    let uniforms = (0..info.actions.len())
        .map(|_| draws.uniform())
        .collect::<Result<_>>()?;
    let shared = SharedRoot {
        info,
        stats,
        uniforms,
    };
    let root_ns = clock.now_ns().saturating_sub(started_ns);
    let result = s.decide_shared(
        &b.identity,
        run.request,
        run.input,
        run.remaining_deadline,
        clock,
        &network,
        &shared,
        b.policy,
    )?;
    let mut neural = EvaluationStats::default();
    for slot in slots {
        add(&mut neural, &slot.lock().unwrap_or_else(PoisonError::into_inner).stats);
    }
    let now = clock.now_ns();
    Ok(Decision {
        identity: tree::IDENTITY,
        request_id: run.request,
        threads: b.policy.threads,
        policy: b.policy,
        response_ready_ns: result.response_ready_ns,
        result,
        neural,
        polls: scope.stats(),
        started_ns,
        root_ns,
        retired_ns: now,
    })
}
