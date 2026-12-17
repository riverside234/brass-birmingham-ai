//! 1.4.65 local search (`shared-tree-v1`): one tree, searched by several threads.
//!
//! Every thread runs the same loop on one shared state, under one lock:
//! - **publish** what is ready, strictly in launch order, so the halving
//!   tournament, the plan ledger and the tree see the same sequence of backups
//!   as a one-at-a-time search would (only the tree each traversal read differs);
//! - **launch** simulations: the halving schedule names the root edge, as in
//!   every other search; below the root, selection also counts in-flight
//!   (virtual) visits, so the next traversal takes a different line. The path
//!   keeps its virtual visits until its backup is published;
//! - **evaluate** new leaves outside the lock: each thread encodes its own
//!   leaves, then either scores them itself (`Layout::PerThread`) or adds them
//!   to one shared batch that a single network call scores (`Layout::Joint`).
//!
//! A traversal that reaches a leaf already awaiting the network (a collision)
//! waits for that one reply; both back it up, with no second network call. A
//! halving round completes only when all its simulations are published, so an
//! unfinished round never eliminates candidates. With one thread and one
//! simulation in flight this is exactly the one-at-a-time count search.
use super::super::{
    trajectory::{self, InFlight, Pending},
    tree::Handle,
};
use super::*;
use crate::{
    work::{self, checkpoint, Stage},
    CoreError,
};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

pub const IDENTITY: &str = "brass-gumbel-is-mcts/shared-tree-v1";
pub const MAX_THREADS: usize = 8;
pub const MAX_IN_FLIGHT: usize = 64;

/// How an in-flight visit reads below the root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VirtualLoss {
    /// One extra visit; the edge keeps its completed Q.
    Visit,
    /// One extra visit returning the worst value to the choosing seat.
    Loss,
}
/// Where a network call runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// One call scores every thread's leaves; the threads wait meanwhile.
    Joint,
    /// Each thread scores its own leaves, so calls may run at the same time.
    PerThread,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub threads: usize,
    /// Simulations in flight in the whole tree; each thread launches at most
    /// `max_in_flight / threads` per turn at the lock.
    pub max_in_flight: usize,
    pub virtual_loss: VirtualLoss,
    pub layout: Layout,
    /// A joint batch waits at most this long for more leaves.
    pub flush_us: u64,
}
impl Policy {
    pub fn validate(&self) -> Result<()> {
        check(
            (1..=MAX_THREADS).contains(&self.threads)
                && (self.threads..=MAX_IN_FLIGHT).contains(&self.max_in_flight)
                && self.max_in_flight % self.threads == 0
                && [0, 500, 1000, 2000].contains(&self.flush_us),
            "shared tree policy bounds",
        )
    }
    pub fn per_thread(&self) -> usize {
        self.max_in_flight / self.threads
    }
    /// The one-at-a-time search: one thread, one simulation in flight.
    pub fn single() -> Self {
        Self {
            threads: 1,
            max_in_flight: 1,
            virtual_loss: VirtualLoss::Visit,
            layout: Layout::PerThread,
            flush_us: 0,
        }
    }
}

/// What a shared-tree search needs of the network, from any of its threads.
pub trait Network: Sync {
    /// One encoded leaf, owned by the search until its network call returns.
    type Leaf: Send;
    /// Encode `info` on search thread `thread`, keeping `spare`'s buffers if given.
    fn encode(
        &self,
        thread: usize,
        info: &Info<Key, String>,
        spare: Option<Self::Leaf>,
    ) -> Result<Self::Leaf>;
    /// One network call for `leaves`, replies in order. The leaves come back
    /// for reuse whether or not the call succeeded.
    fn evaluate(
        &self,
        thread: usize,
        leaves: Vec<Self::Leaf>,
    ) -> (Vec<Self::Leaf>, Result<Vec<Statistics>>);
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Metrics {
    pub threads: usize,
    pub layout: Option<Layout>,
    pub virtual_loss: Option<VirtualLoss>,
    pub policy_max_in_flight: usize,
    pub launched: u64,
    pub published: u64,
    /// Launched but never published (deadline or cancellation).
    pub retired: u64,
    pub max_in_flight: usize,
    pub network_calls: u64,
    pub network_positions: u64,
    pub max_batch: usize,
    /// Calls by size: index n counts calls of n positions (the last index
    /// collects larger calls).
    pub batch_sizes: Vec<u64>,
    pub cache_hits: u64,
    pub terminal_leaves: u64,
    /// Traversals that reached a leaf already awaiting the network.
    pub collisions: u64,
    /// In-flight visits added below the root, and the most at once.
    pub virtual_visits: u64,
    pub max_virtual_visits: u64,
    pub lock_wait_ns: u64,
    pub idle_ns: u64,
    pub traversal_ns: u64,
    pub encoding_ns: u64,
    pub network_ns: u64,
    pub publication_ns: u64,
    pub nodes: usize,
    pub edges: usize,
    /// The work deadline (or a cancellation) stopped the search early.
    pub deadline_stop: bool,
}

enum Ready {
    Waiting,
    Terminal,
    Evaluated(Statistics),
}
struct Slot {
    edge: usize,
    pending: Pending<Brass>,
    result: Ready,
    /// The network leaf this slot waits for (as its owner or a follower).
    leaf: Option<Arc<Key>>,
}
/// A leaf launched for the network and not yet in the tree. Kept until every
/// slot that reached it is published, so a later traversal that reaches it
/// shares the one reply instead of asking the network again.
struct Awaited {
    info: Info<Key, String>,
    result: Option<Statistics>,
    slots: usize,
}
#[derive(PartialEq, Eq)]
enum Stop {
    Done,
    Deadline,
    Failed,
}
struct State<'g, L> {
    game: &'g mut Brass,
    tree: &'g mut Tree<Key, String>,
    draws: &'g mut Draws,
    rounds: &'g mut Rounds,
    ledger: &'g mut plans::Ledger,
    cache: &'g mut Cache,
    slots: VecDeque<Slot>,
    awaited: HashMap<Arc<Key>, Awaited>,
    /// The joint batch: leaves encoded and waiting for one network call.
    joint: Vec<(Arc<Key>, L)>,
    joint_since: Option<u64>,
    calls: usize,
    encoding: usize,
    stop: Option<Stop>,
    error: Option<CoreError>,
    metrics: Metrics,
}
struct Context<'c, N: Network, C: Clock> {
    state: Mutex<State<'c, N::Leaf>>,
    wake: Condvar,
    network: &'c N,
    clock: &'c C,
    budget: Budget,
    config: &'c Config,
    root: Handle,
    actor: usize,
    policy: Policy,
    in_flight: InFlight,
    cache_limit: usize,
    control: Option<work::Control>,
}
fn cached(cache: &mut Cache, info: &Info<Key, String>) -> Result<Option<Statistics>> {
    if let Some(row) = cache.rows.get(&info.key) {
        check(row.info == *info, "NN cache legal/actor mismatch")?;
        cache.hits += 1;
        return Ok(Some(row.stats.clone()));
    }
    Ok(None)
}
fn remember(cache: &mut Cache, limit: usize, info: &Info<Key, String>, stats: &Statistics) {
    if limit == 0 || cache.rows.contains_key(&info.key) {
        return;
    }
    if cache.rows.len() == limit {
        if let Some(key) = cache.order.pop_front() {
            cache.rows.remove(&key);
        }
    }
    cache.order.push_back(info.key.clone());
    cache.rows.insert(
        info.key.clone(),
        CachedEvaluation {
            info: info.clone(),
            stats: stats.clone(),
        },
    );
}
impl<'c, N: Network, C: Clock + Sync> Context<'c, N, C> {
    fn lock(&self) -> MutexGuard<'_, State<'c, N::Leaf>> {
        let began = Instant::now();
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.metrics.lock_wait_ns += super::super::nanos(began);
        guard
    }
    fn open(&self) -> bool {
        self.budget.work_open(self.clock)
    }
}
impl<L> State<'_, L> {
    fn fail(&mut self, error: CoreError, open: bool) {
        if self.stop.is_some() {
            return;
        }
        if open {
            self.error = Some(error);
            self.stop = Some(Stop::Failed);
        } else {
            self.stop = Some(Stop::Deadline);
        }
    }
    fn launchable(&self, max_in_flight: usize) -> bool {
        self.stop.is_none()
            && self.slots.len() < max_in_flight
            && self.rounds.tournament.peek().is_some()
    }
}
fn publish<N: Network, C: Clock + Sync>(
    ctx: &Context<'_, N, C>,
    s: &mut State<'_, N::Leaf>,
) -> Result<()> {
    while s
        .slots
        .front()
        .is_some_and(|slot| !matches!(slot.result, Ready::Waiting))
    {
        if !ctx.open() {
            s.fail(invalid("late backup publication"), false);
            return Ok(());
        }
        let began = Instant::now();
        let slot = s.slots.pop_front().expect("ready front");
        let evaluation = match slot.result {
            Ready::Terminal => None,
            Ready::Evaluated(stats) => Some(stats),
            Ready::Waiting => unreachable!(),
        };
        s.tree.remove_virtual(&slot.pending.path()[1..])?;
        if let Some(key) = &slot.leaf {
            let entry = s.awaited.get_mut(key).expect("awaited leaf");
            entry.slots -= 1;
            if entry.slots == 0 {
                s.awaited.remove(key);
            }
        }
        let value = slot.pending.root_return(evaluation.as_ref())?;
        let actions = plans::completed_prefixes(s.tree, slot.pending.path())?;
        let mut late = false;
        let published = slot.pending.complete_checked(s.tree, evaluation, &mut || {
            let ok = ctx.open();
            late |= !ok;
            check(ok, "late backup publication")
        });
        if let Err(error) = published {
            if late || !ctx.open() {
                // Rolled back: this launch is retired with the rest.
                s.metrics.retired += 1;
                s.fail(error, false);
                return Ok(());
            }
            return Err(error);
        }
        s.ledger
            .record(&actions, s.rounds.tournament.completed + 1, value)?;
        s.rounds.complete(
            slot.edge,
            &s.tree.get(ctx.root)?.stats,
            ctx.actor,
            ctx.config.parameters(),
        )?;
        s.metrics.published += 1;
        s.metrics.publication_ns += super::super::nanos(began);
    }
    if s.stop.is_none() && s.rounds.tournament.completed == s.rounds.budget() {
        s.stop = Some(Stop::Done);
    }
    Ok(())
}
/// Launch one simulation: reserve its root edge, traverse with in-flight
/// visits counted, add its own, and resolve its leaf where no network call is
/// needed. Returns the leaf this thread must have evaluated, if any.
fn launch<N: Network, C: Clock + Sync>(
    ctx: &Context<'_, N, C>,
    s: &mut State<'_, N::Leaf>,
) -> Result<Option<(Arc<Key>, Info<Key, String>)>> {
    let began = Instant::now();
    let edge = s
        .rounds
        .tournament
        .reserve()?
        .ok_or_else(|| invalid("no reservation"))?;
    s.metrics.launched += 1;
    let traversed = trajectory::traverse_in_flight(
        s.game,
        s.tree,
        ctx.root,
        edge,
        ctx.config,
        s.draws,
        ctx.in_flight,
    )
    .and_then(|pending| s.tree.add_virtual(&pending.path()[1..]).map(|_| pending));
    let pending = match traversed {
        Ok(pending) => pending,
        Err(error) => {
            // Reserved but never in flight: retired with the rest.
            s.metrics.retired += 1;
            return Err(error);
        }
    };
    s.metrics.virtual_visits += pending.path().len().saturating_sub(1) as u64;
    s.metrics.max_virtual_visits = s.metrics.max_virtual_visits.max(s.tree.virtual_total());
    let mut owned = None;
    let (result, leaf) = match pending.leaf_info() {
        None => {
            s.metrics.terminal_leaves += 1;
            (Ready::Terminal, None)
        }
        Some(info) => {
            if let Some(entry) = s.awaited.get_mut(&info.key) {
                check(entry.info == *info, "awaited leaf identity mismatch")?;
                entry.slots += 1;
                s.metrics.collisions += 1;
                let result = entry
                    .result
                    .clone()
                    .map_or(Ready::Waiting, Ready::Evaluated);
                (result, Some(info.key.clone()))
            } else if let Some(stats) = cached(s.cache, info)? {
                s.metrics.cache_hits += 1;
                (Ready::Evaluated(stats), None)
            } else {
                s.awaited.insert(
                    info.key.clone(),
                    Awaited {
                        info: info.clone(),
                        result: None,
                        slots: 1,
                    },
                );
                owned = Some((info.key.clone(), info.clone()));
                (Ready::Waiting, Some(info.key.clone()))
            }
        }
    };
    s.slots.push_back(Slot {
        edge,
        pending,
        result,
        leaf,
    });
    s.metrics.max_in_flight = s.metrics.max_in_flight.max(s.slots.len());
    s.metrics.traversal_ns += super::super::nanos(began);
    Ok(owned)
}
/// The network's replies for `keys`: each awaiting slot gets its result.
fn store<N: Network, C: Clock + Sync>(
    ctx: &Context<'_, N, C>,
    s: &mut State<'_, N::Leaf>,
    keys: &[Arc<Key>],
    replies: Vec<Statistics>,
) -> Result<()> {
    check(replies.len() == keys.len(), "network reply count")?;
    check(ctx.open(), "late network reply")?;
    for (key, reply) in keys.iter().zip(replies) {
        let entry = s
            .awaited
            .get_mut(key)
            .ok_or_else(|| invalid("unawaited network reply"))?;
        check(
            reply.logits.len() == entry.info.actions.len()
                && reply.count.iter().all(|n| *n == 0)
                && reply.returns.iter().flatten().all(|v| *v == 0.),
            "network reply width/visits",
        )?;
        let fresh = Statistics::new(reply.logits, reply.value)?;
        remember(s.cache, ctx.cache_limit, &entry.info, &fresh);
        entry.result = Some(fresh.clone());
        for slot in s.slots.iter_mut() {
            if slot.leaf.as_ref() == Some(key) && matches!(slot.result, Ready::Waiting) {
                slot.result = Ready::Evaluated(fresh.clone());
            }
        }
    }
    Ok(())
}
fn record_call(m: &mut Metrics, size: usize, ns: u64) {
    m.network_calls += 1;
    m.network_positions += size as u64;
    m.max_batch = m.max_batch.max(size);
    m.network_ns += ns;
    if m.batch_sizes.len() < MAX_IN_FLIGHT + 1 {
        m.batch_sizes.resize(MAX_IN_FLIGHT + 1, 0);
    }
    m.batch_sizes[size.min(MAX_IN_FLIGHT)] += 1;
}
fn joint_ready<L>(s: &State<'_, L>, policy: &Policy, now: u64) -> bool {
    !s.joint.is_empty()
        && s.calls == 0
        && ((s.encoding == 0 && !s.launchable(policy.max_in_flight))
            || s.stop.is_some()
            || s.joint_since
                .is_some_and(|t| now.saturating_sub(t) >= policy.flush_us * 1000))
}
/// Encode this thread's leaves outside the lock. Fails as a whole.
fn encode_all<N: Network>(
    network: &N,
    thread: usize,
    owned: &[(Arc<Key>, Info<Key, String>)],
    spare: &mut Vec<N::Leaf>,
) -> Result<Vec<N::Leaf>> {
    let mut leaves = Vec::with_capacity(owned.len());
    for (_, info) in owned {
        checkpoint(Stage::Encoding)?;
        leaves.push(network.encode(thread, info, spare.pop())?);
    }
    Ok(leaves)
}
/// A thread that panics stops the search, so the others never wait for it.
struct Unwind<'a, 'c, N: Network, C: Clock + Sync>(&'a Context<'c, N, C>);
impl<N: Network, C: Clock + Sync> Drop for Unwind<'_, '_, N, C> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let mut s = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
            if s.stop.is_none() {
                s.error = Some(invalid("shared tree search thread panicked"));
                s.stop = Some(Stop::Failed);
            }
            drop(s);
            self.0.wake.notify_all();
        }
    }
}
fn thread_loop<N: Network, C: Clock + Sync>(thread: usize, ctx: &Context<'_, N, C>) {
    let _unwind = Unwind(ctx);
    let _scope = if thread > 0 {
        ctx.control.clone().map(work::Scope::enter)
    } else {
        None
    };
    let mut spare: Vec<N::Leaf> = Vec::new();
    let mut s = ctx.lock();
    loop {
        if s.stop.is_none() && !ctx.open() {
            s.stop = Some(Stop::Deadline);
        }
        if let Err(error) = publish(ctx, &mut s) {
            s.fail(error, ctx.open());
        }
        if s.stop.is_some() {
            // Nothing launches after a stop; replies still being computed are
            // dropped by their caller when it returns.
            break;
        }
        // Launch up to this thread's share. A joint layout launches nothing
        // while its network call runs: the call uses every thread's core.
        let mut owned = Vec::new();
        let mut launched = 0;
        while launched < ctx.policy.per_thread()
            && s.launchable(ctx.policy.max_in_flight)
            && !(ctx.policy.layout == Layout::Joint && s.calls > 0)
        {
            launched += 1;
            match launch(ctx, &mut s) {
                Ok(Some(leaf)) => owned.push(leaf),
                Ok(None) => {}
                Err(error) => {
                    let open = ctx.open();
                    s.fail(error, open);
                    break;
                }
            }
        }
        if s.stop.is_some() {
            break;
        }
        if !owned.is_empty() {
            s.encoding += 1;
            drop(s);
            let began = Instant::now();
            let encoded = encode_all(ctx.network, thread, &owned, &mut spare);
            let encoding_ns = super::super::nanos(began);
            let keys: Vec<_> = owned.into_iter().map(|(key, _)| key).collect();
            match (ctx.policy.layout, encoded) {
                (_, Err(error)) => {
                    s = ctx.lock();
                    s.encoding -= 1;
                    s.metrics.encoding_ns += encoding_ns;
                    let open = ctx.open();
                    s.fail(error, open);
                }
                (Layout::PerThread, Ok(leaves)) => {
                    s = ctx.lock();
                    s.encoding -= 1;
                    s.metrics.encoding_ns += encoding_ns;
                    s.calls += 1;
                    drop(s);
                    let began = Instant::now();
                    let size = leaves.len();
                    let (back, replies) = ctx.network.evaluate(thread, leaves);
                    work::runtime_returned();
                    let ns = super::super::nanos(began);
                    spare.extend(back);
                    s = ctx.lock();
                    s.calls -= 1;
                    record_call(&mut s.metrics, size, ns);
                    if let Err(error) = replies.and_then(|r| store(ctx, &mut s, &keys, r)) {
                        let open = ctx.open();
                        s.fail(error, open);
                    }
                }
                (Layout::Joint, Ok(leaves)) => {
                    s = ctx.lock();
                    s.encoding -= 1;
                    s.metrics.encoding_ns += encoding_ns;
                    if s.joint.is_empty() {
                        s.joint_since = Some(ctx.clock.now_ns());
                    }
                    s.joint.extend(keys.into_iter().zip(leaves));
                }
            }
            ctx.wake.notify_all();
            continue;
        }
        if ctx.policy.layout == Layout::Joint && joint_ready(&s, &ctx.policy, ctx.clock.now_ns()) {
            let batch = std::mem::take(&mut s.joint);
            s.joint_since = None;
            s.calls += 1;
            drop(s);
            let (keys, leaves): (Vec<_>, Vec<_>) = batch.into_iter().unzip();
            let began = Instant::now();
            let size = leaves.len();
            let (back, replies) = ctx.network.evaluate(thread, leaves);
            work::runtime_returned();
            let ns = super::super::nanos(began);
            spare.extend(back);
            s = ctx.lock();
            s.calls -= 1;
            record_call(&mut s.metrics, size, ns);
            if let Err(error) = replies.and_then(|r| store(ctx, &mut s, &keys, r)) {
                let open = ctx.open();
                s.fail(error, open);
            }
            ctx.wake.notify_all();
            continue;
        }
        if launched > 0 {
            // Only immediate results (terminal, cached or shared leaves):
            // publish them and launch again.
            continue;
        }
        // Nothing to do until another thread stores, queues or publishes.
        // The timeout bounds a joint flush and rechecks the work deadline.
        let timeout = match (ctx.policy.layout, s.joint_since) {
            (Layout::Joint, Some(since)) => Duration::from_nanos(
                (ctx.policy.flush_us * 1000)
                    .saturating_sub(ctx.clock.now_ns().saturating_sub(since))
                    .max(50_000),
            ),
            _ => Duration::from_millis(1),
        };
        let began = Instant::now();
        s = ctx
            .wake
            .wait_timeout(s, timeout)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
        s.metrics.idle_ns += super::super::nanos(began);
    }
    drop(s);
    ctx.wake.notify_all();
}

/// Search `quota` simulations of `root` on `policy.threads` threads.
#[allow(clippy::too_many_arguments)]
pub(super) fn run<N: Network, C: Clock + Sync>(
    game: &mut Brass,
    tree: &mut Tree<Key, String>,
    root: Handle,
    config: &Config,
    draws: &mut Draws,
    rounds: &mut Rounds,
    ledger: &mut plans::Ledger,
    cache: &mut Cache,
    cache_limit: usize,
    budget: Budget,
    clock: &C,
    network: &N,
    policy: Policy,
    max_cost: f64,
    out: &mut Outcome,
) -> Result<()> {
    policy.validate()?;
    check(max_cost.is_finite() && max_cost >= 0., "virtual loss cost bound")?;
    let actor = tree.get(root)?.info.actor;
    let in_flight = match policy.virtual_loss {
        VirtualLoss::Visit => InFlight::Visit,
        // The worst a seat can do: no win, placement or VP, and the whole
        // insolvency allowance spent.
        VirtualLoss::Loss => InFlight::Loss(-max_cost),
    };
    let metrics = Metrics {
        threads: policy.threads,
        layout: Some(policy.layout),
        virtual_loss: Some(policy.virtual_loss),
        policy_max_in_flight: policy.max_in_flight,
        ..Default::default()
    };
    let ctx = Context {
        state: Mutex::new(State {
            game,
            tree,
            draws,
            rounds,
            ledger,
            cache,
            slots: VecDeque::new(),
            awaited: HashMap::new(),
            joint: Vec::new(),
            joint_since: None,
            calls: 0,
            encoding: 0,
            stop: None,
            error: None,
            metrics,
        }),
        wake: Condvar::new(),
        network,
        clock,
        budget,
        config,
        root,
        actor,
        policy,
        in_flight,
        cache_limit,
        control: work::current(),
    };
    {
        let mut s = ctx.lock();
        if s.rounds.tournament.completed == s.rounds.budget() {
            s.stop = Some(Stop::Done);
        }
    }
    std::thread::scope(|scope| -> Result<()> {
        let mut helpers = Vec::with_capacity(policy.threads.saturating_sub(1));
        for thread in 1..policy.threads {
            let ctx = &ctx;
            helpers.push(
                std::thread::Builder::new()
                    .name(format!("brass-shared-{thread}"))
                    .spawn_scoped(scope, move || thread_loop(thread, ctx))
                    .map_err(|e| invalid(e.to_string()))?,
            );
        }
        thread_loop(0, &ctx);
        for helper in helpers {
            helper
                .join()
                .map_err(|_| invalid("shared tree search thread panicked"))?;
        }
        Ok(())
    })?;
    let mut s = ctx.state.into_inner().unwrap_or_else(PoisonError::into_inner);
    // Retire every launch that was not published: no virtual visit and no
    // reservation may outlive the search.
    let mut cleanup = Ok(());
    while let Some(slot) = s.slots.pop_front() {
        if let Err(error) = s.tree.remove_virtual(&slot.pending.path()[1..]) {
            cleanup = Err(error);
        }
        s.metrics.retired += 1;
    }
    let retired = s.rounds.tournament.retire_all() as u64;
    if let Some(error) = s.error.take() {
        return Err(error);
    }
    cleanup?;
    check(retired == s.metrics.retired, "retired reservations differ from slots")?;
    check(s.tree.virtual_total() == 0, "virtual visits outlived the search")?;
    out.attempted = s.metrics.launched;
    out.retired_pending = retired;
    s.metrics.nodes = s.tree.len();
    s.metrics.edges = s.tree.edges();
    s.metrics.deadline_stop = s.stop == Some(Stop::Deadline);
    let deadline = s.metrics.deadline_stop;
    if let Some(last) = s.metrics.batch_sizes.iter().rposition(|n| *n > 0) {
        s.metrics.batch_sizes.truncate(last + 1);
    }
    out.shared = Some(std::mem::take(&mut s.metrics));
    if deadline {
        out.status = "work_deadline".into();
    }
    Ok(())
}

impl Session {
    /// One shared-tree count search of this turn's root (`shared-tree-v1`).
    /// `shared` carries the root's evaluation and common draws, as for a lane.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_shared<N: Network, C: Clock + Sync>(
        &mut self,
        identity: &Identity,
        request: u64,
        input: Input,
        request_deadline_ns: u64,
        clock: &C,
        network: &N,
        shared: &cooperative::SharedRoot,
        policy: Policy,
    ) -> Result<Outcome> {
        policy.validate()?;
        let (game, info) = self.accept(identity, request, input, request_deadline_ns, clock)?;
        self.search_shared(game, info, clock, network, shared, policy)
    }
    fn search_shared<N: Network, C: Clock + Sync>(
        &mut self,
        mut game: Brass,
        info: Info<Key, String>,
        clock: &C,
        network: &N,
        shared: &cooperative::SharedRoot,
        policy: Policy,
    ) -> Result<Outcome> {
        self.spent.clear();
        if let Some(retired) = self.retained.take() {
            self.spent.push(Box::new(retired));
        }
        self.epoch += 1;
        self.previous = Some(info.clone());
        check(shared.info == info, "shared root identity mismatch")?;
        let phase = plans::phase(&info)?;
        let mut out = self.empty(phase, clock);
        if let Some(previous) = self.continuation.take() {
            for (i, action) in previous.actions.iter().enumerate() {
                if let Some(j) = action
                    .action
                    .steps
                    .iter()
                    .position(|s| s.precondition == info)
                {
                    out.actions = previous.actions[i..].to_vec();
                    out.actions[0].action.steps.drain(..j);
                    out.provenance = format!("continuation/{}", previous.provenance);
                    out.snapshot = previous.snapshot;
                    out.supporting_root_epoch = previous.supporting_root_epoch;
                    return self.deliver(&game, out, clock);
                }
            }
            // A stale continuation is discarded; replanning keeps the same budget.
        }
        if !self.budget.delivery_open(clock) {
            return self.deliver(&game, out, clock);
        }
        let bypass = info.actions.len() == 1 || phase == Phase::Debt;
        let mut draws = Draws::new(
            self.settings.search.seed.wrapping_add(self.epoch - 1),
            None,
            false,
        );
        let hits = self.cache.hits;
        let root_stats = if info.actions.len() == 1 || !self.budget.work_open(clock) {
            None
        } else {
            shared.stats.clone()
        };
        let mut first = info.actions[0].clone();
        if bypass {
            if let Some(stats) = &root_stats {
                first = info.actions[math::argmax(&stats.logits)?].clone();
            }
            out.provenance = if phase == Phase::Debt {
                "debt_policy"
            } else {
                "forced_completion"
            }
            .into();
        } else if let Some(stats) = root_stats {
            let available = self.budget.remaining_work(clock.now_ns());
            let quota = FrozenQuota::count(self.settings.search.simulations, available)?;
            // Keep the draw stream where a lane's would be, then use the common root draws.
            for _ in 0..info.actions.len() {
                draws.uniform()?;
            }
            let mut rounds = Rounds::new(
                &stats.logits,
                &shared.uniforms,
                self.settings.search.k,
                quota.simulations,
            )?;
            let mut tree = Tree::new(
                self.settings.search.max_nodes,
                self.settings.search.max_edges,
            )?;
            let root = tree.insert(info.clone(), stats.clone())?;
            let mut ledger = plans::Ledger::default();
            out.quota = Some(quota.clone());
            {
                let _scope = crate::work::Scope::narrow_remaining(
                    self.budget.remaining_work(clock.now_ns()),
                );
                run(
                    &mut game,
                    &mut tree,
                    root,
                    &self.settings.search,
                    &mut draws,
                    &mut rounds,
                    &mut ledger,
                    &mut self.cache,
                    self.settings.cache_entries,
                    self.budget,
                    clock,
                    network,
                    policy,
                    self.context.max_cost,
                    &mut out,
                )?;
            }
            out.last_completion_ns = (rounds.tournament.completed > 0).then(|| clock.now_ns());
            let ranking = rounds.ranking(&stats, info.actor, self.settings.search.parameters())?;
            first = info.actions[ranking[0]].clone();
            out.completed = rounds.tournament.completed;
            out.effective_k = rounds.tournament.effective_k;
            out.partial_completed =
                out.completed - rounds.eligible.as_ref().map_or(0, |s| s.support_watermark);
            out.plan_events = ledger.events();
            out.gumbels = rounds.tournament.gumbels;
            out.snapshot = rounds.eligible;
            if let Some(s) = &out.snapshot {
                for candidate in ranking {
                    let actions = ledger.select(
                        &info.actions[candidate],
                        s.support_watermark,
                        self.settings.minimum_plan_support,
                        info.actor,
                    );
                    if !actions.is_empty() {
                        out.actions = actions;
                        break;
                    }
                }
            }
            out.provenance = if out.actions.is_empty() {
                if out.snapshot.is_some() {
                    "bounded_policy_completion"
                } else {
                    "gumbel_prior_fallback"
                }
            } else {
                "search_supported"
            }
            .into();
            self.spent.push(Box::new(tree));
            self.spent.push(Box::new(ledger));
        } else {
            out.provenance = "bounded_legal_fallback".into();
        }
        out.cache_hits = self.cache.hits - hits;
        out.work_stopped_ns = clock.now_ns();
        if out.actions.is_empty() && self.budget.delivery_open(clock) {
            match plans::complete(&game, &first, self.budget, clock) {
                Ok(action) => out.actions.push(SupportedAction {
                    action,
                    support: 0,
                    returns: [0.; 4],
                }),
                Err(e) => {
                    if self.budget.delivery_open(clock) {
                        return Err(e);
                    }
                }
            }
        }
        let result = self.deliver(&game, out, clock)?;
        self.spent.push(Box::new(game));
        Ok(result)
    }
}
