//! 1.4.65 shared-tree search (`search/session/shared.rs`).
use brass_ai_core::{
    evaluation::BatchPolicy,
    features::FeatureContext,
    search::{
        brass::{Input, Key},
        math::Statistics,
        reward::{Insolvency, LedgerState, Reward},
        session::{
            clock::{Budget, Clock},
            cooperative::SharedRoot,
            shared::{Layout, Network, Policy, VirtualLoss},
            Identity, Mode, Outcome, Session, Settings,
        },
        Config, Draws, Info, LeafEvaluator,
    },
    state::{dto::StateDto, NativeState},
    types::Seat,
    CoreError,
};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Mutex,
};

#[derive(Default)]
struct Fake {
    now: AtomicU64,
    cancelled: AtomicBool,
}
impl Clock for Fake {
    fn now_ns(&self) -> u64 {
        self.now.load(Ordering::Relaxed)
    }
    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}
fn input() -> Input {
    let dto: StateDto = serde_json::from_str(include_str!("data/initial-state.json")).unwrap();
    let view = NativeState::import(&dto)
        .unwrap()
        .observation(Seat::try_from(dto.context.actor as u8).unwrap())
        .unwrap();
    let reward = Reward {
        version: "brass-combined-return/2.0.0".into(),
        win: 1.,
        placement: 0.1,
        vp: 0.001,
        vp_cap: Some(180),
        insolvency: Insolvency {
            event_cost: 0.025,
            max_cost: 0.075,
        },
    };
    Input {
        view,
        recall: vec![],
        context: FeatureContext {
            model_id: "model".into(),
            reward_id: reward.identity().unwrap(),
            profile_id: "profile".into(),
            style: [0.; 4],
            intent: [0.; 8],
            remaining: [0.075; 4],
            max_cost: 0.075,
            stable_descriptors: None,
        },
        reward,
        ledger: LedgerState {
            spent: [0.; 4],
            settled: vec![],
        },
        shuffle_tape: None,
        sample_seed: 7,
    }
}
fn identity() -> Identity {
    Identity {
        game_instance: "test".into(),
        generation: 1,
        export_sha256: "a".repeat(64),
    }
}
fn mix(text: &str) -> f64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    (h >> 11) as f64 / (1u64 << 53) as f64
}
/// Leaf values that depend on the leaf, as in the cooperative tests.
#[derive(Clone, Copy)]
struct Varied;
impl LeafEvaluator<Key, String> for Varied {
    fn evaluate(&mut self, info: &Info<Key, String>) -> Result<Statistics, CoreError> {
        let v = info.key.information.observation.view.as_ref().unwrap();
        let w = mix(&format!("{}-{}-{}", v.context.revision, v.history.len(), info.actions.len()));
        Statistics::new(
            info.actions.iter().map(|a| 2. * mix(a) - 1.).collect(),
            [w, (1. - w) / 3., (1. - w) / 3., (1. - w) / 3.],
        )
    }
}
/// Nearly certain priors: virtual visits rarely divert a traversal, so
/// in-flight paths often reach the same new leaf.
#[derive(Clone, Copy)]
struct Peaked;
impl LeafEvaluator<Key, String> for Peaked {
    fn evaluate(&mut self, info: &Info<Key, String>) -> Result<Statistics, CoreError> {
        let v = info.key.information.observation.view.as_ref().unwrap();
        let w = mix(&format!("{}-{}", v.context.revision, info.actions.len()));
        Statistics::new(
            info.actions
                .iter()
                .enumerate()
                .map(|(i, _)| if i == 0 { 40. } else { 0. })
                .collect(),
            [w, (1. - w) / 3., (1. - w) / 3., (1. - w) / 3.],
        )
    }
}
/// A test network: encoding clones the leaf; a call scores each leaf with the
/// evaluator, optionally pausing to force different thread interleavings.
struct Net<E> {
    evaluator: E,
    calls: AtomicU64,
    positions: AtomicU64,
    max_call: AtomicU64,
    jitter: bool,
    seen: Mutex<Vec<String>>,
}
impl<E> Net<E> {
    fn new(evaluator: E, jitter: bool) -> Self {
        Self {
            evaluator,
            calls: AtomicU64::new(0),
            positions: AtomicU64::new(0),
            max_call: AtomicU64::new(0),
            jitter,
            seen: Mutex::new(vec![]),
        }
    }
}
impl<E: LeafEvaluator<Key, String> + Copy + Sync> Network for Net<E> {
    type Leaf = Info<Key, String>;
    fn encode(
        &self,
        _: usize,
        info: &Info<Key, String>,
        _: Option<Self::Leaf>,
    ) -> Result<Self::Leaf, CoreError> {
        Ok(info.clone())
    }
    fn evaluate(
        &self,
        _: usize,
        leaves: Vec<Self::Leaf>,
    ) -> (Vec<Self::Leaf>, Result<Vec<Statistics>, CoreError>) {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        self.positions.fetch_add(leaves.len() as u64, Ordering::Relaxed);
        self.max_call.fetch_max(leaves.len() as u64, Ordering::Relaxed);
        if self.jitter {
            // Deterministic pauses of 0-300 us on alternate calls.
            std::thread::sleep(std::time::Duration::from_micros((n * 7919 % 4) * 100));
        }
        {
            let mut seen = self.seen.lock().unwrap();
            for leaf in &leaves {
                seen.push(serde_json::to_string(&*leaf.key).unwrap());
            }
        }
        let mut e = self.evaluator;
        let result = leaves.iter().map(|i| e.evaluate(i)).collect();
        (leaves, result)
    }
}
fn prepared<E: LeafEvaluator<Key, String> + Copy>(config: Config, mut e: E) -> (Session, SharedRoot) {
    let session = Session::new(
        identity(),
        &input(),
        Settings {
            search: config.clone(),
            ..Default::default()
        },
        Budget::new(0, 40_000_000_000).unwrap(),
    )
    .unwrap();
    let (_, info) = session.preview(input()).unwrap();
    let stats = Some(e.evaluate(&info).unwrap());
    let mut draws = Draws::new(config.seed, None, false);
    let uniforms = (0..info.actions.len())
        .map(|_| draws.uniform().unwrap())
        .collect();
    (
        session,
        SharedRoot {
            info,
            stats,
            uniforms,
        },
    )
}
fn shared<E: LeafEvaluator<Key, String> + Copy + Sync>(
    config: &Config,
    e: E,
    policy: Policy,
    clock: &Fake,
    jitter: bool,
) -> (Outcome, Net<E>) {
    let (mut s, root) = prepared(config.clone(), e);
    let net = Net::new(e, jitter);
    let out = s
        .decide_shared(&identity(), 1, input(), 40_000_000_000, clock, &net, &root, policy)
        .unwrap();
    (out, net)
}
fn same_decision(a: &Outcome, b: &Outcome) {
    assert_eq!(a.completed, b.completed);
    assert_eq!(a.gumbels, b.gumbels);
    assert_eq!(a.action_ids, b.action_ids);
    assert_eq!(
        serde_json::to_value(&a.snapshot).unwrap(),
        serde_json::to_value(&b.snapshot).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&a.actions).unwrap(),
        serde_json::to_value(&b.actions).unwrap()
    );
}

#[test]
fn one_thread_one_in_flight_equals_the_one_at_a_time_count_search() {
    for (simulations, k) in [(96, 8), (64, 4), (40, 2), (200, 16), (160, 32)] {
        let config = Config {
            simulations,
            k,
            ..Default::default()
        };
        let (mut s, root) = prepared(config.clone(), Varied);
        let one = s
            .decide_cooperative(
                &identity(),
                1,
                input(),
                40_000_000_000,
                Mode::Count,
                &Fake::default(),
                &mut Varied,
                None,
                &root,
                BatchPolicy::default(),
            )
            .unwrap();
        for layout in [Layout::PerThread, Layout::Joint] {
            for virtual_loss in [VirtualLoss::Visit, VirtualLoss::Loss] {
                let policy = Policy {
                    layout,
                    virtual_loss,
                    ..Policy::single()
                };
                let (out, net) = shared(&config, Varied, policy, &Fake::default(), false);
                assert_eq!(one.completed, simulations);
                same_decision(&one, &out);
                let m = out.shared.as_ref().unwrap();
                assert_eq!((m.launched, m.published, m.retired), (simulations, simulations, 0));
                assert_eq!((m.max_in_flight, m.max_batch, m.collisions), (1, 1, 0));
                assert_eq!(net.calls.load(Ordering::Relaxed), m.network_calls);
            }
        }
    }
}

fn invariants(out: &Outcome, simulations: u64, policy: Policy) {
    let m = out.shared.as_ref().unwrap();
    assert_eq!(out.status, "completed");
    assert_eq!(out.completed, simulations);
    assert_eq!((m.launched, m.published, m.retired), (simulations, simulations, 0));
    assert!(m.max_in_flight <= policy.max_in_flight);
    assert!(m.max_batch <= policy.max_in_flight);
    assert_eq!(m.threads, policy.threads);
    // Root visits are exactly the completed simulations, and the snapshot is
    // the last completed round.
    let snapshot = out.snapshot.as_ref().unwrap();
    assert_eq!(snapshot.stats.count.iter().sum::<u64>(), snapshot.support_watermark);
    assert_eq!(snapshot.support_watermark, simulations);
    // A legal plan was validated on delivery.
    assert!(!out.actions.is_empty() && out.provenance == "search_supported");
    // Every network leaf was scored once per launch that needed it.
    assert!(m.network_positions + m.cache_hits + m.terminal_leaves + m.collisions >= m.launched);
}

#[test]
fn several_threads_complete_every_simulation_without_leaking_virtual_visits() {
    let config = Config {
        simulations: 400,
        k: 16,
        ..Default::default()
    };
    for (threads, max_in_flight) in [(2, 8), (2, 2), (4, 16), (3, 12)] {
        for layout in [Layout::PerThread, Layout::Joint] {
            for virtual_loss in [VirtualLoss::Visit, VirtualLoss::Loss] {
                let policy = Policy {
                    threads,
                    max_in_flight,
                    virtual_loss,
                    layout,
                    flush_us: 2000,
                };
                let (out, net) = shared(&config, Varied, policy, &Fake::default(), false);
                invariants(&out, 400, policy);
                let m = out.shared.as_ref().unwrap();
                assert_eq!(net.calls.load(Ordering::Relaxed), m.network_calls);
                assert_eq!(net.positions.load(Ordering::Relaxed), m.network_positions);
                if layout == Layout::PerThread {
                    assert!(net.max_call.load(Ordering::Relaxed) as usize <= policy.per_thread());
                }
            }
        }
    }
}

#[test]
fn colliding_traversals_share_one_reply() {
    // K1: every simulation goes down one root edge, and the priors leave the
    // first legal choice nearly certain, so in-flight paths meet.
    let config = Config {
        simulations: 120,
        k: 1,
        ..Default::default()
    };
    let mut collided = false;
    for layout in [Layout::PerThread, Layout::Joint] {
        let policy = Policy {
            threads: 2,
            max_in_flight: 8,
            virtual_loss: VirtualLoss::Visit,
            layout,
            flush_us: 2000,
        };
        let (out, net) = shared(&config, Peaked, policy, &Fake::default(), true);
        invariants(&out, 120, policy);
        let m = out.shared.as_ref().unwrap();
        collided |= m.collisions > 0;
        // No leaf went to the network twice.
        let mut seen = net.seen.lock().unwrap().clone();
        let n = seen.len();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), n, "a leaf was scored twice");
    }
    assert!(collided, "the peaked priors should make paths collide");
}

#[test]
fn forced_interleavings_keep_the_invariants() {
    let config = Config {
        simulations: 300,
        k: 8,
        ..Default::default()
    };
    for round in 0..6 {
        let policy = Policy {
            threads: 2 + round % 3,
            max_in_flight: 4 * (2 + round % 3),
            virtual_loss: if round % 2 == 0 { VirtualLoss::Visit } else { VirtualLoss::Loss },
            layout: if round < 3 { Layout::PerThread } else { Layout::Joint },
            flush_us: if round % 2 == 0 { 500 } else { 2000 },
        };
        let (out, _) = shared(&config, Varied, policy, &Fake::default(), true);
        invariants(&out, 300, policy);
    }
}

/// A clock that moves at every read, so the work deadline passes mid-search.
#[derive(Default)]
struct Ticking {
    now: AtomicU64,
    step: u64,
}
impl Clock for Ticking {
    fn now_ns(&self) -> u64 {
        self.now.fetch_add(self.step, Ordering::Relaxed)
    }
    fn cancelled(&self) -> bool {
        false
    }
}
#[test]
fn a_deadline_stops_at_the_last_completed_round_and_retires_the_rest() {
    let config = Config {
        simulations: 4000,
        k: 16,
        ..Default::default()
    };
    for layout in [Layout::PerThread, Layout::Joint] {
        let policy = Policy {
            threads: 2,
            max_in_flight: 8,
            virtual_loss: VirtualLoss::Visit,
            layout,
            flush_us: 2000,
        };
        let (mut s, root) = prepared(config.clone(), Varied);
        let net = Net::new(Varied, false);
        let clock = Ticking {
            now: AtomicU64::new(0),
            step: 500_000,
        };
        // 3 s of work: far fewer reads than 4,000 simulations need.
        let out = s
            .decide_shared(&identity(), 1, input(), 4_000_000_000, &clock, &net, &root, policy)
            .unwrap();
        let m = out.shared.as_ref().unwrap();
        assert!(m.deadline_stop && out.status == "work_deadline", "{}", out.status);
        assert!(out.completed < 4000);
        assert_eq!(m.published, out.completed);
        assert_eq!(m.launched, m.published + m.retired);
        assert_eq!(out.retired_pending, m.retired);
        if let Some(snapshot) = &out.snapshot {
            assert!(snapshot.support_watermark <= out.completed);
            assert_eq!(snapshot.stats.count.iter().sum::<u64>(), snapshot.support_watermark);
        }
    }
}

#[test]
fn a_cancelled_search_returns_no_actions() {
    let config = Config {
        simulations: 2000,
        k: 8,
        ..Default::default()
    };
    let policy = Policy {
        threads: 2,
        max_in_flight: 8,
        virtual_loss: VirtualLoss::Visit,
        layout: Layout::PerThread,
        flush_us: 2000,
    };
    struct Cancelling<'a> {
        inner: Net<Varied>,
        clock: &'a Fake,
    }
    impl Network for Cancelling<'_> {
        type Leaf = Info<Key, String>;
        fn encode(
            &self,
            t: usize,
            info: &Info<Key, String>,
            spare: Option<Self::Leaf>,
        ) -> Result<Self::Leaf, CoreError> {
            self.inner.encode(t, info, spare)
        }
        fn evaluate(
            &self,
            t: usize,
            leaves: Vec<Self::Leaf>,
        ) -> (Vec<Self::Leaf>, Result<Vec<Statistics>, CoreError>) {
            if self.inner.calls.load(Ordering::Relaxed) == 20 {
                self.clock.cancelled.store(true, Ordering::Relaxed);
            }
            self.inner.evaluate(t, leaves)
        }
    }
    let clock = Fake::default();
    let (mut s, root) = prepared(config, Varied);
    let net = Cancelling {
        inner: Net::new(Varied, false),
        clock: &clock,
    };
    let out = s
        .decide_shared(&identity(), 1, input(), 40_000_000_000, &clock, &net, &root, policy)
        .unwrap();
    assert_eq!(out.status, "cancelled");
    assert!(out.actions.is_empty());
    let m = out.shared.as_ref().unwrap();
    assert_eq!(m.launched, m.published + m.retired);
}
