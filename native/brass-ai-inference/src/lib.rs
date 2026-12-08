//! Session-owned CPU evaluation. No inference threads or cross-session batching.
pub mod batch;
pub mod manifest;
pub mod math;
pub mod runtime;
pub mod search;
pub mod service;

use brass_ai_core::{
    evaluation::{Evaluation, EvaluationId, EvaluationStats},
    features::{FeatureContext, FeatureTensors},
    state::dto::Choice,
    CoreError,
};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

pub type Result<T> = std::result::Result<T, CoreError>;
pub fn invalid(message: impl Into<String>) -> CoreError {
    CoreError::Invalid(message.into())
}
pub(crate) fn require(ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid(message))
    }
}
pub fn nanos(since: Instant) -> u64 {
    since.elapsed().as_nanos().min(u64::MAX as u128) as u64
}
pub fn process_clock_ns() -> u64 {
    static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    nanos(*ORIGIN.get_or_init(Instant::now))
}

/// The caller owns the clock. Cancellation retires results, not an active ORT call.
#[derive(Clone)]
pub struct Control {
    pub deadline: Instant,
    pub cancelled: Arc<AtomicBool>,
}
impl Control {
    pub fn status(&self) -> Option<&'static str> {
        if self.cancelled.load(Ordering::Acquire) {
            Some("cancelled")
        } else if Instant::now() >= self.deadline {
            Some("expired")
        } else {
            None
        }
    }
    pub fn check(&self) -> Result<()> {
        self.status().map_or(Ok(()), |s| Err(invalid(s)))
    }
}

/// All borrows remain alive until the synchronous evaluator returns. Neither
/// implementation can retain them in a runtime task, cache or background thread.
pub struct Input<'a> {
    pub id: &'a EvaluationId,
    pub context: &'a FeatureContext,
    pub choices: &'a [Choice],
    pub tensors: &'a FeatureTensors,
}
pub struct BatchOutput {
    pub evaluations: Vec<Evaluation>,
    pub stats: EvaluationStats,
}
/// What a search leaf uses of an evaluation: the policy logits, in candidate
/// order, and the utility head.
pub struct LeafRow {
    pub logits: Vec<f32>,
    pub utility: [f32; 4],
}
pub struct LeafOutput {
    pub rows: Vec<LeafRow>,
    pub stats: EvaluationStats,
}
/// A transport reply's rows, checked against the inputs they answer (request ID
/// and every candidate ID), reduced to what a search leaf uses.
pub fn leaves(inputs: &[Input<'_>], output: BatchOutput) -> Result<LeafOutput> {
    require(output.evaluations.len() == inputs.len(), "leaf reply count")?;
    let rows = output
        .evaluations
        .into_iter()
        .zip(inputs)
        .map(|(row, input)| {
            require(
                row.id == *input.id
                    && row
                        .choice_ids
                        .iter()
                        .map(String::as_str)
                        .eq(input.choices.iter().map(|c| c.id.as_str())),
                "stale/misrouted cooperative reply",
            )?;
            Ok(LeafRow {
                logits: row.logits,
                utility: row.utility,
            })
        })
        .collect::<Result<_>>()?;
    Ok(LeafOutput {
        rows,
        stats: output.stats,
    })
}
pub trait Evaluator {
    fn manifest(&self) -> &manifest::Manifest;
    fn evaluate(&mut self, inputs: &[Input<'_>], control: &Control) -> Result<BatchOutput>;
    /// The search's leaf path: each input's logits and utility, in input order.
    /// A transport keeps the routing checks; the in-process CPU evaluator builds
    /// its rows from the inputs themselves, so it has none to make (1.4.64).
    fn evaluate_leaves(&mut self, inputs: &[Input<'_>], control: &Control) -> Result<LeafOutput> {
        let output = self.evaluate(inputs, control)?;
        leaves(inputs, output)
    }
}
