//! Compile-time model admission for each local package. Both binaries use the
//! same game engine/search implementation; a package cannot replace its weights.
#[cfg(any(all(feature = "local-beta", feature = "local-il"),
          all(feature = "local-beta2", feature = "local-beta"),
          all(feature = "local-beta2", feature = "local-il"),
          all(feature = "local-gamma1", any(feature = "local-beta", feature = "local-il", feature = "local-beta2")),
          all(feature = "local-gamma2", any(feature = "local-beta", feature = "local-il", feature = "local-beta2", feature = "local-gamma1")),
          all(feature = "local-gamma3", any(feature = "local-beta", feature = "local-il", feature = "local-beta2", feature = "local-gamma1", feature = "local-gamma2"))))]
compile_error!("Select only one local model feature");
#[cfg(not(any(feature = "local-beta", feature = "local-il", feature = "local-beta2", feature = "local-gamma1", feature = "local-gamma2", feature = "local-gamma3")))]
mod selected {
    pub const BACKEND: &str = "brass-gumbel-is-mcts/alpha-g890-v1";
    pub const MODEL: &str = "1145fecba3289511df1c518bb71fbfb5b2f6df351777151a5eb999b89cba0761";
    pub const EXPORT: &str = "64e4a8340f4beb7bbc4ee70219b5e461b1185bcde9e25c4bfc78e30936c91ae9";
    pub const CHECKPOINT: &str = "ecad3b932a8dd9d3b5d0cc49b5e9bb94a9e98b4536ffdc86a44179d003995cb8";
    pub const PROFILE: &str = "alpha-test-g890-neutral/1.0.0";
    pub const PROFILE_PREFIX: &str = "alpha-test-g890-";
    pub const SCOPE: &str = "part1-local-alpha-test";
    pub const DECISION: &str = "user-2026-10-25";
    pub const INDUSTRY_FOCUSES: &[&str] = &["neutral", "cotton", "manufacturer", "pottery", "brewery", "iron", "coal"];
    pub const BETA: bool = false;
}
#[cfg(feature = "local-beta")]
mod selected {
    pub const BACKEND: &str = "brass-gumbel-is-mcts/beta-g1290-v1";
    pub const MODEL: &str = "73fd0aa12a7a6496414b03e106ae52367d865767922aed7b40ea88a7940891ff";
    pub const EXPORT: &str = "1ee3340c0279592eb28cf2ce0bdbd24691e63be60f81d0196984bfc27c921424";
    pub const CHECKPOINT: &str = "ed8edb039a1257d591cc0d2e2b87eb7a2d7aa411ce0f7710a2d7f8ad487dc3b0";
    pub const PROFILE: &str = "beta-g1290-neutral/1.0.0";
    pub const PROFILE_PREFIX: &str = "beta-g1290-";
    pub const SCOPE: &str = "part1-local-beta-test";
    pub const DECISION: &str = "user-2026-11-01";
    pub const INDUSTRY_FOCUSES: &[&str] = &["neutral"];
    pub const BETA: bool = true;
}
pub use selected::*;
#[cfg(not(any(feature = "local-beta2", feature = "local-gamma1", feature = "local-gamma2", feature = "local-gamma3")))]
pub const REWARD: &str = "a84a3fccf2421d40aefc71c80d3b8839cf3ff22900eb6c5b917b821b5bb8d72e";
#[cfg(not(any(feature = "local-beta2", feature = "local-gamma1", feature = "local-gamma2", feature = "local-gamma3")))]
pub const MAX_COST: f64 = 0.075;
#[cfg(feature = "local-beta2")]
mod selected {
    pub const BACKEND: &str = "brass-gumbel-is-mcts/beta2-g1190-v1";
    pub const MODEL: &str = "d872ea925d6643ee3a3eeec99a52d16c6a78c2de1f757617f1aaaa47d175f864";
    pub const EXPORT: &str = "39a536967350d02ffcaa1b9aea6a3239777bae03783fabb58d4ae38e45bb73f9";
    pub const CHECKPOINT: &str = "f228f4dd7f1a913ea11e908cb2ccb53b76cd14ca302da9e2e5479c505d1294f1";
    pub const PROFILE: &str = "beta2-g1190-neutral/1.0.0";
    pub const PROFILE_PREFIX: &str = "beta2-g1190-";
    pub const SCOPE: &str = "part1-local-beta2-test";
    pub const DECISION: &str = "user-2026-11-10";
    pub const INDUSTRY_FOCUSES: &[&str] = &["neutral"];
    pub const BETA: bool = false;
    pub const REWARD: &str = "49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1";
    pub const MAX_COST: f64 = 0.025;
}
// Gamma-1: the g12310 checkpoint (user, 2026-12-17). Trained with reward 3.0.0, the 2.0.0 coefficients with the VP
// paid in two parts; its value stays in the full-game coordinate, so the local search admits it under Beta-Plus's
// 2.0.0 reward (scripts/local-game/gamma1/build-gamma1.py). MODEL is the export's ID under that label; the training
// ID is 00c4ab44cd13896b7d79c790f0f3e92d2e4976eeb6c9b3d27f29d081507b4407.
#[cfg(feature = "local-gamma1")]
mod selected {
    pub const BACKEND: &str = "brass-gumbel-is-mcts/gamma1-g12310-v1";
    pub const MODEL: &str = "3a8ca40d9ddb7e64556581a486f914fd4544f07c62954781a64e027d93bf0a5d";
    pub const EXPORT: &str = "ac74a4e8a6e7e75ce33bf991e51d421d4c6daaa94e4cf9f2acca8eb53231d97a";
    pub const CHECKPOINT: &str = "62010412ba2b24f9a6ac10cbd69a425445aef1af209bad69971dcdf36fae5ae1";
    pub const PROFILE: &str = "gamma1-g12310-neutral/1.0.0";
    pub const PROFILE_PREFIX: &str = "gamma1-g12310-";
    pub const SCOPE: &str = "part1-local-gamma1-test";
    pub const DECISION: &str = "user-2026-12-17";
    pub const INDUSTRY_FOCUSES: &[&str] = &["neutral"];
    pub const BETA: bool = false;
    pub const REWARD: &str = "49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1";
    pub const MAX_COST: f64 = 0.025;
}
// Gamma-2: the g11870 checkpoint of the same run (user, 2026-12-17; the default model from 1.4.67). Admitted like
// Gamma-1 (scripts/local-game/gamma2/build-gamma2.py); training ID c30e3cc8dc297b21d9dd3232dbc54c73f88c06d27a1303d3863e116c772730f2.
#[cfg(feature = "local-gamma2")]
mod selected {
    pub const BACKEND: &str = "brass-gumbel-is-mcts/gamma2-g11870-v1";
    pub const MODEL: &str = "144ef8777852ea741f948c31969a323189b5fb95712ecd1db3b7a67f78e03b3c";
    pub const EXPORT: &str = "800b003971eeba0d1d5ea252c371e8cc9f00ead727749a5eb79bb43d3eb914f4";
    pub const CHECKPOINT: &str = "024f02eb71874214e88ab84aeae0bde4cd1990ea8d7d0b0669c533970484d641";
    pub const PROFILE: &str = "gamma2-g11870-neutral/1.0.0";
    pub const PROFILE_PREFIX: &str = "gamma2-g11870-";
    pub const SCOPE: &str = "part1-local-gamma2-test";
    pub const DECISION: &str = "user-2026-12-17";
    pub const INDUSTRY_FOCUSES: &[&str] = &["neutral"];
    pub const BETA: bool = false;
    pub const REWARD: &str = "49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1";
    pub const MAX_COST: f64 = 0.025;
}
// Gamma-3: the g12630 checkpoint of the same run (user, 2026-12-18). Admitted like Gamma-1 and Gamma-2
// (scripts/local-game/gamma3/build-gamma3.py); training ID 6b2b34bc929ecd59ff6039df7ec65a53a18ed177b9d816ab5635723d194ab612.
#[cfg(feature = "local-gamma3")]
mod selected {
    pub const BACKEND: &str = "brass-gumbel-is-mcts/gamma3-g12630-v1";
    pub const MODEL: &str = "686821119b5b3dc16b366c68a3f2f17ee74e3801737597a0930d821543eba6db";
    pub const EXPORT: &str = "fb3bf48bf351cbbb943c972a8f0eaceffd6c7d200fd42ac59af2eda99e239ccf";
    pub const CHECKPOINT: &str = "ae8dba97e4f34c744b5b59111a9ec9a2f43f53bf15fba3da054bfa24828b0569";
    pub const PROFILE: &str = "gamma3-g12630-neutral/1.0.0";
    pub const PROFILE_PREFIX: &str = "gamma3-g12630-";
    pub const SCOPE: &str = "part1-local-gamma3-test";
    pub const DECISION: &str = "user-2026-12-18";
    pub const INDUSTRY_FOCUSES: &[&str] = &["neutral"];
    pub const BETA: bool = false;
    pub const REWARD: &str = "49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1";
    pub const MAX_COST: f64 = 0.025;
}
#[cfg(feature = "local-il")]
mod selected {
    pub const BACKEND: &str = "brass-gumbel-is-mcts/il-v11-2-v1";
    pub const MODEL: &str = "c4cdf78a1b90ae9ade7156878009e34ee355ec71ee67226f3fd8a95d09335a94";
    pub const EXPORT: &str = "a42304fa909cbc833cf258bcbe7d046647a272a6a1424def2e6d968bb079a141";
    pub const CHECKPOINT: &str = "657fe1901ab35d144e5d86e16b42e795d281946829c87bcb8e0245927b70a263";
    pub const PROFILE: &str = "il-v11-2-neutral/1.0.0";
    pub const PROFILE_PREFIX: &str = "il-v11-2-";
    pub const SCOPE: &str = "part1-local-il-test";
    pub const DECISION: &str = "user-2026-11-02";
    pub const INDUSTRY_FOCUSES: &[&str] = &["neutral"];
    // The exact IL outcome-prior export is mechanically admitted, with no
    // learned utility correction or calibration receipt.
    pub const BETA: bool = false;
}
pub const CALIBRATION_REQUEST: &str = "f56bd03a91e661c5be0f941765ec9420c4729ef6caca0f8d294d61b3d3550670";
pub const SOURCE_CHECKPOINT: &str = "e14d5b7a4596944ac7dec1b30c676b52ab79beb7bbf2e55a8b8540cc8a312937";
