//! Perceptual-target encoding using zenjpeg's quality search.
//!
//! The trial closure sets the base JPEG quality, encodes and decodes the
//! Ultra HDR image, and scores the result with the caller's HDR metric.

/// Search configuration for [`search_target`] / [`encode_with_target`].
#[derive(Debug, Clone)]
pub struct TargetOptions {
    /// Lowest quality the search may try (inclusive), 0–100.
    pub min_quality: f32,
    /// Highest quality the search may try (inclusive), 0–100.
    pub max_quality: f32,
    /// Convergence half-width: a trial within `target ± tolerance` stops the loop.
    pub tolerance: f64,
    /// Hard cap on encode→decode→score iterations.
    pub max_encodes: u8,
    /// Optional starting quality (e.g. a zenpredict Zq seed). `None` uses
    /// [`anchor_guess`].
    pub q_start: Option<f32>,
}

impl Default for TargetOptions {
    fn default() -> Self {
        Self {
            min_quality: 1.0,
            max_quality: 100.0,
            tolerance: 0.5,
            max_encodes: 8,
            q_start: None,
        }
    }
}

/// Outcome of [`search_target`]: which quality won, its achieved score, and
/// whether the target band was actually reached.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TargetSearchResult {
    /// The selected quality (lowest quality reaching the target band, or the
    /// closest-scoring quality if the target was unreachable).
    pub quality: f32,
    /// The achieved score at [`Self::quality`].
    pub score: f64,
    /// `true` iff some trial reached `>= target - tolerance`.
    pub converged: bool,
    /// Number of trial encodes performed.
    pub encodes: u8,
}

/// Initial quality estimate for a perceptual target.
#[must_use]
pub fn anchor_guess(target: f64) -> f32 {
    zenjpeg::target_quality::anchor_guess(target)
}

impl TargetOptions {
    fn jpeg_options(&self) -> zenjpeg::target_quality::TargetOptions {
        zenjpeg::target_quality::TargetOptions {
            min_quality: self.min_quality,
            max_quality: self.max_quality,
            tolerance: self.tolerance,
            max_encodes: self.max_encodes,
            q_start: self.q_start,
            quality_step: 1.0,
        }
    }
}

impl TargetSearchResult {
    fn from_jpeg(result: zenjpeg::target_quality::TargetSearchResult) -> Self {
        Self {
            quality: result.quality,
            score: result.score,
            converged: result.converged,
            encodes: result.encodes,
        }
    }
}

/// Pure bracketed secant/bisection search over a monotone score-vs-quality
/// curve. `trial(q)` performs one encode-at-`q` and returns the achieved score
/// (higher score = higher fidelity). Returns the lowest quality whose score
/// reaches `target - tolerance` (the smallest file at the target, by
/// monotonicity), or the closest-scoring quality if the target is unreachable in
/// `[min_quality, max_quality]`.
///
/// The caller supplies the metric through `trial`.
///
/// # Errors
/// Propagates the first error returned by `trial`.
pub fn search_target<E, Err>(
    target: f64,
    options: &TargetOptions,
    trial: E,
) -> Result<TargetSearchResult, Err>
where
    E: FnMut(f32) -> Result<f64, Err>,
{
    zenjpeg::target_quality::search_target(target, &options.jpeg_options(), trial)
        .map(TargetSearchResult::from_jpeg)
}

/// Result of [`encode_with_target`]: the winning encode plus the search outcome.
#[derive(Debug, Clone)]
pub struct TargetedEncode {
    /// The encoded bytes at the selected quality.
    pub data: Vec<u8>,
    /// The search outcome (quality, achieved score, converged, encodes).
    pub search: TargetSearchResult,
}

/// Return the winning encode from the target-quality search.
/// Each trial returns the encoded bytes and their score.
///
/// # Errors
/// Propagates the first error returned by `trial`.
pub fn encode_with_target<E, Err>(
    target: f64,
    options: &TargetOptions,
    trial: E,
) -> Result<TargetedEncode, Err>
where
    E: FnMut(f32) -> Result<(Vec<u8>, f64), Err>,
{
    let result =
        zenjpeg::target_quality::encode_with_target(target, &options.jpeg_options(), trial)?;
    Ok(TargetedEncode {
        data: result.data,
        search: TargetSearchResult::from_jpeg(result.search),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // A synthetic monotone score-vs-quality curve: score(q) = q (identity), so
    // the target IS the quality that hits it.
    #[test]
    fn identity_curve_converges_to_target() {
        let opts = TargetOptions {
            tolerance: 0.5,
            max_encodes: 12,
            ..Default::default()
        };
        let r = search_target(72.0, &opts, |q| Ok::<_, ()>(q as f64)).unwrap();
        assert!(r.converged);
        assert!((r.score - 72.0).abs() <= 0.5, "score {} off band", r.score);
        assert!((r.quality - 72.0).abs() <= 1.0, "quality {}", r.quality);
    }

    // Selection + walk-down: a SATURATED curve (many high qualities all score
    // the same, over target beyond tolerance) must not stop at the high seed —
    // it brackets DOWN and returns a low quality near the saturation knee (the
    // lowest reaching quality = smallest file). Small tolerance so the seed does
    // NOT immediately satisfy.
    #[test]
    fn selects_lowest_reaching_quality() {
        let opts = TargetOptions {
            tolerance: 1.0,
            max_encodes: 24,
            q_start: Some(95.0), // start high, well above the band, force walk-down
            ..Default::default()
        };
        // score(q) = 92 for q>=40 (saturated), else q*2.3. Target 85, band [84,∞):
        // reached for q >= ~36.5. Seed q95 scores 92 (over by 7 > tol) → must walk
        // down past the saturation plateau to the knee, not stop at 95.
        let curve = |q: f32| if q >= 40.0 { 92.0 } else { q as f64 * 2.3 };
        let r = search_target(85.0, &opts, |q| Ok::<_, ()>(curve(q))).unwrap();
        assert!(r.converged, "should reach the band");
        assert!(r.score >= 84.0, "score {} not in band", r.score);
        assert!(
            r.quality < 50.0,
            "did not walk down to the low reaching region from q95 seed: {}",
            r.quality
        );
    }

    // Unreachable target: even at max_quality the score falls short → converged
    // is false and the best (highest) score is reported.
    #[test]
    fn unreachable_target_reports_best_not_converged() {
        let opts = TargetOptions {
            tolerance: 0.5,
            max_encodes: 12,
            ..Default::default()
        };
        // score(q) = q*0.5: max at q100 is 50, target 80 is unreachable.
        let r = search_target(80.0, &opts, |q| Ok::<_, ()>(q as f64 * 0.5)).unwrap();
        assert!(!r.converged);
        assert!(
            (r.quality - 100.0).abs() <= 1.0,
            "should pin at max_quality: {}",
            r.quality
        );
        assert!(r.score <= 50.5 && r.score >= 49.0, "best score {}", r.score);
    }

    // Trivially-reachable target (score always over): converge at the LOWEST
    // quality via downward extrapolation.
    #[test]
    fn always_over_walks_to_min_quality() {
        let opts = TargetOptions {
            min_quality: 5.0,
            tolerance: 0.5,
            max_encodes: 20,
            ..Default::default()
        };
        // score(q) = 95 constant: every q reaches target 60 → lowest = min_quality.
        let r = search_target(60.0, &opts, |_q| Ok::<_, ()>(95.0)).unwrap();
        assert!(r.converged);
        assert!(
            (r.quality - 5.0).abs() <= 1.0,
            "should reach min_quality: {}",
            r.quality
        );
    }

    // The search respects max_encodes (never exceeds the budget).
    #[test]
    fn honors_encode_budget() {
        let opts = TargetOptions {
            tolerance: 0.0, // impossible exact match forces max iterations
            max_encodes: 5,
            ..Default::default()
        };
        let mut calls = 0u32;
        let r = search_target(33.3, &opts, |q| {
            calls += 1;
            Ok::<_, ()>(q as f64)
        })
        .unwrap();
        assert!(calls <= 5, "exceeded encode budget: {calls}");
        assert!(r.encodes <= 5);
    }

    // Error propagation: a failing trial surfaces the error.
    #[test]
    fn propagates_trial_error() {
        let opts = TargetOptions::default();
        let r = search_target(50.0, &opts, |_q| Err::<f64, _>("boom"));
        assert_eq!(r, Err("boom"));
    }

    #[test]
    fn anchor_guess_is_monotone_and_clamped() {
        assert!(anchor_guess(0.0) >= 1.0);
        assert!(anchor_guess(100.0) <= 100.0);
        assert!(anchor_guess(90.0) > anchor_guess(10.0));
    }

    // encode_with_target returns the WINNING iterate's bytes (not a re-encode):
    // each quality's "bytes" are a marker (q as a single byte); the returned
    // data must be the marker for the selected quality.
    #[test]
    fn encode_with_target_returns_winning_bytes() {
        let opts = TargetOptions {
            tolerance: 0.5,
            max_encodes: 12,
            ..Default::default()
        };
        // score(q) = q (identity); target 70 → selected quality ~70.
        let out = encode_with_target(70.0, &opts, |q| {
            let qi = q.round().clamp(0.0, 100.0) as u8;
            Ok::<_, ()>((vec![qi], q as f64))
        })
        .unwrap();
        assert!(out.search.converged);
        assert_eq!(out.data.len(), 1);
        assert_eq!(
            out.data[0],
            out.search.quality.round() as u8,
            "returned bytes are not the selected quality's encode"
        );
        assert!((out.search.quality - 70.0).abs() <= 1.0);
    }

    // encode_with_target propagates a trial error.
    #[test]
    fn encode_with_target_propagates_error() {
        let opts = TargetOptions::default();
        let r = encode_with_target(50.0, &opts, |_q| Err::<(Vec<u8>, f64), _>("enc-fail"));
        assert!(matches!(r, Err("enc-fail")));
    }
}
