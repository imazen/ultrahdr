//! Color space handling: transfer functions, gamut matrices, HDR→SDR tone mapping.
//!
//! Packed pixel format normalization (`RGB10A2`, 16-bit, `RGBF32`, Gray/GrayAlpha,
//! narrow studio range, wide-gamut/ICC) and planar reconstruction (`P010`, NV12,
//! planar YCbCr/RGB) are handled internally via `zenpixels-convert`.
//! This module owns the codec-agnostic, Ultra-HDR-specific color math.

pub mod gamut;
pub mod transfer;

/// The full `color::tonemap` surface (AdaptiveTonemapper, ProfileToneCurve,
/// tonemap_image_to_srgb8, and the zentone curve re-exports). Callers
/// computing the SDR base for a gain map can also drive the splitter
/// directly via [`zentone::LumaGainMapSplitter`] (re-exported at the
/// crate root) with [`zentone::HableFilmic`] or any other
/// [`zentone::LumaToneMap`] implementation.
///
/// Gated behind the `tonemap` feature (default-on); the entire module is
/// zentone-backed so decoder-only consumers (`--no-default-features
/// --features std`) opt out of it along with the transitive zentone dep.
#[cfg(feature = "tonemap")]
pub mod tonemap;

/// BT.2446 Method A tone mapping and content-light measurement from zenpixels-convert.
#[cfg(feature = "tonemap-bt2446a")]
pub mod audited {
    pub use zenpixels::{ContentLightLevel, DiffuseWhite};
    pub use zenpixels_convert::{
        Bt2446A, LightLevelMethod, measure_content_light_level, measure_peak,
    };
}

pub use gamut::*;
pub use transfer::*;

#[cfg(feature = "tonemap")]
pub use tonemap::*;

#[cfg(feature = "tonemap-bt2446a")]
pub use audited::*;

/// **Deprecated** — slated for removal in 0.5.0. Pass-through re-export
/// of `zentone::experimental::{StreamingTonemapConfig, StreamingTonemapper}`;
/// no ultrahdr-core-specific logic here. Import directly from `zentone`.
#[cfg(feature = "tonemap")]
#[doc(hidden)]
pub mod streaming_tonemap {
    pub use zentone::experimental::{StreamingTonemapConfig, StreamingTonemapper};
}
#[cfg(feature = "tonemap")]
#[doc(hidden)]
pub use streaming_tonemap::*;
