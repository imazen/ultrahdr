//! Core types for Ultra HDR encoding/decoding.
//!
//! The pixel container is [`zenpixels::PixelBuf`] (owning) /
//! [`zenpixels::PixelView`] (borrowed). ultrahdr-core used to ship its own
//! `RawImage` / `RawImageRef` / `RawImageRefMut` triplet; those were
//! eliminated so every `zen*` crate speaks the same vocabulary.
//!
//! The gain map byte buffer is [`GainMap`], kept bespoke because its bytes
//! are log2-quantized gain, not color samples with a transfer function.

// Unit tests and Windows ARM expose the inherent f64 method even without
// this crate's std feature; other no_std builds need the extension.
#[cfg(all(
    not(any(feature = "std", test)),
    not(all(target_os = "windows", target_arch = "aarch64"))
))]
use num_traits::Float;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use enough::StopReason;
use thiserror::Error;
use whereat::at;

use crate::limits;

/// Errors that can occur during Ultra HDR operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// Operation was stopped via cooperative cancellation.
    #[error("operation stopped: {0}")]
    Stopped(StopReason),

    /// Image dimensions are invalid (zero or too large).
    #[error("invalid image dimensions: {0}x{1}")]
    InvalidDimensions(u32, u32),

    /// HDR and SDR images have different dimensions.
    #[error("dimension mismatch: HDR is {hdr_w}x{hdr_h}, SDR is {sdr_w}x{sdr_h}")]
    DimensionMismatch {
        /// HDR image width.
        hdr_w: u32,
        /// HDR image height.
        hdr_h: u32,
        /// SDR image width.
        sdr_w: u32,
        /// SDR image height.
        sdr_h: u32,
    },

    /// The pixel format is not supported for this operation.
    #[error("unsupported pixel format: {0:?}")]
    UnsupportedFormat(PixelFormat),

    /// A required input (HDR image, SDR image, etc.) was not provided.
    #[error("missing required input: {0}")]
    MissingInput(&'static str),

    /// Gain map metadata is invalid or malformed.
    #[error("invalid metadata: {0}")]
    InvalidMetadata(String),

    /// The input is not an Ultra HDR image.
    #[error("not an Ultra HDR image")]
    NotUltraHdr,

    /// XMP metadata parsing failed.
    #[error("XMP parsing error: {0}")]
    XmpParse(String),

    /// ISO 21496-1 metadata parsing failed.
    #[error("ISO 21496-1 parsing error: {0}")]
    IsoParse(String),

    /// Multi-Picture Format parsing failed.
    #[error("MPF parsing error: {0}")]
    MpfParse(String),

    /// Input exceeds safety limits.
    #[error("input exceeds safety limit: {0}")]
    LimitExceeded(String),

    /// Pixel data is invalid or corrupted.
    #[error("invalid pixel data: {0}")]
    InvalidPixelData(String),

    /// Allocation failed.
    #[error("allocation failed: requested {0} bytes")]
    AllocationFailed(usize),

    /// JPEG encoding failed.
    #[error("JPEG encoding error: {0}")]
    JpegEncode(String),

    /// JPEG decoding failed.
    #[error("JPEG decoding error: {0}")]
    JpegDecode(String),

    /// General encoding error.
    #[error("encoding error: {0}")]
    EncodeError(String),

    /// General decoding error.
    #[error("decoding error: {0}")]
    DecodeError(String),
}

/// Result type for Ultra HDR operations.
///
/// The error carries a [`whereat::At`] origin trace for server-side
/// diagnostics. Foreign `?` sites that yield a bare [`enum@Error`] are auto-bridged
/// by whereat's blanket `From<Error> for At<Error>`; explicit `at!()` at the
/// literal `Err(Error::…)` origins captures the precise call site.
pub type Result<T> = core::result::Result<T, whereat::At<Error>>;

impl From<StopReason> for Error {
    fn from(reason: StopReason) -> Self {
        Error::Stopped(reason)
    }
}

impl<E: core::fmt::Display> From<zenpixels::At<E>> for Error {
    fn from(err: zenpixels::At<E>) -> Self {
        Error::InvalidPixelData(alloc::string::ToString::to_string(&err))
    }
}

/// Color primaries for raw images.
pub use zenpixels::Primaries as ColorPrimaries;
/// Electro-optical transfer function.
pub use zenpixels::Transfer as TransferFunction;

/// Physical sample layout. The gain-map kernels accept a subset of these layouts.
pub use zenpixels::SampleLayout as PixelFormat;

/// Owning pixel container.
pub use zenpixels::PixelBuf as PixelBuffer;
/// Borrowed pixel view.
pub use zenpixels::PixelView as PixelSlice;
/// Mutably borrowed pixel view.
pub use zenpixels::PixelViewMut as PixelSliceMut;

use zenpixels::{AlphaMode, ColorSpace, SignalRange};

/// Build a pixel specification for the given layout, primaries and transfer.
pub fn descriptor_for(
    format: PixelFormat,
    primaries: ColorPrimaries,
    transfer: TransferFunction,
) -> zenpixels::PixelFormat {
    let alpha = if format.order().has_padding_slot() {
        AlphaMode::Undefined
    } else if format.order().has_alpha_slot() {
        AlphaMode::Straight
    } else {
        AlphaMode::None
    };
    let color = if format.order().is_gray_family() {
        ColorSpace::gray(transfer, SignalRange::Full, alpha, None)
    } else {
        ColorSpace::rgb(primaries, transfer, SignalRange::Full, alpha, None)
    };
    zenpixels::PixelFormat::new_const(format, color)
}

pub(crate) fn pixel_primaries(spec: &zenpixels::PixelFormat) -> ColorPrimaries {
    spec.primaries().unwrap_or(ColorPrimaries::Bt709)
}

pub(crate) fn pixel_transfer(spec: &zenpixels::PixelFormat) -> TransferFunction {
    spec.transfer().unwrap_or(TransferFunction::Unknown)
}

/// Controls which metadata format(s) to embed in Ultra HDR output.
///
/// For maximum cross-platform compatibility, use [`Both`](Self::Both) (the default).
/// XMP is universally supported; ISO 21496-1 binary is preferred by Android 15+
/// and iOS 18+ when present.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum GainMapEncodingFormat {
    /// XMP only (`hdrgm:` namespace in APP1). Universally supported.
    Xmp,
    /// ISO 21496-1 binary only (APP2 with `urn:iso:std:iso:ts:21496:-1`).
    /// Newer apps prefer this when present. Some older tools may not read it.
    Iso21496,
    /// Both XMP and ISO 21496-1 binary. Maximum compatibility.
    /// XMP goes in the gain map JPEG's APP1; ISO binary goes in APP2.
    /// Cost: ~60 bytes extra for the ISO binary block.
    #[default]
    Both,
}

/// Wire format variant for ISO 21496-1 gain map metadata serialization.
///
/// Re-exported from [`zenmeta::gainmap::Iso21496Format`].
pub use zenmeta::gainmap::Iso21496Format;

// ============================================================================
// ultrahdr-core-specific validators
// ============================================================================

/// Validate image dimensions against ultrahdr-core's stricter caps.
///
/// `PixelBuffer::new` only checks for arithmetic overflow. ultrahdr-core
/// additionally rejects dimensions above [`limits::MAX_IMAGE_DIMENSION`] and
/// total pixel counts above [`limits::MAX_TOTAL_PIXELS`] to bound the work
/// the gain map / tone mapping kernels are willing to do.
pub fn validate_ultrahdr_dimensions(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(at!(Error::InvalidDimensions(width, height)));
    }

    if width > limits::MAX_IMAGE_DIMENSION || height > limits::MAX_IMAGE_DIMENSION {
        return Err(at!(Error::LimitExceeded(format!(
            "dimension {} exceeds maximum {}",
            width.max(height),
            limits::MAX_IMAGE_DIMENSION
        ))));
    }

    let total_pixels = width as u64 * height as u64;
    if total_pixels > limits::MAX_TOTAL_PIXELS {
        return Err(at!(Error::LimitExceeded(format!(
            "total pixels {} exceeds maximum {}",
            total_pixels,
            limits::MAX_TOTAL_PIXELS
        ))));
    }

    Ok(())
}

/// Reject pixel layouts the kernels and internal converter do not accept.
///
/// Accepts packed RGB-family (`RGB`, `BGR`, `RGBA`, `BGRA`, `RGBX`, `BGRX`)
/// and Gray-family (`Gray`, `GrayAlpha`) layouts in `u8`, `u16` (including
/// `U10_LSB`, `U12_LSB`, `P010`, and `RGB565`), `RGB10A2`, and `f32`. With the
/// `f16` feature, `f16` layouts (`RgbaF16`, `RgbF16`, `GrayF16`, `GrayAF16`)
/// are also accepted; without it they are rejected with
/// [`Error::UnsupportedFormat`] (a loud error — never a silent
/// decode-to-black). Non-RGB/Gray layouts (such as `CMYK`, `Oklab`, `XYZ`) are
/// always rejected.
pub fn require_supported_format(format: PixelFormat) -> Result<()> {
    if crate::convert::is_supported_layout(format) {
        Ok(())
    } else {
        Err(at!(Error::UnsupportedFormat(format)))
    }
}

/// Validate a [`PixelBuffer`] against ultrahdr-core's dimension caps,
/// supported layouts, and explicit color-space requirements. Used at public
/// entry points.
pub fn validate_ultrahdr_image(buffer: &PixelBuffer) -> Result<()> {
    validate_ultrahdr_dimensions(buffer.width(), buffer.height())?;
    require_supported_spec(buffer.format())
}

/// Validate a [`PixelSlice`] against ultrahdr-core's dimension caps,
/// supported layouts, and explicit color-space requirements.
pub fn validate_ultrahdr_slice(slice: &PixelSlice<'_>) -> Result<()> {
    validate_ultrahdr_dimensions(slice.width(), slice.height())?;
    require_supported_spec(slice.format())
}

fn require_supported_spec(spec: &zenpixels::PixelFormat) -> Result<()> {
    require_supported_format(spec.layout())?;
    crate::convert::validate_color_spec(spec)
}

/// Allocate a [`PixelBuffer`] for ultrahdr-core's kernels.
///
/// Convenience over [`PixelBuffer::new`] that also enforces the stricter
/// ultrahdr-core dimension caps. The descriptor is built from `format`,
/// `primaries`, and `transfer`.
pub fn new_pixel_buffer(
    width: u32,
    height: u32,
    format: PixelFormat,
    primaries: ColorPrimaries,
    transfer: TransferFunction,
) -> Result<PixelBuffer> {
    validate_ultrahdr_dimensions(width, height)?;
    require_supported_format(format)?;
    let desc = descriptor_for(format, primaries, transfer);
    let buf = PixelBuffer::new(width, height, desc)
        .map_err(|e| at!(Error::AllocationFailed(error_size_hint(&e))))?;
    Ok(buf)
}

/// Deep-copy a [`PixelBuffer`] into tightly packed storage with the same image
/// specification and provenance.
///
/// # Panics
///
/// Panics if the pixel copy cannot be allocated.
pub fn clone_pixel_buffer(src: &PixelBuffer) -> PixelBuffer {
    src.as_view()
        .to_tight_buf()
        .expect("full-image pixel clone allocation")
        .with_origin(src.origin().clone())
}

/// Wrap an existing `Vec<u8>` as a [`PixelBuffer`], validating ultrahdr-core's
/// dimension caps and format subset.
pub fn pixel_buffer_from_vec(
    data: Vec<u8>,
    width: u32,
    height: u32,
    format: PixelFormat,
    primaries: ColorPrimaries,
    transfer: TransferFunction,
) -> Result<PixelBuffer> {
    validate_ultrahdr_dimensions(width, height)?;
    require_supported_format(format)?;
    let desc = descriptor_for(format, primaries, transfer);
    PixelBuffer::from_bytes(data, width, height, desc).map_err(|e| at!(Error::from(e)))
}

/// Convert a multi-plane image ([`zenpixels::PlanarView`]) — such as 10-bit
/// `P010` (PQ or HLG), NV12, YCbCr 4:2:0/4:2:2/4:4:4, planar RGB, or
/// monochrome — into a linear-light `RGBAF32` [`PixelBuffer`] anchored at
/// ITU-R BT.2408 diffuse white (`203 cd/m²`, `1.0` = SDR white).
///
/// Honors declared color primaries, transfer function, full/narrow signal
/// range, YCbCr matrix coefficients, and chroma siting. Refuses untagged
/// views, unknown primaries, unknown transfer functions, and unspecified
/// YCbCr matrices rather than silently assuming color semantics.
pub fn pixel_buffer_from_planar(planar: &zenpixels::PlanarView<'_>) -> Result<PixelBuffer> {
    pixel_buffer_from_planar_with_stop(planar, enough::Unstoppable)
}

/// [`pixel_buffer_from_planar`] with cooperative cancellation.
pub fn pixel_buffer_from_planar_with_stop(
    planar: &zenpixels::PlanarView<'_>,
    stop: impl enough::Stop,
) -> Result<PixelBuffer> {
    crate::convert::pixel_buffer_from_planar_with_stop(planar, stop)
}

fn error_size_hint<E>(_: &E) -> usize {
    0
}

/// A gain map image (8-bit grayscale or per-channel).
///
/// Kept bespoke: gain map bytes are log2-quantized gain, not color samples,
/// so a [`PixelBuffer`] descriptor would misrepresent them.
#[derive(Debug, Clone)]
pub struct GainMap {
    /// Width of the gain map (may be smaller than base image).
    pub width: u32,
    /// Height of the gain map.
    pub height: u32,
    /// Number of channels (1 for luminance-only, 3 for per-channel RGB).
    pub channels: u8,
    /// Pixel data (u8 values 0-255).
    pub data: Vec<u8>,
}

impl GainMap {
    /// Validate a [`GainMap`]'s field invariants.
    ///
    /// Constructors ([`GainMap::new`], [`GainMap::new_multichannel`])
    /// preserve these invariants, but the fields are `pub` for serde /
    /// codec interop, so a struct-literal `GainMap { ... }` can produce
    /// values that violate them. Every consumer that derefs `data`
    /// based on `width`/`height`/`channels` must call this first.
    ///
    /// Rejects:
    /// * `width == 0` / `height == 0` (every sampler does
    ///   `width - 1` arithmetic that would underflow);
    /// * `width` / `height` above [`limits::MAX_IMAGE_DIMENSION`];
    /// * `channels` outside `{1, 3}`;
    /// * `data.len() < width * height * channels`.
    pub fn validate(&self) -> Result<()> {
        validate_ultrahdr_dimensions(self.width, self.height)?;
        if self.channels != 1 && self.channels != 3 {
            return Err(at!(Error::InvalidPixelData(alloc::format!(
                "gainmap.channels must be 1 or 3, got {}",
                self.channels
            ))));
        }
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|p| p.checked_mul(self.channels as usize))
            .ok_or_else(|| {
                at!(Error::LimitExceeded(alloc::string::ToString::to_string(
                    &"gainmap dimensions overflow usize",
                )))
            })?;
        if self.data.len() < expected {
            return Err(at!(Error::InvalidPixelData(alloc::format!(
                "gainmap data buffer too small: {} < {}",
                self.data.len(),
                expected
            ))));
        }
        Ok(())
    }

    /// Create a new single-channel gain map.
    pub fn new(width: u32, height: u32) -> Result<Self> {
        validate_ultrahdr_dimensions(width, height)?;

        let size = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| at!(Error::LimitExceeded("gain map size overflow".into())))?;

        Ok(Self {
            width,
            height,
            channels: 1,
            data: alloc::vec![0u8; size],
        })
    }

    /// Create a new multi-channel (RGB) gain map.
    pub fn new_multichannel(width: u32, height: u32) -> Result<Self> {
        validate_ultrahdr_dimensions(width, height)?;

        let size = (width as usize)
            .checked_mul(height as usize)
            .and_then(|s| s.checked_mul(3))
            .ok_or_else(|| at!(Error::LimitExceeded("gain map size overflow".into())))?;

        Ok(Self {
            width,
            height,
            channels: 3,
            data: alloc::vec![0u8; size],
        })
    }
}

/// ISO 21496-1 gain map metadata.
///
/// Canonical [`zenpixels::GainMapMetadata`] type. All gains and headroom values
/// are stored as exact rationals in the **log2 domain** matching ISO 21496-1.
pub type GainMapMetadata = zenpixels::GainMapMetadata;

/// The display boost for a full reconstruction at the gain map's encoded
/// maximum — the `GainMapRender::ReconstructHdr { target_headroom: None }`
/// semantics: the alternate image's linear headroom, clamped to ≥ 1.0.
#[must_use]
pub fn full_reconstruction_boost(params: &GainMapMetadata) -> f32 {
    let stops = params.alternate_hdr_headroom().to_f64();
    let boost = (if stops <= 0.0 {
        1.0
    } else {
        2.0_f64.powf(stops)
    }) as f32;
    if boost > 1.0 { boost } else { 1.0 }
}

/// Per-channel gain map parameters.
///
/// Re-exported from [`zenpixels::GainMapComponent`].
pub use zenpixels::GainMapComponent as GainMapChannel;

/// Reject gain map metadata whose magnitude would push f32 math to
/// `±inf` / `NaN`.
pub fn validate_gainmap_magnitude(metadata: &GainMapMetadata) -> Result<()> {
    let base_hdr_headroom = metadata.base_hdr_headroom().to_f64();
    let alternate_hdr_headroom = metadata.alternate_hdr_headroom().to_f64();
    if !alternate_hdr_headroom.is_finite() || !base_hdr_headroom.is_finite() {
        return Err(at!(Error::InvalidMetadata(
            "hdr headroom must be finite".into()
        )));
    }
    if alternate_hdr_headroom.abs() > limits::MAX_HEADROOM_MAGNITUDE
        || base_hdr_headroom.abs() > limits::MAX_HEADROOM_MAGNITUDE
    {
        return Err(at!(Error::InvalidMetadata(alloc::format!(
            "hdr headroom magnitude exceeds {} (log2 domain)",
            limits::MAX_HEADROOM_MAGNITUDE
        ))));
    }
    for i in 0..3 {
        let ch = metadata.channel(i);
        let min = ch.min_gain_stops().to_f64();
        let max = ch.max_gain_stops().to_f64();
        let gamma = ch.gamma().to_f64();
        let base_offset = ch.base_offset().to_f64();
        let alternate_offset = ch.alternate_offset().to_f64();
        if !min.is_finite()
            || !max.is_finite()
            || !gamma.is_finite()
            || !base_offset.is_finite()
            || !alternate_offset.is_finite()
        {
            return Err(at!(Error::InvalidMetadata(alloc::format!(
                "channel {i} contains non-finite values"
            ))));
        }
        if min.abs() > limits::MAX_LOG_GAIN_MAGNITUDE || max.abs() > limits::MAX_LOG_GAIN_MAGNITUDE
        {
            return Err(at!(Error::InvalidMetadata(alloc::format!(
                "channel {} min/max magnitude exceeds {} (log2 domain)",
                i,
                limits::MAX_LOG_GAIN_MAGNITUDE
            ))));
        }
        if base_offset.abs() > limits::MAX_OFFSET_MAGNITUDE
            || alternate_offset.abs() > limits::MAX_OFFSET_MAGNITUDE
        {
            return Err(at!(Error::InvalidMetadata(alloc::format!(
                "channel {} offset magnitude exceeds {} (linear domain)",
                i,
                limits::MAX_OFFSET_MAGNITUDE
            ))));
        }
        if !(limits::MIN_GAMMA..=limits::MAX_GAMMA).contains(&gamma) {
            return Err(at!(Error::InvalidMetadata(alloc::format!(
                "channel {} gamma must be within [{}, {}]",
                i,
                limits::MIN_GAMMA,
                limits::MAX_GAMMA
            ))));
        }
    }
    Ok(())
}

/// Validate gain map metadata with ultrahdr-core's stricter checks.
pub fn validate_gainmap_metadata(metadata: &GainMapMetadata) -> Result<()> {
    if !metadata.is_valid() {
        return Err(at!(Error::InvalidMetadata(
            "invalid gain map metadata".into()
        )));
    }
    let base_hdr_headroom = metadata.base_hdr_headroom().to_f64();
    let alternate_hdr_headroom = metadata.alternate_hdr_headroom().to_f64();
    if alternate_hdr_headroom < 0.0 {
        return Err(at!(Error::InvalidMetadata(
            "alternate_hdr_headroom must be >= 0.0 (log2 domain)".into(),
        )));
    }
    if alternate_hdr_headroom.abs() > limits::MAX_HEADROOM_MAGNITUDE
        || base_hdr_headroom.abs() > limits::MAX_HEADROOM_MAGNITUDE
    {
        return Err(at!(Error::InvalidMetadata(alloc::format!(
            "hdr headroom magnitude exceeds {} (log2 domain)",
            limits::MAX_HEADROOM_MAGNITUDE
        ))));
    }
    for i in 0..3 {
        let ch = metadata.channel(i);
        let min = ch.min_gain_stops().to_f64();
        let max = ch.max_gain_stops().to_f64();
        let gamma = ch.gamma().to_f64();
        let base_offset = ch.base_offset().to_f64();
        let alternate_offset = ch.alternate_offset().to_f64();
        if min.abs() > limits::MAX_LOG_GAIN_MAGNITUDE || max.abs() > limits::MAX_LOG_GAIN_MAGNITUDE
        {
            return Err(at!(Error::InvalidMetadata(alloc::format!(
                "channel {} min/max magnitude exceeds {} (log2 domain)",
                i,
                limits::MAX_LOG_GAIN_MAGNITUDE
            ))));
        }
        if base_offset.abs() > limits::MAX_OFFSET_MAGNITUDE
            || alternate_offset.abs() > limits::MAX_OFFSET_MAGNITUDE
        {
            return Err(at!(Error::InvalidMetadata(alloc::format!(
                "channel {} offset magnitude exceeds {} (linear domain)",
                i,
                limits::MAX_OFFSET_MAGNITUDE
            ))));
        }
        if !(limits::MIN_GAMMA..=limits::MAX_GAMMA).contains(&gamma) {
            return Err(at!(Error::InvalidMetadata(alloc::format!(
                "channel {} gamma must be within [{}, {}]",
                i,
                limits::MIN_GAMMA,
                limits::MAX_GAMMA
            ))));
        }
    }
    Ok(())
}

/// Signed fraction for ISO 21496-1 metadata encoding.
///
/// Re-exported from [`zenmeta::gainmap::Fraction`].
pub type Fraction = zenmeta::gainmap::Fraction;

/// Unsigned fraction for ISO 21496-1 metadata encoding.
///
/// Re-exported from [`zenmeta::gainmap::UFraction`].
pub type UnsignedFraction = zenmeta::gainmap::UFraction;

/// Construct a [`GainMapMetadata`] from per-channel flat arrays.
#[allow(clippy::too_many_arguments)]
pub(crate) fn metadata_from_arrays(
    min: [f64; 3],
    max: [f64; 3],
    gamma: [f64; 3],
    base_offset: [f64; 3],
    alt_offset: [f64; 3],
    base_hdr_headroom: f64,
    alt_hdr_headroom: f64,
    use_base_cs: bool,
    backward: bool,
) -> GainMapMetadata {
    let sf = |v: f64| {
        let f = zenmeta::gainmap::Fraction::from_f64_cf(v);
        zenpixels::SignedFraction::try_new(f.numerator, f.denominator)
            .unwrap_or(zenpixels::SignedFraction::ZERO)
    };
    let uf = |v: f64| {
        let u = zenmeta::gainmap::UFraction::from_f64_cf(v.max(0.0));
        zenpixels::UnsignedFraction::try_new(u.numerator, u.denominator)
            .unwrap_or(zenpixels::UnsignedFraction::ZERO)
    };
    let comp = |i: usize| {
        let lo = sf(min[i]);
        let hi = sf(max[i]);
        let (lo, hi) = if lo.cmp_rational(hi).is_gt() {
            (lo, lo)
        } else {
            (lo, hi)
        };
        let g = uf(gamma[i]);
        let g = if g.numerator == 0 {
            zenpixels::UnsignedFraction::ONE
        } else {
            g
        };
        zenpixels::GainMapComponent::new(lo, hi, g, sf(base_offset[i]), sf(alt_offset[i]))
            .expect("clamped GainMapComponent is valid")
    };
    let c0 = comp(0);
    let c1 = comp(1);
    let c2 = comp(2);
    let channels = if c0 == c1 && c1 == c2 {
        zenpixels::GainMapChannels::Shared(c0)
    } else {
        zenpixels::GainMapChannels::PerChannel([c0, c1, c2])
    };
    let space = if use_base_cs {
        zenpixels::GainMapColorSpace::Base
    } else {
        zenpixels::GainMapColorSpace::Alternate
    };
    let meta = GainMapMetadata::new(channels, uf(base_hdr_headroom), uf(alt_hdr_headroom), space)
        .expect("GainMapMetadata::new from valid channels");
    if backward {
        meta.clone().with_backward_direction(true).unwrap_or(meta)
    } else {
        meta
    }
}

/// Reference display luminance values (in nits).
pub mod luminance {
    /// SDR reference white (diffuse white)
    pub const SDR_WHITE_NITS: f32 = 203.0;

    /// HLG reference white (75% signal level)
    pub const HLG_WHITE_NITS: f32 = 1000.0;

    /// PQ peak luminance
    pub const PQ_PEAK_NITS: f32 = 10000.0;

    /// PQ reference white (58% signal level, ~203 nits)
    pub const PQ_WHITE_NITS: f32 = 203.0;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to construct GainMapMetadata from per-channel arrays.
    #[allow(clippy::too_many_arguments)]
    fn make_metadata(
        min: [f64; 3],
        max: [f64; 3],
        gamma: [f64; 3],
        base_offset: [f64; 3],
        alt_offset: [f64; 3],
        base_hdr_headroom: f64,
        alt_hdr_headroom: f64,
        use_base_cs: bool,
        backward: bool,
    ) -> GainMapMetadata {
        metadata_from_arrays(
            min,
            max,
            gamma,
            base_offset,
            alt_offset,
            base_hdr_headroom,
            alt_hdr_headroom,
            use_base_cs,
            backward,
        )
    }

    #[test]
    fn test_error_from_stop_reason() {
        let err: Error = StopReason::Cancelled.into();
        assert!(matches!(err, Error::Stopped(StopReason::Cancelled)));
    }

    #[test]
    fn test_dimension_limits() {
        assert!(validate_ultrahdr_dimensions(1920, 1080).is_ok());
        assert!(validate_ultrahdr_dimensions(0, 100).is_err());
        assert!(validate_ultrahdr_dimensions(100, 0).is_err());
        assert!(validate_ultrahdr_dimensions(100_000, 100).is_err());
    }

    #[test]
    fn test_new_pixel_buffer_validates() {
        let buf = new_pixel_buffer(
            16,
            16,
            PixelFormat::RGBA8,
            ColorPrimaries::Bt709,
            TransferFunction::Srgb,
        )
        .unwrap();
        assert_eq!(buf.width(), 16);
        assert_eq!(buf.height(), 16);
        assert_eq!(buf.format().layout(), PixelFormat::RGBA8);
        assert_eq!(pixel_primaries(buf.format()), ColorPrimaries::Bt709);

        // Reject zero dimensions.
        assert!(
            new_pixel_buffer(
                0,
                16,
                PixelFormat::RGBA8,
                ColorPrimaries::Bt709,
                TransferFunction::Srgb
            )
            .is_err()
        );

        // Reject unsupported formats.
        let err = new_pixel_buffer(
            16,
            16,
            PixelFormat::CMYK8,
            ColorPrimaries::Bt709,
            TransferFunction::Srgb,
        )
        .unwrap_err();
        assert!(matches!(err.error(), Error::UnsupportedFormat(_)));
    }

    /// Zero-corruption guarantee: without the `f16` feature, f16 input formats
    /// are loudly rejected with [`Error::UnsupportedFormat`] — never silently
    /// decoded to black (which the `_ => [0, 0, 0]` read fallback would do if
    /// they slipped past validation).
    #[cfg(not(feature = "f16"))]
    #[test]
    fn test_f16_formats_rejected_without_feature() {
        let err = require_supported_format(PixelFormat::RGBAF16).unwrap_err();
        assert!(matches!(err.error(), Error::UnsupportedFormat(_)));
        let err = require_supported_format(PixelFormat::RGBF16).unwrap_err();
        assert!(matches!(err.error(), Error::UnsupportedFormat(_)));
        // Control: always-supported formats still pass.
        assert!(require_supported_format(PixelFormat::RGBA8).is_ok());
    }

    /// With the `f16` feature, f16 input formats are accepted by the kernels.
    #[cfg(feature = "f16")]
    #[test]
    fn test_f16_formats_accepted_with_feature() {
        assert!(require_supported_format(PixelFormat::RGBAF16).is_ok());
        assert!(require_supported_format(PixelFormat::RGBF16).is_ok());
    }

    #[test]
    fn test_gain_map_metadata_validation() {
        let metadata = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
        assert!(metadata.is_valid());
        assert!(validate_gainmap_metadata(&metadata).is_ok());

        assert!(zenpixels::SignedFraction::from_f32_approx(f32::NAN).is_none());
        assert!(zenpixels::UnsignedFraction::from_f32_approx(f32::NAN).is_none());
        assert!(zenpixels::UnsignedFraction::from_f32_approx(f32::INFINITY).is_none());
    }

    #[test]
    fn test_validate_rejects_min_gt_max_boost() {
        assert!(
            zenpixels::GainMapComponent::new(
                zenpixels::SignedFraction::from_int(5),
                zenpixels::SignedFraction::from_int(2),
                zenpixels::UnsignedFraction::ONE,
                zenpixels::SignedFraction::ONE_64TH,
                zenpixels::SignedFraction::ONE_64TH,
            )
            .is_none(),
            "min > max must be rejected at construction"
        );
    }

    #[test]
    fn test_validate_rejects_negative_gamma() {
        assert!(
            zenpixels::UnsignedFraction::from_f32_approx(-1.0).is_none(),
            "negative gamma must be rejected at construction"
        );
        assert!(
            zenpixels::GainMapComponent::new(
                zenpixels::SignedFraction::ZERO,
                zenpixels::SignedFraction::from_int(2),
                zenpixels::UnsignedFraction::ZERO,
                zenpixels::SignedFraction::ONE_64TH,
                zenpixels::SignedFraction::ONE_64TH,
            )
            .is_none(),
            "zero gamma must be rejected at construction"
        );
    }

    #[test]
    fn test_validate_rejects_negative_headroom() {
        assert!(
            zenpixels::UnsignedFraction::from_f32_approx(-0.5).is_none(),
            "negative alternate_hdr_headroom must be rejected at construction"
        );
    }

    #[test]
    fn test_validate_rejects_nan_infinity() {
        let base = make_metadata(
            [0.0; 3],
            [2.0; 3],
            [1.0; 3],
            [1.0 / 64.0; 3],
            [1.0 / 64.0; 3],
            0.0,
            2.0,
            true,
            false,
        );
        assert!(base.is_valid());
        assert!(zenpixels::SignedFraction::from_f32_approx(f32::NAN).is_none());
        assert!(zenpixels::SignedFraction::from_f32_approx(f32::INFINITY).is_none());
        assert!(zenpixels::SignedFraction::from_f32_approx(f32::NEG_INFINITY).is_none());
        assert!(zenpixels::UnsignedFraction::from_f32_approx(f32::NAN).is_none());
        assert!(zenpixels::UnsignedFraction::from_f32_approx(f32::INFINITY).is_none());
    }

    #[test]
    fn test_fraction_roundtrip() {
        let values = [0.0, 1.0, -1.0, 0.5, 3.5, -2.5];
        for &v in &values {
            let f = Fraction::from_f64_cf(v);
            let roundtrip = f.to_f64();
            assert!(
                (roundtrip - v).abs() < 0.000001,
                "roundtrip failed for {}: got {}",
                v,
                roundtrip
            );
        }
    }

    #[test]
    fn test_iso21496_format_identity() {
        assert_eq!(
            Iso21496Format::AvifTmap,
            zenmeta::gainmap::Iso21496Format::AvifTmap
        );
        assert_eq!(
            Iso21496Format::JxlJhgm,
            zenmeta::gainmap::Iso21496Format::JxlJhgm
        );
        assert_eq!(
            Iso21496Format::JpegApp2BodyWithUrn,
            zenmeta::gainmap::Iso21496Format::JpegApp2BodyWithUrn
        );
    }

    #[test]
    fn iso21496_roundtrip_preserves_metadata() {
        let original = make_metadata(
            [0.5, 0.25, 1.0],
            [4.0, 8.0, 2.0],
            [1.0, 0.75, 1.5],
            [1.0 / 64.0, 1.0 / 32.0, 1.0 / 128.0],
            [1.0 / 64.0; 3],
            1.0,
            8.0,
            true,
            false,
        );

        let bytes =
            zenmeta::gainmap::serialize_iso21496_metadata(&original, Iso21496Format::AvifTmap)
                .unwrap();
        let parsed = zenmeta::gainmap::parse_iso21496_metadata(&bytes, Iso21496Format::AvifTmap)
            .expect("ISO parse failed");

        for ch in 0..3 {
            assert!(
                (original.channel(ch).max_gain_stops().to_f64()
                    - parsed.channel(ch).max_gain_stops().to_f64())
                .abs()
                    < 1e-3
            );
            assert!(
                (original.channel(ch).gamma().to_f64() - parsed.channel(ch).gamma().to_f64()).abs()
                    < 1e-4
            );
        }
        assert!(
            (original.alternate_hdr_headroom().to_f64() - parsed.alternate_hdr_headroom().to_f64())
                .abs()
                < 1e-3
        );
    }

    // Regression: large finite metadata values used to cast `f64 * ln2` to
    // `f32 +inf`, propagating `+inf` into LinearFloat / LinearF16 output
    // (security audit 2026-05-06, finding C1).
    #[test]
    fn validate_gainmap_magnitude_rejects_huge_finite_min_max() {
        let ch = zenpixels::GainMapComponent::new(
            zenpixels::SignedFraction::from_int(10_000),
            zenpixels::SignedFraction::from_int(10_000),
            zenpixels::UnsignedFraction::ONE,
            zenpixels::SignedFraction::ZERO,
            zenpixels::SignedFraction::ZERO,
        )
        .unwrap();
        let metadata = GainMapMetadata::new(
            zenpixels::GainMapChannels::Shared(ch),
            zenpixels::UnsignedFraction::ZERO,
            zenpixels::UnsignedFraction::from_uint(2),
            zenpixels::GainMapColorSpace::Base,
        )
        .unwrap();
        let err = validate_gainmap_magnitude(&metadata).unwrap_err();
        let msg = alloc::string::ToString::to_string(&err);
        assert!(
            msg.contains("magnitude") && msg.contains("log2"),
            "expected magnitude/log2 message: {msg}"
        );
    }

    #[test]
    fn validate_gainmap_magnitude_rejects_huge_headroom() {
        let ch = zenpixels::GainMapComponent::new(
            zenpixels::SignedFraction::ZERO,
            zenpixels::SignedFraction::from_int(2),
            zenpixels::UnsignedFraction::ONE,
            zenpixels::SignedFraction::ZERO,
            zenpixels::SignedFraction::ZERO,
        )
        .unwrap();
        let metadata = GainMapMetadata::new(
            zenpixels::GainMapChannels::Shared(ch),
            zenpixels::UnsignedFraction::ZERO,
            zenpixels::UnsignedFraction::from_uint(10_000),
            zenpixels::GainMapColorSpace::Base,
        )
        .unwrap();
        assert!(validate_gainmap_magnitude(&metadata).is_err());
    }

    #[test]
    fn validate_gainmap_magnitude_rejects_huge_offsets() {
        let metadata = make_metadata(
            [0.0; 3], [2.0; 3], [1.0; 3],
            [100.0; 3], // base_offset way past MAX_OFFSET_MAGNITUDE
            [0.0; 3], 0.0, 2.0, true, false,
        );
        assert!(validate_gainmap_magnitude(&metadata).is_err());

        let metadata = make_metadata(
            [0.0; 3], [2.0; 3], [1.0; 3], [0.0; 3],
            [100.0; 3], // alternate_offset way past MAX_OFFSET_MAGNITUDE
            0.0, 2.0, true, false,
        );
        assert!(validate_gainmap_magnitude(&metadata).is_err());
    }

    #[test]
    fn validate_gainmap_magnitude_rejects_extreme_gamma() {
        let metadata = make_metadata(
            [0.0; 3],
            [2.0; 3],
            [1000.0, 1.0, 1.0], // gamma > MAX_GAMMA
            [0.0; 3],
            [0.0; 3],
            0.0,
            2.0,
            true,
            false,
        );
        assert!(validate_gainmap_magnitude(&metadata).is_err());
    }

    #[test]
    fn validate_gainmap_magnitude_accepts_realistic_values() {
        let metadata = make_metadata(
            [-2.0, -2.0, -2.0],
            [3.0, 3.0, 3.0],
            [1.0, 1.0, 1.0],
            [1.0 / 64.0; 3],
            [1.0 / 64.0; 3],
            0.0,
            3.0,
            true,
            false,
        );
        assert!(validate_gainmap_magnitude(&metadata).is_ok());
    }

    // Regression: zero-dim GainMap used to underflow `width - 1` in every
    // sampler (security audit 2026-05-06, finding C2).
    #[test]
    fn gainmap_validate_rejects_zero_dim() {
        let gm = GainMap {
            width: 0,
            height: 4,
            channels: 1,
            data: alloc::vec![0u8; 0],
        };
        assert!(gm.validate().is_err());

        let gm = GainMap {
            width: 4,
            height: 0,
            channels: 1,
            data: alloc::vec![0u8; 0],
        };
        assert!(gm.validate().is_err());
    }

    #[test]
    fn gainmap_validate_rejects_bad_channels() {
        for c in [0u8, 2, 4, 255] {
            let gm = GainMap {
                width: 2,
                height: 2,
                channels: c,
                data: alloc::vec![0u8; 16],
            };
            assert!(gm.validate().is_err(), "channels={c} should be rejected");
        }
    }

    #[test]
    fn gainmap_validate_rejects_short_data_buffer() {
        let gm = GainMap {
            width: 4,
            height: 4,
            channels: 1,
            data: alloc::vec![0u8; 4], // expected 16
        };
        assert!(gm.validate().is_err());
    }
}

#[cfg(test)]
mod boost_route_tests {
    use super::*;

    /// heic#20 pin: the canonical route differs from the double-rounding
    /// `powf` route by exactly 1 ULP for the corpus 1520 stops value — and
    /// the helper is the f64-exp2 single-rounding side.
    #[test]
    fn canonical_boost_is_single_rounded() {
        let ch = zenpixels::GainMapComponent::new(
            zenpixels::SignedFraction::ZERO,
            zenpixels::SignedFraction::from_int(3),
            zenpixels::UnsignedFraction::ONE,
            zenpixels::SignedFraction::ONE_64TH,
            zenpixels::SignedFraction::ONE_64TH,
        )
        .unwrap();
        let params = GainMapMetadata::new(
            zenpixels::GainMapChannels::Shared(ch),
            zenpixels::UnsignedFraction::ZERO,
            zenpixels::UnsignedFraction::new(
                2_662_831_179,
                core::num::NonZeroU32::new(1_000_000_000).unwrap(),
            ),
            zenpixels::GainMapColorSpace::Base,
        )
        .unwrap();
        let canonical = full_reconstruction_boost(&params);
        assert_eq!(canonical.to_bits(), 0x40ca_a5db);
        let double_rounded = 2.0f32.powf(params.alternate_hdr_headroom().to_f32());
        assert_eq!(double_rounded.to_bits(), 0x40ca_a5da);
        assert_ne!(canonical.to_bits(), double_rounded.to_bits());
    }

    /// Zero alternate headroom clamps to 1.0 (never darken below the base).
    #[test]
    fn boost_clamps_to_one() {
        let ch = zenpixels::GainMapComponent::new(
            zenpixels::SignedFraction::from_int(-2),
            zenpixels::SignedFraction::ZERO,
            zenpixels::UnsignedFraction::ONE,
            zenpixels::SignedFraction::ONE_64TH,
            zenpixels::SignedFraction::ONE_64TH,
        )
        .unwrap();
        let params = GainMapMetadata::new(
            zenpixels::GainMapChannels::Shared(ch),
            zenpixels::UnsignedFraction::from_uint(2),
            zenpixels::UnsignedFraction::ZERO,
            zenpixels::GainMapColorSpace::Base,
        )
        .unwrap();
        assert_eq!(full_reconstruction_boost(&params), 1.0);
    }
}
