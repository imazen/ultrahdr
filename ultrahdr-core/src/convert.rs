//! Internal pixel normalization and planar reconstruction powered by
//! `zenpixels-convert`.
//!
//! `ultrahdr-core` keeps its existing `RGBA8` / `RGB8` / `RGBAF32` / `GRAY8`
//! (and `f16`-gated `RGBAF16` / `RGBF16`) full-range fast paths bit-exact and
//! allocation-free, while normalizing all other valid RGB/Gray packed formats
//! (such as `RGB10A2` PQ/HLG, `RGBF32`, 16-bit integer, `BGRA8`/`BGR8`/`RGBX8`,
//! narrow studio range, wide-gamut/custom primaries, and substitutable
//! matrix+TRC ICC profiles) and multi-plane inputs (`P010` PQ/HLG, NV12,
//! planar YCbCr/RGB/monochrome) into linear-light `RGBAF32` anchored at
//! ITU-R BT.2408 diffuse white (`203 cd/m²`, `1.0` = SDR white).
//!
//! Unknown color metadata (`Primaries::Unknown`, `Transfer::Unknown`,
//! `ColorSpace::Untagged`, unspecified YCbCr matrices, or arbitrary LUT ICC
//! profiles without a CMS) is always refused rather than silently relabeled.

use alloc::format;
use alloc::string::ToString;
#[cfg(feature = "tonemap")]
use alloc::vec::Vec;

use enough::Stop;
use whereat::at;
use zenpixels::{
    AlphaMode, BitPacking, ChromaSiting, ColorSpace, DiffuseWhite, HlgMode, HlgRendering,
    ImageSignalView, PeakSource, PlanarView, PlaneRole, Primaries, SampleType, SignalRange,
    Transfer,
};
use zenpixels_convert::{
    ConvertError, ConvertPlan, ConvertPolicy, PixelPlan, PlanarReconstructionOptions, RowPlan,
    StopOnly,
};

use crate::types::{ColorPrimaries, Error, PixelBuffer, PixelFormat, PixelSlice, Result};

/// True when `format` is a packed RGB-family or Gray-family layout that
/// `ultrahdr-core` accepts (either directly on a kernel fast path or via
/// `zenpixels-convert` normalization).
pub(crate) fn is_supported_layout(format: PixelFormat) -> bool {
    let order = format.order();
    if !(order.is_rgb_family() || order.is_gray_family()) {
        return false;
    }
    let packing = format.packing();
    match format.sample() {
        SampleType::U8 => packing.is_full(),
        SampleType::U16 => {
            packing.is_full()
                || matches!(packing, BitPacking::Lsb { .. } | BitPacking::Msb { .. })
                || (order.is_rgb_family() && packing.is_packed_word())
        }
        SampleType::U32 => order.is_rgb_family() && packing.is_packed_word(),
        SampleType::F32 => packing.is_full(),
        #[cfg(feature = "f16")]
        SampleType::F16 => packing.is_full(),
        #[cfg(not(feature = "f16"))]
        SampleType::F16 => false,
        _ => false,
    }
}

/// Validate the color semantics of a packed `PixelFormat` descriptor.
///
/// Refuses unknown primaries, unknown transfer functions, untagged buffers,
/// non-RGB/non-Gray color spaces, and arbitrary LUT ICC profiles that cannot
/// be natively substituted without a CMS backend.
pub(crate) fn validate_color_spec(spec: &zenpixels::PixelFormat) -> Result<()> {
    let layout = spec.layout();
    match spec.color() {
        ColorSpace::Rgb {
            primaries,
            transfer,
            ..
        } => {
            if *primaries == Primaries::Unknown {
                return Err(at!(Error::InvalidPixelData(
                    "unknown color primaries; declare explicit primaries instead of relying on an assumed gamut"
                        .into(),
                )));
            }
            if *transfer == Transfer::Unknown {
                return Err(at!(Error::InvalidPixelData(
                    "unknown transfer function; declare an explicit transfer function".into(),
                )));
            }
            Ok(())
        }
        ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. } => {
            if *transfer == Transfer::Unknown {
                return Err(at!(Error::InvalidPixelData(
                    "unknown transfer function; declare an explicit transfer function".into(),
                )));
            }
            Ok(())
        }
        ColorSpace::Icc { color_channels, .. } => {
            let channels_match = (*color_channels == 1 && layout.order().is_gray_family())
                || (*color_channels == 3 && layout.order().is_rgb_family());
            if !channels_match {
                return Err(at!(Error::InvalidPixelData(format!(
                    "ICC profile channel count ({color_channels}) does not match pixel layout ({layout:?})"
                ))));
            }
            // Verify the profile can be natively substituted (safe matrix+TRC
            // profile). Arbitrary LUT/CLUT profiles require a CMS backend and
            // are refused loudly rather than silently relabeled.
            let dst = target_linear_spec(spec);
            let policy = linear_working_policy();
            RowPlan::build(spec, &dst, &policy, None)
                .map(|_| ())
                .map_err(|e| map_convert_error(e, Some(layout)))
        }
        ColorSpace::Untagged { .. } => Err(at!(Error::InvalidPixelData(
            "untagged pixel buffer; declare an explicit RGB, Gray, or ICC color space".into(),
        ))),
        _ => Err(at!(Error::UnsupportedFormat(layout))),
    }
}

/// True when `spec` belongs to the untouched legacy `compute_gainmap` fast path
/// (guaranteed byte- and bit-identical with pre-normalization outputs).
pub(crate) fn is_native_compute_fast_path(spec: &zenpixels::PixelFormat) -> bool {
    let layout = spec.layout();
    let legacy_layout = matches!(
        layout,
        PixelFormat::RGBA8 | PixelFormat::RGB8 | PixelFormat::RGBAF32 | PixelFormat::GRAY8
    ) || {
        #[cfg(feature = "f16")]
        {
            matches!(layout, PixelFormat::RGBAF16 | PixelFormat::RGBF16)
        }
        #[cfg(not(feature = "f16"))]
        {
            false
        }
    };
    if !legacy_layout {
        return false;
    }
    match spec.color() {
        ColorSpace::Rgb {
            primaries,
            transfer,
            range: SignalRange::Full,
            ..
        } => {
            matches!(
                primaries,
                ColorPrimaries::Bt709 | ColorPrimaries::DisplayP3 | ColorPrimaries::Bt2020
            ) && matches!(
                transfer,
                Transfer::Linear | Transfer::Srgb | Transfer::Pq | Transfer::Hlg(_)
            )
        }
        ColorSpace::Gray {
            transfer,
            range: SignalRange::Full,
            ..
        } => layout == PixelFormat::GRAY8 && matches!(transfer, Transfer::Linear | Transfer::Srgb),
        _ => false,
    }
}

/// True when `spec` belongs to the untouched legacy `apply_gainmap` fast path
/// (guaranteed byte- and bit-identical with pre-normalization outputs).
pub(crate) fn is_native_apply_fast_path(spec: &zenpixels::PixelFormat) -> bool {
    let layout = spec.layout();
    match spec.color() {
        ColorSpace::Rgb {
            primaries,
            transfer,
            range: SignalRange::Full,
            ..
        } => {
            if !matches!(
                primaries,
                ColorPrimaries::Bt709 | ColorPrimaries::DisplayP3 | ColorPrimaries::Bt2020
            ) {
                return false;
            }
            match layout {
                PixelFormat::RGBA8 | PixelFormat::RGB8 => *transfer == Transfer::Srgb,
                PixelFormat::RGBAF32 => *transfer == Transfer::Linear,
                #[cfg(feature = "f16")]
                PixelFormat::RGBAF16 | PixelFormat::RGBF16 => *transfer == Transfer::Linear,
                _ => false,
            }
        }
        ColorSpace::Gray {
            transfer,
            range: SignalRange::Full,
            ..
        } => layout == PixelFormat::GRAY8 && matches!(transfer, Transfer::Linear | Transfer::Srgb),
        _ => false,
    }
}

/// True when `spec` belongs to the untouched legacy `color::tonemap` fast path
/// (guaranteed byte- and bit-identical with pre-normalization outputs).
#[cfg(feature = "tonemap")]
pub(crate) fn is_native_tonemap_fast_path(spec: &zenpixels::PixelFormat) -> bool {
    let layout = spec.layout();
    if !matches!(
        layout,
        PixelFormat::RGBA8 | PixelFormat::RGB8 | PixelFormat::RGBAF32
    ) {
        return false;
    }
    matches!(
        spec.color(),
        ColorSpace::Rgb {
            primaries: ColorPrimaries::Bt709 | ColorPrimaries::DisplayP3 | ColorPrimaries::Bt2020,
            transfer: Transfer::Linear | Transfer::Srgb | Transfer::Pq | Transfer::Hlg(_),
            range: SignalRange::Full,
            ..
        }
    )
}

/// Select the Ultra HDR working gamut (`Bt709`, `DisplayP3`, or `Bt2020`) for a
/// validated input color space. Standard Ultra HDR gamuts are preserved;
/// wider or custom gamuts map to `Bt2020`; grayscale and BT.601 map to `Bt709`.
pub(crate) fn working_primaries(color: &ColorSpace) -> ColorPrimaries {
    match color {
        ColorSpace::Rgb { primaries, .. } => map_known_primaries(*primaries),
        ColorSpace::RgbCustom { .. } => ColorPrimaries::Bt2020,
        ColorSpace::Gray { .. } => ColorPrimaries::Bt709,
        ColorSpace::Icc {
            profile,
            color_channels,
            intent,
            ..
        } => {
            if *color_channels == 1 {
                return ColorPrimaries::Bt709;
            }
            match zenpixels::icc::IccIdentification::from_icc_for_intent(
                profile,
                *intent,
                zenpixels::IccMatchTolerance::RelaxedTrc,
            ) {
                Some(id) => map_known_primaries(id.primaries()),
                None => ColorPrimaries::Bt2020,
            }
        }
        _ => ColorPrimaries::Bt709,
    }
}

fn map_known_primaries(primaries: ColorPrimaries) -> ColorPrimaries {
    match primaries {
        ColorPrimaries::Bt709
        | ColorPrimaries::Bt470Bg
        | ColorPrimaries::Bt601
        | ColorPrimaries::Smpte240M
        | ColorPrimaries::Ebu3213 => ColorPrimaries::Bt709,
        ColorPrimaries::DisplayP3 | ColorPrimaries::DciP3 => ColorPrimaries::DisplayP3,
        _ => ColorPrimaries::Bt2020,
    }
}

fn target_alpha_for(alpha: AlphaMode) -> AlphaMode {
    match alpha {
        AlphaMode::Straight => AlphaMode::Straight,
        AlphaMode::Premultiplied => AlphaMode::Premultiplied,
        _ => AlphaMode::Opaque,
    }
}

fn target_linear_spec(src: &zenpixels::PixelFormat) -> zenpixels::PixelFormat {
    let primaries = working_primaries(src.color());
    let alpha = target_alpha_for(src.color().alpha());
    zenpixels::PixelFormat::new_const(
        PixelFormat::RGBAF32,
        ColorSpace::rgb(
            primaries,
            Transfer::Linear,
            SignalRange::Full,
            alpha,
            Some(DiffuseWhite::BT2408),
        ),
    )
}

fn linear_working_policy() -> ConvertPolicy {
    ConvertPolicy::working_linear()
        .with_diffuse_white(DiffuseWhite::BT2408)
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT)
}

/// Normalize any validated packed [`PixelSlice`] to linear-light `RGBAF32`
/// anchored at ITU-R BT.2408 diffuse white (`203 cd/m²`, `1.0` = SDR white).
///
/// Honors source primaries, transfer function (sRGB, PQ, HLG, BT.709, Gamma,
/// Linear), full/narrow signal range, bit packing (`RGB10A2`, `U10_LSB`,
/// `U12_LSB`, `P010`, `RGB565`), straight alpha, and substitutable matrix+TRC
/// ICC profiles.
pub(crate) fn normalize_to_linear_rgba_f32(
    slice: &PixelSlice<'_>,
    stop: &impl Stop,
) -> Result<PixelBuffer> {
    let src_spec = slice.format();
    let dst_spec = target_linear_spec(src_spec);
    let policy = linear_working_policy();
    let pulse = StopOnly::borrowed(stop);

    // BT.2100 HLG display OOTF requires full-range BT.2020 input; expand
    // narrow-range BT.2020 HLG into full-range HLG first so zenpixels-convert
    // applies the reference OOTF cleanly.
    if matches!(
        src_spec.color(),
        ColorSpace::Rgb {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Hlg(HlgMode::Scene),
            range: SignalRange::Narrow,
            ..
        }
    ) {
        let full_hlg = zenpixels::PixelFormat::new_const(
            PixelFormat::RGBAF32,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Hlg(HlgMode::Scene),
                SignalRange::Full,
                target_alpha_for(src_spec.color().alpha()),
                None,
            ),
        );
        let expanded = PixelPlan::convert_with_pulse(
            slice,
            &full_hlg,
            &policy,
            PeakSource::Measured,
            Some(&pulse),
        )
        .map_err(|e| map_convert_error(e, Some(src_spec.layout())))?;
        return PixelPlan::convert_with_pulse(
            &expanded.as_view(),
            &dst_spec,
            &policy,
            PeakSource::Measured,
            Some(&pulse),
        )
        .map_err(|e| map_convert_error(e, Some(src_spec.layout())));
    }

    PixelPlan::convert_with_pulse(
        slice,
        &dst_spec,
        &policy,
        PeakSource::Measured,
        Some(&pulse),
    )
    .map_err(|e| map_convert_error(e, Some(src_spec.layout())))
}

/// Tone-map and gamut-convert a non-fast-path [`PixelSlice`] directly to tight
/// `RGBA8` sRGB bytes in `target_gamut` via `zenpixels-convert` (BT.2446A).
#[cfg(feature = "tonemap")]
pub(crate) fn tonemap_to_srgb8_via_convert(
    slice: &PixelSlice<'_>,
    target_gamut: ColorPrimaries,
    stop: &impl Stop,
) -> Result<Vec<u8>> {
    if target_gamut == ColorPrimaries::Unknown {
        return Err(at!(Error::InvalidPixelData(
            "unknown target color primaries for tonemap".into(),
        )));
    }
    let src_spec = slice.format();
    let dst_spec = zenpixels::PixelFormat::new_const(
        PixelFormat::RGBA8,
        ColorSpace::rgb(
            target_gamut,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Opaque,
            None,
        ),
    );
    let policy = ConvertPolicy::display_sdr_bt2408();
    let pulse = StopOnly::borrowed(stop);

    // Narrow-range BT.2020 HLG needs full-range expansion before BT.2100 OOTF.
    let buf = if matches!(
        src_spec.color(),
        ColorSpace::Rgb {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Hlg(HlgMode::Scene),
            range: SignalRange::Narrow,
            ..
        }
    ) {
        let full_hlg = zenpixels::PixelFormat::new_const(
            PixelFormat::RGBAF32,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Hlg(HlgMode::Scene),
                SignalRange::Full,
                target_alpha_for(src_spec.color().alpha()),
                None,
            ),
        );
        let expanded = PixelPlan::convert_with_pulse(
            slice,
            &full_hlg,
            &linear_working_policy(),
            PeakSource::Measured,
            Some(&pulse),
        )
        .map_err(|e| map_convert_error(e, Some(src_spec.layout())))?;
        PixelPlan::convert_with_pulse(
            &expanded.as_view(),
            &dst_spec,
            &policy,
            PeakSource::Measured,
            Some(&pulse),
        )
        .map_err(|e| map_convert_error(e, Some(src_spec.layout())))?
    } else {
        PixelPlan::convert_with_pulse(
            slice,
            &dst_spec,
            &policy,
            PeakSource::Measured,
            Some(&pulse),
        )
        .map_err(|e| map_convert_error(e, Some(src_spec.layout())))?
    };

    let tight = buf
        .as_view()
        .to_tight_buf()
        .map_err(|e| at!(Error::from(e)))?;
    let expected = (buf.width() as usize) * (buf.height() as usize) * 4;
    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|_| at!(Error::AllocationFailed(expected)))?;
    let view = tight.as_view();
    for y in 0..view.height() {
        out.extend_from_slice(view.row(y));
    }
    Ok(out)
}

/// Convert a multi-plane image ([`PlanarView`]) — such as 10-bit `P010` PQ/HLG,
/// NV12, YCbCr 4:2:0/4:2:2/4:4:4, planar RGB, or monochrome — into a
/// linear-light `RGBAF32` [`PixelBuffer`] anchored at BT.2408 diffuse white
/// (`203 cd/m²`, `1.0` = SDR white).
pub(crate) fn pixel_buffer_from_planar_with_stop(
    planar: &PlanarView<'_>,
    stop: impl Stop,
) -> Result<PixelBuffer> {
    crate::types::validate_ultrahdr_dimensions(planar.width(), planar.height())?;

    let color = planar.color().ok_or_else(|| {
        at!(Error::InvalidPixelData(
            "planar view has no color space; specify explicit primaries and transfer".into(),
        ))
    })?;

    match color {
        ColorSpace::Rgb {
            primaries,
            transfer,
            ..
        } => {
            if *primaries == Primaries::Unknown {
                return Err(at!(Error::InvalidPixelData(
                    "planar view has unknown color primaries; specify explicit primaries".into(),
                )));
            }
            if *transfer == Transfer::Unknown {
                return Err(at!(Error::InvalidPixelData(
                    "planar view has unknown transfer function; specify an explicit transfer"
                        .into(),
                )));
            }
        }
        ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. } => {
            if *transfer == Transfer::Unknown {
                return Err(at!(Error::InvalidPixelData(
                    "planar view has unknown transfer function; specify an explicit transfer"
                        .into(),
                )));
            }
        }
        ColorSpace::Untagged { .. } => {
            return Err(at!(Error::InvalidPixelData(
                "untagged planar view; specify an explicit RGB or Gray color space".into(),
            )));
        }
        _ => {
            return Err(at!(Error::InvalidPixelData(
                "unsupported planar color space; specify an explicit RGB or Gray color space"
                    .into(),
            )));
        }
    }

    let has_alpha = planar.plane_by_role(PlaneRole::Alpha).is_some();
    let dst_alpha = if has_alpha {
        match planar.effective_alpha() {
            Some(AlphaMode::Premultiplied) => AlphaMode::Premultiplied,
            Some(AlphaMode::Opaque) => AlphaMode::Opaque,
            _ => AlphaMode::Straight,
        }
    } else {
        AlphaMode::Opaque
    };
    let dst_spec = zenpixels::PixelFormat::new_const(
        PixelFormat::RGBAF32,
        ColorSpace::rgb(
            working_primaries(color),
            Transfer::Linear,
            SignalRange::Full,
            dst_alpha,
            Some(DiffuseWhite::BT2408),
        ),
    );
    let policy = linear_working_policy();
    // Use siting-exact bilinear upsampling when chroma siting is declared; fall
    // back to nearest-neighbor when Unknown rather than guessing a siting phase.
    let planar_options = if planar.chroma_siting() == ChromaSiting::Unknown {
        PlanarReconstructionOptions::nearest()
    } else {
        PlanarReconstructionOptions::bilinear()
    };
    let pulse = StopOnly::borrowed(&stop);

    ConvertPlan::convert_signal_with_options(
        ImageSignalView::Planar(planar.reborrow()),
        &dst_spec,
        &policy,
        PeakSource::Measured,
        planar_options,
        Some(&pulse),
    )
    .map_err(|e| map_convert_error(e, None))
}

fn map_convert_error(
    err: zenpixels::At<ConvertError>,
    layout_hint: Option<PixelFormat>,
) -> whereat::At<Error> {
    match err.error() {
        ConvertError::Cancelled(reason) => at!(Error::Stopped(*reason)),
        ConvertError::AllocationFailed => at!(Error::AllocationFailed(0)),
        ConvertError::CmsRequired => at!(Error::InvalidPixelData(
            "ICC profile requires a CMS backend (not natively substitutable); convert to an explicit RGB/Gray PixelFormat with zenpixels-convert (Lcms via cms-lcms) first"
                .into(),
        )),
        ConvertError::UnsupportedRoute => match layout_hint {
            Some(layout) if !is_supported_layout(layout) => at!(Error::UnsupportedFormat(layout)),
            _ => at!(Error::InvalidPixelData(err.to_string())),
        },
        _ => at!(Error::InvalidPixelData(err.to_string())),
    }
}
