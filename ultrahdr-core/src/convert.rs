//! Thin `zenpixels-convert` adapter for `ultrahdr-core`.

use alloc::{string::ToString, vec::Vec};
use enough::Stop;
use whereat::at;
#[cfg(not(feature = "f16"))]
use zenpixels::SampleType;
use zenpixels::{
    AlphaMode as A, ChromaSiting, ColorSpace as CS, DiffuseWhite as DW, HlgRendering,
    IccMatchTolerance, ImageSignalView, PeakSource, PixelFormat as ZenFmt, PlanarView, PlaneRole,
    Primaries as P, SignalRange as SR, Transfer as T, icc::IccIdentification,
};
use zenpixels_convert::{
    ConvertError, ConvertPlan, ConvertPolicy, PlanarReconstructionOptions as PlanarOpts, RowPlan,
    StopOnly,
};

#[cfg(feature = "tonemap")]
use zenpixels_convert::{AlphaPolicy, GamutPolicy};

use crate::types::{ColorPrimaries, Error, PixelBuffer, PixelFormat, Result};

fn inv(msg: &str) -> whereat::At<Error> {
    at!(Error::InvalidPixelData(msg.into()))
}

pub(crate) fn is_supported_layout(fmt: PixelFormat) -> bool {
    let o = fmt.order();
    if !(o.is_rgb_family() || o.is_gray_family()) {
        return false;
    }
    #[cfg(not(feature = "f16"))]
    if fmt.sample() == SampleType::F16 {
        return false;
    }
    linear_reader(&crate::types::descriptor_for(fmt, P::Bt709, T::Linear)).is_ok()
}

pub(crate) fn validate_color(color: &CS, packed: Option<&ZenFmt>) -> Result<()> {
    if color.primaries() == Some(P::Unknown) || color.transfer() == Some(T::Unknown) {
        return Err(inv("unknown primaries or transfer"));
    }
    match color {
        CS::Rgb { .. } | CS::RgbCustom { .. } | CS::Gray { .. } => Ok(()),
        CS::Icc { .. } if packed.is_some() => linear_reader(packed.unwrap()).map(|_| ()),
        CS::Untagged { .. } => Err(inv("untagged pixel buffer")),
        _ => Err(packed.map_or_else(
            || inv("unsupported planar color space"),
            |s| at!(Error::UnsupportedFormat(s.layout())),
        )),
    }
}

pub(crate) fn working_primaries(color: &CS) -> ColorPrimaries {
    let map = |p| match p {
        P::Bt709 | P::Bt470Bg | P::Bt601 | P::Smpte240M | P::Ebu3213 => P::Bt709,
        P::DisplayP3 | P::DciP3 => P::DisplayP3,
        _ => P::Bt2020,
    };
    match color {
        CS::Rgb { primaries, .. } => map(*primaries),
        CS::RgbCustom { .. } => P::Bt2020,
        CS::Icc {
            profile: b,
            color_channels: 3,
            intent: i,
            ..
        } => IccIdentification::from_icc_for_intent(b, *i, IccMatchTolerance::RelaxedTrc)
            .map_or(P::Bt2020, |id| map(id.primaries())),
        _ => P::Bt709,
    }
}

fn linear_dst(cs: &CS, alpha: Option<A>) -> ZenFmt {
    let a = alpha.unwrap_or(match cs.alpha() {
        A::Straight | A::Premultiplied => A::Straight,
        _ => A::Opaque,
    });
    let rgb = CS::rgb(
        working_primaries(cs),
        T::Linear,
        SR::Full,
        a,
        Some(DW::BT2408),
    );
    ZenFmt::new_const(PixelFormat::RGBAF32, rgb)
}

fn linear_policy() -> ConvertPolicy {
    ConvertPolicy::working_linear().with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT)
}

pub(crate) fn linear_reader(src: &ZenFmt) -> Result<(RowPlan, ColorPrimaries, A)> {
    let dst = linear_dst(src.color(), None);
    let plan = RowPlan::build(src, &dst, &linear_policy(), None)
        .map_err(|e| map_err(e, Some(src.layout())))?;
    Ok((plan, working_primaries(src.color()), dst.color().alpha()))
}

#[cfg(feature = "tonemap")]
pub(crate) fn linear_writer(p: ColorPrimaries, a: A, dst: &ZenFmt) -> Result<RowPlan> {
    let cs = CS::rgb(p, T::Linear, SR::Full, a, dst.diffuse_white());
    let src = ZenFmt::new_const(PixelFormat::RGBAF32, cs);
    let mut pol = ConvertPolicy::codec_fit().with_alpha(AlphaPolicy::DiscardUnchecked);
    if dst.layout().sample().is_float() {
        pol = pol.with_gamut(GamutPolicy::PreserveExtended);
    }
    RowPlan::build(&src, dst, &pol, None).map_err(|e| map_err(e, Some(dst.layout())))
}

pub(crate) fn try_rgba_f32_row(width: u32) -> Result<Vec<[f32; 4]>> {
    bytemuck::allocation::try_zeroed_vec(width as usize)
        .map_err(|_| at!(Error::AllocationFailed((width as usize).saturating_mul(16))))
}

pub(crate) fn from_planar(p: &PlanarView<'_>, stop: impl Stop) -> Result<PixelBuffer> {
    crate::types::validate_ultrahdr_dimensions(p.width(), p.height())?;
    let cs = p
        .color()
        .ok_or_else(|| inv("planar view has no color space"))?;
    validate_color(cs, None)?;
    let a = p
        .plane_by_role(PlaneRole::Alpha)
        .map_or(A::Opaque, |_| p.effective_alpha().unwrap_or(A::Straight));
    let opts = if p.chroma_siting() == ChromaSiting::Unknown {
        PlanarOpts::nearest()
    } else {
        PlanarOpts::bilinear()
    };
    ConvertPlan::convert_signal_with_options(
        ImageSignalView::Planar(p.reborrow()),
        &linear_dst(cs, Some(a)),
        &linear_policy(),
        PeakSource::Measured,
        opts,
        Some(&StopOnly::borrowed(&stop)),
    )
    .map_err(|e| map_err(e, None))
}

pub(crate) fn map_err(
    e: zenpixels::At<ConvertError>,
    layout: Option<PixelFormat>,
) -> whereat::At<Error> {
    match e.error() {
        ConvertError::Cancelled(r) => at!(Error::Stopped(*r)),
        ConvertError::AllocationFailed => at!(Error::AllocationFailed(0)),
        ConvertError::UnsupportedRoute if layout.is_some_and(|l| !is_supported_layout(l)) => {
            at!(Error::UnsupportedFormat(layout.unwrap()))
        }
        _ => at!(Error::InvalidPixelData(e.to_string())),
    }
}
