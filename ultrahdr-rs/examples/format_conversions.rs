//! Compiling examples for format conversion, `P010` / `RGB10A2` Ultra HDR
//! encoding, downstream output conversion, arbitrary ICC conversion via CMS,
//! and zero-reencode metadata rewrite.
//!
//! Run with: `cargo run -p ultrahdr-rs --example format_conversions`

use std::sync::Arc;
use ultrahdr_rs::{
    ColorPrimaries, Decoder, Encoder, HdrOutputFormat, PixelBuffer, PixelFormat, Result,
    TransferFunction, encode_ultrahdr_with_metadata_policy, pixel_buffer_from_vec,
};
use zenpixels::{
    AlphaMode, BitPacking, ChromaSiting, Cicp, ColorSpace, DiffuseWhite, HlgRendering,
    MatrixCoefficients, PixelFormat as ZenFormat, PlanarView, PlaneFormat, PlaneRole, PlaneView,
    Primaries, RenderingIntent, SampleType, SignalRange, Transfer,
};
use zenpixels_convert::{
    AlphaPolicy, CaptureScratch, ConvertPolicy, MoxCms, PixelPlan, PlanarCapturePlan,
    PlanarCaptureSpec,
};

fn main() -> Result<()> {
    let (w, h) = (32u32, 32u32);

    // 1. Direct RGB10A2 PQ HDR encode
    let pq_1000 = ultrahdr_core::color::transfer::pq_oetf(1000.0 / 10000.0);
    let c10 = (pq_1000 * 1023.0).round() as u32;
    let word = c10 | (c10 << 10) | (c10 << 20) | (3 << 30);
    let mut rgb10a2_bytes = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        rgb10a2_bytes.extend_from_slice(&word.to_le_bytes());
    }
    let hdr_10bit = pixel_buffer_from_vec(
        rgb10a2_bytes,
        w,
        h,
        PixelFormat::RGB10A2,
        ColorPrimaries::Bt2020,
        TransferFunction::Pq,
    )?;
    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr_10bit);
    let uhdr_jpg = enc.encode()?;

    // 2. Direct P010 PQ planar HDR encode
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let uv_fmt = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();
    let y_code = ((64.0 + 876.0 * pq_1000).round() as u16) << 6;
    let y_bytes: Vec<u8> = (0..(w * h)).flat_map(|_| y_code.to_ne_bytes()).collect();
    let c_code = 512u16 << 6;
    let uv_bytes: Vec<u8> = (0..((w / 2) * (h / 2) * 2))
        .flat_map(|_| c_code.to_ne_bytes())
        .collect();
    let y_plane = PlaneView::new(&y_bytes, w, h, w as usize * 2, y_fmt).unwrap();
    let uv_plane = PlaneView::new(&uv_bytes, w / 2, h / 2, w as usize * 2, uv_fmt).unwrap();
    let p010_view = PlanarView::new(w, h, &[y_plane, uv_plane])
        .unwrap()
        .with_color(ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Narrow,
            AlphaMode::None,
            None,
        ))
        .with_matrix_coefficients(MatrixCoefficients::BT2020_NCL)
        .with_chroma_siting(ChromaSiting::TopLeft);

    let mut enc_p010 = Encoder::new();
    enc_p010.set_hdr_planar(&p010_view)?;
    let _p010_jpg = enc_p010.encode()?;

    // 3. Convert decoded LinearFloat HDR (already tagged BT.2408 = 203 cd/m²)
    //    to RGB10A2 PQ or P010 PQ using zenpixels-convert.
    let dec = Decoder::new(&uhdr_jpg)?;
    let hdr_linear = dec.decode_hdr_with_format(4.0, HdrOutputFormat::LinearFloat)?;
    let out_policy = ConvertPolicy::codec_fit()
        .with_diffuse_white(DiffuseWhite::BT2408)
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT);

    let dst_rgb10a2_pq = ZenFormat::new(
        PixelFormat::RGB10A2,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let _hdr_rgb10a2 = PixelPlan::convert(&hdr_linear.as_view(), &dst_rgb10a2_pq, &out_policy)
        .expect("convert LinearFloat -> RGB10A2 PQ");

    let p010_capture_policy = out_policy.clone().with_alpha(AlphaPolicy::DiscardUnchecked);
    let cap_spec = PlanarCaptureSpec::full_frame(
        w,
        h,
        [y_fmt, uv_fmt],
        ChromaSiting::TopLeft,
        Cicp::new(9, 16, 9, false),
    );
    let cap_plan =
        PlanarCapturePlan::build(hdr_linear.format(), cap_spec, &p010_capture_policy).unwrap();
    let mut scratch = CaptureScratch::owned();
    let _hdr_p010 = cap_plan
        .capture_to_buf(hdr_linear.as_view(), &mut scratch)
        .expect("capture LinearFloat -> P010 PQ");

    // 4. Convert an arbitrary ICC-profiled buffer explicitly before passing to
    //    ultrahdr-core (using MoxCms here; zenpixels-convert also provides
    //    `Lcms` behind its `cms-lcms` feature for AbsoluteColorimetric / ICC v4
    //    float MPE profiles).
    let icc_bytes: Arc<[u8]> =
        Arc::from(moxcms::ColorProfile::new_pro_photo_rgb().encode().unwrap());
    let icc_src = PixelBuffer::from_bytes(
        vec![200u8; (w * h * 3) as usize],
        w,
        h,
        ZenFormat::new(
            PixelFormat::RGB8,
            ColorSpace::icc(
                icc_bytes,
                3,
                AlphaMode::None,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap(),
    )
    .unwrap();
    let cms_policy = ConvertPolicy::working_linear().with_cms(Arc::new(MoxCms));
    let bt2020_rgb8 = ZenFormat::new(
        PixelFormat::RGB8,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Bt709,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let _core_ready = PixelPlan::convert(&icc_src.as_view(), &bt2020_rgb8, &cms_policy)
        .expect("CMS ICC -> BT.2020 RGB8");

    // 5. Zero-reencode metadata rewrite / privacy filtering (preserves primary
    //    and gain-map DCT scan bytes untouched).
    let rewritten = encode_ultrahdr_with_metadata_policy(
        dec.primary_jpeg().expect("primary JPEG"),
        dec.gainmap_jpeg().expect("gain map JPEG"),
        dec.metadata().expect("metadata"),
        ColorPrimaries::Bt709,
        &zencodec::MetadataPolicy::ColorAndRotation,
    )?;
    assert!(Decoder::new(&rewritten)?.is_ultrahdr());

    println!(
        "format_conversions OK: uhdr={} B, rewritten={} B",
        uhdr_jpg.len(),
        rewritten.len()
    );
    Ok(())
}
