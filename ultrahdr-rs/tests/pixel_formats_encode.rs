//! End-to-end encode/decode tests for newly unblocked pixel formats, planar
//! `P010` / `NV12` inputs, non-RGBA8 SDR bases, `Lcms` ICC conversion,
//! `HdrOutputFormat::LinearFloat` downstream format conversion, and
//! zero-reencode metadata rewrite.

use std::sync::Arc;
use ultrahdr_rs::{
    ColorPrimaries, Decoder, Encoder, HdrOutputFormat, PixelBuffer, PixelFormat, TransferFunction,
    encode_ultrahdr_with_metadata_policy, pixel_buffer_from_vec,
};
use zenpixels::{
    AlphaMode, BitPacking, ChromaSiting, Cicp, ColorSpace, DiffuseWhite, HlgMode, HlgRendering,
    MatrixCoefficients, PixelFormat as ZenFormat, PlanarView, PlaneFormat, PlaneRole, PlaneView,
    Primaries, RenderingIntent, SampleType, SignalRange, Transfer,
};
use zenpixels_convert::{
    CaptureScratch, ConvertPolicy, PixelPlan, PlanarCapturePlan, PlanarCaptureSpec,
};

const SDR_WHITE_NITS: f32 = 203.0;

fn pack_rgb10a2(r: u32, g: u32, b: u32, a: u32) -> [u8; 4] {
    let word = (r & 0x3ff) | ((g & 0x3ff) << 10) | ((b & 0x3ff) << 20) | ((a & 0x3) << 30);
    word.to_le_bytes()
}

fn nits_to_pq10(nits: f32) -> u32 {
    let pq = ultrahdr_core::color::transfer::pq_oetf((nits / 10000.0).clamp(0.0, 1.0));
    (pq * 1023.0).round().clamp(0.0, 1023.0) as u32
}

fn decode_full_boost(bytes: &[u8]) -> PixelBuffer {
    let dec = Decoder::new(bytes).expect("decode Ultra HDR");
    assert!(dec.is_ultrahdr());
    let meta = dec.metadata().expect("metadata");
    let boost = 2.0f32
        .powf((meta.alternate_hdr_headroom().to_f64() as f32).max(0.0))
        .max(1.0);
    dec.decode_hdr(boost).expect("decode_hdr")
}

fn sample_f32(buf: &PixelBuffer, x: u32, y: u32) -> [f32; 4] {
    let view = buf.as_view();
    let row = view.row(y);
    let off = x as usize * 16;
    [
        f32::from_ne_bytes(row[off..off + 4].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 4..off + 8].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 8..off + 12].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn make_sdr_rgba8(w: u32, h: u32, v: u8) -> PixelBuffer {
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&[v, v, v, 255]);
    }
    pixel_buffer_from_vec(
        data,
        w,
        h,
        PixelFormat::RGBA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .unwrap()
}

#[test]
fn encode_decode_rgb10a2_pq_hdr_only_and_with_sdr() {
    let (w, h) = (64u32, 64u32);
    let code_203 = nits_to_pq10(203.0);
    let code_1500 = nits_to_pq10(1500.0);
    let mut bytes = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let c = if x < w / 2 { code_203 } else { code_1500 };
            bytes.extend_from_slice(&pack_rgb10a2(c, c, c, 3));
        }
    }
    let hdr = pixel_buffer_from_vec(
        bytes,
        w,
        h,
        PixelFormat::RGB10A2,
        ColorPrimaries::Bt2020,
        TransferFunction::Pq,
    )
    .unwrap();

    // HDR-only (auto BT.2446A tonemapped SDR base)
    let mut enc_only = Encoder::new();
    enc_only.set_hdr_image(ultrahdr_rs::clone_pixel_buffer(&hdr));
    let jpg_only = enc_only.encode().expect("RGB10A2 PQ HDR-only encode");
    let out_only = decode_full_boost(&jpg_only);
    let peak_only = sample_f32(&out_only, 48, 32)[0] * SDR_WHITE_NITS;
    assert!(
        (1250.0..=1750.0).contains(&peak_only),
        "RGB10A2 PQ HDR-only peak expected ~1500 nits, got {peak_only:.1}"
    );

    // HDR + explicit SDR
    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr)
        .set_sdr_image(make_sdr_rgba8(w, h, 255));
    let jpg = enc.encode().expect("RGB10A2 PQ HDR+SDR encode");
    let out = decode_full_boost(&jpg);
    let peak = sample_f32(&out, 48, 32)[0] * SDR_WHITE_NITS;
    assert!(
        (1300.0..=1700.0).contains(&peak),
        "RGB10A2 PQ HDR+SDR peak expected ~1500 nits, got {peak:.1}"
    );
}

#[test]
fn encode_decode_rgb10a2_hlg_hdr_only() {
    let (w, h) = (64u32, 64u32);
    let code_75 = (0.75f32 * 1023.0).round() as u32;
    let mut bytes = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let c = if x < w / 2 { code_75 } else { 1023 };
            bytes.extend_from_slice(&pack_rgb10a2(c, c, c, 3));
        }
    }
    let hdr = pixel_buffer_from_vec(
        bytes,
        w,
        h,
        PixelFormat::RGB10A2,
        ColorPrimaries::Bt2020,
        TransferFunction::Hlg(HlgMode::Scene),
    )
    .unwrap();

    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr);
    let jpg = enc.encode().expect("RGB10A2 HLG encode");
    let out = decode_full_boost(&jpg);
    let peak = sample_f32(&out, 48, 32)[0] * SDR_WHITE_NITS;
    assert!(
        (850.0..=1150.0).contains(&peak),
        "RGB10A2 HLG peak expected ~1000 nits, got {peak:.1}"
    );
}

#[test]
fn encode_decode_p010_pq_and_hlg_via_set_hdr_planar() {
    let (w, h) = (64u32, 64u32);
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let uv_fmt = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();

    let pq_203 = ultrahdr_core::color::transfer::pq_oetf(203.0 / 10000.0);
    let pq_1500 = ultrahdr_core::color::transfer::pq_oetf(1500.0 / 10000.0);
    let y_lo = (64.0 + 876.0 * pq_203).round() as u16;
    let y_hi = (64.0 + 876.0 * pq_1500).round() as u16;
    let mut y_bytes = Vec::with_capacity((w * h * 2) as usize);
    for _y in 0..h {
        for x in 0..w {
            let v = (if x < w / 2 { y_lo } else { y_hi }) << 6;
            y_bytes.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let neutral: u16 = 512u16 << 6;
    let mut uv_bytes = Vec::with_capacity((w * h) as usize);
    for _ in 0..((w / 2) * (h / 2)) {
        uv_bytes.extend_from_slice(&neutral.to_ne_bytes());
        uv_bytes.extend_from_slice(&neutral.to_ne_bytes());
    }

    let yp = PlaneView::new(&y_bytes, w, h, w as usize * 2, y_fmt).unwrap();
    let uvp = PlaneView::new(&uv_bytes, w / 2, h / 2, w as usize * 2, uv_fmt).unwrap();
    let p010_pq = PlanarView::new(w, h, &[yp, uvp])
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

    let mut enc = Encoder::new();
    enc.set_hdr_planar(&p010_pq).expect("set_hdr_planar PQ");
    let jpg = enc.encode().expect("P010 PQ encode");
    let out = decode_full_boost(&jpg);
    let peak = sample_f32(&out, 48, 32)[0] * SDR_WHITE_NITS;
    assert!(
        (1300.0..=1700.0).contains(&peak),
        "P010 PQ peak expected ~1500 nits, got {peak:.1}"
    );

    // P010 HLG (narrow: 0.75 -> 721, 1.0 -> 940)
    let mut y_hlg = Vec::with_capacity((w * h * 2) as usize);
    for _y in 0..h {
        for x in 0..w {
            let v = (if x < w / 2 { 721u16 } else { 940u16 }) << 6;
            y_hlg.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let yp_hlg = PlaneView::new(&y_hlg, w, h, w as usize * 2, y_fmt).unwrap();
    let p010_hlg = PlanarView::new(w, h, &[yp_hlg, uvp])
        .unwrap()
        .with_color(ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Narrow,
            AlphaMode::None,
            None,
        ))
        .with_matrix_coefficients(MatrixCoefficients::BT2020_NCL)
        .with_chroma_siting(ChromaSiting::TopLeft);

    let mut enc_hlg = Encoder::new();
    enc_hlg
        .set_hdr_planar(&p010_hlg)
        .expect("set_hdr_planar HLG");
    let jpg_hlg = enc_hlg.encode().expect("P010 HLG encode");
    let out_hlg = decode_full_boost(&jpg_hlg);
    let peak_hlg = sample_f32(&out_hlg, 48, 32)[0] * SDR_WHITE_NITS;
    assert!(
        (850.0..=1150.0).contains(&peak_hlg),
        "P010 HLG peak expected ~1000 nits, got {peak_hlg:.1}"
    );
}

#[test]
fn encode_accepts_diverse_sdr_formats_and_planar_nv12() {
    let (w, h) = (32u32, 32u32);
    // 4.0x linear HDR
    let mut hdr_bytes = Vec::with_capacity((w * h * 16) as usize);
    for _ in 0..(w * h) {
        for v in [4.0f32, 4.0, 4.0, 1.0] {
            hdr_bytes.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let make_hdr = || {
        pixel_buffer_from_vec(
            hdr_bytes.clone(),
            w,
            h,
            PixelFormat::RGBAF32,
            ColorPrimaries::Bt709,
            TransferFunction::Linear,
        )
        .unwrap()
    };

    // GRAY8, RGB16, BGRA8, RGBX8, RGBAF32, RGBF32, Narrow RGB8, AdobeRgb RGB16
    let sdr_variants: Vec<(&str, PixelBuffer)> = vec![
        (
            "GRAY8",
            pixel_buffer_from_vec(
                vec![255u8; (w * h) as usize],
                w,
                h,
                PixelFormat::GRAY8,
                ColorPrimaries::Bt709,
                TransferFunction::Srgb,
            )
            .unwrap(),
        ),
        (
            "RGB16",
            pixel_buffer_from_vec(
                (0..(w * h * 3))
                    .flat_map(|_| 65535u16.to_ne_bytes())
                    .collect(),
                w,
                h,
                PixelFormat::RGB16,
                ColorPrimaries::Bt709,
                TransferFunction::Srgb,
            )
            .unwrap(),
        ),
        (
            "BGRA8",
            pixel_buffer_from_vec(
                vec![255u8; (w * h * 4) as usize],
                w,
                h,
                PixelFormat::BGRA8,
                ColorPrimaries::Bt709,
                TransferFunction::Srgb,
            )
            .unwrap(),
        ),
        (
            "RGBX8",
            pixel_buffer_from_vec(
                vec![255u8; (w * h * 4) as usize],
                w,
                h,
                PixelFormat::RGBX8,
                ColorPrimaries::Bt709,
                TransferFunction::Srgb,
            )
            .unwrap(),
        ),
        (
            "RGBAF32",
            pixel_buffer_from_vec(
                (0..(w * h))
                    .flat_map(|_| {
                        [1.0f32, 1.0, 1.0, 1.0]
                            .into_iter()
                            .flat_map(f32::to_ne_bytes)
                    })
                    .collect(),
                w,
                h,
                PixelFormat::RGBAF32,
                ColorPrimaries::Bt709,
                TransferFunction::Linear,
            )
            .unwrap(),
        ),
        (
            "RGBF32",
            pixel_buffer_from_vec(
                (0..(w * h * 3))
                    .flat_map(|_| 1.0f32.to_ne_bytes())
                    .collect(),
                w,
                h,
                PixelFormat::RGBF32,
                ColorPrimaries::Bt709,
                TransferFunction::Linear,
            )
            .unwrap(),
        ),
        (
            "AdobeRgb_RGB16",
            pixel_buffer_from_vec(
                (0..(w * h * 3))
                    .flat_map(|_| 65535u16.to_ne_bytes())
                    .collect(),
                w,
                h,
                PixelFormat::RGB16,
                ColorPrimaries::AdobeRgb,
                TransferFunction::Gamma22,
            )
            .unwrap(),
        ),
    ];

    for (label, sdr) in sdr_variants {
        let mut enc = Encoder::new();
        enc.set_hdr_image(make_hdr()).set_sdr_image(sdr);
        let jpg = enc
            .encode()
            .unwrap_or_else(|e| panic!("encode failed for SDR {label}: {e}"));
        let out = decode_full_boost(&jpg);
        let px = sample_f32(&out, 16, 16);
        assert!(
            (px[0] - 4.0).abs() < 0.35,
            "SDR {label}: expected reconstructed ~4.0 linear, got {}",
            px[0]
        );
    }

    // NV12 SDR via set_sdr_planar
    let y_data = vec![235u8; (w * h) as usize];
    let uv_data = vec![128u8; (w * h / 2) as usize];
    let yp = PlaneView::new(
        &y_data,
        w,
        h,
        w as usize,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let uvp = PlaneView::new(
        &uv_data,
        w / 2,
        h / 2,
        w as usize,
        PlaneFormat::new(PlaneRole::CbCr, SampleType::U8)
            .try_with_subsampling(2, 2)
            .unwrap(),
    )
    .unwrap();
    let nv12 = PlanarView::new(w, h, &[yp, uvp])
        .unwrap()
        .with_color(ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Narrow,
            AlphaMode::None,
            None,
        ))
        .with_matrix_coefficients(MatrixCoefficients::BT709)
        .with_chroma_siting(ChromaSiting::Center);

    let mut enc = Encoder::new();
    enc.set_hdr_image(make_hdr())
        .set_sdr_planar(&nv12)
        .expect("set_sdr_planar NV12");
    let jpg = enc.encode().expect("encode with NV12 SDR");
    let out = decode_full_boost(&jpg);
    assert!((sample_f32(&out, 16, 16)[0] - 4.0).abs() < 0.35);
}

#[test]
fn encode_handles_non_substitutable_icc_via_lcms_and_refuses_untagged() {
    let (w, h) = (32u32, 32u32);

    // 1. Display P3 ICC with AbsoluteColorimetric intent — refused by
    //    ultrahdr-core's zero-CMS substitution (and unsupported by moxcms),
    //    exercising ultrahdr-rs's zenpixels-convert `Lcms` backend directly.
    let p3_icc: Arc<[u8]> = Arc::from(zenpixels_convert::icc_profiles::DISPLAY_P3_V2);
    let icc_abs_spec = ZenFormat::new(
        PixelFormat::RGB8,
        ColorSpace::icc(
            p3_icc,
            3,
            AlphaMode::None,
            RenderingIntent::AbsoluteColorimetric,
        ),
    )
    .unwrap();
    let sdr_icc_abs =
        PixelBuffer::from_bytes(vec![255u8; (w * h * 3) as usize], w, h, icc_abs_spec).unwrap();
    // Confirm ultrahdr-core refuses it (no CMS) while ultrahdr-rs Encoder converts via Lcms!
    assert!(ultrahdr_core::validate_ultrahdr_image(&sdr_icc_abs).is_err());

    let mut hdr_bytes = Vec::with_capacity((w * h * 16) as usize);
    for _ in 0..(w * h) {
        for v in [3.0f32, 3.0, 3.0, 1.0] {
            hdr_bytes.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let make_hdr = || {
        pixel_buffer_from_vec(
            hdr_bytes.clone(),
            w,
            h,
            PixelFormat::RGBAF32,
            ColorPrimaries::Bt709,
            TransferFunction::Linear,
        )
        .unwrap()
    };

    let mut enc = Encoder::new();
    enc.set_hdr_image(make_hdr()).set_sdr_image(sdr_icc_abs);
    let jpg = enc
        .encode()
        .expect("Encoder handles AbsoluteColorimetric ICC via Lcms");
    let out = decode_full_boost(&jpg);
    assert!((sample_f32(&out, 16, 16)[0] - 3.0).abs() < 0.35);

    // 2. Non-D65 ICC profile (BT.470M Illuminant C via SynthesizedIcc) with
    //    RelativeColorimetric intent — also exercises Lcms cross-sample-type
    //    U16 -> RGBAF32 linear conversion.
    let bt470m_icc =
        match zenpixels_convert::icc_profiles::SynthesizedIcc::for_cicp(Cicp::new(4, 4, 0, true)) {
            zenpixels_convert::icc_profiles::SynthesizedIcc::Profile(bytes) => {
                Arc::<[u8]>::from(bytes.as_ref())
            }
            other => panic!("expected synthesized BT.470M ICC profile, got {other:?}"),
        };
    let icc_u16_spec = ZenFormat::new(
        PixelFormat::RGB16,
        ColorSpace::icc(
            bt470m_icc,
            3,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap();
    let sdr_u16_icc = PixelBuffer::from_bytes(
        (0..(w * h * 3))
            .flat_map(|_| 65535u16.to_ne_bytes())
            .collect(),
        w,
        h,
        icc_u16_spec,
    )
    .unwrap();
    let mut enc2 = Encoder::new();
    enc2.set_hdr_image(make_hdr()).set_sdr_image(sdr_u16_icc);
    let jpg2 = enc2.encode().expect("Encoder handles U16 ICC via Lcms");
    let out2 = decode_full_boost(&jpg2);
    assert!((sample_f32(&out2, 16, 16)[0] - 3.0).abs() < 0.35);

    // Untagged input is refused even in ultrahdr-rs
    let untagged_spec = ZenFormat::new(
        PixelFormat::RGBA8,
        ColorSpace::untagged(4, AlphaMode::Straight),
    )
    .unwrap();
    let untagged =
        PixelBuffer::from_bytes(vec![128u8; (w * h * 4) as usize], w, h, untagged_spec).unwrap();
    let mut bad_enc = Encoder::new();
    bad_enc.set_hdr_image(untagged);
    assert!(bad_enc.encode().is_err());
}

#[test]
fn decoded_linear_float_converts_to_rgb10a2_pq_hlg_rgb16_and_p010() {
    let (w, h) = (32u32, 32u32);
    let mut hdr_bytes = Vec::with_capacity((w * h * 16) as usize);
    for _ in 0..(w * h) {
        for v in [4.0f32, 4.0, 4.0, 1.0] {
            hdr_bytes.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let hdr = pixel_buffer_from_vec(
        hdr_bytes,
        w,
        h,
        PixelFormat::RGBAF32,
        ColorPrimaries::Bt709,
        TransferFunction::Linear,
    )
    .unwrap();
    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr)
        .set_sdr_image(make_sdr_rgba8(w, h, 255));
    let jpg = enc.encode().unwrap();

    let dec = Decoder::new(&jpg).unwrap();
    let meta = dec.metadata().unwrap();
    let full_boost = 2.0f32
        .powf((meta.alternate_hdr_headroom().to_f64() as f32).max(0.0))
        .max(1.0);
    let linear_hdr = dec
        .decode_hdr_with_format(full_boost, HdrOutputFormat::LinearFloat)
        .unwrap();
    assert_eq!(
        linear_hdr.format().color().diffuse_white(),
        Some(DiffuseWhite::BT2408)
    );

    let policy = ConvertPolicy::codec_fit()
        .with_diffuse_white(DiffuseWhite::BT2408)
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT);

    // 1. LinearFloat -> RGB10A2 BT.2020 PQ
    let dst_pq10 = ZenFormat::new(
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
    let pq10 = PixelPlan::convert(&linear_hdr.as_view(), &dst_pq10, &policy).unwrap();
    let word = u32::from_le_bytes(pq10.as_view().row(16)[0..4].try_into().unwrap());
    let r10 = word & 0x3ff;
    let expected_r10 = nits_to_pq10(4.0 * SDR_WHITE_NITS);
    assert!(
        r10.abs_diff(expected_r10) <= 25,
        "decoded RGB10A2 PQ r10={r10}, expected ~{expected_r10}"
    );

    // 2. LinearFloat -> RGB10A2 BT.2020 HLG
    let dst_hlg10 = ZenFormat::new(
        PixelFormat::RGB10A2,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let hlg10 = PixelPlan::convert(&linear_hdr.as_view(), &dst_hlg10, &policy).unwrap();
    assert_eq!(hlg10.width(), w);

    // 3. LinearFloat -> RGB16 BT.2020 PQ
    let dst_pq16 = ZenFormat::new(
        PixelFormat::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let pq16_policy = policy
        .clone()
        .with_alpha(zenpixels_convert::AlphaPolicy::DiscardUnchecked);
    let pq16 = PixelPlan::convert(&linear_hdr.as_view(), &dst_pq16, &pq16_policy).unwrap();
    assert_eq!(pq16.width(), w);

    // 4. LinearFloat -> P010 BT.2020 PQ Narrow via PlanarCapturePlan
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let uv_fmt = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();
    // CICP: BT.2020 primaries (9), PQ transfer (16), BT.2020 NCL matrix (9), narrow (false).
    let cicp = Cicp::new(9, 16, 9, false);
    let cap_spec =
        PlanarCaptureSpec::full_frame(w, h, [y_fmt, uv_fmt], ChromaSiting::TopLeft, cicp);
    let plan = PlanarCapturePlan::build(linear_hdr.format(), cap_spec, &pq16_policy).unwrap();
    let mut scratch = CaptureScratch::owned();
    let p010_out = plan
        .capture_to_buf(linear_hdr.as_view(), &mut scratch)
        .unwrap();
    assert_eq!(p010_out.width(), w);
    assert_eq!(p010_out.planes().len(), 2);
}

#[test]
fn zero_reencode_metadata_rewrite_preserves_components() {
    let (w, h) = (32u32, 32u32);
    let mut hdr_bytes = Vec::with_capacity((w * h * 16) as usize);
    for _ in 0..(w * h) {
        for v in [3.0f32, 3.0, 3.0, 1.0] {
            hdr_bytes.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let hdr = pixel_buffer_from_vec(
        hdr_bytes,
        w,
        h,
        PixelFormat::RGBAF32,
        ColorPrimaries::Bt709,
        TransferFunction::Linear,
    )
    .unwrap();
    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr)
        .set_sdr_image(make_sdr_rgba8(w, h, 255));
    let original = enc.encode().unwrap();

    let dec = Decoder::new(&original).unwrap();
    let base_jpeg = dec.primary_jpeg().unwrap();
    let gm_jpeg = dec.gainmap_jpeg().unwrap();
    let meta = dec.metadata().unwrap().clone();

    let rewritten = encode_ultrahdr_with_metadata_policy(
        base_jpeg,
        gm_jpeg,
        &meta,
        ColorPrimaries::Bt709,
        &zencodec::MetadataPolicy::ColorAndRotation,
    )
    .expect("zero-reencode metadata rewrite");

    let dec2 = Decoder::new(&rewritten).unwrap();
    assert!(dec2.is_ultrahdr());
    assert_eq!(
        dec.decode_hdr(3.0).unwrap().as_strided().unwrap().0,
        dec2.decode_hdr(3.0).unwrap().as_strided().unwrap().0,
        "zero-reencode metadata rewrite must preserve reconstructed HDR pixels bit-for-bit"
    );
}
