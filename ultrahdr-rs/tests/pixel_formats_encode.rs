//! Table-driven encode/decode pixel-format, planar, Lcms ICC, and metadata tests for `ultrahdr-rs`.

use std::sync::Arc;
use ultrahdr_rs::{
    ColorPrimaries as CP, Decoder, Encoder, HdrOutputFormat, PixelBuffer, PixelFormat as PF,
    TransferFunction as TF, encode_ultrahdr_with_metadata_policy, pixel_buffer_from_vec,
};
use zenpixels::{
    AlphaMode as A, BitPacking as BP, ChromaSiting, Cicp, ColorSpace as CS, DiffuseWhite, HlgMode,
    HlgRendering, MatrixCoefficients as MC, PixelFormat as ZF, PlanarView, PlaneFormat,
    PlaneRole as PR, PlaneView, Primaries as P, RenderingIntent as RI, SampleType as ST,
    SignalRange as SR, Transfer as T,
};
use zenpixels_convert::{
    AlphaPolicy, CaptureScratch, ConvertPolicy, PixelPlan, PlanarCapturePlan, PlanarCaptureSpec,
};

fn pack10(c: u32) -> [u8; 4] {
    ((c & 0x3ff) | ((c & 0x3ff) << 10) | ((c & 0x3ff) << 20) | (3 << 30)).to_le_bytes()
}
fn pq(nits: f32) -> f32 {
    ultrahdr_core::color::transfer::pq_oetf((nits / 10000.0).clamp(0.0, 1.0))
}
fn f32_r(buf: &PixelBuffer, x: u32, y: u32) -> f32 {
    let v = buf.as_view();
    let o = x as usize * 16;
    f32::from_ne_bytes(v.row(y)[o..o + 4].try_into().unwrap())
}
fn decode_full(jpg: &[u8]) -> PixelBuffer {
    let dec = Decoder::new(jpg).expect("decode Ultra HDR");
    let h = dec.metadata().unwrap().alternate_hdr_headroom().to_f64() as f32;
    dec.decode_hdr(2.0f32.powf(h.max(0.0)).max(1.0)).unwrap()
}
fn split(w: u32, h: u32, l: &[u8], r: &[u8]) -> Vec<u8> {
    (0..h)
        .flat_map(|_| (0..w).flat_map(move |x| if x < w / 2 { l } else { r }.iter().copied()))
        .collect()
}
fn fill(w: u32, h: u32, f: PF, cs: CS, px: &[u8]) -> PixelBuffer {
    let bytes: Vec<u8> = (0..w * h).flat_map(|_| px.iter().copied()).collect();
    PixelBuffer::from_bytes(bytes, w, h, ZF::new(f, cs).unwrap()).unwrap()
}

#[test]
fn encode_decode_packed_and_planar_hdr_formats() {
    let (w, h) = (64, 64);
    let (p203, p1k) = (pq(203.0), pq(1000.0));
    let (c203, c1k) = (
        (p203 * 1023.0).round() as u32,
        (p1k * 1023.0).round() as u32,
    );
    let h75 = (0.75 * 1023.0f32).round() as u32;
    let white = || fill(w, h, PF::RGBA8, CS::SRGB_ALPHA, &[255; 4]);

    let packed = [
        ("RGB10A2-PQ-hdr", c203, c1k, TF::Pq, false),
        ("RGB10A2-PQ-pair", c203, c1k, TF::Pq, true),
        ("RGB10A2-HLG-hdr", h75, 1023, TF::Hlg(HlgMode::Scene), false),
    ];
    for (name, cl, cr, tf, with_sdr) in packed {
        let data = split(w, h, &pack10(cl), &pack10(cr));
        let hdr = pixel_buffer_from_vec(data, w, h, PF::RGB10A2, CP::Bt2020, tf).unwrap();
        let mut enc = Encoder::new();
        enc.set_hdr_image(hdr)
            .set_gainmap_scale(1)
            .set_quality(95, 95);
        if with_sdr {
            enc.set_sdr_image(white());
        }
        let rec = decode_full(&enc.encode().expect(name));
        let (l, r) = (f32_r(&rec, 16, 32), f32_r(&rec, 48, 32));
        assert!(
            (l - 1.0).abs() < 0.25 && (r - 1000.0 / 203.0).abs() < 0.45,
            "{name}: {l:.3}/{r:.3}"
        );
    }

    let yf = PlaneFormat::new(PR::Y, ST::U16)
        .try_with_packing(BP::P010)
        .unwrap();
    let uvf = PlaneFormat::new(PR::CbCr, ST::U16)
        .try_with_packing(BP::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();
    let uvb: Vec<u8> = (0..2048)
        .flat_map(|_| (512u16 << 6).to_le_bytes())
        .collect();
    let p010 = [
        (
            "P010-PQ",
            T::Pq,
            (64.0 + 876.0 * p203).round() as u16,
            (64.0 + 876.0 * p1k).round() as u16,
        ),
        ("P010-HLG", T::Hlg(HlgMode::Scene), 721, 940),
    ];
    for (name, tf, yl, yr) in p010 {
        let yb = split(w, h, &(yl << 6).to_le_bytes(), &(yr << 6).to_le_bytes());
        let pl = [
            PlaneView::new(&yb, w, h, 128, yf).unwrap(),
            PlaneView::new(&uvb, 32, 32, 128, uvf).unwrap(),
        ];
        let pv = PlanarView::new(w, h, &pl)
            .unwrap()
            .with_color(CS::rgb(P::Bt2020, tf, SR::Narrow, A::None, None))
            .with_matrix_coefficients(MC::BT2020_NCL)
            .with_chroma_siting(ChromaSiting::TopLeft);
        let mut enc = Encoder::new();
        enc.set_hdr_planar(&pv)
            .expect(name)
            .set_sdr_image(white())
            .set_gainmap_scale(1)
            .set_quality(95, 95);
        let rec = decode_full(&enc.encode().expect(name));
        let (l, r) = (f32_r(&rec, 16, 32), f32_r(&rec, 48, 32));
        assert!(
            (l - 1.0).abs() < 0.25 && (r - 1000.0 / 203.0).abs() < 0.45,
            "{name}: {l:.3}/{r:.3}"
        );
    }
}

#[test]
fn encode_diverse_sdr_formats_planar_nv12_and_lcms_icc() {
    let (w, h) = (32, 32);
    let hdr_px = [2.0f32, 2.0, 2.0, 1.0].map(f32::to_ne_bytes).concat();
    let mk_hdr = || fill(w, h, PF::RGBAF32, CS::LINEAR_SRGB_ALPHA, &hdr_px);
    let u16_3 = [48000u16; 3].map(u16::to_ne_bytes).concat();
    let f3 = [0.5f32; 3].map(f32::to_ne_bytes).concat();
    let narrow = CS::rgb(P::Bt709, T::Srgb, SR::Narrow, A::Straight, None);
    let p3 = CS::rgb(P::DisplayP3, T::Srgb, SR::Full, A::Straight, None);
    let bt2020 = CS::rgb(P::Bt2020, T::Srgb, SR::Full, A::Straight, None);
    let icc = CS::icc(
        Arc::from(zenpixels_convert::icc_profiles::DISPLAY_P3_V2),
        3,
        A::None,
        RI::AbsoluteColorimetric,
    );

    let cases: [(&str, PF, CS, &[u8]); 8] = [
        ("BGRA8", PF::BGRA8, CS::SRGB_ALPHA, &[186, 186, 186, 255]),
        ("RGB16", PF::RGB16, CS::SRGB, &u16_3),
        ("GRAY8", PF::GRAY8, CS::GRAY_SRGB, &[186]),
        ("RGBF32", PF::RGBF32, CS::LINEAR_SRGB, &f3),
        ("Narrow8", PF::RGBA8, narrow, &[180, 180, 180, 255]),
        ("P3", PF::RGBA8, p3, &[186, 186, 186, 255]),
        ("Bt2020", PF::RGBA8, bt2020, &[186, 186, 186, 255]),
        ("ICC-Lcms", PF::RGB8, icc.clone(), &[186, 186, 186]),
    ];
    for (name, fmt, cs, px) in cases {
        let mut enc = Encoder::new();
        enc.set_hdr_image(mk_hdr())
            .set_sdr_image(fill(w, h, fmt, cs, px))
            .set_gainmap_scale(1)
            .set_quality(95, 95);
        let rec = decode_full(&enc.encode().expect(name));
        assert!((f32_r(&rec, 16, 16) - 2.0).abs() < 0.35, "{name}");
    }

    // Lcms ICC as HDR + untagged refusal + NV12 planar SDR
    let mut enc = Encoder::new();
    enc.set_hdr_image(fill(w, h, PF::RGB8, icc, &[220; 3]))
        .set_quality(95, 95);
    assert!(
        Decoder::new(&enc.encode().expect("Lcms HDR"))
            .unwrap()
            .is_ultrahdr()
    );

    let mut bad = Encoder::new();
    bad.set_hdr_image(fill(
        w,
        h,
        PF::RGBA8,
        CS::untagged(4, A::Straight),
        &[128; 4],
    ));
    assert!(bad.encode().is_err());

    let (ny, nuv) = (vec![180u8; 1024], vec![128u8; 512]);
    let u8_f = |r| PlaneFormat::new(r, ST::U8);
    let pl = [
        PlaneView::new(&ny, w, h, 32, u8_f(PR::Y)).unwrap(),
        PlaneView::new(
            &nuv,
            16,
            16,
            32,
            u8_f(PR::CbCr).try_with_subsampling(2, 2).unwrap(),
        )
        .unwrap(),
    ];
    let nv12 = PlanarView::new(w, h, &pl)
        .unwrap()
        .with_color(CS::rgb(P::Bt709, T::Srgb, SR::Narrow, A::None, None))
        .with_matrix_coefficients(MC::BT709);
    let mut enc = Encoder::new();
    enc.set_hdr_image(mk_hdr())
        .set_sdr_planar(&nv12)
        .unwrap()
        .set_gainmap_scale(1);
    assert!(Decoder::new(&enc.encode().unwrap()).unwrap().is_ultrahdr());
}

#[test]
fn downstream_output_conversion_and_metadata_rewrite() {
    let (w, h) = (32, 32);
    let px = [3.0f32, 3.0, 3.0, 1.0].map(f32::to_ne_bytes).concat();
    let mut enc = Encoder::new();
    enc.set_hdr_image(fill(w, h, PF::RGBAF32, CS::LINEAR_SRGB_ALPHA, &px))
        .set_gainmap_scale(1)
        .set_quality(95, 95);
    let jpg = enc.encode().unwrap();
    let dec = Decoder::new(&jpg).unwrap();
    let lin = dec
        .decode_hdr_with_format(4.0, HdrOutputFormat::LinearFloat)
        .unwrap();
    assert_eq!(lin.format().diffuse_white(), Some(DiffuseWhite::BT2408));

    let pol = ConvertPolicy::codec_fit()
        .with_diffuse_white(DiffuseWhite::BT2408)
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT);
    let pq_cs = CS::rgb(P::Bt2020, T::Pq, SR::Full, A::Straight, None);
    let dst_pq = ZF::new(PF::RGB10A2, pq_cs).unwrap();
    assert_eq!(
        PixelPlan::convert(&lin.as_view(), &dst_pq, &pol)
            .unwrap()
            .format()
            .layout(),
        PF::RGB10A2
    );

    let yf = PlaneFormat::new(PR::Y, ST::U16)
        .try_with_packing(BP::P010)
        .unwrap();
    let uvf = PlaneFormat::new(PR::CbCr, ST::U16)
        .try_with_packing(BP::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();
    let spec = PlanarCaptureSpec::full_frame(
        w,
        h,
        [yf, uvf],
        ChromaSiting::TopLeft,
        Cicp::new(9, 16, 9, false),
    );
    let cap = PlanarCapturePlan::build(
        lin.format(),
        spec,
        &pol.with_alpha(AlphaPolicy::DiscardUnchecked),
    )
    .unwrap();
    assert_eq!(
        cap.capture_to_buf(lin.as_view(), &mut CaptureScratch::owned())
            .unwrap()
            .as_view()
            .width(),
        w
    );

    let rew = encode_ultrahdr_with_metadata_policy(
        dec.primary_jpeg().unwrap(),
        dec.gainmap_jpeg().unwrap(),
        dec.metadata().unwrap(),
        CP::Bt709,
        &zencodec::MetadataPolicy::ColorAndRotation,
    )
    .unwrap();
    assert!(Decoder::new(&rew).unwrap().is_ultrahdr());

    #[cfg(feature = "tonemap-bt2446a")]
    {
        let sdr = dec.decode_full_sdr(CP::Bt709).unwrap();
        assert_eq!(sdr.format().layout(), PF::RGBA8);
        assert_eq!(sdr.as_view().row(16)[16 * 4 + 3], 255);
    }
}
