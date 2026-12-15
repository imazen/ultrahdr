//! Table-driven pixel-format, planar, rejection, and cancellation tests for `ultrahdr-core`.

use std::sync::Arc;
use ultrahdr_core::gainmap::apply::{HdrOutputFormat, apply_gainmap};
use ultrahdr_core::gainmap::compute::{GainMapConfig, compute_gainmap};
use ultrahdr_core::{
    ColorPrimaries as CP, Error, PixelBuffer, PixelFormat as PF, TransferFunction as TF,
    Unstoppable, descriptor_for, pixel_buffer_from_planar, pixel_buffer_from_planar_with_stop,
    pixel_buffer_from_vec,
};
use zenpixels::{
    AlphaMode as A, BitPacking as BP, ChromaSiting, ColorSpace as CS, HlgMode,
    MatrixCoefficients as MC, PixelFormat as ZF, PlanarView, PlaneFormat, PlaneRole as PR,
    PlaneView, Primaries as P, RenderingIntent as RI, SampleType as ST, SignalRange as SR,
    Transfer as T,
};

fn pack10(c: u32) -> [u8; 4] {
    ((c & 0x3ff) | ((c & 0x3ff) << 10) | ((c & 0x3ff) << 20) | (3 << 30)).to_le_bytes()
}
fn pq(nits: f32) -> f32 {
    ultrahdr_core::color::transfer::pq_oetf((nits / 10000.0).clamp(0.0, 1.0))
}
fn f32_px(buf: &PixelBuffer, x: u32, y: u32) -> [f32; 4] {
    let v = buf.as_view();
    let o = x as usize * 16;
    [0, 4, 8, 12].map(|k| f32::from_ne_bytes(v.row(y)[o + k..o + k + 4].try_into().unwrap()))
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
fn packed_hdr_formats_roundtrip_gainmap_luminance() {
    let (w, h) = (32, 32);
    let sdr = fill(w, h, PF::RGBA8, CS::SRGB_ALPHA, &[255; 4]);
    let cfg = GainMapConfig {
        scale_factor: 1,
        max_boost: 10.0,
        alternate_hdr_headroom: 10.0,
        ..Default::default()
    };
    let (c203, c1000) = (
        (pq(203.0) * 1023.0).round() as u32,
        (pq(1000.0) * 1023.0).round() as u32,
    );
    let h75 = (0.75 * 1023.0f32).round() as u32;
    let f3 = |v: f32| [v; 3].map(f32::to_ne_bytes).concat();
    let (p203, p1k, ph75, ph1) = (pack10(c203), pack10(c1000), pack10(h75), pack10(1023));
    let (l1, l4) = (f3(1.0), f3(4.0));
    type HdrCase<'a> = (&'a str, PF, CP, TF, &'a [u8], &'a [u8], f32, f32);
    let cases: [HdrCase<'_>; 3] = [
        (
            "RGB10A2-PQ",
            PF::RGB10A2,
            CP::Bt2020,
            TF::Pq,
            &p203,
            &p1k,
            1000.0 / 203.0,
            0.12,
        ),
        (
            "RGB10A2-HLG",
            PF::RGB10A2,
            CP::Bt2020,
            TF::Hlg(HlgMode::Scene),
            &ph75,
            &ph1,
            1000.0 / 203.0,
            0.20,
        ),
        (
            "RGBF32-Lin",
            PF::RGBF32,
            CP::Bt709,
            TF::Linear,
            &l1,
            &l4,
            4.0,
            0.10,
        ),
    ];
    for (name, fmt, cp, tf, lp, rp, exp_r, tol) in cases {
        let hdr = pixel_buffer_from_vec(split(w, h, lp, rp), w, h, fmt, cp, tf).unwrap();
        let (gm, meta) = compute_gainmap(&hdr, &sdr, &cfg, Unstoppable).expect(name);
        let rec = apply_gainmap(
            &sdr,
            &gm,
            &meta,
            10.0,
            HdrOutputFormat::LinearFloat,
            Unstoppable,
        )
        .expect(name);
        let (l, r) = (f32_px(&rec, 8, 16)[0], f32_px(&rec, 24, 16)[0]);
        assert!(
            (l - 1.0).abs() < tol && (r - exp_r).abs() < tol,
            "{name}: {l:.3}/{r:.3}"
        );
    }
}

#[test]
fn packed_narrow_hlg_matches_independent_u16_reference() {
    use zenpixels::{DiffuseWhite, HlgRendering};
    use zenpixels_convert::{ConvertPolicy, PixelPlan};

    // Python binary64 oracle in reference/packed_narrow_hlg.py. The columns
    // are packed HLG input, decoded linear U16, gain-map U8, and reconstructed
    // linear U16. A linear U16 code covers 0..1624 cd/m² (8 × 203) and rounds
    // to nearest. Both comparisons require exact code equality.
    let oracle: [(u16, u16, u8, u16); 8] = [
        (4_096, 0, 25, 0),
        (8_192, 20, 30, 19),
        (18_112, 388, 76, 385),
        (32_128, 2_046, 129, 2_039),
        (39_840, 4_220, 155, 4_264),
        (46_144, 8_198, 179, 8_306),
        (53_152, 17_946, 207, 17_926),
        (60_160, 40_354, 237, 40_677),
    ];
    let (w, h) = (24, 4);
    let pixels = oracle
        .iter()
        .cycle()
        .take((w * h) as usize)
        .flat_map(|&(code, _, _, _)| [code, code, code, u16::MAX])
        .flat_map(u16::to_ne_bytes)
        .collect();
    let color = CS::rgb(
        P::Bt2020,
        T::Hlg(HlgMode::Scene),
        SR::Narrow,
        A::Straight,
        None,
    );
    let hdr = PixelBuffer::from_bytes(pixels, w, h, ZF::new(PF::RGBA16, color).unwrap()).unwrap();
    let sdr = fill(w, h, PF::RGBA8, CS::SRGB_ALPHA, &[255; 4]);
    let linear_format = descriptor_for(PF::RGBAF32, CP::Bt2020, TF::Linear)
        .with_diffuse_white(DiffuseWhite::BT2408);
    let policy =
        ConvertPolicy::working_linear().with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT);
    let decoded = PixelPlan::convert(&hdr.as_view(), &linear_format, &policy).unwrap();
    let cfg = GainMapConfig {
        scale_factor: 1,
        min_boost: 1.0 / 128.0,
        max_boost: 8.0,
        alternate_hdr_headroom: 8.0,
        ..Default::default()
    };
    let (map, metadata) = compute_gainmap(&hdr, &sdr, &cfg, Unstoppable).unwrap();
    let reconstructed = apply_gainmap(
        &sdr,
        &map,
        &metadata,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .unwrap();
    let quantize_u16 = |sample: f32| (f64::from(sample) * 65_535.0 / 8.0).round() as u16;
    for y in 0..h {
        for x in 0..w {
            let (code, decoded_u16, gain, reconstructed_u16) = oracle[x as usize % oracle.len()];
            let [r, g, b, alpha] = f32_px(&decoded, x, y);
            assert_eq!(
                [r, g, b].map(quantize_u16),
                [decoded_u16; 3],
                "HLG decode at {code}"
            );
            assert_eq!(alpha, 1.0);
            assert_eq!(map.data[(y * w + x) as usize], gain, "gain code at {code}");
            let [r, g, b, alpha] = f32_px(&reconstructed, x, y);
            assert_eq!(
                [r, g, b].map(quantize_u16),
                [reconstructed_u16; 3],
                "HLG reconstruction at {code}",
            );
            assert_eq!(alpha, 1.0);
        }
    }
}

#[test]
fn packed_sdr_formats_table_apply_and_compute() {
    let (w, h) = (16, 16);
    let hdr_px = [2.0f32, 2.0, 2.0, 1.0].map(f32::to_ne_bytes).concat();
    let hdr = fill(w, h, PF::RGBAF32, CS::LINEAR_SRGB_ALPHA, &hdr_px);
    let cfg = GainMapConfig {
        scale_factor: 1,
        max_boost: 12.0,
        alternate_hdr_headroom: 12.0,
        ..Default::default()
    };
    let u16_3 = [32896u16; 3].map(u16::to_ne_bytes).concat();
    let u16_4 = [32896u16, 32896, 32896, u16::MAX]
        .map(u16::to_ne_bytes)
        .concat();
    let u10 = [512u16, 512, 512, 1023].map(u16::to_ne_bytes).concat();
    let u12 = [2048u16, 2048, 2048, 4095].map(u16::to_ne_bytes).concat();
    let p010 = [512u16 << 6, 512 << 6, 512 << 6, 1023 << 6]
        .map(u16::to_ne_bytes)
        .concat();
    let rgb565 = ((16u16 << 11) | (32u16 << 5) | 16u16).to_ne_bytes();
    let undef = CS::rgb(P::Bt709, T::Srgb, SR::Full, A::Undefined, None);
    let narrow = CS::rgb(P::Bt709, T::Srgb, SR::Narrow, A::Straight, None);
    let p3 = CS::rgb(P::DisplayP3, T::Srgb, SR::Full, A::Straight, None);
    let adobe = CS::rgb(P::AdobeRgb, T::AdobeRgb, SR::Full, A::Straight, None);
    let icc = CS::icc(
        Arc::from(zenpixels_convert::icc_profiles::DISPLAY_P3_V2),
        3,
        A::None,
        RI::Perceptual,
    );
    let pk = |bp| PF::RGBA16.try_with_packing(bp).unwrap();

    let cases: [(&str, PF, CS, &[u8], f32); 16] = [
        (
            "BGRA8",
            PF::BGRA8,
            CS::SRGB_ALPHA,
            &[128, 128, 128, 200],
            200.0 / 255.0,
        ),
        ("BGR8", PF::BGR8, CS::SRGB, &[128, 128, 128], 1.0),
        ("RGBX8", PF::RGBX8, undef.clone(), &[128, 128, 128, 7], 1.0),
        ("BGRX8", PF::BGRX8, undef, &[128, 128, 128, 9], 1.0),
        ("GRAY8", PF::GRAY8, CS::GRAY_SRGB, &[128], 1.0),
        (
            "GRAYA8",
            PF::GRAYA8,
            CS::gray(T::Srgb, SR::Full, A::Straight, None),
            &[128, 180],
            180.0 / 255.0,
        ),
        ("RGB16", PF::RGB16, CS::SRGB, &u16_3, 1.0),
        ("RGBA16", PF::RGBA16, CS::SRGB_ALPHA, &u16_4, 1.0),
        ("U10_LSB", pk(BP::U10_LSB), CS::SRGB_ALPHA, &u10, 1.0),
        ("U12_LSB", pk(BP::U12_LSB), CS::SRGB_ALPHA, &u12, 1.0),
        ("P010-pk", pk(BP::P010), CS::SRGB_ALPHA, &p010, 1.0),
        ("RGB565", PF::RGB565, CS::SRGB, &rgb565, 1.0),
        ("Narrow8", PF::RGBA8, narrow, &[126, 126, 126, 255], 1.0),
        ("P3", PF::RGBA8, p3, &[128, 128, 128, 255], 1.0),
        ("AdobeRGB", PF::RGBA8, adobe, &[128, 128, 128, 255], 1.0),
        ("ICC-P3", PF::RGB8, icc, &[128, 128, 128], 1.0),
    ];
    for (name, fmt, cs, px, exp_a) in cases {
        let sdr = fill(w, h, fmt, cs, px);
        let (gm, meta) = compute_gainmap(&hdr, &sdr, &cfg, Unstoppable).expect(name);
        let rec = apply_gainmap(
            &sdr,
            &gm,
            &meta,
            12.0,
            HdrOutputFormat::LinearFloat,
            Unstoppable,
        )
        .expect(name);
        let p = f32_px(&rec, 8, 8);
        assert!(
            (p[0] - 2.0).abs() < 0.15 && (p[3] - exp_a).abs() < 0.02,
            "{name}: {p:?}"
        );
    }
}

#[test]
fn planar_inputs_reconstruct_linear_bt2408() {
    let (w, h) = (32u32, 32u32);
    let yf = PlaneFormat::new(PR::Y, ST::U16)
        .try_with_packing(BP::P010)
        .unwrap();
    let uvf = PlaneFormat::new(PR::CbCr, ST::U16)
        .try_with_packing(BP::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();
    let uvb: Vec<u8> = (0..512).flat_map(|_| (512u16 << 6).to_le_bytes()).collect();
    let (p203, p1k) = (pq(203.0), pq(1000.0));
    let p010 = [
        (
            "P010-PQ-N",
            T::Pq,
            SR::Narrow,
            (64.0 + 876.0 * p203).round() as u16,
            (64.0 + 876.0 * p1k).round() as u16,
        ),
        (
            "P010-PQ-F",
            T::Pq,
            SR::Full,
            (1023.0 * p203).round() as u16,
            (1023.0 * p1k).round() as u16,
        ),
        ("P010-HLG-N", T::Hlg(HlgMode::Scene), SR::Narrow, 721, 940),
    ];
    for (name, tf, sr, yl, yr) in p010 {
        let yb = split(w, h, &(yl << 6).to_le_bytes(), &(yr << 6).to_le_bytes());
        let pl = [
            PlaneView::new(&yb, w, h, 64, yf).unwrap(),
            PlaneView::new(&uvb, 16, 16, 64, uvf).unwrap(),
        ];
        let pv = PlanarView::new(w, h, &pl)
            .unwrap()
            .with_color(CS::rgb(P::Bt2020, tf, sr, A::None, None))
            .with_matrix_coefficients(MC::BT2020_NCL)
            .with_chroma_siting(ChromaSiting::TopLeft);
        let b = pixel_buffer_from_planar(&pv).expect(name);
        let (l, r) = (f32_px(&b, 8, 16)[0], f32_px(&b, 24, 16)[0]);
        assert!(
            (l - 1.0).abs() < 0.08 && (r - 1000.0 / 203.0).abs() < 0.15,
            "{name}: {l:.3}/{r:.3}"
        );
    }

    // NV12 sRGB + planar RGB + monochrome Y
    let (ny, nuv, pl) = (vec![235u8; 1024], vec![128u8; 512], vec![186u8; 1024]);
    let u8_f = |r| PlaneFormat::new(r, ST::U8);
    let nv_p = [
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
    let nv = PlanarView::new(w, h, &nv_p)
        .unwrap()
        .with_color(CS::rgb(P::Bt709, T::Srgb, SR::Narrow, A::None, None))
        .with_matrix_coefficients(MC::BT709);
    assert!((f32_px(&pixel_buffer_from_planar(&nv).unwrap(), 8, 8)[0] - 1.0).abs() < 0.02);

    let rgb_p = [PR::R, PR::G, PR::B].map(|r| PlaneView::new(&pl, w, h, 32, u8_f(r)).unwrap());
    let rgb_v = PlanarView::new(w, h, &rgb_p).unwrap().with_color(CS::SRGB);
    assert!((f32_px(&pixel_buffer_from_planar(&rgb_v).unwrap(), 8, 8)[0] - 0.5).abs() < 0.03);

    let mono_p = [PlaneView::new(&pl, w, h, 32, u8_f(PR::Y)).unwrap()];
    let mono_v = PlanarView::new(w, h, &mono_p)
        .unwrap()
        .with_color(CS::GRAY_SRGB);
    assert!((f32_px(&pixel_buffer_from_planar(&mono_v).unwrap(), 8, 8)[0] - 0.5).abs() < 0.03);
}

#[cfg(feature = "tonemap")]
#[test]
fn tonemap_handles_rgb10a2_pq_and_gray8() {
    use ultrahdr_core::color::tonemap::tonemap_image_to_srgb8;
    let g = fill(16, 16, PF::GRAY8, CS::GRAY_SRGB, &[186]);
    let tg = tonemap_image_to_srgb8(&g, CP::Bt709).unwrap();
    assert!((tg[0] as i32 - 186).abs() <= 2 && tg[3] == 255);

    let px = pack10((pq(1000.0) * 1023.0).round() as u32);
    let p = fill(
        16,
        16,
        PF::RGB10A2,
        CS::rgb(P::Bt2020, T::Pq, SR::Full, A::Straight, None),
        &px,
    );
    let tp = tonemap_image_to_srgb8(&p, CP::Bt709).unwrap();
    assert!(tp[0] > 200 && tp[3] == 255);
}

#[test]
fn refuses_invalid_color_spaces_and_propagates_cancellation() {
    let sdr = fill(8, 8, PF::RGBA8, CS::SRGB_ALPHA, &[128; 4]);
    let cfg = GainMapConfig {
        scale_factor: 1,
        ..Default::default()
    };
    let icc: Arc<[u8]> = Arc::from(zenpixels_convert::icc_profiles::DISPLAY_P3_V2);
    let bad = [
        (
            "unknown-p",
            PF::RGBA8,
            CS::rgb(P::Unknown, T::Srgb, SR::Full, A::Straight, None),
        ),
        (
            "unknown-t",
            PF::RGBA8,
            CS::rgb(P::Bt709, T::Unknown, SR::Full, A::Straight, None),
        ),
        ("untagged", PF::RGBA8, CS::untagged(4, A::Straight)),
        ("cmyk", PF::CMYK8, CS::cmyk(false, A::None, None)),
        (
            "abs-icc",
            PF::RGB8,
            CS::icc(icc, 3, A::None, RI::AbsoluteColorimetric),
        ),
    ];
    for (name, fmt, cs) in bad {
        let spec = ZF::new(fmt, cs).unwrap();
        let b = PixelBuffer::from_bytes(vec![128; 64 * fmt.bytes_per_pixel()], 8, 8, spec).unwrap();
        assert!(
            compute_gainmap(&b, &sdr, &cfg, Unstoppable).is_err(),
            "{name}"
        );
    }

    let premul = fill(
        8,
        8,
        PF::RGBA8,
        CS::rgb(P::Bt709, T::Srgb, SR::Full, A::Premultiplied, None),
        &[64, 64, 64, 128],
    );
    let (gm, meta) = compute_gainmap(&sdr, &sdr, &cfg, Unstoppable).unwrap();
    assert!(
        apply_gainmap(
            &premul,
            &gm,
            &meta,
            2.0,
            HdrOutputFormat::LinearFloat,
            Unstoppable
        )
        .is_err()
    );

    struct Cancel;
    impl enough::Stop for Cancel {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }
    let y = vec![128u8; 64];
    let p = [PlaneView::new(&y, 8, 8, 8, PlaneFormat::new(PR::Y, ST::U8)).unwrap()];
    let pv = PlanarView::new(8, 8, &p).unwrap().with_color(CS::GRAY_SRGB);
    assert!(matches!(
        pixel_buffer_from_planar_with_stop(&pv, Cancel)
            .unwrap_err()
            .error(),
        Error::Stopped(_)
    ));

    for (f, a) in [
        (PF::RGBA8, A::Straight),
        (PF::RGB8, A::None),
        (PF::RGBX8, A::Undefined),
        (PF::GRAYA8, A::Straight),
    ] {
        assert_eq!(descriptor_for(f, CP::Bt709, TF::Srgb).color().alpha(), a);
    }
}
