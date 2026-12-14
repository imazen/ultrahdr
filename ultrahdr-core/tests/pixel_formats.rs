//! Format coverage, planar reconstruction, color-honesty refusals, and
//! bit-exact non-regression tests for `ultrahdr-core`.

use std::sync::Arc;
use ultrahdr_core::gainmap::{
    GainMapConfig, HdrOutputFormat, apply_gainmap, compute_gainmap, compute_gainmap_content_fit,
};
use ultrahdr_core::{
    ColorPrimaries, Error, PixelBuffer, PixelFormat, Stop, StopReason, TransferFunction,
    Unstoppable, descriptor_for, new_pixel_buffer, pixel_buffer_from_planar,
    pixel_buffer_from_planar_with_stop, pixel_buffer_from_vec, require_supported_format,
    validate_ultrahdr_image,
};
use zenpixels::{
    AlphaMode, BitPacking, ChromaSiting, ColorSpace, CustomPrimaries, DiffuseWhite, HlgMode,
    MatrixCoefficients, PixelFormat as ZenFormat, PlanarView, PlaneFormat, PlaneRole, PlaneView,
    Primaries, RenderingIntent, SampleType, SignalRange, Transfer,
};

const SDR_WHITE_NITS: f32 = 203.0;

/// Pack 10-bit R, G, B and 2-bit A into a little-endian `RGB10A2` u32 word.
fn pack_rgb10a2(r: u32, g: u32, b: u32, a: u32) -> [u8; 4] {
    let word = (r & 0x3ff) | ((g & 0x3ff) << 10) | ((b & 0x3ff) << 20) | ((a & 0x3) << 30);
    word.to_le_bytes()
}

/// Encode linear nits (0..=10000) into 10-bit PQ code (0..=1023).
fn nits_to_pq10(nits: f32) -> u32 {
    let pq = ultrahdr_core::color::transfer::pq_oetf((nits / 10000.0).clamp(0.0, 1.0));
    (pq * 1023.0).round().clamp(0.0, 1023.0) as u32
}

/// Read linear `RGBAF32` pixel at `(x, y)`.
fn sample_f32(buf: &PixelBuffer, x: u32, y: u32) -> [f32; 4] {
    let view = buf.as_view();
    assert_eq!(view.format().layout(), PixelFormat::RGBAF32);
    let row = view.row(y);
    let off = x as usize * 16;
    [
        f32::from_ne_bytes(row[off..off + 4].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 4..off + 8].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 8..off + 12].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 12..off + 16].try_into().unwrap()),
    ]
}

/// Build an SDR white / gray RGBA8 buffer with known brightness.
fn make_sdr_rgba8(width: u32, height: u32, v: u8) -> PixelBuffer {
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for _ in 0..(width * height) {
        data.extend_from_slice(&[v, v, v, 255]);
    }
    pixel_buffer_from_vec(
        data,
        width,
        height,
        PixelFormat::RGBA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .unwrap()
}

/// Build a neutral gray `P010` semi-planar 4:2:0 buffer (Y + interleaved CbCr)
/// with 10-bit luma code `y10` (0..=1023) and neutral chroma `512`, stored
/// MSB-aligned (`code << 6`) in `u16`.
fn make_p010_planes(
    width: u32,
    height: u32,
    y10_fn: impl Fn(u32, u32) -> u16,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(width % 2, 0);
    assert_eq!(height % 2, 0);
    let mut y_bytes = Vec::with_capacity((width * height * 2) as usize);
    for y in 0..height {
        for x in 0..width {
            let code = (y10_fn(x, y) & 0x3ff) << 6;
            y_bytes.extend_from_slice(&code.to_ne_bytes());
        }
    }
    let cw = width / 2;
    let ch = height / 2;
    let mut uv_bytes = Vec::with_capacity((cw * ch * 4) as usize);
    let neutral_c: u16 = 512u16 << 6;
    for _ in 0..(cw * ch) {
        uv_bytes.extend_from_slice(&neutral_c.to_ne_bytes());
        uv_bytes.extend_from_slice(&neutral_c.to_ne_bytes());
    }
    (y_bytes, uv_bytes)
}

#[test]
fn rgb10a2_pq_hdr_roundtrips_gainmap_luminance() {
    let (w, h) = (32u32, 32u32);
    // Left half = 203 nits (1.0x SDR white), right half = 1000 nits (~4.93x).
    let mut hdr_bytes = Vec::with_capacity((w * h * 4) as usize);
    let code_203 = nits_to_pq10(203.0);
    let code_1000 = nits_to_pq10(1000.0);
    for _y in 0..h {
        for x in 0..w {
            let c = if x < w / 2 { code_203 } else { code_1000 };
            hdr_bytes.extend_from_slice(&pack_rgb10a2(c, c, c, 3));
        }
    }
    let hdr = pixel_buffer_from_vec(
        hdr_bytes,
        w,
        h,
        PixelFormat::RGB10A2,
        ColorPrimaries::Bt2020,
        TransferFunction::Pq,
    )
    .expect("RGB10A2 PQ buffer");
    let sdr = make_sdr_rgba8(w, h, 255);

    let cfg = GainMapConfig {
        scale_factor: 1,
        max_boost: 8.0,
        alternate_hdr_headroom: 8.0,
        ..GainMapConfig::default()
    };
    let (gm, meta) =
        compute_gainmap_content_fit(hdr.as_view(), sdr.as_view(), &cfg, Unstoppable).unwrap();
    let boost = 2.0f32.powf(meta.alternate_hdr_headroom().to_f64() as f32);
    let out = apply_gainmap(
        &sdr,
        &gm,
        &meta,
        boost,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .unwrap();

    let left = sample_f32(&out, 4, 16);
    let right = sample_f32(&out, 28, 16);
    assert!(
        (left[0] - 1.0).abs() < 0.08,
        "203-nit PQ pixel should reconstruct near 1.0 linear, got {}",
        left[0]
    );
    let expected_1000 = 1000.0 / SDR_WHITE_NITS;
    assert!(
        (right[0] - expected_1000).abs() < 0.2,
        "1000-nit PQ pixel should reconstruct near {expected_1000:.3}, got {}",
        right[0]
    );
}

#[test]
fn rgb10a2_hlg_hdr_roundtrips_gainmap_luminance() {
    let (w, h) = (32u32, 32u32);
    // Left half = HLG 0.75 (~203 nits), right half = HLG 1.0 (1000 nits = 4.93x).
    let code_75 = (0.75f32 * 1023.0).round() as u32;
    let code_100 = 1023u32;
    let mut hdr_bytes = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let c = if x < w / 2 { code_75 } else { code_100 };
            hdr_bytes.extend_from_slice(&pack_rgb10a2(c, c, c, 3));
        }
    }
    let hdr = pixel_buffer_from_vec(
        hdr_bytes,
        w,
        h,
        PixelFormat::RGB10A2,
        ColorPrimaries::Bt2020,
        TransferFunction::Hlg(HlgMode::Scene),
    )
    .expect("RGB10A2 HLG buffer");
    let sdr = make_sdr_rgba8(w, h, 255);

    let cfg = GainMapConfig {
        scale_factor: 1,
        max_boost: 8.0,
        alternate_hdr_headroom: 8.0,
        ..GainMapConfig::default()
    };
    let (gm, meta) =
        compute_gainmap_content_fit(hdr.as_view(), sdr.as_view(), &cfg, Unstoppable).unwrap();
    let boost = 2.0f32.powf(meta.alternate_hdr_headroom().to_f64() as f32);
    let out = apply_gainmap(
        &sdr,
        &gm,
        &meta,
        boost,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .unwrap();

    let left = sample_f32(&out, 4, 16);
    let right = sample_f32(&out, 28, 16);
    assert!(
        (left[0] - 1.0).abs() < 0.15,
        "HLG 0.75 should reconstruct near 1.0 linear, got {}",
        left[0]
    );
    let expected_1000 = 1000.0 / SDR_WHITE_NITS;
    assert!(
        (right[0] - expected_1000).abs() < 0.2,
        "HLG 1.0 should reconstruct near {expected_1000:.3}, got {}",
        right[0]
    );
}

#[test]
fn p010_pq_narrow_and_full_reconstruct_linear_bt2408() {
    let (w, h) = (16u32, 16u32);
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let uv_fmt = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();

    // Narrow-range P010 PQ: 64 + 876 * pq
    let pq_203 = ultrahdr_core::color::transfer::pq_oetf(203.0 / 10000.0);
    let pq_1000 = ultrahdr_core::color::transfer::pq_oetf(1000.0 / 10000.0);
    let narrow_203 = (64.0 + 876.0 * pq_203).round() as u16;
    let narrow_1000 = (64.0 + 876.0 * pq_1000).round() as u16;
    let (y_bytes, uv_bytes) =
        make_p010_planes(
            w,
            h,
            |x, _| {
                if x < w / 2 { narrow_203 } else { narrow_1000 }
            },
        );

    let y_plane = PlaneView::new(&y_bytes, w, h, w as usize * 2, y_fmt).unwrap();
    let uv_plane = PlaneView::new(&uv_bytes, w / 2, h / 2, w as usize * 2, uv_fmt).unwrap();
    let planar = PlanarView::new(w, h, &[y_plane, uv_plane])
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

    let linear = pixel_buffer_from_planar(&planar).expect("P010 narrow PQ");
    assert_eq!(
        linear.format().color().diffuse_white(),
        Some(DiffuseWhite::BT2408)
    );
    let left = sample_f32(&linear, 2, 8);
    let right = sample_f32(&linear, 12, 8);
    assert!(
        (left[0] - 1.0).abs() < 0.03,
        "P010 narrow 203 nits -> expected ~1.0, got {}",
        left[0]
    );
    assert!(
        (right[0] - 1000.0 / SDR_WHITE_NITS).abs() < 0.1,
        "P010 narrow 1000 nits -> expected ~4.926, got {}",
        right[0]
    );

    // Full-range P010 PQ with unknown siting (uses nearest without guessing bilinear)
    let full_1000 = (1023.0 * pq_1000).round() as u16;
    let (y_full, uv_full) = make_p010_planes(w, h, |_, _| full_1000);
    let yp = PlaneView::new(&y_full, w, h, w as usize * 2, y_fmt).unwrap();
    let uvp = PlaneView::new(&uv_full, w / 2, h / 2, w as usize * 2, uv_fmt).unwrap();
    let planar_full = PlanarView::new(w, h, &[yp, uvp])
        .unwrap()
        .with_color(ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ))
        .with_matrix_coefficients(MatrixCoefficients::BT2020_NCL);
    let linear_full = pixel_buffer_from_planar(&planar_full).expect("P010 full PQ");
    let px = sample_f32(&linear_full, 8, 8);
    assert!(
        (px[0] - 1000.0 / SDR_WHITE_NITS).abs() < 0.1,
        "P010 full 1000 nits -> expected ~4.926, got {}",
        px[0]
    );
}

#[test]
fn p010_hlg_narrow_reconstructs_linear_bt2408() {
    let (w, h) = (16u32, 16u32);
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let uv_fmt = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();

    // Narrow-range HLG 1.0 = code 940 (64 + 876).
    let (y_bytes, uv_bytes) = make_p010_planes(w, h, |_, _| 940);
    let y_plane = PlaneView::new(&y_bytes, w, h, w as usize * 2, y_fmt).unwrap();
    let uv_plane = PlaneView::new(&uv_bytes, w / 2, h / 2, w as usize * 2, uv_fmt).unwrap();
    let planar = PlanarView::new(w, h, &[y_plane, uv_plane])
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

    let linear = pixel_buffer_from_planar(&planar).expect("P010 narrow HLG");
    let px = sample_f32(&linear, 8, 8);
    assert!(
        (px[0] - 1000.0 / SDR_WHITE_NITS).abs() < 0.1,
        "P010 narrow HLG 1.0 -> expected ~4.926, got {}",
        px[0]
    );
}

#[test]
fn nv12_planar_rgb_and_monochrome_reconstruct() {
    let (w, h) = (8u32, 8u32);

    // NV12 BT.709 sRGB narrow white (Y=235, Cb=Cr=128)
    let y_data = vec![235u8; (w * h) as usize];
    let uv_data = vec![128u8; (w * h / 2) as usize];
    let y_plane = PlaneView::new(
        &y_data,
        w,
        h,
        w as usize,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let uv_plane = PlaneView::new(
        &uv_data,
        w / 2,
        h / 2,
        w as usize,
        PlaneFormat::new(PlaneRole::CbCr, SampleType::U8)
            .try_with_subsampling(2, 2)
            .unwrap(),
    )
    .unwrap();
    let nv12 = PlanarView::new(w, h, &[y_plane, uv_plane])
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
    let nv12_buf = pixel_buffer_from_planar(&nv12).expect("NV12 sRGB");
    let px = sample_f32(&nv12_buf, 4, 4);
    assert!((px[0] - 1.0).abs() < 0.02 && (px[1] - 1.0).abs() < 0.02 && (px[2] - 1.0).abs() < 0.02);

    // 3-plane planar RGB U8 sRGB
    let r = vec![255u8; (w * h) as usize];
    let g = vec![0u8; (w * h) as usize];
    let b = vec![0u8; (w * h) as usize];
    let pr = PlaneView::new(
        &r,
        w,
        h,
        w as usize,
        PlaneFormat::new(PlaneRole::R, SampleType::U8),
    )
    .unwrap();
    let pg = PlaneView::new(
        &g,
        w,
        h,
        w as usize,
        PlaneFormat::new(PlaneRole::G, SampleType::U8),
    )
    .unwrap();
    let pb = PlaneView::new(
        &b,
        w,
        h,
        w as usize,
        PlaneFormat::new(PlaneRole::B, SampleType::U8),
    )
    .unwrap();
    let planar_rgb = PlanarView::new(w, h, &[pr, pg, pb])
        .unwrap()
        .with_color(ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ));
    let rgb_buf = pixel_buffer_from_planar(&planar_rgb).expect("planar RGB");
    let red = sample_f32(&rgb_buf, 2, 2);
    assert!((red[0] - 1.0).abs() < 0.01 && red[1] < 0.01 && red[2] < 0.01);

    // Monochrome planar Y U8 sRGB
    let mono_y = vec![255u8; (w * h) as usize];
    let py = PlaneView::new(
        &mono_y,
        w,
        h,
        w as usize,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let mono = PlanarView::new(w, h, &[py])
        .unwrap()
        .with_color(ColorSpace::gray(
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ));
    let mono_buf = pixel_buffer_from_planar(&mono).expect("planar monochrome");
    let white = sample_f32(&mono_buf, 2, 2);
    assert!((white[0] - 1.0).abs() < 0.01 && (white[2] - 1.0).abs() < 0.01);
}

#[test]
fn packed_formats_rgbf32_16bit_bgr_rgbx_gray_narrow_wide_gamut_work() {
    let (w, h) = (16u32, 16u32);
    let sdr = make_sdr_rgba8(w, h, 255);
    let cfg = GainMapConfig {
        scale_factor: 1,
        max_boost: 8.0,
        alternate_hdr_headroom: 8.0,
        ..GainMapConfig::default()
    };

    // 1. RGBF32 linear (4.0x white)
    let mut rgbf32 = Vec::with_capacity((w * h * 12) as usize);
    for _ in 0..(w * h) {
        for _ in 0..3 {
            rgbf32.extend_from_slice(&4.0f32.to_ne_bytes());
        }
    }
    let hdr_rgbf32 = pixel_buffer_from_vec(
        rgbf32,
        w,
        h,
        PixelFormat::RGBF32,
        ColorPrimaries::Bt709,
        TransferFunction::Linear,
    )
    .expect("RGBF32");
    let (gm, meta) = compute_gainmap(&hdr_rgbf32, &sdr, &cfg, Unstoppable).expect("RGBF32 compute");
    let out = apply_gainmap(
        &sdr,
        &gm,
        &meta,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .unwrap();
    assert!((sample_f32(&out, 4, 4)[0] - 4.0).abs() < 0.15);

    // 2. RGB16 PQ (1000 nits)
    let pq_1000 = ultrahdr_core::color::transfer::pq_oetf(1000.0 / 10000.0);
    let u16_1000 = (pq_1000 * 65535.0).round() as u16;
    let mut rgb16 = Vec::with_capacity((w * h * 6) as usize);
    for _ in 0..(w * h) {
        for _ in 0..3 {
            rgb16.extend_from_slice(&u16_1000.to_ne_bytes());
        }
    }
    let hdr_rgb16 = pixel_buffer_from_vec(
        rgb16,
        w,
        h,
        PixelFormat::RGB16,
        ColorPrimaries::Bt2020,
        TransferFunction::Pq,
    )
    .expect("RGB16 PQ");
    let (gm16, meta16) =
        compute_gainmap(&hdr_rgb16, &sdr, &cfg, Unstoppable).expect("RGB16 compute");
    let out16 = apply_gainmap(
        &sdr,
        &gm16,
        &meta16,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .unwrap();
    assert!((sample_f32(&out16, 4, 4)[0] - 1000.0 / SDR_WHITE_NITS).abs() < 0.2);

    // 3. BGRA8 straight alpha preserved in apply_gainmap + channel order honored (pure red = [0, 0, 255, 128])
    let mut bgra = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        bgra.extend_from_slice(&[0u8, 0, 255, 128]);
    }
    let sdr_bgra = pixel_buffer_from_vec(
        bgra,
        w,
        h,
        PixelFormat::BGRA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .expect("BGRA8");
    let out_bgra = apply_gainmap(
        &sdr_bgra,
        &gm,
        &meta,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .expect("BGRA8 apply");
    let p_bgra = sample_f32(&out_bgra, 4, 4);
    assert!(
        p_bgra[0] > 3.5 && p_bgra[2] < 0.1,
        "BGRA red channel order: {p_bgra:?}"
    );
    assert!(
        (p_bgra[3] - 128.0 / 255.0).abs() < 0.01,
        "BGRA straight alpha preserved: {}",
        p_bgra[3]
    );

    // 4. RGBX8 padding layout (descriptor_for sets AlphaMode::Undefined)
    let rgbx = vec![255u8; (w * h * 4) as usize];
    let sdr_rgbx = pixel_buffer_from_vec(
        rgbx,
        w,
        h,
        PixelFormat::RGBX8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .expect("RGBX8");
    assert_eq!(sdr_rgbx.format().color().alpha(), AlphaMode::Undefined);
    let out_rgbx = apply_gainmap(
        &sdr_rgbx,
        &gm,
        &meta,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .expect("RGBX8 apply");
    assert!((sample_f32(&out_rgbx, 4, 4)[0] - 4.0).abs() < 0.15);

    // 5. GRAY16, GRAYA8 (descriptor_for sets ColorSpace::Gray + AlphaMode::Straight), GRAYF32
    let gray16: Vec<u8> = (0..(w * h)).flat_map(|_| 65535u16.to_ne_bytes()).collect();
    let sdr_g16 = pixel_buffer_from_vec(
        gray16,
        w,
        h,
        PixelFormat::GRAY16,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .expect("GRAY16");
    assert!(
        apply_gainmap(
            &sdr_g16,
            &gm,
            &meta,
            8.0,
            HdrOutputFormat::LinearFloat,
            Unstoppable
        )
        .is_ok()
    );

    let graya8: Vec<u8> = (0..(w * h)).flat_map(|_| [255u8, 64]).collect();
    let sdr_ga8 = pixel_buffer_from_vec(
        graya8,
        w,
        h,
        PixelFormat::GRAYA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .expect("GRAYA8");
    let out_ga8 = apply_gainmap(
        &sdr_ga8,
        &gm,
        &meta,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .expect("GRAYA8 apply");
    assert!((sample_f32(&out_ga8, 4, 4)[3] - 64.0 / 255.0).abs() < 0.01);

    let grayf32: Vec<u8> = (0..(w * h)).flat_map(|_| 1.0f32.to_ne_bytes()).collect();
    let sdr_gf32 = pixel_buffer_from_vec(
        grayf32,
        w,
        h,
        PixelFormat::GRAYF32,
        ColorPrimaries::Bt709,
        TransferFunction::Linear,
    )
    .expect("GRAYF32");
    assert!(
        apply_gainmap(
            &sdr_gf32,
            &gm,
            &meta,
            8.0,
            HdrOutputFormat::LinearFloat,
            Unstoppable
        )
        .is_ok()
    );

    // 6. Narrow-range RGB8 (235 = SDR white)
    let narrow_spec = ZenFormat::new(
        PixelFormat::RGB8,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Narrow,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let sdr_narrow =
        PixelBuffer::from_bytes(vec![235u8; (w * h * 3) as usize], w, h, narrow_spec).unwrap();
    let out_narrow = apply_gainmap(
        &sdr_narrow,
        &gm,
        &meta,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .expect("narrow RGB8 apply");
    assert!((sample_f32(&out_narrow, 4, 4)[0] - 4.0).abs() < 0.15);

    // 7. Wide-gamut AdobeRgb + custom primaries RgbCustom
    let adobe = pixel_buffer_from_vec(
        vec![255u8; (w * h * 3) as usize],
        w,
        h,
        PixelFormat::RGB8,
        ColorPrimaries::AdobeRgb,
        TransferFunction::Gamma22,
    )
    .expect("AdobeRgb");
    let out_adobe = apply_gainmap(
        &adobe,
        &gm,
        &meta,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .expect("AdobeRgb apply");
    assert_eq!(out_adobe.format().primaries(), Some(ColorPrimaries::Bt2020));

    let custom_p = Arc::new(
        CustomPrimaries::new((0.68, 0.32), (0.265, 0.69), (0.15, 0.06), (0.3127, 0.3290)).unwrap(),
    );
    let custom_spec = ZenFormat::new(
        PixelFormat::RGB8,
        ColorSpace::rgb_custom_arc(
            custom_p,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let sdr_custom =
        PixelBuffer::from_bytes(vec![255u8; (w * h * 3) as usize], w, h, custom_spec).unwrap();
    assert!(
        apply_gainmap(
            &sdr_custom,
            &gm,
            &meta,
            8.0,
            HdrOutputFormat::LinearFloat,
            Unstoppable
        )
        .is_ok()
    );

    // 8. Substitutable matrix+TRC ICC profile (Display P3 v2 ICC) works in ultrahdr-core with zero CMS
    let p3_icc: Arc<[u8]> = Arc::from(zenpixels_convert::icc_profiles::DISPLAY_P3_V2);
    let icc_spec = ZenFormat::new(
        PixelFormat::RGB8,
        ColorSpace::icc(
            p3_icc,
            3,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap();
    let sdr_icc =
        PixelBuffer::from_bytes(vec![255u8; (w * h * 3) as usize], w, h, icc_spec).unwrap();
    validate_ultrahdr_image(&sdr_icc).expect("matrix+TRC Display P3 ICC accepted");
    let out_icc = apply_gainmap(
        &sdr_icc,
        &gm,
        &meta,
        8.0,
        HdrOutputFormat::LinearFloat,
        Unstoppable,
    )
    .expect("matrix+TRC ICC apply");
    assert_eq!(
        out_icc.format().primaries(),
        Some(ColorPrimaries::DisplayP3)
    );
    assert!((sample_f32(&out_icc, 4, 4)[0] - 4.0).abs() < 0.15);
}

#[cfg(feature = "tonemap")]
#[test]
fn tonemap_handles_rgb10a2_pq_and_gray8_honestly() {
    use ultrahdr_core::color::tonemap::tonemap_image_to_srgb8;

    let (w, h) = (16u32, 16u32);
    // GRAY8 black (0) and white (255) — previously returned silent [0.5, 0.5, 0.5]
    let mut gray = Vec::with_capacity((w * h) as usize);
    for _y in 0..h {
        for x in 0..w {
            gray.push(if x < w / 2 { 0 } else { 255 });
        }
    }
    let gray_buf = pixel_buffer_from_vec(
        gray,
        w,
        h,
        PixelFormat::GRAY8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .unwrap();
    let tm_gray = tonemap_image_to_srgb8(&gray_buf, ColorPrimaries::Bt709).unwrap();
    assert_eq!(tm_gray[0], 0, "GRAY8 black must tonemap to 0");
    assert_eq!(
        tm_gray[(w as usize - 1) * 4],
        255,
        "GRAY8 white must tonemap to 255"
    );

    // RGB10A2 PQ ramp (50 nits -> 2000 nits) produces monotonic non-degenerate sRGB8
    let mut pq_bytes = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let nits = 50.0 + (x as f32 / (w - 1) as f32) * 1950.0;
            let c = nits_to_pq10(nits);
            pq_bytes.extend_from_slice(&pack_rgb10a2(c, c, c, 3));
        }
    }
    let pq_buf = pixel_buffer_from_vec(
        pq_bytes,
        w,
        h,
        PixelFormat::RGB10A2,
        ColorPrimaries::Bt2020,
        TransferFunction::Pq,
    )
    .unwrap();
    let tm_pq = tonemap_image_to_srgb8(&pq_buf, ColorPrimaries::Bt709).unwrap();
    let dark = tm_pq[0];
    let mid = tm_pq[(w as usize / 2) * 4];
    let bright = tm_pq[(w as usize - 1) * 4];
    assert!(
        dark < mid && mid < bright,
        "RGB10A2 PQ tonemap should be strictly increasing: dark={dark}, mid={mid}, bright={bright}"
    );
}

#[test]
fn refuses_unknown_color_untagged_cmyk_premultiplied_and_lut_icc() {
    let (w, h) = (4u32, 4u32);

    // 1. Primaries::Unknown refused
    let unknown_p = pixel_buffer_from_vec(
        vec![128u8; (w * h * 4) as usize],
        w,
        h,
        PixelFormat::RGBA8,
        ColorPrimaries::Unknown,
        TransferFunction::Srgb,
    )
    .unwrap();
    assert!(validate_ultrahdr_image(&unknown_p).is_err());

    // 2. Transfer::Unknown refused
    let unknown_t = pixel_buffer_from_vec(
        vec![128u8; (w * h * 4) as usize],
        w,
        h,
        PixelFormat::RGBA8,
        ColorPrimaries::Bt709,
        TransferFunction::Unknown,
    )
    .unwrap();
    assert!(validate_ultrahdr_image(&unknown_t).is_err());

    // 3. ColorSpace::Untagged refused
    let untagged_spec = ZenFormat::new(
        PixelFormat::RGBA8,
        ColorSpace::untagged(4, AlphaMode::Straight),
    )
    .unwrap();
    let untagged =
        PixelBuffer::from_bytes(vec![128u8; (w * h * 4) as usize], w, h, untagged_spec).unwrap();
    assert!(validate_ultrahdr_image(&untagged).is_err());

    // 4. CMYK8 refused with UnsupportedFormat
    assert!(matches!(
        require_supported_format(PixelFormat::CMYK8)
            .unwrap_err()
            .error(),
        Error::UnsupportedFormat(PixelFormat::CMYK8)
    ));

    // 5. Planar missing color space refused
    let y_data = vec![128u8; (w * h) as usize];
    let yp = PlaneView::new(
        &y_data,
        w,
        h,
        w as usize,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let planar_no_color = PlanarView::new(w, h, &[yp]).unwrap();
    assert!(pixel_buffer_from_planar(&planar_no_color).is_err());

    // 6. Planar with Unknown primaries or Unknown transfer refused
    let planar_unknown_p = PlanarView::new(w, h, &[yp])
        .unwrap()
        .with_color(ColorSpace::rgb(
            Primaries::Unknown,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ));
    assert!(pixel_buffer_from_planar(&planar_unknown_p).is_err());

    let planar_unknown_t = PlanarView::new(w, h, &[yp])
        .unwrap()
        .with_color(ColorSpace::gray(
            Transfer::Unknown,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ));
    assert!(pixel_buffer_from_planar(&planar_unknown_t).is_err());

    // 7. Non-substitutable arbitrary ICC profile refused in ultrahdr-core (mentions CMS)
    let mut fake_lut_icc = vec![0u8; 160];
    fake_lut_icc[0..4].copy_from_slice(&(160u32).to_be_bytes());
    fake_lut_icc[12..16].copy_from_slice(b"mntr");
    fake_lut_icc[16..20].copy_from_slice(b"RGB ");
    fake_lut_icc[20..24].copy_from_slice(b"XYZ ");
    fake_lut_icc[36..40].copy_from_slice(b"acsp");
    let lut_spec = ZenFormat::new(
        PixelFormat::RGB8,
        ColorSpace::icc(
            Arc::from(fake_lut_icc),
            3,
            AlphaMode::None,
            RenderingIntent::Perceptual,
        ),
    )
    .unwrap();
    let lut_buf =
        PixelBuffer::from_bytes(vec![128u8; (w * h * 3) as usize], w, h, lut_spec).unwrap();
    let err = validate_ultrahdr_image(&lut_buf).unwrap_err();
    assert!(
        err.error().to_string().contains("CMS"),
        "expected CMS error for unsubstitutable ICC, got: {err}"
    );
}

#[test]
fn cancellation_propagates_through_planar_and_normalized_paths() {
    struct AlwaysStop;
    impl Stop for AlwaysStop {
        fn check(&self) -> Result<(), StopReason> {
            Err(StopReason::Cancelled)
        }
    }

    let (w, h) = (8u32, 8u32);
    let y_data = vec![200u8; (w * h) as usize];
    let yp = PlaneView::new(
        &y_data,
        w,
        h,
        w as usize,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let planar = PlanarView::new(w, h, &[yp])
        .unwrap()
        .with_color(ColorSpace::gray(
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ));
    let err = pixel_buffer_from_planar_with_stop(&planar, AlwaysStop).unwrap_err();
    assert!(matches!(err.error(), Error::Stopped(StopReason::Cancelled)));

    let hdr = new_pixel_buffer(
        w,
        h,
        PixelFormat::RGB10A2,
        ColorPrimaries::Bt2020,
        TransferFunction::Pq,
    )
    .unwrap();
    let sdr = make_sdr_rgba8(w, h, 200);
    let err2 = compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), AlwaysStop).unwrap_err();
    assert!(matches!(
        err2.error(),
        Error::Stopped(StopReason::Cancelled)
    ));
}

#[test]
fn descriptor_for_legacy_formats_is_unchanged() {
    let rgba = descriptor_for(
        PixelFormat::RGBA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    );
    assert_eq!(rgba.color().alpha(), AlphaMode::Straight);
    assert!(rgba.is_rgb());

    let rgb = descriptor_for(
        PixelFormat::RGB8,
        ColorPrimaries::DisplayP3,
        TransferFunction::Srgb,
    );
    assert_eq!(rgb.color().alpha(), AlphaMode::None);
    assert_eq!(rgb.primaries(), Some(ColorPrimaries::DisplayP3));

    let gray = descriptor_for(
        PixelFormat::GRAY8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    );
    assert_eq!(gray.color().alpha(), AlphaMode::None);
    assert!(gray.is_gray());
}
