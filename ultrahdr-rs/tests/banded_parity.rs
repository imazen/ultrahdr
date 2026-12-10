use ultrahdr_core::gainmap::{GainMapConfig, apply_gainmap, compute_gainmap};
use ultrahdr_core::{
    ColorPrimaries, HdrOutputFormat, PixelFormat, TransferFunction, new_pixel_buffer,
};
use ultrahdr_rs::Encoder;
use zenpixels::{BandSizing, PixelBuf};

#[test]
fn banded_pixel_buf_matches_single_slab_zero_bit() {
    let w = 24u32;
    let h = 18u32;

    let mut hdr_single = new_pixel_buffer(
        w,
        h,
        PixelFormat::RGBAF32,
        ColorPrimaries::Bt709,
        TransferFunction::Linear,
    )
    .unwrap();
    let mut sdr_single = new_pixel_buffer(
        w,
        h,
        PixelFormat::RGB8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .unwrap();

    for y in 0..h {
        let hdr_row = hdr_single.row_mut(y);
        let sdr_row = sdr_single.row_mut(y);
        for x in 0..w {
            let r = 0.2 + (x as f32 / w as f32) * 3.0;
            let g = 0.1 + (y as f32 / h as f32) * 2.5;
            let b = 0.05 + ((x + y) as f32 / (w + h) as f32) * 2.0;
            let ho = x as usize * 16;
            hdr_row[ho..ho + 4].copy_from_slice(&r.to_ne_bytes());
            hdr_row[ho + 4..ho + 8].copy_from_slice(&g.to_ne_bytes());
            hdr_row[ho + 8..ho + 12].copy_from_slice(&b.to_ne_bytes());
            hdr_row[ho + 12..ho + 16].copy_from_slice(&1.0f32.to_ne_bytes());

            let so = x as usize * 3;
            sdr_row[so] = ((r / 3.2).clamp(0.0, 1.0) * 255.0) as u8;
            sdr_row[so + 1] = ((g / 2.6).clamp(0.0, 1.0) * 255.0) as u8;
            sdr_row[so + 2] = ((b / 2.1).clamp(0.0, 1.0) * 255.0) as u8;
        }
    }

    let mut hdr_banded = PixelBuf::new_banded(
        w,
        h,
        hdr_single.format().clone(),
        BandSizing::RowsPerBand(5),
    )
    .unwrap();
    hdr_banded.copy_from(hdr_single.as_view()).unwrap();
    assert!(hdr_banded.as_view().as_strided().is_none());

    let mut sdr_banded = PixelBuf::new_banded(
        w,
        h,
        sdr_single.format().clone(),
        BandSizing::RowsPerBand(4),
    )
    .unwrap();
    sdr_banded.copy_from(sdr_single.as_view()).unwrap();
    assert!(sdr_banded.as_view().as_strided().is_none());

    let cfg = GainMapConfig::default();
    let (gm_s, meta_s) =
        compute_gainmap(&hdr_single, &sdr_single, &cfg, ultrahdr_core::Unstoppable).unwrap();
    let (gm_b, meta_b) =
        compute_gainmap(&hdr_banded, &sdr_banded, &cfg, ultrahdr_core::Unstoppable).unwrap();
    assert_eq!(
        gm_s.data, gm_b.data,
        "gainmap bytes diverged for banded input"
    );
    assert_eq!(meta_s, meta_b);

    let out_s = apply_gainmap(
        &sdr_single,
        &gm_s,
        &meta_s,
        4.0,
        HdrOutputFormat::LinearFloat,
        ultrahdr_core::Unstoppable,
    )
    .unwrap();
    let out_b = apply_gainmap(
        &sdr_banded,
        &gm_b,
        &meta_b,
        4.0,
        HdrOutputFormat::LinearFloat,
        ultrahdr_core::Unstoppable,
    )
    .unwrap();
    assert!(
        out_s.as_view().pixels_eq(&out_b.as_view()),
        "apply_gainmap output diverged for banded SDR"
    );

    let jpg_s = Encoder::new()
        .set_hdr_image(hdr_single)
        .set_sdr_image(sdr_single)
        .encode()
        .unwrap();
    let jpg_b = Encoder::new()
        .set_hdr_image(hdr_banded)
        .set_sdr_image(sdr_banded)
        .encode()
        .unwrap();
    assert_eq!(
        jpg_s, jpg_b,
        "UltraHDR JPEG encode diverged for banded RGB8/HDR"
    );
}
