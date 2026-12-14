//! Minimal runnable example: `RGB10A2` PQ, planar `P010` PQ, `zenpixels-convert`
//! (`RGB10A2` + `Lcms` ICC), and zero-reencode metadata rewrite.
//!
//! Run: `cargo run -p ultrahdr-rs --example format_conversions`

use std::sync::Arc;
use ultrahdr_rs::{
    ColorPrimaries as CP, Decoder, Encoder, HdrOutputFormat, PixelBuffer, PixelFormat as PF,
    Result, TransferFunction as TF, encode_ultrahdr_with_metadata_policy, pixel_buffer_from_vec,
};
use zenpixels::{
    AlphaMode as A, BitPacking as BP, ChromaSiting, ColorSpace as CS, DiffuseWhite,
    MatrixCoefficients as MC, PixelFormat as ZF, PlanarView, PlaneFormat, PlaneRole as PR,
    PlaneView, Primaries as P, RenderingIntent as RI, SampleType as ST, SignalRange as SR,
    Transfer as T,
};
use zenpixels_convert::{ConvertPolicy, Lcms, PixelPlan};

fn main() -> Result<()> {
    let (w, h) = (32u32, 32u32);
    let pq = ultrahdr_core::color::transfer::pq_oetf(1000.0 / 10000.0);

    // 1. Direct RGB10A2 PQ encode
    let c = (pq * 1023.0).round() as u32;
    let px = (c | (c << 10) | (c << 20) | (3 << 30)).to_le_bytes();
    let raw: Vec<u8> = (0..w * h).flat_map(|_| px).collect();
    let hdr = pixel_buffer_from_vec(raw, w, h, PF::RGB10A2, CP::Bt2020, TF::Pq)?;
    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr);
    let uhdr = enc.encode()?;

    // 2. Direct P010 PQ planar encode
    let yf = PlaneFormat::new(PR::Y, ST::U16)
        .try_with_packing(BP::P010)
        .unwrap();
    let uvf = PlaneFormat::new(PR::CbCr, ST::U16)
        .try_with_packing(BP::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();
    let yc = (((64.0 + 876.0 * pq).round() as u16) << 6).to_le_bytes();
    let cc = (512u16 << 6).to_le_bytes();
    let yb: Vec<u8> = (0..w * h).flat_map(|_| yc).collect();
    let uvb: Vec<u8> = (0..(w / 2) * (h / 2) * 2).flat_map(|_| cc).collect();
    let pl = [
        PlaneView::new(&yb, w, h, 64, yf).unwrap(),
        PlaneView::new(&uvb, 16, 16, 64, uvf).unwrap(),
    ];
    let p010 = PlanarView::new(w, h, &pl)
        .unwrap()
        .with_color(CS::rgb(P::Bt2020, T::Pq, SR::Narrow, A::None, None))
        .with_matrix_coefficients(MC::BT2020_NCL)
        .with_chroma_siting(ChromaSiting::TopLeft);
    let mut enc_p010 = Encoder::new();
    enc_p010.set_hdr_planar(&p010)?;
    let _ = enc_p010.encode()?;

    // 3. Decode LinearFloat -> RGB10A2 PQ & Lcms ICC via zenpixels-convert
    let dec = Decoder::new(&uhdr)?;
    let lin = dec.decode_hdr_with_format(4.0, HdrOutputFormat::LinearFloat)?;
    let pq_cs = CS::rgb(P::Bt2020, T::Pq, SR::Full, A::Straight, None);
    let dst_pq = ZF::new(PF::RGB10A2, pq_cs).unwrap();
    let _ = PixelPlan::convert(&lin.as_view(), &dst_pq, &ConvertPolicy::codec_fit()).unwrap();

    let p3 = Arc::from(zenpixels_convert::icc_profiles::DISPLAY_P3_V2);
    let icc_cs = CS::icc(p3, 3, A::None, RI::AbsoluteColorimetric);
    let icc = PixelBuffer::from_bytes(vec![200u8; 3072], w, h, ZF::new(PF::RGB8, icc_cs).unwrap())
        .unwrap();
    let lin_cs = CS::rgb(
        P::Bt2020,
        T::Linear,
        SR::Full,
        A::Opaque,
        Some(DiffuseWhite::BT2408),
    );
    let dst_lin = ZF::new(PF::RGBAF32, lin_cs).unwrap();
    let cms_pol = ConvertPolicy::working_linear().with_cms(Arc::new(Lcms));
    let _ = PixelPlan::convert(&icc.as_view(), &dst_lin, &cms_pol).unwrap();

    // 4. Zero-reencode metadata rewrite
    let rew = encode_ultrahdr_with_metadata_policy(
        dec.primary_jpeg().unwrap(),
        dec.gainmap_jpeg().unwrap(),
        dec.metadata().unwrap(),
        CP::Bt709,
        &zencodec::MetadataPolicy::ColorAndRotation,
    )?;
    println!("OK: uhdr={} B, rewritten={} B", uhdr.len(), rew.len());
    Ok(())
}
