#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Structured fuzzer for gain map application.
    // Exercises: GainMapLut, apply_gainmap, color conversions, transfer functions.
    // Requires at least 24 bytes of control data + some pixel data.
    if data.len() < 48 {
        return;
    }

    // Extract structured parameters from first bytes
    let width = u16::from_le_bytes([data[0], data[1]]).clamp(1, 64) as u32;
    let height = u16::from_le_bytes([data[2], data[3]]).clamp(1, 64) as u32;
    let gm_width = u16::from_le_bytes([data[4], data[5]]).clamp(1, 64) as u32;
    let gm_height = u16::from_le_bytes([data[6], data[7]]).clamp(1, 64) as u32;

    let display_boost = f32::from_bits(u32::from_le_bytes([data[8], data[9], data[10], data[11]]));
    if !display_boost.is_finite() || display_boost < 0.0 {
        return;
    }

    // Metadata fields from fuzzer data. GainMapParams uses log2 domain and
    // per-channel structs; values chosen to exercise positive, negative, and
    // near-zero gains via the 128-centered byte-to-float map.
    let Some(ch) = ultrahdr_core::GainMapChannel::new(
        zenpixels::SignedFraction::try_new(i32::from(data[13]) - 128, 32).unwrap(),
        zenpixels::SignedFraction::try_new(i32::from(data[12]) - 128, 32).unwrap(),
        zenpixels::UnsignedFraction::try_new(u32::from(data[14]) * 25 + 32, 3200).unwrap(),
        zenpixels::SignedFraction::try_new(i32::from(data[15]), 255).unwrap(),
        zenpixels::SignedFraction::try_new(i32::from(data[16]), 255).unwrap(),
    ) else {
        return;
    };
    // Negative headrooms, reversed gain bounds, equal headrooms and conflicting
    // direction flags are now rejected at the canonical type boundary.
    let (Some(base), Some(alt)) = (data[17].checked_sub(128), data[18].checked_sub(128)) else {
        return;
    };
    let space = if data[22] & 1 != 0 {
        zenpixels::GainMapColorSpace::Base
    } else {
        zenpixels::GainMapColorSpace::Alternate
    };
    let Some(metadata) = ultrahdr_core::GainMapMetadata::new(
        zenpixels::GainMapChannels::PerChannel([ch; 3]),
        zenpixels::UnsignedFraction::try_new(u32::from(base), 32).unwrap(),
        zenpixels::UnsignedFraction::try_new(u32::from(alt), 32).unwrap(),
        space,
    )
    .and_then(|m| m.with_backward_direction(data[22] & 2 != 0)) else {
        return;
    };
    let channels = if data[19] & 1 == 0 { 1u8 } else { 3u8 };
    let output_format_idx = data[20] & 1;
    let sdr_format_idx = data[21] % 2;

    let output_format = if output_format_idx == 0 {
        ultrahdr_core::gainmap::apply::HdrOutputFormat::LinearFloat
    } else {
        ultrahdr_core::gainmap::apply::HdrOutputFormat::Srgb8
    };

    let sdr_format = if sdr_format_idx == 0 {
        ultrahdr_core::PixelFormat::RGBA8
    } else {
        ultrahdr_core::PixelFormat::RGB8
    };

    let pixel_data_start = 24;
    // PixelFormat::bytes_per_pixel now returns `usize` directly (no Result).
    let bpp = sdr_format.bytes_per_pixel();
    let sdr_size = (width as usize) * (height as usize) * bpp;
    let gm_size = (gm_width as usize) * (gm_height as usize) * (channels as usize);

    if data.len() < pixel_data_start + sdr_size + gm_size {
        return;
    }

    let sdr_data = data[pixel_data_start..pixel_data_start + sdr_size].to_vec();
    let gm_data = data[pixel_data_start + sdr_size..pixel_data_start + sdr_size + gm_size].to_vec();

    let sdr = match ultrahdr_core::pixel_buffer_from_vec(
        sdr_data,
        width,
        height,
        sdr_format,
        ultrahdr_core::ColorPrimaries::Bt709,
        ultrahdr_core::TransferFunction::Srgb,
    ) {
        Ok(img) => img,
        Err(_) => return,
    };

    let gainmap = ultrahdr_core::GainMap {
        width: gm_width,
        height: gm_height,
        channels,
        data: gm_data,
    };

    let _ = ultrahdr_core::gainmap::apply::apply_gainmap(
        &sdr,
        &gainmap,
        &metadata,
        display_boost,
        output_format,
        ultrahdr_core::Unstoppable,
    );
});
