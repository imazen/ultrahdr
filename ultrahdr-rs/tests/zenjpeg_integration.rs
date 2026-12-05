//! Integration tests demonstrating ultrahdr + zenjpeg workflow.
//!
//! These tests show the recommended usage patterns for UltraHDR encode/decode
//! using zenjpeg for JPEG codec operations and ultrahdr for gain map math.

use ultrahdr_rs::{
    ColorPrimaries, GainMap, PixelBuffer, PixelFormat, TransferFunction,
    Unstoppable as CoreUnstoppable,
    gainmap::{
        apply::{HdrOutputFormat, apply_gainmap},
        compute::{GainMapConfig, compute_gainmap},
    },
    pixel_buffer_from_vec,
};

// Re-export zenjpeg types for tests
use zenjpeg::decoder::{Decoder, PreserveConfig};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout, Unstoppable};
use zenmeta::xmp::gainmap::{generate_xmp, parse_xmp};

/// Create test HDR PixelBuffer (gradient with bright highlights).
fn create_test_hdr_image(width: u32, height: u32) -> PixelBuffer {
    let mut pixels = Vec::with_capacity((width * height * 16) as usize);

    for y in 0..height {
        for x in 0..width {
            let u = x as f32 / width as f32;
            let v = y as f32 / height as f32;

            let r = u;
            let g = v;
            let b = 1.0 - u;

            let cx = (x as f32 - width as f32 / 2.0).abs() / (width as f32 / 2.0);
            let cy = (y as f32 - height as f32 / 2.0).abs() / (height as f32 / 2.0);
            let dist = (cx * cx + cy * cy).sqrt();

            let highlight = if dist < 0.3 {
                4.0 * (1.0 - dist / 0.3)
            } else {
                0.0
            };

            pixels.extend_from_slice(&(r + highlight).to_le_bytes());
            pixels.extend_from_slice(&(g + highlight).to_le_bytes());
            pixels.extend_from_slice(&(b + highlight).to_le_bytes());
            pixels.extend_from_slice(&1.0f32.to_le_bytes());
        }
    }

    pixel_buffer_from_vec(
        pixels,
        width,
        height,
        PixelFormat::RGBAF32,
        ColorPrimaries::Bt709,
        TransferFunction::Linear,
    )
    .expect("create HDR image")
}

/// Create SDR PixelBuffer from HDR (simple tonemap by clamping).
fn create_sdr_from_hdr(hdr: &PixelBuffer) -> PixelBuffer {
    let mut pixels = Vec::with_capacity((hdr.width() * hdr.height() * 4) as usize);

    let hdr_data = &hdr.as_view().as_strided_bytes();
    for i in 0..(hdr.width() * hdr.height()) as usize {
        let idx = i * 16;
        let r = f32::from_le_bytes([
            hdr_data[idx],
            hdr_data[idx + 1],
            hdr_data[idx + 2],
            hdr_data[idx + 3],
        ]);
        let g = f32::from_le_bytes([
            hdr_data[idx + 4],
            hdr_data[idx + 5],
            hdr_data[idx + 6],
            hdr_data[idx + 7],
        ]);
        let b = f32::from_le_bytes([
            hdr_data[idx + 8],
            hdr_data[idx + 9],
            hdr_data[idx + 10],
            hdr_data[idx + 11],
        ]);

        let sdr_r = linear_to_srgb_u8(r.clamp(0.0, 1.0));
        let sdr_g = linear_to_srgb_u8(g.clamp(0.0, 1.0));
        let sdr_b = linear_to_srgb_u8(b.clamp(0.0, 1.0));

        pixels.push(sdr_r);
        pixels.push(sdr_g);
        pixels.push(sdr_b);
        pixels.push(255);
    }

    pixel_buffer_from_vec(
        pixels,
        hdr.width(),
        hdr.height(),
        PixelFormat::RGBA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .expect("create SDR image")
}

fn linear_to_srgb_u8(linear: f32) -> u8 {
    let srgb = if linear <= 0.0031308 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Convert RGBA8 PixelBuffer to RGB8 bytes for zenjpeg encoding.
fn rgba8_to_rgb8(img: &PixelBuffer) -> Vec<u8> {
    let width = img.width();
    let height = img.height();
    let data = img.as_view();
    let bytes = data.as_strided_bytes();
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for i in 0..(width * height) as usize {
        let idx = i * 4;
        rgb.push(bytes[idx]);
        rgb.push(bytes[idx + 1]);
        rgb.push(bytes[idx + 2]);
    }
    rgb
}

/// Convert zenjpeg RGB output to PixelBuffer.
fn rgb8_to_raw_image(data: &[u8], width: u32, height: u32) -> PixelBuffer {
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for i in 0..(width * height) as usize {
        let idx = i * 3;
        rgba.push(data[idx]);
        rgba.push(data[idx + 1]);
        rgba.push(data[idx + 2]);
        rgba.push(255);
    }

    pixel_buffer_from_vec(
        rgba,
        width,
        height,
        PixelFormat::RGBA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )
    .expect("create raw image")
}

/// Convert zenjpeg grayscale output to GainMap.
fn gray8_to_gainmap(data: &[u8], width: u32, height: u32) -> GainMap {
    GainMap {
        width,
        height,
        channels: 1,
        data: data.to_vec(),
    }
}

/// Encode grayscale data to JPEG using zenjpeg.
fn encode_grayscale(data: &[u8], width: u32, height: u32, quality: f32) -> Vec<u8> {
    let config = EncoderConfig::grayscale(quality);
    let mut enc = config
        .encode_from_bytes(width, height, PixelLayout::Gray8Srgb)
        .expect("create encoder");
    enc.push_packed(data, Unstoppable).expect("push data");
    enc.finish().expect("finish encoding")
}

/// Encode RGB data to JPEG using zenjpeg.
fn encode_rgb(data: &[u8], width: u32, height: u32, quality: f32) -> Vec<u8> {
    let config = EncoderConfig::ycbcr(quality, ChromaSubsampling::Quarter);
    let mut enc = config
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .expect("create encoder");
    enc.push_packed(data, Unstoppable).expect("push data");
    enc.finish().expect("finish encoding")
}

/// Encode UltraHDR JPEG with XMP and embedded gain map.
fn encode_ultrahdr(
    sdr_rgb: &[u8],
    width: u32,
    height: u32,
    quality: f32,
    xmp: &str,
    gainmap_jpeg: Vec<u8>,
) -> Vec<u8> {
    let config =
        EncoderConfig::ycbcr(quality, ChromaSubsampling::Quarter).add_gainmap(gainmap_jpeg);

    let mut enc = config
        .request()
        .xmp(xmp.as_bytes())
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .expect("create encoder");
    enc.push_packed(sdr_rgb, Unstoppable).expect("push data");
    enc.finish().expect("finish encoding")
}

// =============================================================================
// Gain map computation and application tests
// =============================================================================

#[test]
fn test_gainmap_compute_with_zenjpeg_encode() {
    let width = 64u32;
    let height = 64u32;

    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);

    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    // Verify gain map dimensions and data
    assert!(gainmap.width > 0);
    assert!(gainmap.height > 0);
    assert_eq!(gainmap.channels, 1);
    assert!(!gainmap.data.is_empty());

    // Verify metadata is sensible
    assert!(metadata.alternate_hdr_headroom().to_f64() > 1.0);
    assert!((0..3).any(|i| metadata.channel(i).max_gain_stops().to_f64() > 1.0));

    // Encode gain map with zenjpeg
    let gainmap_jpeg = encode_grayscale(&gainmap.data, gainmap.width, gainmap.height, 75.0);
    assert!(!gainmap_jpeg.is_empty());
    assert_eq!(&gainmap_jpeg[..2], &[0xFF, 0xD8]);

    // Generate XMP
    let xmp = generate_xmp(&metadata, gainmap_jpeg.len()).unwrap();
    assert!(xmp.contains("hdrgm:"));
    assert!(xmp.contains("Version=\"1.0\""));
}

#[test]
fn test_xmp_roundtrip() {
    let width = 32u32;
    let height = 32u32;

    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);

    let config = GainMapConfig {
        max_boost: 8.0,
        alternate_hdr_headroom: 3.0,
        ..Default::default()
    };
    let (_gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    let xmp = generate_xmp(&metadata, 1000).unwrap();
    let parsed_xmp = parse_xmp(&xmp).expect("parse XMP");
    let (parsed, gainmap_len) = (parsed_xmp.params, parsed_xmp.gain_map_byte_len);

    assert_eq!(gainmap_len, Some(1000));

    for i in 0..3 {
        assert!(
            (parsed.channel(i).max_gain_stops().to_f64()
                - metadata.channel(i).max_gain_stops().to_f64())
            .abs()
                < 0.01,
            "max_content_boost[{}] mismatch",
            i
        );
        assert!(
            (parsed.channel(i).min_gain_stops().to_f64()
                - metadata.channel(i).min_gain_stops().to_f64())
            .abs()
                < 0.01,
            "min_content_boost[{}] mismatch",
            i
        );
        assert!(
            (parsed.channel(i).gamma().to_f64() - metadata.channel(i).gamma().to_f64()).abs()
                < 0.01,
            "gamma[{}] mismatch",
            i
        );
    }
}

#[test]
fn test_gainmap_apply() {
    let width = 32u32;
    let height = 32u32;

    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);

    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    let reconstructed = apply_gainmap(
        &sdr_image,
        &gainmap,
        &metadata,
        4.0,
        HdrOutputFormat::LinearFloat,
        CoreUnstoppable,
    )
    .expect("apply gainmap");

    assert_eq!(reconstructed.width(), width);
    assert_eq!(reconstructed.height(), height);

    // Verify HDR values exist
    let data = &reconstructed.as_view().as_strided_bytes();
    let mut max_value = 0.0f32;
    for i in 0..(width * height) as usize {
        let idx = i * 16;
        let r = f32::from_le_bytes([data[idx], data[idx + 1], data[idx + 2], data[idx + 3]]);
        max_value = max_value.max(r);
    }
    assert!(
        max_value > 1.0,
        "HDR should have values > 1.0, got {}",
        max_value
    );
}

// =============================================================================
// zenjpeg encode/decode tests
// =============================================================================

#[test]
fn test_zenjpeg_encode_decode_sdr() {
    let width = 64u32;
    let height = 64u32;

    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);
    let sdr_rgb = rgba8_to_rgb8(&sdr_image);

    let jpeg = encode_rgb(&sdr_rgb, width, height, 90.0);
    assert!(!jpeg.is_empty());

    let decoded = Decoder::new().decode(&jpeg, Unstoppable).expect("decode");

    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);

    let diff: i32 = sdr_rgb
        .iter()
        .zip(decoded.pixels_u8().unwrap().iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .sum();
    let avg_diff = diff as f32 / sdr_rgb.len() as f32;
    assert!(
        avg_diff < 10.0,
        "Average pixel difference too high: {}",
        avg_diff
    );
}

#[test]
fn test_zenjpeg_xmp_preservation() {
    let width = 32u32;
    let height = 32u32;

    let pixels = vec![128u8; (width * height * 3) as usize];
    let xmp_content = "<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'><rdf:Description hdrgm:Version=\"1.0\"/></rdf:RDF></x:xmpmeta>";

    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);

    let mut enc = config
        .request()
        .xmp(xmp_content.as_bytes())
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .expect("create encoder");
    enc.push_packed(&pixels, Unstoppable).expect("push data");
    let jpeg = enc.finish().expect("finish encoding");

    let has_xmp = jpeg
        .windows(29)
        .any(|w| w == b"http://ns.adobe.com/xap/1.0/\0");
    assert!(has_xmp, "XMP marker not found");

    let decoded = Decoder::new()
        .preserve(PreserveConfig::default())
        .decode(&jpeg, Unstoppable)
        .expect("decode");

    let extras = decoded.extras().expect("should have extras");
    let xmp_str = extras.xmp().expect("should have XMP");
    assert!(xmp_str.contains("hdrgm:Version"));
}

// =============================================================================
// Full UltraHDR integration tests
// =============================================================================

#[test]
fn test_ultrahdr_encode() {
    let width = 64u32;
    let height = 64u32;

    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);

    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    let gainmap_jpeg = encode_grayscale(&gainmap.data, gainmap.width, gainmap.height, 75.0);
    let xmp = generate_xmp(&metadata, gainmap_jpeg.len()).unwrap();

    let sdr_rgb = rgba8_to_rgb8(&sdr_image);
    let ultrahdr = encode_ultrahdr(&sdr_rgb, width, height, 90.0, &xmp, gainmap_jpeg.clone());

    // Verify structure: should have 2 EOIs (primary + secondary)
    let eoi_count = ultrahdr.windows(2).filter(|w| w == &[0xFF, 0xD9]).count();
    assert_eq!(eoi_count, 2, "UltraHDR should have 2 EOI markers");

    // Verify XMP is present
    let has_xmp = ultrahdr
        .windows(29)
        .any(|w| w == b"http://ns.adobe.com/xap/1.0/\0");
    assert!(has_xmp, "XMP not found");

    // Verify MPF is present
    let has_mpf = ultrahdr.windows(4).any(|w| w == b"MPF\0");
    assert!(has_mpf, "MPF not found");

    // Verify size includes gainmap
    let sdr_only = encode_rgb(&sdr_rgb, width, height, 90.0);
    assert!(
        ultrahdr.len() > sdr_only.len() + gainmap_jpeg.len() / 2,
        "UltraHDR should be larger than SDR due to embedded gainmap"
    );
}

#[test]
fn test_ultrahdr_decode() {
    let width = 64u32;
    let height = 64u32;

    // Encode
    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);

    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    let gainmap_jpeg = encode_grayscale(&gainmap.data, gainmap.width, gainmap.height, 75.0);
    let xmp = generate_xmp(&metadata, gainmap_jpeg.len()).unwrap();

    let sdr_rgb = rgba8_to_rgb8(&sdr_image);
    let ultrahdr = encode_ultrahdr(&sdr_rgb, width, height, 90.0, &xmp, gainmap_jpeg);

    // Decode
    let decoded = Decoder::new()
        .preserve(PreserveConfig::default())
        .decode(&ultrahdr, Unstoppable)
        .expect("decode");

    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);

    let extras = decoded.extras().expect("should have extras");

    // Verify XMP
    let xmp_str = extras.xmp().expect("should have XMP");
    let parsed_metadata = parse_xmp(xmp_str).expect("parse XMP").params;
    assert!(parsed_metadata.alternate_hdr_headroom().to_f64() > 1.0);

    // Verify gainmap
    let gainmap_data = extras.gainmap().expect("should have gainmap");
    assert!(!gainmap_data.is_empty());
    assert_eq!(&gainmap_data[..2], &[0xFF, 0xD8]); // Valid JPEG
}

#[test]
fn test_ultrahdr_roundtrip() {
    let width = 64u32;
    let height = 64u32;

    // Create HDR and SDR
    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);

    // Encode UltraHDR
    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    let gainmap_jpeg = encode_grayscale(&gainmap.data, gainmap.width, gainmap.height, 75.0);
    let xmp = generate_xmp(&metadata, gainmap_jpeg.len()).unwrap();

    let sdr_rgb = rgba8_to_rgb8(&sdr_image);
    let ultrahdr = encode_ultrahdr(&sdr_rgb, width, height, 90.0, &xmp, gainmap_jpeg);

    // Decode
    let decoded = Decoder::new()
        .preserve(PreserveConfig::default())
        .decode(&ultrahdr, Unstoppable)
        .expect("decode");

    let extras = decoded.extras().expect("extras");
    let xmp_str = extras.xmp().expect("XMP");
    let parsed_metadata = parse_xmp(xmp_str).expect("parse XMP").params;

    let gainmap_data = extras.gainmap().expect("gainmap");
    let gainmap_decoded = Decoder::new()
        .decode(gainmap_data, Unstoppable)
        .expect("decode gainmap");

    // Apply gainmap to reconstruct HDR
    let sdr_raw = rgb8_to_raw_image(
        decoded.pixels_u8().unwrap(),
        decoded.width(),
        decoded.height(),
    );
    let gainmap_raw = gray8_to_gainmap(
        gainmap_decoded.pixels_u8().unwrap(),
        gainmap_decoded.width(),
        gainmap_decoded.height(),
    );

    let reconstructed = apply_gainmap(
        &sdr_raw,
        &gainmap_raw,
        &parsed_metadata,
        4.0,
        HdrOutputFormat::LinearFloat,
        CoreUnstoppable,
    )
    .expect("apply gainmap");

    assert_eq!(reconstructed.width(), width);
    assert_eq!(reconstructed.height(), height);

    // Verify HDR values
    let data = &reconstructed.as_view().as_strided_bytes();
    let mut max_value = 0.0f32;
    for i in 0..(width * height) as usize {
        let idx = i * 16;
        let r = f32::from_le_bytes([data[idx], data[idx + 1], data[idx + 2], data[idx + 3]]);
        max_value = max_value.max(r);
    }
    assert!(
        max_value > 1.0,
        "Reconstructed HDR should have values > 1.0"
    );
}

#[test]
fn test_roundtrip_edit_sdr_keep_gainmap() {
    let width = 64u32;
    let height = 64u32;

    // Encode original
    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);

    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    let gainmap_jpeg = encode_grayscale(&gainmap.data, gainmap.width, gainmap.height, 75.0);
    let xmp = generate_xmp(&metadata, gainmap_jpeg.len()).unwrap();

    let sdr_rgb = rgba8_to_rgb8(&sdr_image);
    let original = encode_ultrahdr(&sdr_rgb, width, height, 90.0, &xmp, gainmap_jpeg);

    // Decode
    let decoded = Decoder::new()
        .preserve(PreserveConfig::default())
        .decode(&original, Unstoppable)
        .expect("decode");

    let extras = decoded.extras().unwrap();

    // Edit SDR pixels
    let edited_sdr: Vec<u8> = decoded
        .pixels_u8()
        .unwrap()
        .iter()
        .map(|v| v.saturating_add(10))
        .collect();

    // Re-encode with preserved metadata using to_encoder_segments()
    let encoder_segments = extras.to_encoder_segments();

    let config =
        EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter).with_segments(encoder_segments);
    let mut enc = config
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .expect("create encoder");
    enc.push_packed(&edited_sdr, Unstoppable).expect("push");
    let re_encoded = enc.finish().expect("finish");

    // Verify metadata preserved
    let re_decoded = Decoder::new()
        .preserve(PreserveConfig::default())
        .decode(&re_encoded, Unstoppable)
        .expect("decode");

    let re_extras = re_decoded.extras().unwrap();
    assert!(re_extras.xmp().is_some(), "XMP should be preserved");
    assert!(re_extras.gainmap().is_some(), "Gainmap should be preserved");

    // Verify pixels were edited
    assert_ne!(
        &re_decoded.pixels_u8().unwrap()[..100],
        &decoded.pixels_u8().unwrap()[..100],
        "SDR pixels should be different"
    );
}

// =============================================================================
// README workflow example test
// =============================================================================

/// This test exercises the exact workflow documented in README.md
/// for using ultrahdr-core with zenjpeg directly.
#[test]
fn test_readme_workflow_encode_decode() {
    // === ENCODING (as documented in README) ===

    let width = 64u32;
    let height = 64u32;

    // Create test HDR and SDR images
    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);
    let sdr_rgb = rgba8_to_rgb8(&sdr_image);

    // 1. Compute gain map from HDR + SDR
    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    // 2. Encode gain map to JPEG
    let gainmap_jpeg = {
        let cfg = EncoderConfig::grayscale(75.0);
        let mut enc = cfg
            .encode_from_bytes(gainmap.width, gainmap.height, PixelLayout::Gray8Srgb)
            .expect("create gainmap encoder");
        enc.push_packed(&gainmap.data, Unstoppable)
            .expect("push gainmap");
        enc.finish().expect("finish gainmap")
    };

    // 3. Generate XMP metadata
    let xmp = generate_xmp(&metadata, gainmap_jpeg.len()).unwrap();
    assert!(xmp.contains("hdrgm:Version"));
    assert!(xmp.contains("hdrgm:GainMapMax"));

    // 4. Encode UltraHDR with embedded gain map
    let ultrahdr_jpeg = {
        let cfg = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter).add_gainmap(gainmap_jpeg);
        let mut enc = cfg
            .request()
            .xmp(xmp.as_bytes())
            .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
            .expect("create ultrahdr encoder");
        enc.push_packed(&sdr_rgb, Unstoppable).expect("push sdr");
        enc.finish().expect("finish ultrahdr")
    };

    // Verify UltraHDR structure
    assert!(!ultrahdr_jpeg.is_empty());
    assert_eq!(
        &ultrahdr_jpeg[..2],
        &[0xFF, 0xD8],
        "Should start with JPEG SOI"
    );

    // === DECODING (as documented in README) ===

    // 1. Decode with metadata preservation
    let decoded = Decoder::new()
        .preserve(PreserveConfig::default())
        .decode(&ultrahdr_jpeg, Unstoppable)
        .expect("decode ultrahdr");

    let extras = decoded.extras().expect("should have extras");

    // 2. Parse XMP metadata
    let xmp_str = extras.xmp().expect("should have XMP");
    let parsed_xmp = parse_xmp(xmp_str).expect("parse XMP");
    let (parsed_metadata, gainmap_len) = (parsed_xmp.params, parsed_xmp.gain_map_byte_len);

    assert!(gainmap_len.is_some(), "XMP should contain gainmap length");
    assert!(
        parsed_metadata.alternate_hdr_headroom().to_f64() > 1.0,
        "HDR capacity should be > 1.0"
    );

    // 3. Decode gain map JPEG
    let gainmap_data = extras.gainmap().expect("should have gainmap");
    let gainmap_decoded = Decoder::new()
        .decode(gainmap_data, Unstoppable)
        .expect("decode gainmap jpeg");

    // 4. Build PixelBuffer and GainMap structs
    let sdr_raw = rgb8_to_raw_image(
        decoded.pixels_u8().unwrap(),
        decoded.width(),
        decoded.height(),
    );
    let gainmap_raw = GainMap {
        width: gainmap_decoded.width(),
        height: gainmap_decoded.height(),
        channels: 1,
        data: gainmap_decoded.pixels_u8().unwrap().to_vec(),
    };

    // 5. Apply gain map to reconstruct HDR
    let hdr_reconstructed = apply_gainmap(
        &sdr_raw,
        &gainmap_raw,
        &parsed_metadata,
        4.0, // display boost
        HdrOutputFormat::LinearFloat,
        CoreUnstoppable,
    )
    .expect("apply gainmap");

    // Verify HDR reconstruction
    assert_eq!(hdr_reconstructed.width(), width);
    assert_eq!(hdr_reconstructed.height(), height);
    assert_eq!(hdr_reconstructed.format().layout(), PixelFormat::RGBAF32);

    // Verify HDR values exceed SDR range (> 1.0)
    let hdr_data = &hdr_reconstructed.as_view().as_strided_bytes();
    let mut max_value = 0.0f32;
    for i in 0..(width * height) as usize {
        let idx = i * 16; // 4 floats × 4 bytes
        let r = f32::from_le_bytes([
            hdr_data[idx],
            hdr_data[idx + 1],
            hdr_data[idx + 2],
            hdr_data[idx + 3],
        ]);
        let g = f32::from_le_bytes([
            hdr_data[idx + 4],
            hdr_data[idx + 5],
            hdr_data[idx + 6],
            hdr_data[idx + 7],
        ]);
        let b = f32::from_le_bytes([
            hdr_data[idx + 8],
            hdr_data[idx + 9],
            hdr_data[idx + 10],
            hdr_data[idx + 11],
        ]);
        max_value = max_value.max(r).max(g).max(b);
    }

    assert!(
        max_value > 1.0,
        "Reconstructed HDR should have values > 1.0, got max={}",
        max_value
    );

    println!(
        "README workflow test passed: max HDR value = {:.2}, gainmap {}x{}",
        max_value, gainmap_raw.width, gainmap_raw.height
    );
}

/// Test the lossless round-trip workflow from README
#[test]
fn test_readme_workflow_lossless_roundtrip() {
    let width = 64u32;
    let height = 64u32;

    // Create and encode original UltraHDR
    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);
    let sdr_rgb = rgba8_to_rgb8(&sdr_image);

    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    let gainmap_jpeg = encode_grayscale(&gainmap.data, gainmap.width, gainmap.height, 75.0);
    let xmp = generate_xmp(&metadata, gainmap_jpeg.len()).unwrap();
    let original = encode_ultrahdr(&sdr_rgb, width, height, 90.0, &xmp, gainmap_jpeg);

    // === LOSSLESS ROUND-TRIP (as documented in README) ===

    // Decode
    let decoded = Decoder::new()
        .preserve(PreserveConfig::default())
        .decode(&original, Unstoppable)
        .expect("decode");
    let extras = decoded.extras().unwrap();

    // Edit SDR pixels (simple brightness adjustment)
    let edited_sdr: Vec<u8> = decoded
        .pixels_u8()
        .unwrap()
        .iter()
        .map(|v| v.saturating_add(20))
        .collect();

    // Re-encode preserving XMP + gainmap
    let encoder_segments = extras.to_encoder_segments();
    let cfg =
        EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter).with_segments(encoder_segments);
    let mut enc = cfg
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .expect("create encoder");
    enc.push_packed(&edited_sdr, Unstoppable).expect("push");
    let re_encoded = enc.finish().expect("finish");

    // Verify round-trip preserved metadata
    let re_decoded = Decoder::new()
        .preserve(PreserveConfig::default())
        .decode(&re_encoded, Unstoppable)
        .expect("decode re-encoded");

    let re_extras = re_decoded.extras().expect("should have extras");

    // XMP should be preserved
    let re_xmp = re_extras.xmp().expect("XMP preserved");
    assert!(
        re_xmp.contains("hdrgm:"),
        "XMP should contain hdrgm namespace"
    );

    // Gainmap should be preserved
    let re_gainmap = re_extras.gainmap().expect("gainmap preserved");
    assert_eq!(
        &re_gainmap[..2],
        &[0xFF, 0xD8],
        "Preserved gainmap should be valid JPEG"
    );

    // Pixels should be different (we edited them)
    let pixel_diff: i32 = decoded
        .pixels_u8()
        .unwrap()
        .iter()
        .zip(re_decoded.pixels_u8().unwrap().iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .sum();
    assert!(pixel_diff > 0, "Pixels should have changed after edit");

    // HDR reconstruction should still work with edited SDR + preserved gainmap
    let parsed_metadata = parse_xmp(re_xmp).expect("parse XMP").params;
    let gainmap_decoded = Decoder::new()
        .decode(re_gainmap, Unstoppable)
        .expect("decode gainmap");

    let sdr_raw = rgb8_to_raw_image(
        re_decoded.pixels_u8().unwrap(),
        re_decoded.width(),
        re_decoded.height(),
    );
    let gainmap_raw = GainMap {
        width: gainmap_decoded.width(),
        height: gainmap_decoded.height(),
        channels: 1,
        data: gainmap_decoded.pixels_u8().unwrap().to_vec(),
    };

    let hdr = apply_gainmap(
        &sdr_raw,
        &gainmap_raw,
        &parsed_metadata,
        4.0,
        HdrOutputFormat::LinearFloat,
        CoreUnstoppable,
    )
    .expect("apply gainmap after round-trip");

    assert_eq!(hdr.width(), width);
    assert_eq!(hdr.height(), height);

    println!("README lossless round-trip test passed");
}

/// Test set_existing_gainmap_jpeg() API - bypasses gain map encode entirely.
///
/// This tests the raw JPEG passthrough path used when we want to avoid
/// re-encoding the gain map (e.g., WASM where grayscale decode/encode crashes).
#[test]
fn test_set_existing_gainmap_jpeg() {
    use ultrahdr_rs::Encoder;

    let width = 64;
    let height = 64;

    // Create test HDR image
    let hdr_image = create_test_hdr_image(width, height);

    // Create SDR via tone mapping
    let sdr_image = create_sdr_from_hdr(&hdr_image);

    // Compute gain map to get metadata and JPEG bytes
    let config = GainMapConfig::default();
    let (gainmap, metadata) =
        compute_gainmap(&hdr_image, &sdr_image, &config, CoreUnstoppable).expect("compute gainmap");

    // Encode gain map to JPEG bytes
    let gainmap_jpeg = encode_grayscale(&gainmap.data, gainmap.width, gainmap.height, 75.0);
    assert!(!gainmap_jpeg.is_empty());
    assert_eq!(&gainmap_jpeg[..2], &[0xFF, 0xD8], "valid JPEG header");

    // Test 1: Encode using set_existing_gainmap_jpeg()
    let result_1 = Encoder::new()
        .set_hdr_image(ultrahdr_rs::clone_pixel_buffer(&hdr_image))
        .set_sdr_image(ultrahdr_rs::clone_pixel_buffer(&sdr_image))
        .set_existing_gainmap_jpeg(gainmap_jpeg.clone(), metadata)
        .encode()
        .expect("encode with raw JPEG passthrough");

    // Test 2: Encode using set_existing_gainmap() (normal path)
    let result_2 = Encoder::new()
        .set_hdr_image(ultrahdr_rs::clone_pixel_buffer(&hdr_image))
        .set_sdr_image(ultrahdr_rs::clone_pixel_buffer(&sdr_image))
        .set_existing_gainmap(gainmap.clone(), metadata)
        .encode()
        .expect("encode with GainMap struct");

    // Both should produce valid UltraHDR JPEGs
    assert_eq!(&result_1[..2], &[0xFF, 0xD8], "result 1 valid JPEG");
    assert_eq!(&result_2[..2], &[0xFF, 0xD8], "result 2 valid JPEG");

    // Sizes should be similar (raw passthrough may differ due to re-encode)
    let size_diff = (result_1.len() as i64 - result_2.len() as i64).abs();
    assert!(
        size_diff < 1000,
        "Size difference too large: {} vs {} (diff: {})",
        result_1.len(),
        result_2.len(),
        size_diff
    );

    // Both should be decodable
    let decoder_1 = ultrahdr_rs::Decoder::new(&result_1).expect("create decoder 1");
    let decoder_2 = ultrahdr_rs::Decoder::new(&result_2).expect("create decoder 2");

    assert!(decoder_1.is_ultrahdr(), "result 1 is UltraHDR");
    assert!(decoder_2.is_ultrahdr(), "result 2 is UltraHDR");

    // Both should have metadata
    let meta_1 = decoder_1.metadata().expect("metadata 1");
    let meta_2 = decoder_2.metadata().expect("metadata 2");

    assert!(
        (meta_1.alternate_hdr_headroom().to_f64() - meta_2.alternate_hdr_headroom().to_f64()).abs()
            < 0.01,
        "metadata should match: {} vs {}",
        meta_1.alternate_hdr_headroom().to_f64(),
        meta_2.alternate_hdr_headroom().to_f64()
    );

    println!("set_existing_gainmap_jpeg test passed");
}

/// Test that set_existing_gainmap_jpeg() works without HDR image
/// when SDR + compressed SDR + raw gain map JPEG are provided.
#[test]
fn test_set_existing_gainmap_jpeg_sdr_only() {
    use ultrahdr_rs::Encoder;

    let width = 64;
    let height = 64;

    // Create HDR and derive SDR from it
    let hdr_image = create_test_hdr_image(width, height);
    let sdr_image = create_sdr_from_hdr(&hdr_image);
    let sdr_rgb = rgba8_to_rgb8(&sdr_image);

    // Create dummy gain map (all 0.5 = neutral)
    let gainmap_data: Vec<u8> = vec![128; (width * height / 16) as usize]; // 1/4 scale
    let gm_width = width / 4;
    let gm_height = height / 4;
    let gainmap_jpeg = encode_grayscale(&gainmap_data, gm_width, gm_height, 75.0);

    // Preserve the authored [1, 4] stop curve and 2-stop headroom exactly.
    let channel = ultrahdr_core::GainMapChannel::new(
        zenpixels::SignedFraction::from_int(1),
        zenpixels::SignedFraction::from_int(4),
        zenpixels::UnsignedFraction::ONE,
        zenpixels::SignedFraction::ONE_64TH,
        zenpixels::SignedFraction::ONE_64TH,
    )
    .unwrap();
    let metadata = ultrahdr_rs::GainMapMetadata::new(
        zenpixels::GainMapChannels::Shared(channel),
        zenpixels::UnsignedFraction::ZERO,
        zenpixels::UnsignedFraction::from_uint(2),
        zenpixels::GainMapColorSpace::Base,
    )
    .unwrap();

    // Encode compressed SDR JPEG
    let sdr_jpeg = {
        let cfg = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
        let mut enc = cfg
            .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
            .expect("create encoder");
        enc.push_packed(&sdr_rgb, Unstoppable).expect("push");
        enc.finish().expect("finish")
    };

    // Use the fast path: compressed SDR + raw gain map JPEG
    let result = Encoder::new()
        .set_compressed_sdr(sdr_jpeg)
        .set_existing_gainmap_jpeg(gainmap_jpeg, metadata)
        .encode()
        .expect("encode with SDR + raw JPEG");

    // Should produce valid UltraHDR
    assert_eq!(&result[..2], &[0xFF, 0xD8], "valid JPEG");

    let decoder = ultrahdr_rs::Decoder::new(&result).expect("create decoder");
    assert!(decoder.is_ultrahdr(), "should be UltraHDR");

    println!("set_existing_gainmap_jpeg SDR-only test passed");
}
