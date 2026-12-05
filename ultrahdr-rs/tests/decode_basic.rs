//! Basic decoding tests (Phase 2 from TESTING_PLAN.md).
//!
//! Tests the decoder against the existing test_ultrahdr.jpg sample file.

use ultrahdr_rs::{Decoder, PixelFormat};

const TEST_ULTRAHDR: &[u8] = include_bytes!("../../test_ultrahdr.jpg");

/// Test that the decoder recognizes a valid Ultra HDR file.
#[test]
fn test_recognizes_ultrahdr() {
    let decoder = Decoder::new(TEST_ULTRAHDR).expect("Should parse Ultra HDR");
    assert!(decoder.is_ultrahdr(), "Should recognize as Ultra HDR");
}

/// Test that metadata can be extracted.
#[test]
fn test_extracts_metadata() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    let metadata = decoder.metadata();

    assert!(metadata.is_some(), "Should have metadata");

    let meta = metadata.unwrap();
    // log2 domain: max >= 0.0 means at least 1× boost (non-negative); real UltraHDR
    // content has positive headroom.
    assert!(
        meta.channel(0).max_gain_stops().to_f64() > 0.0,
        "Max boost (log2) should be > 0, got {}",
        meta.channel(0).max_gain_stops().to_f64()
    );
    assert!(
        meta.alternate_hdr_headroom().to_f64() > 0.0,
        "HDR headroom (log2) should be > 0, got {}",
        meta.alternate_hdr_headroom().to_f64()
    );
}

/// Test SDR decoding produces valid output.
#[test]
fn test_decode_sdr() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    let sdr = decoder.decode_sdr().expect("Should decode SDR");

    assert!(sdr.width() > 0, "Width should be positive");
    assert!(sdr.height() > 0, "Height should be positive");
    assert_eq!(
        sdr.format().layout(),
        PixelFormat::RGBA8,
        "SDR should be RGBA8"
    );
    assert_eq!(
        sdr.as_view().as_strided_bytes().len(),
        (sdr.width() * sdr.height() * 4) as usize,
        "Data size should match dimensions"
    );
}

/// Test gain map extraction.
#[test]
fn test_decode_gainmap() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();

    assert!(decoder.is_ultrahdr());

    let gainmap = decoder.decode_gainmap().expect("Should decode gain map");

    assert!(gainmap.width > 0, "Gain map width should be positive");
    assert!(gainmap.height > 0, "Gain map height should be positive");
    assert_eq!(gainmap.channels, 1, "Gain map should be single-channel");
}

/// Test that gain map is smaller than primary image.
#[test]
fn test_gainmap_scaled() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    let sdr = decoder.decode_sdr().unwrap();
    let gainmap = decoder.decode_gainmap().unwrap();

    // Gain map should be smaller (typically 1/4 size)
    assert!(
        gainmap.width <= sdr.width(),
        "Gain map width {} should be <= SDR width {}",
        gainmap.width,
        sdr.width()
    );
    assert!(
        gainmap.height <= sdr.height(),
        "Gain map height {} should be <= SDR height {}",
        gainmap.height,
        sdr.height()
    );
}

/// Test HDR reconstruction at SDR boost (1.0).
#[test]
fn test_decode_hdr_sdr_boost() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    let hdr = decoder
        .decode_hdr(1.0)
        .expect("Should decode HDR at 1.0 boost");

    assert!(hdr.width() > 0);
    assert!(hdr.height() > 0);
    // At 1.0 boost, should be similar to SDR
}

/// Test HDR reconstruction at 4x boost.
#[test]
fn test_decode_hdr_4x_boost() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    let hdr = decoder
        .decode_hdr(4.0)
        .expect("Should decode HDR at 4.0 boost");

    assert!(hdr.width() > 0);
    assert!(hdr.height() > 0);
    assert_eq!(
        hdr.format().layout(),
        PixelFormat::RGBAF32,
        "HDR output should be linear float RGBA, got {:?}",
        hdr.format().layout()
    );
}

/// Test dimensions are consistent across decode methods.
#[test]
fn test_dimensions_consistent() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();

    let (w, h) = decoder.dimensions().expect("Should get dimensions");
    let sdr = decoder.decode_sdr().unwrap();
    let hdr = decoder.decode_hdr(2.0).unwrap();

    assert_eq!(w, sdr.width(), "dimensions() width should match SDR");
    assert_eq!(h, sdr.height(), "dimensions() height should match SDR");
    assert_eq!(sdr.width(), hdr.width(), "SDR and HDR width should match");
    assert_eq!(
        sdr.height(),
        hdr.height(),
        "SDR and HDR height should match"
    );
}

/// Test raw gain map JPEG is accessible.
#[test]
fn test_gainmap_jpeg_accessible() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();

    let gm_jpeg = decoder.gainmap_jpeg();
    assert!(gm_jpeg.is_some(), "Should access gain map JPEG");

    let data = gm_jpeg.unwrap();
    // Should be a valid JPEG
    assert_eq!(&data[0..2], &[0xFF, 0xD8], "Should start with JPEG SOI");
}

/// Test ICC profile extraction (if present).
#[test]
fn test_icc_profile_extraction() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();

    // ICC profile may or may not be present
    let _icc = decoder.icc_profile();
    // Just verify the method doesn't crash
}

/// Test decoder rejects invalid data.
#[test]
fn test_rejects_invalid_data() {
    let result = Decoder::new(&[0, 1, 2, 3]);
    assert!(result.is_err(), "Should reject non-JPEG data");
}

/// Test decoder handles minimal JPEG (not Ultra HDR).
#[test]
fn test_handles_regular_jpeg() {
    // Minimal valid JPEG structure
    let regular_jpeg = [0xFF, 0xD8, 0xFF, 0xD9];
    let decoder = Decoder::new(&regular_jpeg);

    assert!(decoder.is_ok(), "Should accept minimal JPEG");
    assert!(
        !decoder.unwrap().is_ultrahdr(),
        "Regular JPEG should not be Ultra HDR"
    );
}

/// Test metadata values are in valid ranges.
#[test]
fn test_metadata_value_ranges() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    let metadata = decoder.metadata().unwrap();

    // Check all channels
    for (i, ch) in (0..3).map(|i| metadata.channel(i)).enumerate() {
        assert!(
            ch.max_gain_stops().to_f64() >= ch.min_gain_stops().to_f64(),
            "max_content_boost[{}] should be >= min_content_boost[{}]",
            i,
            i
        );
        assert!(ch.gamma().to_f64() > 0.0, "gamma[{}] should be positive", i);
        assert!(
            ch.base_offset().to_f64() >= 0.0,
            "offset_sdr[{}] should be non-negative",
            i
        );
        assert!(
            ch.alternate_offset().to_f64() >= 0.0,
            "offset_hdr[{}] should be non-negative",
            i
        );
    }

    assert!(
        metadata.alternate_hdr_headroom().to_f64() >= metadata.base_hdr_headroom().to_f64(),
        "hdr_capacity_max should be >= hdr_capacity_min"
    );
}

/// Test pixel values are in valid range.
#[test]
fn test_pixel_values_valid() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    let sdr = decoder.decode_sdr().unwrap();

    let hdr = decoder.decode_hdr(4.0).unwrap();
    let sdr_view = sdr.as_view();
    let hdr_view = hdr.as_view();
    for y in 0..sdr.height() {
        for rgb in sdr_view.row(y).as_chunks::<4>().0 {
            assert_eq!(rgb[3], 255, "JPEG SDR alpha at row {y}");
        }
        for rgb in hdr_view.row_as::<f32>(y).unwrap().as_chunks::<4>().0 {
            assert_eq!(
                rgb[3].to_bits(),
                1.0_f32.to_bits(),
                "JPEG HDR alpha at row {y}"
            );
            assert!(rgb[..3].iter().all(|sample| sample.is_finite()));
        }
    }
}

// ============================================================================
// Decoder Parameter Validation (C++ libultrahdr parity)
// ============================================================================

/// decode_hdr with display_boost < 1.0 should error.
#[test]
fn test_decode_hdr_rejects_boost_below_one() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    assert!(decoder.is_ultrahdr());

    let result = decoder.decode_hdr(0.5);
    assert!(
        result.is_err(),
        "display_boost=0.5 should be rejected, got Ok"
    );

    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("display_boost") || err.contains("1.0"),
        "Error should mention display_boost: {}",
        err
    );
}

/// decode_hdr with display_boost = 0.0 should error.
#[test]
fn test_decode_hdr_rejects_zero_boost() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    assert!(decoder.is_ultrahdr());

    let result = decoder.decode_hdr(0.0);
    assert!(
        result.is_err(),
        "display_boost=0.0 should be rejected, got Ok"
    );
}

/// decode_hdr with negative display_boost should error.
#[test]
fn test_decode_hdr_rejects_negative_boost() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    assert!(decoder.is_ultrahdr());

    let result = decoder.decode_hdr(-1.0);
    assert!(
        result.is_err(),
        "display_boost=-1.0 should be rejected, got Ok"
    );
}

/// decode_hdr with NaN display_boost should error.
#[test]
fn test_decode_hdr_rejects_nan_boost() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    assert!(decoder.is_ultrahdr());

    let result = decoder.decode_hdr(f32::NAN);
    assert!(
        result.is_err(),
        "display_boost=NaN should be rejected, got Ok"
    );
}

/// decode_hdr with exactly 1.0 should succeed (SDR output).
#[test]
fn test_decode_hdr_accepts_exactly_one() {
    let decoder = Decoder::new(TEST_ULTRAHDR).unwrap();
    assert!(decoder.is_ultrahdr());

    let result = decoder.decode_hdr(1.0);
    assert!(
        result.is_ok(),
        "display_boost=1.0 should be accepted: {:?}",
        result.err()
    );
}
