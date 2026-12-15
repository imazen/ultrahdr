//! ICC profile handling for JPEG images.

use ultrahdr_core::ColorPrimaries;
use zenpixels::Cicp;
use zenpixels_convert::icc_profiles::SynthesizedIcc;

/// ICC profile APP2 identifier.
pub const ICC_IDENTIFIER: &[u8] = b"ICC_PROFILE\0";

/// Embed ICC profile data into JPEG APP2 marker(s).
///
/// Large ICC profiles may be split across multiple APP2 markers.
pub fn create_icc_markers(icc_data: &[u8]) -> Vec<Vec<u8>> {
    let max_chunk_size = 65533 - ICC_IDENTIFIER.len() - 2; // Max APP2 payload minus header

    let chunks: Vec<&[u8]> = icc_data.chunks(max_chunk_size).collect();
    let num_chunks = chunks.len() as u8;

    chunks
        .iter()
        .enumerate()
        .map(|(i, chunk)| {
            let mut marker = Vec::with_capacity(4 + ICC_IDENTIFIER.len() + 2 + chunk.len());

            // APP2 marker
            marker.push(0xFF);
            marker.push(0xE2);

            // Length (2 bytes)
            let length = 2 + ICC_IDENTIFIER.len() + 2 + chunk.len();
            marker.push(((length >> 8) & 0xFF) as u8);
            marker.push((length & 0xFF) as u8);

            // ICC_PROFILE identifier
            marker.extend_from_slice(ICC_IDENTIFIER);

            // Chunk index (1-based) and total chunks
            marker.push((i + 1) as u8);
            marker.push(num_chunks);

            // ICC data chunk
            marker.extend_from_slice(chunk);

            marker
        })
        .collect()
}

/// Extract ICC profile from JPEG data.
pub fn extract_icc_profile(data: &[u8]) -> Option<Vec<u8>> {
    let mut chunks: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut pos = 0;

    while pos + 4 < data.len() {
        if data[pos] == 0xFF && data[pos + 1] == 0xE2 {
            let length = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
            let marker_data = &data[pos + 4..];

            // `.get()`-guarded reads: the chunk-index byte pair after the
            // identifier may be truncated off the end of the input — skip
            // the segment instead of indexing past it.
            if marker_data.starts_with(ICC_IDENTIFIER)
                && let Some(&chunk_num) = marker_data.get(ICC_IDENTIFIER.len())
                && marker_data.get(ICC_IDENTIFIER.len() + 1).is_some()
            {
                let data_start = ICC_IDENTIFIER.len() + 2;
                let data_end = length.saturating_sub(2);

                if data_start < data_end
                    && let Some(chunk_data) = marker_data.get(data_start..data_end)
                {
                    chunks.push((chunk_num, chunk_data.to_vec()));
                }
            }

            pos += 2 + length;
        } else {
            pos += 1;
        }
    }

    if chunks.is_empty() {
        return None;
    }

    // Sort by chunk number and concatenate
    chunks.sort_by_key(|(num, _)| *num);

    let mut profile = Vec::new();
    for (_, chunk) in chunks {
        profile.extend(chunk);
    }

    Some(profile)
}

/// Get the appropriate ICC profile bytes for a color gamut.
///
/// Embeds an explicit RGB profile with the sRGB transfer used by the SDR base JPEG.
pub fn get_icc_profile_for_gamut(gamut: ColorPrimaries) -> Vec<u8> {
    let cicp = match gamut {
        ColorPrimaries::DisplayP3 => Cicp::DISPLAY_P3,
        ColorPrimaries::Bt2020 => Cicp::new(9, 13, 0, true),
        _ => Cicp::SRGB,
    };
    match SynthesizedIcc::for_cicp_explicit(cicp) {
        SynthesizedIcc::Profile(bytes) => bytes.into_owned(),
        other => {
            unreachable!("zenpixels-convert (`icc-db`) always bundles {cicp} ICC, got {other:?}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::{AlphaMode, CicpTag, ColorSpace, PixelFormat, RenderingIntent, SampleLayout};
    use zenpixels_convert::{CmsBackend, Lcms};

    #[test]
    fn test_create_icc_markers_small() {
        let profile = vec![0u8; 1000];
        let markers = create_icc_markers(&profile);

        assert_eq!(markers.len(), 1);
        assert_eq!(markers[0][0], 0xFF);
        assert_eq!(markers[0][1], 0xE2);
    }

    #[test]
    fn test_create_icc_markers_large() {
        let profile = vec![0u8; 100000];
        let markers = create_icc_markers(&profile);

        // Should be split across multiple markers
        assert!(markers.len() > 1);

        // Each should be valid APP2
        for marker in &markers {
            assert_eq!(marker[0], 0xFF);
            assert_eq!(marker[1], 0xE2);
        }
    }

    #[test]
    fn test_icc_roundtrip() {
        let original = get_icc_profile_for_gamut(ColorPrimaries::Bt709);
        let markers = create_icc_markers(&original);

        // Build fake JPEG with ICC markers
        let mut jpeg = vec![0xFF, 0xD8]; // SOI
        for m in &markers {
            jpeg.extend_from_slice(m);
        }
        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let extracted = extract_icc_profile(&jpeg).expect("should extract ICC");
        assert_eq!(extracted, original);
    }

    fn check_rgb_profile(gamut: ColorPrimaries, cicp: Cicp) {
        let profile_bytes = get_icc_profile_for_gamut(gamut);
        assert!(profile_bytes.len() > 128, "ICC profile too short");
        assert_eq!(&profile_bytes[36..40], b"acsp");
        assert_eq!(
            CicpTag::from_icc(&profile_bytes).map(CicpTag::cicp),
            Some(cicp)
        );
        let src = PixelFormat::new(
            SampleLayout::RGB8,
            ColorSpace::icc(
                profile_bytes.into(),
                3,
                AlphaMode::None,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        assert!(
            Lcms.build_transform(&src, &PixelFormat::RGB8_SRGB, None)
                .is_ok(),
            "LCMS could not use the embedded {cicp} profile"
        );
    }

    #[test]
    fn test_get_icc_profile_srgb() {
        check_rgb_profile(ColorPrimaries::Bt709, Cicp::SRGB);
    }

    #[test]
    fn test_get_icc_profile_p3() {
        check_rgb_profile(ColorPrimaries::DisplayP3, Cicp::DISPLAY_P3);
    }

    #[test]
    fn test_get_icc_profile_bt2020() {
        check_rgb_profile(ColorPrimaries::Bt2020, Cicp::new(9, 13, 0, true));
    }

    #[test]
    fn test_extract_icc_profile_no_icc() {
        // JPEG with no ICC markers
        let jpeg = vec![0xFF, 0xD8, 0xFF, 0xD9];
        assert!(extract_icc_profile(&jpeg).is_none());
    }

    #[test]
    fn test_extract_icc_profile_empty_data() {
        assert!(extract_icc_profile(&[]).is_none());
    }

    #[test]
    fn test_create_icc_markers_empty() {
        let markers = create_icc_markers(&[]);
        // Empty input produces no chunks
        assert_eq!(markers.len(), 0);
    }

    #[test]
    fn test_create_icc_markers_exact_chunk_boundary() {
        // Create data that's exactly one chunk
        let max_chunk_size = 65533 - ICC_IDENTIFIER.len() - 2;
        let profile = vec![0xABu8; max_chunk_size];
        let markers = create_icc_markers(&profile);
        assert_eq!(markers.len(), 1);

        // One byte over should split
        let profile = vec![0xABu8; max_chunk_size + 1];
        let markers = create_icc_markers(&profile);
        assert_eq!(markers.len(), 2);
    }
}
