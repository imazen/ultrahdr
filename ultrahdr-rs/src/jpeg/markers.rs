//! JPEG marker handling utilities.

use ultrahdr_core::{Error, Result};
use whereat::at;

/// JPEG marker types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Marker {
    /// Start of Image
    Soi = 0xD8,
    /// End of Image
    Eoi = 0xD9,
    /// Start of Frame (baseline DCT)
    Sof0 = 0xC0,
    /// Start of Frame (progressive DCT)
    Sof2 = 0xC2,
    /// Define Huffman Table
    Dht = 0xC4,
    /// Define Quantization Table
    Dqt = 0xDB,
    /// Define Restart Interval
    Dri = 0xDD,
    /// Start of Scan
    Sos = 0xDA,
    /// APP0 (JFIF)
    App0 = 0xE0,
    /// APP1 (EXIF/XMP)
    App1 = 0xE1,
    /// APP2 (ICC/MPF)
    App2 = 0xE2,
    /// Comment
    Com = 0xFE,
}

impl Marker {
    /// Check if this marker type has a length field.
    pub fn has_length(&self) -> bool {
        !matches!(self, Marker::Soi | Marker::Eoi)
    }
}

/// A parsed JPEG segment.
#[derive(Debug, Clone)]
pub struct JpegSegment {
    /// Marker type.
    pub marker: u8,
    /// Segment data (excluding marker and length bytes).
    pub data: Vec<u8>,
    /// Offset in the original file.
    pub offset: usize,
}

/// Parse the primary JPEG into segments, including its entropy-coded scans.
pub fn parse_jpeg_segments(data: &[u8]) -> Result<Vec<JpegSegment>> {
    use zenjpeg::container::marker::{MarkerKind, iter};

    if !data.starts_with(&[0xff, Marker::Soi as u8]) {
        return Err(at!(Error::JpegDecode(
            "Not a valid JPEG (missing SOI)".into()
        )));
    }

    let mut segments = Vec::new();
    for span in iter(data) {
        segments.push(JpegSegment {
            marker: data[span.offset + 1],
            data: span.payload.to_vec(),
            offset: span.offset,
        });
        match span.kind {
            MarkerKind::Sos => {
                let start = span.offset + 4 + span.payload.len();
                let end = span.offset + span.length;
                if start < end {
                    segments.push(JpegSegment {
                        marker: 0,
                        data: data[start..end].to_vec(),
                        offset: start,
                    });
                }
            }
            MarkerKind::Eoi => return Ok(segments),
            _ => {}
        }
    }

    Err(at!(Error::JpegDecode(
        "Invalid or incomplete JPEG marker stream".into()
    )))
}

/// Reconstruct JPEG from segments.
pub fn reconstruct_jpeg(segments: &[JpegSegment]) -> Vec<u8> {
    let mut data = Vec::new();

    for segment in segments {
        if segment.marker == 0x00 {
            // Scan data - no marker
            data.extend_from_slice(&segment.data);
        } else if matches!(segment.marker, 0x01 | 0xD0..=0xD9) {
            // TEM, restart, SOI, and EOI markers have no length.
            data.push(0xFF);
            data.push(segment.marker);
        } else {
            // Marker with length
            data.push(0xFF);
            data.push(segment.marker);
            let length = (segment.data.len() + 2) as u16;
            data.push((length >> 8) as u8);
            data.push((length & 0xFF) as u8);
            data.extend_from_slice(&segment.data);
        }
    }

    data
}

/// Insert a segment after the SOI marker.
pub fn insert_segment_after_soi(jpeg: &[u8], segment: &JpegSegment) -> Result<Vec<u8>> {
    if jpeg.len() < 2 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return Err(at!(Error::JpegDecode("Not a valid JPEG".into())));
    }

    let mut result = Vec::with_capacity(jpeg.len() + segment.data.len() + 4);

    // SOI
    result.push(0xFF);
    result.push(0xD8);

    // New segment
    result.push(0xFF);
    result.push(segment.marker);
    let length = (segment.data.len() + 2) as u16;
    result.push((length >> 8) as u8);
    result.push((length & 0xFF) as u8);
    result.extend_from_slice(&segment.data);

    // Rest of original JPEG
    result.extend_from_slice(&jpeg[2..]);

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_minimal_jpeg() {
        // Minimal JPEG: SOI + EOI
        let data = vec![0xFF, 0xD8, 0xFF, 0xD9];
        let segments = parse_jpeg_segments(&data).unwrap();

        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].marker, 0xD8);
        assert_eq!(segments[1].marker, 0xD9);
    }

    #[test]
    fn segment_roundtrip_preserves_scan_bytes() {
        let bytes = [
            0xff, 0xd8, // SOI
            0xff, 0xda, 0, 8, 1, 1, 0, 0, 0, 0, // First SOS
            0xa1, 0xff, 0, 0xd9, 0xff, 0xd0, 0xa2, // Stuffed FF and restart
            0xff, 0xda, 0, 8, 1, 1, 0, 1, 63, 0, // Second SOS
            0xa3, 0xff, 0, 0xa4, // Second scan
            0xff, 0xd9, // EOI
        ];
        let segments = parse_jpeg_segments(&bytes).unwrap();
        let scans: Vec<_> = segments.iter().filter(|seg| seg.marker == 0).collect();

        assert_eq!(scans.len(), 2);
        assert_eq!(scans[0].data, bytes[12..19]);
        assert_eq!(scans[1].data, bytes[29..33]);
        assert_eq!(reconstruct_jpeg(&segments), bytes);
        assert!(parse_jpeg_segments(&bytes[..17]).is_err());
    }

    #[test]
    fn test_reconstruct_jpeg() {
        let segments = vec![
            JpegSegment {
                marker: 0xD8,
                data: Vec::new(),
                offset: 0,
            },
            JpegSegment {
                marker: 0xE0,
                data: vec![0x4A, 0x46, 0x49, 0x46, 0x00],
                offset: 2,
            },
            JpegSegment {
                marker: 0xD9,
                data: Vec::new(),
                offset: 10,
            },
        ];

        let reconstructed = reconstruct_jpeg(&segments);

        // SOI
        assert_eq!(reconstructed[0], 0xFF);
        assert_eq!(reconstructed[1], 0xD8);
        // APP0
        assert_eq!(reconstructed[2], 0xFF);
        assert_eq!(reconstructed[3], 0xE0);
    }
}
