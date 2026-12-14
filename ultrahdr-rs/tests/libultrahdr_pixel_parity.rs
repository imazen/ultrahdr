//! Pixel-and-byte-level parity against the libultrahdr `ultrahdr_app` binary (BSD-3-Clause).
//!
//! # How this file is gated
//!
//! This suite is compiled **only** when the `__pixel-parity` feature is set.
//! Per CLAUDE.md: "the skip decision must be made by the *caller*, not
//! buried inside the test body" — the caller (CI's Gain Map Interop
//! workflow, or a developer's `just` target) enables the feature when the
//! `ultrahdr_app` binary is available. Under that feature the tests MUST
//! complete; a missing binary is a hard failure, not a silent pass.
//!
//! To run locally:
//! ```sh
//! cargo test -p ultrahdr-rs --features __pixel-parity \
//!     --test libultrahdr_pixel_parity
//! ```
//!
//! Set `ULTRAHDR_APP=/path/to/ultrahdr_app` to override PATH discovery.
//!
//! # What this covers (from the correctness-gap audit)
//!
//! | Item | Coverage |
//! |------|----------|
//! | #13 MPF byte offsets       | `mpf_offsets_match_libultrahdr` |
//! | #14 Probe field-by-field   | `probe_metadata_matches_libultrahdr` |
//! | #15 SDR bit parity         | `sdr_decode_matches_libultrahdr` |
//! | #16 HDR similarity         | `hdr_decode_matches_libultrahdr` |
//!
//! # Thresholds
//!
//! Pixel thresholds are grounded in zenjpeg's own chroma-upsample regression
//! gate (`zenjpeg/tests/bundled/chroma_upsample_regression.rs`): post-fix
//! `boundary_max <= 6` at MCU boundaries (IDCT rounding only, ISO/IEC
//! 10918-2 allows ±1 per channel but both sides use libjpeg-turbo-family
//! IDCT, so realistic maxes are 2-5). We assert `max_delta <= 8` to keep
//! one byte of headroom over that gate.
//!
//! The HDR format is `UHDR_IMG_FMT_64bppRGBAHalfFloat` — 8 bytes/pixel
//! (f16 RGBA), not f32. We decode f32, convert to f16 via `half::f16`,
//! then compare.

#![cfg(all(not(target_arch = "wasm32"), feature = "__pixel-parity"))]

use codec_corpus::Corpus;
use std::path::PathBuf;
use std::process::Command;
use ultrahdr_rs::Decoder;

// ---------------------------------------------------------------------------
// Binary discovery (hard-fails when missing — the feature gate is the switch)
// ---------------------------------------------------------------------------

fn ultrahdr_app() -> PathBuf {
    if let Ok(path) = std::env::var("ULTRAHDR_APP") {
        let p = PathBuf::from(&path);
        assert!(
            p.is_file(),
            "ULTRAHDR_APP={path} does not point at an existing file"
        );
        return p;
    }
    if let Ok(p) = which::which("ultrahdr_app") {
        return p;
    }
    for guess in [
        "/usr/local/bin/ultrahdr_app",
        "/usr/bin/ultrahdr_app",
        "/opt/homebrew/bin/ultrahdr_app",
    ] {
        let p = PathBuf::from(guess);
        if p.is_file() {
            return p;
        }
    }
    panic!(
        "ultrahdr_app not found. The `__pixel-parity` feature is enabled — \
         either put `ultrahdr_app` on PATH, set ULTRAHDR_APP, or disable the \
         feature. CI's Gain Map Interop workflow installs it automatically."
    )
}

fn corpus() -> Corpus {
    Corpus::new().expect(
        "codec-corpus initialisation failed — pixel-parity tests require \
         network access on first run to fetch the imazen/codec-corpus ZIP. \
         Subsequent runs use the local cache.",
    )
}

/// Fixture 05 drives the single-file probe, MPF and SDR checks.
fn first_pixel_sample(corpus: &Corpus) -> PathBuf {
    let [_, _, sample] = all_pixel_samples(corpus);
    sample
}

/// The three authored HDR parity witnesses. A missing sample fails the oracle job.
fn all_pixel_samples(corpus: &Corpus) -> [PathBuf; 3] {
    let dir = corpus
        .get("ultrahdr-conformance/valid/jpeg/pixel-ultrahdr")
        .expect("ultrahdr-conformance/valid/jpeg/pixel-ultrahdr must exist in codec-corpus");
    ["01", "02", "05"].map(|id| {
        let path = dir.join(format!("Ultra_HDR_Samples_Originals_{id}.jpg"));
        assert!(
            path.is_file(),
            "required fixture missing: {}",
            path.display()
        );
        path
    })
}

// ---------------------------------------------------------------------------
// #14 — Probe metadata, field-by-field
// ---------------------------------------------------------------------------

#[test]
fn probe_metadata_matches_libultrahdr() {
    let bin = ultrahdr_app();
    let c = corpus();
    let fixture = first_pixel_sample(&c);

    let out = Command::new(&bin)
        .args(["-m", "1", "-P", "-j"])
        .arg(&fixture)
        .output()
        .expect("invoke ultrahdr_app");
    assert!(
        out.status.success(),
        "ultrahdr_app probe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let probe = String::from_utf8_lossy(&out.stdout);

    fn field(probe: &str, key: &str) -> Option<f64> {
        for line in probe.lines() {
            let line = line.trim_start();
            if let Some(rest) = line.strip_prefix(&format!("--{key}")) {
                return rest.trim().parse::<f64>().ok();
            }
        }
        None
    }

    let lib_max = field(&probe, "maxContentBoost").expect("libultrahdr printed maxContentBoost");
    let lib_min = field(&probe, "minContentBoost").expect("libultrahdr printed minContentBoost");
    let lib_gamma = field(&probe, "gamma").expect("libultrahdr printed gamma");
    let lib_sdr_offset = field(&probe, "offsetSdr").expect("libultrahdr printed offsetSdr");
    let lib_hdr_offset = field(&probe, "offsetHdr").expect("libultrahdr printed offsetHdr");
    let lib_cap_max = field(&probe, "hdrCapacityMax").expect("libultrahdr printed hdrCapacityMax");
    let lib_cap_min = field(&probe, "hdrCapacityMin").expect("libultrahdr printed hdrCapacityMin");

    let data = std::fs::read(&fixture).expect("read fixture");
    let dec = Decoder::new(&data).expect("our Decoder::new");
    let meta = dec.metadata().expect("our metadata()");

    // libultrahdr's probe prints linear-domain boost/capacity. Our metadata
    // is log2; convert with 2^x.
    let our_max = 2f64.powf(meta.channel(0).max_gain_stops().to_f64());
    let our_min = 2f64.powf(meta.channel(0).min_gain_stops().to_f64());
    let our_gamma = meta.channel(0).gamma().to_f64();
    let our_sdr_offset = meta.channel(0).base_offset().to_f64();
    let our_hdr_offset = meta.channel(0).alternate_offset().to_f64();
    let our_cap_max = 2f64.powf(meta.alternate_hdr_headroom().to_f64());
    let our_cap_min = 2f64.powf(meta.base_hdr_headroom().to_f64());

    fn close(tag: &str, ours: f64, theirs: f64, tol: f64) {
        let diff = (ours - theirs).abs();
        assert!(
            diff <= tol,
            "{tag}: ours={ours:.6}, libultrahdr={theirs:.6}, diff={diff:.6} > tol={tol}"
        );
    }

    close("maxContentBoost", our_max, lib_max, 1e-3);
    close("minContentBoost", our_min, lib_min, 1e-3);
    close("gamma", our_gamma, lib_gamma, 1e-4);
    close("offsetSdr", our_sdr_offset, lib_sdr_offset, 1e-4);
    close("offsetHdr", our_hdr_offset, lib_hdr_offset, 1e-4);
    close("hdrCapacityMax", our_cap_max, lib_cap_max, 1e-3);
    close("hdrCapacityMin", our_cap_min, lib_cap_min, 1e-3);

    eprintln!(
        "probe_metadata_matches_libultrahdr: {} — all 7 fields within tolerance",
        fixture
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("<?>")
    );
}

// ---------------------------------------------------------------------------
// #13 — MPF byte offsets in our-encoded output
//
// We re-encode a known SDR+HDR pair through our encoder, then probe with
// ultrahdr_app. If MPF is wrong ultrahdr_app will fail to find the
// secondary or report wrong dimensions. Semantic check: libultrahdr agrees
// with our MPF.
// ---------------------------------------------------------------------------

#[test]
fn mpf_offsets_match_libultrahdr() {
    let bin = ultrahdr_app();
    let c = corpus();
    let fixture = first_pixel_sample(&c);

    let data = std::fs::read(&fixture).expect("read");
    let dec = Decoder::new(&data).expect("parse");
    let hdr = dec.decode_hdr(4.0).expect("decode HDR");
    let sdr = dec.decode_sdr().expect("decode SDR");

    let our_jpeg = ultrahdr_rs::Encoder::new()
        .set_hdr_image(hdr)
        .set_sdr_image(sdr)
        .set_quality(90, 85)
        .encode()
        .expect("re-encode");

    let tmp = tempfile::tempdir().expect("tempdir");
    let reenc = tmp.path().join("reenc.jpg");
    std::fs::write(&reenc, &our_jpeg).expect("write reenc");

    let out = Command::new(&bin)
        .args(["-m", "1", "-P", "-j"])
        .arg(&reenc)
        .output()
        .expect("invoke ultrahdr_app on our re-encoded output");
    let probe = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success()
            && probe.contains("Ultra HDR Image: Yes")
            && probe.contains("maxContentBoost"),
        "libultrahdr rejected our re-encoded UltraHDR (MPF likely wrong):\n\
         stdout: {}\nstderr: {}",
        probe,
        String::from_utf8_lossy(&out.stderr)
    );
    eprintln!("mpf_offsets_match_libultrahdr: libultrahdr probed our re-encode cleanly");
}

// ---------------------------------------------------------------------------
// #15 — SDR pixel parity against `ultrahdr_app -m 1 -o 3 -O 3`
//
// Threshold is grounded in zenjpeg/tests/bundled/chroma_upsample_regression.rs,
// which asserts boundary_max <= 6 at MCU boundaries after the h2v2-fancy
// fix (3ba1f1ab, in zenjpeg >= 0.8.0). One byte of headroom → 8.
// ---------------------------------------------------------------------------

#[test]
fn sdr_decode_matches_libultrahdr() {
    let bin = ultrahdr_app();
    let c = corpus();
    let fixture = first_pixel_sample(&c);

    let tmp = tempfile::tempdir().expect("tempdir");
    let rgb_path = tmp.path().join("out.rgb");

    // -o 3 = sRGB transfer, -O 3 = rgba8888 color format.
    let status = Command::new(&bin)
        .args(["-m", "1", "-j"])
        .arg(&fixture)
        .args(["-o", "3", "-O", "3", "-z"])
        .arg(&rgb_path)
        .status()
        .expect("invoke ultrahdr_app sdr decode");
    assert!(status.success(), "ultrahdr_app sdr decode failed");

    let lib_raw = std::fs::read(&rgb_path).expect("read libultrahdr output");

    let data = std::fs::read(&fixture).expect("read");
    let dec = Decoder::new(&data).expect("parse");
    let our_sdr = dec.decode_sdr().expect("our decode_sdr");
    let expected_bytes = (our_sdr.width() as usize) * (our_sdr.height() as usize) * 4;
    assert_eq!(
        lib_raw.len(),
        expected_bytes,
        "libultrahdr raw size mismatch: {} bytes vs expected {}",
        lib_raw.len(),
        expected_bytes
    );

    let mut max_delta = 0i32;
    let mut sum_abs_delta: u64 = 0;
    let mut count: u64 = 0;
    let mut histogram = [0u64; 256];
    // Per-row max delta buckets in groups of 16 rows to find MCU-row
    // patterns without 10K-row spam.
    let w = our_sdr.width() as usize;
    let h = our_sdr.height() as usize;
    let row_bytes = w * 4;
    let row_bucket = |y: usize| y / 16;
    let n_buckets = h.div_ceil(16);
    let mut row_max = vec![0i32; n_buckets];
    // Per-column bucket max (columns in groups of 16).
    let col_bucket = |x: usize| (x / 4) / 16;
    let n_col_buckets = w.div_ceil(16);
    let mut col_max = vec![0i32; n_col_buckets];
    // Sample high-delta hotspots.
    let mut hot: Vec<(usize, usize, u8, i32)> = Vec::new(); // (y, x, channel, delta)
    for y in 0..h {
        let our_row_start = y * our_sdr.as_strided().unwrap().1;
        let lib_row_start = y * row_bytes;
        for x in 0..row_bytes {
            let a = our_sdr.as_strided().unwrap().0[our_row_start + x] as i32;
            let b = lib_raw[lib_row_start + x] as i32;
            let d = (a - b).abs();
            if d > max_delta {
                max_delta = d;
            }
            sum_abs_delta += d as u64;
            count += 1;
            histogram[d as usize] += 1;
            let rb = row_bucket(y);
            if d > row_max[rb] {
                row_max[rb] = d;
            }
            let cb = col_bucket(x);
            if d > col_max[cb] {
                col_max[cb] = d;
            }
            if d >= 30 && hot.len() < 20 {
                let px = x / 4;
                let ch = (x % 4) as u8;
                hot.push((y, px, ch, d));
            }
        }
    }
    let mae = sum_abs_delta as f64 / count as f64;
    eprintln!(
        "sdr_decode_matches_libultrahdr: MAE={mae:.6}, max_delta={max_delta} over {count} bytes"
    );
    eprintln!(
        "  size: {w}x{h}  stride={}",
        our_sdr.as_strided().unwrap().1
    );
    // Delta histogram (top bins only).
    let mut cum: u64 = 0;
    eprintln!("  delta histogram (cumulative %):");
    for (d, c) in histogram.iter().enumerate() {
        if *c == 0 {
            continue;
        }
        cum += *c;
        if d <= 10 || d % 5 == 0 || *c > count / 1000 {
            let pct = (cum as f64 / count as f64) * 100.0;
            eprintln!("    delta={d:>3}: count={c:>10} cum={pct:7.4}%");
        }
    }
    // Row bucket max — look for MCU-row bottom boundaries (y % 16 == 15)
    // or MCU-row top (y % 16 == 0).
    eprintln!("  per-16-row max delta (first 8 + last 4):");
    for (rb, max) in row_max.iter().enumerate().take(8) {
        eprintln!("    rows {:>5}..{:>5}: max={}", rb * 16, rb * 16 + 15, max);
    }
    for (rb, max) in row_max.iter().enumerate().skip(n_buckets.saturating_sub(4)) {
        eprintln!("    rows {:>5}..{:>5}: max={}", rb * 16, rb * 16 + 15, max);
    }
    // Column bucket max — should be roughly flat unless there's a horizontal edge issue.
    let col_max_overall = *col_max.iter().max().unwrap_or(&0);
    let col_min_of_max = *col_max.iter().min().unwrap_or(&0);
    eprintln!(
        "  col buckets: {} total, max-across={col_max_overall}, min-of-maxes={col_min_of_max}",
        n_col_buckets
    );
    // High-delta hotspots.
    eprintln!("  sample pixels with delta >= 30:");
    for (y, px, ch, d) in hot.iter().take(10) {
        let name = match ch {
            0 => "R",
            1 => "G",
            2 => "B",
            _ => "A",
        };
        let y_mod16 = y % 16;
        eprintln!(
            "    ({:>5},{:>5}) ch={name} delta={d}  y%16={y_mod16}",
            y, px
        );
    }

    assert!(
        max_delta <= 8,
        "max per-byte delta {max_delta} exceeds zenjpeg's own chroma-upsample \
         regression gate (boundary_max <= 6 + 1 byte headroom). Diagnostics \
         above show where the deltas live."
    );
    assert!(mae < 0.1, "MAE {mae} is too high for the same JPEG input");
}

// ---------------------------------------------------------------------------
// #16 — HDR pixel similarity
//
// libultrahdr `-O 4` is UHDR_IMG_FMT_64bppRGBAHalfFloat (8 bytes/pixel,
// f16 RGBA). We decode to f32 RGBA via LinearFloat, convert to f16, and
// compare.
// ---------------------------------------------------------------------------

#[test]
fn hdr_decode_matches_libultrahdr() {
    let bin = ultrahdr_app();
    let c = corpus();
    let fixtures = all_pixel_samples(&c);

    // CRITICAL: libultrahdr's `ultrahdr_app -o 0 -O 4` (no explicit
    // `--max_display_boost` flag) defaults `max_display_boost` to `FLT_MAX`
    // inside `uhdr_dec_set_out_max_display_boost`. The decoder then clamps
    // that to `gainmap_metadata->hdr_capacity_max`, so the effective
    // `gainmap_weight` becomes `1.0` (full boost) — NOT zero. We mirror
    // that by passing `2^alternate_hdr_headroom` as our `display_boost`,
    // which our `calculate_weight` maps to weight=1.0 for this fixture.
    //
    // Passing `display_boost = 1.0` (the previous behaviour) was the root
    // cause of the apparent "HDR divergence": every pixel with a non-zero
    // gain-map byte produced SDR output instead of full HDR, yielding
    // MAEs of 0.2–0.8 vs libultrahdr's full-boost output.
    let mut failures: Vec<String> = Vec::new();
    for fixture in &fixtures {
        let name = fixture
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("<?>")
            .to_string();

        let tmp = tempfile::tempdir().expect("tempdir");
        let hdr_path = tmp.path().join("out.hdr");
        let status = Command::new(&bin)
            .args(["-m", "1", "-j"])
            .arg(fixture)
            .args(["-o", "0", "-O", "4", "-z"])
            .arg(&hdr_path)
            .status()
            .expect("invoke ultrahdr_app hdr decode");
        assert!(
            status.success(),
            "ultrahdr_app hdr decode failed for {name}"
        );

        let lib_raw = std::fs::read(&hdr_path).expect("read libultrahdr hdr output");
        // 8 bytes/pixel (f16 RGBA). f16 lacks AnyBitPattern, so go via u16 bits.
        let lib_halfs: Vec<half::f16> = bytemuck::cast_slice::<u8, u16>(&lib_raw)
            .iter()
            .map(|&bits| half::f16::from_bits(bits))
            .collect();

        let data = std::fs::read(fixture).expect("read");
        let dec = Decoder::new(&data).expect("parse");
        let meta = dec.metadata().expect("metadata present");
        let boost = 2f32.powf(meta.alternate_hdr_headroom().to_f64() as f32);
        let our_hdr = dec
            .decode_hdr_with_format(boost, ultrahdr_rs::HdrOutputFormat::LinearFloat)
            .expect("our decode_hdr");

        assert_eq!(
            lib_raw.len() as u32,
            our_hdr.width() * our_hdr.height() * 8,
            "{name}: HDR byte size mismatch (expected 8 bytes/pixel for f16 RGBA)"
        );

        let our_floats: &[f32] = bytemuck::cast_slice(our_hdr.as_strided().unwrap().0);
        assert_eq!(
            our_floats.len(),
            lib_halfs.len(),
            "{name}: pixel count mismatch"
        );

        let mut sum_abs: f64 = 0.0;
        let mut count: u64 = 0;
        let mut max_abs: f32 = 0.0;
        for (i, (&ours_f32, &theirs_f16)) in our_floats.iter().zip(lib_halfs.iter()).enumerate() {
            if i % 4 == 3 {
                continue; // alpha
            }
            let theirs = theirs_f16.to_f32();
            if !(ours_f32.is_finite() && theirs.is_finite()) {
                continue;
            }
            let d = (ours_f32 - theirs).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d as f64;
            count += 1;
        }
        let mae = sum_abs / count as f64;
        eprintln!(
            "hdr_decode_matches_libultrahdr: {name} boost={boost:.4} MAE={mae:.6} max_abs={max_abs:.4}"
        );
        // Linear HDR values span ~[0, 16] for 4× boost content; 0.1 MAE is
        // ~0.6% of dynamic range. f16 quantizes to ~10-bit mantissa so we
        // can't go tighter than a few ULPs at large magnitudes.
        if mae >= 0.1 {
            failures.push(format!(
                "{name}: MAE={mae:.6} >= 0.1 (max_abs={max_abs:.4})"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "HDR parity failed for {} fixture(s):\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

// ---------------------------------------------------------------------------
// #17 — Independent libultrahdr oracle parity for RGBA1010102 & P010 (PQ/HLG)
//
// Bidirectional check:
//   (a) Feed raw RGBA1010102 / P010 + SDR into `ultrahdr-rs::Encoder`, then
//       probe AND decode the resulting Ultra HDR JPEG with `ultrahdr_app`
//       (`-m 1 -o 0 -O 4` linear f16) and check reconstructed luminance.
//   (b) Feed the exact same raw files into `ultrahdr_app -m 0`, then decode
//       with `ultrahdr-rs::Decoder` and verify reconstructed luminance parity.
// ---------------------------------------------------------------------------

fn pack_rgb10a2_le(r: u32, g: u32, b: u32, a: u32) -> [u8; 4] {
    let word = (r & 0x3ff) | ((g & 0x3ff) << 10) | ((b & 0x3ff) << 20) | ((a & 0x3) << 30);
    word.to_le_bytes()
}

fn nits_to_pq10(nits: f32) -> u32 {
    let pq = ultrahdr_core::color::transfer::pq_oetf((nits / 10000.0).clamp(0.0, 1.0));
    (pq * 1023.0).round().clamp(0.0, 1023.0) as u32
}

fn read_f16_rgba_pixel(raw: &[u8], width: u32, x: u32, y: u32) -> [f32; 4] {
    let idx = ((y * width + x) as usize) * 8;
    let words: [u16; 4] = [
        u16::from_le_bytes([raw[idx], raw[idx + 1]]),
        u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]),
        u16::from_le_bytes([raw[idx + 4], raw[idx + 5]]),
        u16::from_le_bytes([raw[idx + 6], raw[idx + 7]]),
    ];
    words.map(|w| half::f16::from_bits(w).to_f32())
}

fn read_f32_rgba_pixel(buf: &ultrahdr_rs::PixelBuffer, x: u32, y: u32) -> [f32; 4] {
    let view = buf.as_view();
    let row = view.row(y);
    let off = x as usize * 16;
    [
        f32::from_ne_bytes(row[off..off + 4].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 4..off + 8].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 8..off + 12].try_into().unwrap()),
        f32::from_ne_bytes(row[off + 12..off + 16].try_into().unwrap()),
    ]
}

struct OracleCase<'a> {
    label: &'a str,
    w: u32,
    h: u32,
    raw_hdr_bytes: &'a [u8],
    raw_sdr_bytes: &'a [u8],
    our_uhdr_jpg: &'a [u8],
    lib_fmt_flag: &'a str,      // "5" for RGBA1010102, "0" for P010
    lib_transfer_flag: &'a str, // "2" for PQ, "1" for HLG
    lib_range_flag: &'a str,    // "1" for full, "0" for narrow
    expected_left_lin: f32,
    expected_right_lin: f32,
}

fn run_bidirectional_oracle_check(case: &OracleCase<'_>) {
    let OracleCase {
        label,
        w,
        h,
        raw_hdr_bytes,
        raw_sdr_bytes,
        our_uhdr_jpg,
        lib_fmt_flag,
        lib_transfer_flag,
        lib_range_flag,
        expected_left_lin,
        expected_right_lin,
    } = *case;
    let bin = ultrahdr_app();
    let tmp = tempfile::tempdir().expect("tempdir");

    // (a) Probe & decode OUR Ultra HDR JPEG with libultrahdr `ultrahdr_app`
    let our_jpg_path = tmp.path().join("ours.jpg");
    let our_dec_path = tmp.path().join("ours_dec.f16");
    std::fs::write(&our_jpg_path, our_uhdr_jpg).expect("write ours.jpg");

    let probe = Command::new(&bin)
        .args(["-m", "1", "-P", "-j"])
        .arg(&our_jpg_path)
        .output()
        .expect("probe ours.jpg");
    assert!(
        probe.status.success(),
        "{label}: libultrahdr probe rejected our Ultra HDR JPEG: {}",
        String::from_utf8_lossy(&probe.stderr)
    );

    let dec_status = Command::new(&bin)
        .args(["-m", "1", "-j"])
        .arg(&our_jpg_path)
        .args(["-o", "0", "-O", "4", "-z"])
        .arg(&our_dec_path)
        .status()
        .expect("decode ours.jpg with libultrahdr");
    assert!(
        dec_status.success(),
        "{label}: libultrahdr decode failed on our Ultra HDR JPEG"
    );
    let lib_decoded_ours = std::fs::read(&our_dec_path).expect("read ours_dec.f16");
    let left_lib = read_f16_rgba_pixel(&lib_decoded_ours, w, w / 4, h / 2)[0];
    let right_lib = read_f16_rgba_pixel(&lib_decoded_ours, w, 3 * w / 4, h / 2)[0];
    eprintln!(
        "{label} (ours -> libultrahdr decode): left={left_lib:.3} (exp {expected_left_lin:.3}), \
         right={right_lib:.3} (exp {expected_right_lin:.3})"
    );
    assert!(
        (left_lib - expected_left_lin).abs() < 0.25,
        "{label}: libultrahdr decoded left={left_lib:.3}, expected ~{expected_left_lin:.3}"
    );
    assert!(
        (right_lib - expected_right_lin).abs() < 0.45,
        "{label}: libultrahdr decoded right={right_lib:.3}, expected ~{expected_right_lin:.3}"
    );

    // (b) Encode the exact same raw files with libultrahdr `ultrahdr_app`, then
    //     decode with our `Decoder` and compare against the same expected luminance
    let hdr_path = tmp.path().join("hdr.raw");
    let sdr_path = tmp.path().join("sdr.raw");
    let lib_jpg_path = tmp.path().join("lib.jpg");
    std::fs::write(&hdr_path, raw_hdr_bytes).expect("write hdr.raw");
    std::fs::write(&sdr_path, raw_sdr_bytes).expect("write sdr.raw");

    let enc_out = Command::new(&bin)
        .args(["-m", "0", "-p"])
        .arg(&hdr_path)
        .args(["-y"])
        .arg(&sdr_path)
        .args([
            "-w",
            &w.to_string(),
            "-h",
            &h.to_string(),
            "-a",
            lib_fmt_flag,
            "-b",
            "3",
            "-C",
            "2",
            "-c",
            "0",
            "-t",
            lib_transfer_flag,
            "-R",
            lib_range_flag,
            "-s",
            "1",
            "-q",
            "95",
            "-Q",
            "95",
            "-z",
        ])
        .arg(&lib_jpg_path)
        .output()
        .expect("encode with libultrahdr");
    assert!(
        enc_out.status.success(),
        "{label}: libultrahdr encode failed: {}",
        String::from_utf8_lossy(&enc_out.stderr)
    );

    let lib_jpg = std::fs::read(&lib_jpg_path).expect("read lib.jpg");
    let dec = Decoder::new(&lib_jpg).expect("our Decoder parses libultrahdr JPEG");
    let meta = dec.metadata().expect("metadata");
    let boost = 2.0f32
        .powf((meta.alternate_hdr_headroom().to_f64() as f32).max(0.0))
        .max(1.0);
    let our_decoded_lib = dec.decode_hdr(boost).expect("our decode_hdr on lib.jpg");
    let left_ours = read_f32_rgba_pixel(&our_decoded_lib, w / 4, h / 2)[0];
    let right_ours = read_f32_rgba_pixel(&our_decoded_lib, 3 * w / 4, h / 2)[0];
    eprintln!("{label} (libultrahdr -> our decode): left={left_ours:.3}, right={right_ours:.3}");
    assert!(
        (left_ours - expected_left_lin).abs() < 0.25,
        "{label}: our decode of libultrahdr JPEG left={left_ours:.3}, expected ~{expected_left_lin:.3}"
    );
    assert!(
        (right_ours - expected_right_lin).abs() < 0.45,
        "{label}: our decode of libultrahdr JPEG right={right_ours:.3}, expected ~{expected_right_lin:.3}"
    );
}

#[test]
fn rgba1010102_pq_matches_libultrahdr_oracle() {
    let (w, h) = (64u32, 64u32);
    let c_left = nits_to_pq10(203.0);
    let c_right = nits_to_pq10(1000.0);
    let mut hdr_raw = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let c = if x < w / 2 { c_left } else { c_right };
            hdr_raw.extend_from_slice(&pack_rgb10a2_le(c, c, c, 3));
        }
    }
    let sdr_raw = vec![255u8; (w * h * 4) as usize];

    let hdr = ultrahdr_rs::pixel_buffer_from_vec(
        hdr_raw.clone(),
        w,
        h,
        ultrahdr_rs::PixelFormat::RGB10A2,
        ultrahdr_rs::ColorPrimaries::Bt2020,
        ultrahdr_rs::TransferFunction::Pq,
    )
    .unwrap();
    let sdr = ultrahdr_rs::pixel_buffer_from_vec(
        sdr_raw.clone(),
        w,
        h,
        ultrahdr_rs::PixelFormat::RGBA8,
        ultrahdr_rs::ColorPrimaries::Bt709,
        ultrahdr_rs::TransferFunction::Srgb,
    )
    .unwrap();

    let mut enc = ultrahdr_rs::Encoder::new();
    enc.set_hdr_image(hdr)
        .set_sdr_image(sdr)
        .set_gainmap_scale(1)
        .set_quality(95, 95);
    let our_jpg = enc.encode().expect("our RGB10A2 PQ encode");

    run_bidirectional_oracle_check(&OracleCase {
        label: "RGB10A2-PQ",
        w,
        h,
        raw_hdr_bytes: &hdr_raw,
        raw_sdr_bytes: &sdr_raw,
        our_uhdr_jpg: &our_jpg,
        lib_fmt_flag: "5",
        lib_transfer_flag: "2",
        lib_range_flag: "1",
        expected_left_lin: 1.0,
        expected_right_lin: 1000.0 / 203.0,
    });
}

#[test]
fn rgba1010102_hlg_matches_libultrahdr_oracle() {
    let (w, h) = (64u32, 64u32);
    let c_left = (0.75f32 * 1023.0).round() as u32;
    let c_right = 1023u32;
    let mut hdr_raw = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let c = if x < w / 2 { c_left } else { c_right };
            hdr_raw.extend_from_slice(&pack_rgb10a2_le(c, c, c, 3));
        }
    }
    let sdr_raw = vec![255u8; (w * h * 4) as usize];

    let hdr = ultrahdr_rs::pixel_buffer_from_vec(
        hdr_raw.clone(),
        w,
        h,
        ultrahdr_rs::PixelFormat::RGB10A2,
        ultrahdr_rs::ColorPrimaries::Bt2020,
        ultrahdr_rs::TransferFunction::Hlg(zenpixels::HlgMode::Scene),
    )
    .unwrap();
    let sdr = ultrahdr_rs::pixel_buffer_from_vec(
        sdr_raw.clone(),
        w,
        h,
        ultrahdr_rs::PixelFormat::RGBA8,
        ultrahdr_rs::ColorPrimaries::Bt709,
        ultrahdr_rs::TransferFunction::Srgb,
    )
    .unwrap();

    let mut enc = ultrahdr_rs::Encoder::new();
    enc.set_hdr_image(hdr)
        .set_sdr_image(sdr)
        .set_gainmap_scale(1)
        .set_quality(95, 95);
    let our_jpg = enc.encode().expect("our RGB10A2 HLG encode");

    run_bidirectional_oracle_check(&OracleCase {
        label: "RGB10A2-HLG",
        w,
        h,
        raw_hdr_bytes: &hdr_raw,
        raw_sdr_bytes: &sdr_raw,
        our_uhdr_jpg: &our_jpg,
        lib_fmt_flag: "5",
        lib_transfer_flag: "1",
        lib_range_flag: "1",
        expected_left_lin: 1.0,
        expected_right_lin: 1000.0 / 203.0,
    });
}

#[test]
fn p010_pq_matches_libultrahdr_oracle() {
    use zenpixels::{
        AlphaMode, BitPacking, ChromaSiting, ColorSpace, MatrixCoefficients, PlanarView,
        PlaneFormat, PlaneRole, PlaneView, Primaries, SampleType, SignalRange, Transfer,
    };

    let (w, h) = (64u32, 64u32);
    let pq_203 = ultrahdr_core::color::transfer::pq_oetf(203.0 / 10000.0);
    let pq_1000 = ultrahdr_core::color::transfer::pq_oetf(1000.0 / 10000.0);
    let y_left = (64.0 + 876.0 * pq_203).round() as u16;
    let y_right = (64.0 + 876.0 * pq_1000).round() as u16;

    let mut y_bytes = Vec::with_capacity((w * h * 2) as usize);
    for _y in 0..h {
        for x in 0..w {
            let v = (if x < w / 2 { y_left } else { y_right }) << 6;
            y_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let neutral = 512u16 << 6;
    let mut uv_bytes = Vec::with_capacity((w * h) as usize);
    for _ in 0..((w / 2) * (h / 2) * 2) {
        uv_bytes.extend_from_slice(&neutral.to_le_bytes());
    }
    let mut p010_raw = Vec::with_capacity(y_bytes.len() + uv_bytes.len());
    p010_raw.extend_from_slice(&y_bytes);
    p010_raw.extend_from_slice(&uv_bytes);
    let sdr_raw = vec![255u8; (w * h * 4) as usize];

    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let uv_fmt = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();
    let yp = PlaneView::new(&y_bytes, w, h, w as usize * 2, y_fmt).unwrap();
    let uvp = PlaneView::new(&uv_bytes, w / 2, h / 2, w as usize * 2, uv_fmt).unwrap();
    let planar = PlanarView::new(w, h, &[yp, uvp])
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

    let sdr = ultrahdr_rs::pixel_buffer_from_vec(
        sdr_raw.clone(),
        w,
        h,
        ultrahdr_rs::PixelFormat::RGBA8,
        ultrahdr_rs::ColorPrimaries::Bt709,
        ultrahdr_rs::TransferFunction::Srgb,
    )
    .unwrap();

    let mut enc = ultrahdr_rs::Encoder::new();
    enc.set_hdr_planar(&planar)
        .expect("set_hdr_planar P010 PQ")
        .set_sdr_image(sdr)
        .set_gainmap_scale(1)
        .set_quality(95, 95);
    let our_jpg = enc.encode().expect("our P010 PQ encode");

    run_bidirectional_oracle_check(&OracleCase {
        label: "P010-PQ-narrow",
        w,
        h,
        raw_hdr_bytes: &p010_raw,
        raw_sdr_bytes: &sdr_raw,
        our_uhdr_jpg: &our_jpg,
        lib_fmt_flag: "0",
        lib_transfer_flag: "2",
        lib_range_flag: "0",
        expected_left_lin: 1.0,
        expected_right_lin: 1000.0 / 203.0,
    });
}

#[test]
fn p010_hlg_matches_libultrahdr_oracle() {
    use zenpixels::{
        AlphaMode, BitPacking, ChromaSiting, ColorSpace, HlgMode, MatrixCoefficients, PlanarView,
        PlaneFormat, PlaneRole, PlaneView, Primaries, SampleType, SignalRange, Transfer,
    };

    let (w, h) = (64u32, 64u32);
    let y_left: u16 = 721; // narrow HLG 0.75 (~203 nits)
    let y_right: u16 = 940; // narrow HLG 1.0 (1000 nits)

    let mut y_bytes = Vec::with_capacity((w * h * 2) as usize);
    for _y in 0..h {
        for x in 0..w {
            let v = (if x < w / 2 { y_left } else { y_right }) << 6;
            y_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let neutral = 512u16 << 6;
    let mut uv_bytes = Vec::with_capacity((w * h) as usize);
    for _ in 0..((w / 2) * (h / 2) * 2) {
        uv_bytes.extend_from_slice(&neutral.to_le_bytes());
    }
    let mut p010_raw = Vec::with_capacity(y_bytes.len() + uv_bytes.len());
    p010_raw.extend_from_slice(&y_bytes);
    p010_raw.extend_from_slice(&uv_bytes);
    let sdr_raw = vec![255u8; (w * h * 4) as usize];

    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let uv_fmt = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap()
        .try_with_subsampling(2, 2)
        .unwrap();
    let yp = PlaneView::new(&y_bytes, w, h, w as usize * 2, y_fmt).unwrap();
    let uvp = PlaneView::new(&uv_bytes, w / 2, h / 2, w as usize * 2, uv_fmt).unwrap();
    let planar = PlanarView::new(w, h, &[yp, uvp])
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

    let sdr = ultrahdr_rs::pixel_buffer_from_vec(
        sdr_raw.clone(),
        w,
        h,
        ultrahdr_rs::PixelFormat::RGBA8,
        ultrahdr_rs::ColorPrimaries::Bt709,
        ultrahdr_rs::TransferFunction::Srgb,
    )
    .unwrap();

    let mut enc = ultrahdr_rs::Encoder::new();
    enc.set_hdr_planar(&planar)
        .expect("set_hdr_planar P010 HLG")
        .set_sdr_image(sdr)
        .set_gainmap_scale(1)
        .set_quality(95, 95);
    let our_jpg = enc.encode().expect("our P010 HLG encode");

    run_bidirectional_oracle_check(&OracleCase {
        label: "P010-HLG-narrow",
        w,
        h,
        raw_hdr_bytes: &p010_raw,
        raw_sdr_bytes: &sdr_raw,
        our_uhdr_jpg: &our_jpg,
        lib_fmt_flag: "0",
        lib_transfer_flag: "1",
        lib_range_flag: "0",
        expected_left_lin: 1.0,
        expected_right_lin: 1000.0 / 203.0,
    });
}
