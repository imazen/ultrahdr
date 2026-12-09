# <img src="https://raw.githubusercontent.com/imazen/ultrahdr/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> ultrahdr

<!-- crates.io:skip-start -->
[![crates.io](https://img.shields.io/crates/v/ultrahdr?style=flat-square)](https://crates.io/crates/ultrahdr)
[![docs.rs](https://img.shields.io/docsrs/ultrahdr/latest?style=flat-square)](https://docs.rs/ultrahdr/latest/ultrahdr/)
[![deps.rs](https://deps.rs/crate/ultrahdr/latest/status.svg?style=flat-square)](https://deps.rs/crate/ultrahdr)
[![MSRV](https://img.shields.io/badge/MSRV-1.92-52525b?style=flat-square)](https://github.com/imazen/ultrahdr/blob/main/Cargo.toml)
[![codecov](https://img.shields.io/codecov/c/github/imazen/ultrahdr/main?style=flat-square)](https://codecov.io/gh/imazen/ultrahdr)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/ultrahdr-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/ultrahdr-light.svg">
    <img alt="Imazen Support ultrahdr spec plate" src="https://www.imazen.io/badges/ultrahdr.svg">
  </picture>
</a>

`ultrahdr-core` provides gain-map and color compatibility APIs backed in part by `zenpixels-convert`. `ultrahdr-rs` uses `zenjpeg` to encode and decode Ultra HDR JPEGs.

> **Support Tier 3 (Best-Effort) — First-Class Gain Maps Now Live in `zenpixels` / `zencodec`.**
> Gain maps now have first-class, cross-format support across the zen codec ecosystem via [`zenpixels`](https://github.com/imazen/zenpixels) (`GainMapMetadata`, `PixelBuf`), [`zenpixels-convert`](https://github.com/imazen/zenpixels) (`hdr::Bt2446A`, `hdr::SoftCompress`), and [`zencodec`](https://github.com/imazen/zencodec) (`GainMapRender`, `DecodedGainMap`, `EncodeJob::with_gain_map_pixels`). Going forward, `ultrahdr` will transition to a thin wrapper over those shared APIs. For new projects — especially multi-format HDR workflows — use the `zencodec` + `zenpixels` / `zencodecs` APIs below directly.

## Cross-Format Gain Maps via `zencodec` + `zenpixels` (Recommended)

Every gain-map-capable zen codec speaks the exact same ISO 21496-1 [`zenpixels::GainMapMetadata`] + [`zencodec`] trait contract (and [`zencodecs`](https://github.com/imazen/zenpipe) dispatches across them automatically):

| Format | Crate | Container Carrier | Decode / Reconstruct HDR | Extract & Transcode | Encode |
|---|---|---|---|---|---|
| **JPEG UltraHDR** | [`zenjpeg`](https://github.com/imazen/zenjpeg) | MPF + ISO 21496-1 APP2 / XMP | Yes | Yes | Yes |
| **AVIF** | [`zenavif`](https://github.com/imazen/zenavif) | ISO 21496-1 `tmap` derived item | Yes | Yes | Yes |
| **JPEG XL** | [`zenjxl`](https://github.com/imazen/zenjxl) | `jhgm` gain-map box | Yes | Yes | Yes |
| **HEIC / HEIF** | [`heic`](https://github.com/imazen/heic) | ISO 21496-1 `tmap` / Apple HDR | Yes | Yes | Decode-only |

### 1. Decode & Reconstruct HDR (JPEG, AVIF, JXL, or HEIC)

The same `zencodec::GainMapRender` call works across `zenjpeg`, `zenavif`, `zenjxl`, `heic`, and unified `zencodecs::DecodeRequest`:

```rust
use zencodec::decode::{DecodeJob, Decoder, DecoderConfig};
use zencodec::GainMapRender;

// Works identically with zenjpeg::JpegDecoderConfig, zenavif::AvifDecoderConfig,
// zenjxl::JxlDecoderConfig, or heic::HeicDecoderConfig:
fn decode_hdr_any<C: DecoderConfig>(config: &C, encoded: &[u8]) -> Result<zencodec::decode::DecodeOutput, C::Error> {
    let info = config.probe_header(encoded)?;
    let render = if info.gain_map.is_present() {
        // 4.0x linear display headroom (1.0 = SDR, None = full encoded max headroom)
        GainMapRender::ReconstructHdr { target_headroom: Some(4.0) }
    } else {
        GainMapRender::BaseOnly
    };

    config
        .job()
        .with_gain_map_render(render)
        .decoder(std::borrow::Cow::Borrowed(encoded), &[])?
        .decode()
}
```

Or with automatic format detection via [`zencodecs`](https://github.com/imazen/zenpipe) (handles JPEG, AVIF, JXL, and HEIC in one call):

```rust
use zencodec::GainMapRender;
use zencodecs::DecodeRequest;

let output = DecodeRequest::new(encoded_bytes)
    .with_gain_map_render(GainMapRender::ReconstructHdr { target_headroom: Some(4.0) })
    .decode()?;
```

### 2. Extract & Transcode Gain Maps Across Formats (e.g. HEIC/AVIF/JXL → JPEG or JPEG → AVIF/JXL)

Decode with `GainMapRender::Components` to obtain both the SDR base pixels and the normalized `zencodec::gainmap::DecodedGainMap` (`zenpixels::PixelBuf` + `zenpixels::GainMapMetadata`), then hand it to any `zencodec::encode::EncodeJob` via `with_gain_map_pixels` (or `with_gain_map_encoded` for zero-reencode same-format pass-through):

```rust
use zencodec::decode::{DecodeJob, Decoder, DecoderConfig};
use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};
use zencodec::gainmap::DecodedGainMap;
use zencodec::GainMapRender;

fn transcode_with_gain_map<D: DecoderConfig, E: EncoderConfig>(
    dec_cfg: &D,
    enc_cfg: &E,
    input: &[u8],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    // 1. Decode SDR base + extract normalized gain map (works from HEIC, AVIF, JXL, or JPEG)
    let decoded = dec_cfg
        .job()
        .with_gain_map_render(GainMapRender::Components)
        .decoder(std::borrow::Cow::Borrowed(input), &[])?
        .decode()?;

    // 2. Attach gain map pixels + ISO 21496-1 metadata to target encoder (JPEG, AVIF, or JXL)
    let mut job = enc_cfg.job();
    if let Some(gm) = decoded.extras::<DecodedGainMap>().cloned() {
        job = job.with_gain_map_pixels(gm)?;
    }

    let out = job.encoder()?.encode(decoded.pixels())?;
    Ok(out.into_vec())
}
```

For HDR-to-SDR tone mapping and gamut compression when building gain maps from scratch, use `zenpixels_convert::hdr::{Bt2446A, SoftCompress, LightLevelHistogram}`.


Pure-Rust encoder and decoder for [Ultra HDR](https://developer.android.com/media/platform/hdr-image-format) gain map JPEGs. An Ultra HDR file is a normal SDR JPEG with a second JPEG (the gain map) and a small block of metadata stapled onto it; HDR-capable readers reconstruct an HDR image, everything else sees the SDR base. This workspace ships the gain map math (`ultrahdr-core`) and a JPEG-bundled encoder/decoder (`ultrahdr-rs`) built on [zenjpeg](https://github.com/imazen/zenjpeg).

> **Pre-1.0, still being shaped.** Expect renames and re-exports between point releases — for example, `ultrahdr_core::metadata` is being retired in favor of `zenjpeg::container` and `zencodec::gainmap` ([#8](https://github.com/imazen/ultrahdr/issues/8)), and the streaming types are `#[doc(hidden)]` pending removal. Pin patch versions and read `CHANGELOG.md` before upgrading. Semver 0.x rules apply: breaking changes ride a minor bump.

## Acknowledgments

Built on the foundation of the [Ultra HDR Image Format specification](https://developer.android.com/media/platform/hdr-image-format) and the [libultrahdr](https://github.com/google/libultrahdr) reference implementation (BSD-3-Clause) by Dichen Zhang, Ram Mohan and contributors. The gain map math, ISO 21496-1 metadata layout, and most of the algorithm choices follow libultrahdr directly. This Rust port would not exist without that work.

The wire format is also defined by ISO/IEC 21496-1 (Gain map metadata for image conversion), which formalizes the on-disk gain map interchange.

## Crates

| Crate | Description |
|-------|-------------|
| [`ultrahdr-core`](https://github.com/imazen/ultrahdr/tree/main/ultrahdr-core) | Core gain map math and metadata for Ultra HDR — no codec dependencies (`no_std + alloc`, WASM-compatible) |
| [`ultrahdr-rs`](https://github.com/imazen/ultrahdr/tree/main/ultrahdr-rs) | Pure Rust Ultra HDR (JPEG with gain map) encoder/decoder, with [zenjpeg](https://github.com/imazen/zenjpeg) bundled |

`ultrahdr-core` carries the per-pixel kernels, the `GainMapMetadata` types, and the validators. `ultrahdr-rs` adds JPEG container assembly, MPF, XMP, ISO 21496-1 APP2 wiring, and the `Encoder` / `Decoder` types that hand you HDR or SDR pixels back. Pull `ultrahdr-core` directly if you already have your own JPEG codec, are decoding gain maps stored in AVIF/JXL/HEIF containers, or want to run on WASM.

## Quick start

Add `ultrahdr-rs` if you want a JPEG codec bundled, or `ultrahdr-core` if you bring your own:

```toml
[dependencies]
ultrahdr-rs = "0.4"        # full encoder + decoder, zenjpeg included
# or
ultrahdr-core = "0.6"      # math + metadata only, BYO codec
```

### Decode an Ultra HDR JPEG

```rust
use ultrahdr_rs::{Decoder, HdrOutputFormat};

fn decode(bytes: &[u8]) -> ultrahdr_rs::Result<()> {
    let decoder = Decoder::new(bytes)?;
    if !decoder.is_ultrahdr() {
        return Ok(()); // plain SDR JPEG
    }

    // 4× display boost = a typical "HDR display" target. 1.0 = SDR.
    let hdr = decoder.decode_hdr(4.0)?;        // PixelBuffer, RgbaF32, linear
    let sdr = decoder.decode_sdr()?;           // PixelBuffer, Rgba8, sRGB

    // Or hand off f16 directly to a compositor / GPU texture upload
    // (requires the `f16` feature):
    let _hdr_f16 = decoder.decode_hdr_with_format(4.0, HdrOutputFormat::LinearF16)?;

    let _meta = decoder.metadata().cloned();   // GainMapMetadata, log2 domain
    let _ = (hdr, sdr);
    Ok(())
}
```

#### Resource limits (untrusted input)

`Decoder::new` decodes uncapped — fine for trusted files. For server-side /
user-upload decoding, construct with `Decoder::new_with_limits` so JPEG header
dimensions are checked against a pixel/memory budget *before* any pixel
allocation. Over-budget input returns `Error::LimitExceeded`; the caps clamp
to the crate-wide hard limits (500 MP) and can only tighten them. Every decode
and encode entry point also has a `*_with_stop` variant taking an
[`enough::Stop`](https://lib.rs/crates/enough) token for cooperative
cancellation (`Error::Stopped`).

```rust
use ultrahdr_rs::{Decoder, ResourceLimits};

fn decode_untrusted(bytes: &[u8]) -> ultrahdr_rs::Result<()> {
    let limits = ResourceLimits::new()
        .with_max_pixels(100_000_000)  // 100 MP
        .with_max_memory(1 << 30);     // 1 GiB output-allocation cap
    let decoder = Decoder::new_with_limits(bytes, limits)?;
    let _sdr = decoder.decode_sdr()?;  // bomb => clean Err, never OOM
    Ok(())
}
```

### Errors (for a server)

Decode/encode return `ultrahdr_rs::Result<T>` = `Result<T, whereat::At<Error>>` —
a `#[non_exhaustive]` `Error` enum wrapped in a [`whereat::At`] that captures the
call site for server-side stack traces. Get the inner error with `e.error()`
(borrow) or `e.into_inner()` / `e.decompose().0` (owned). Map it to an HTTP
status:

```rust
use ultrahdr_rs::{Decoder, Error};

fn http_status(bytes: &[u8]) -> u16 {
    match Decoder::new(bytes).and_then(|d| d.decode_hdr(4.0)) {
        Ok(_hdr) => 200,
        Err(at_err) => match at_err.error() {
            Error::LimitExceeded(_) | Error::AllocationFailed(_) => 413, // Payload Too Large
            Error::UnsupportedFormat(_) => 415,                          // Unsupported Media Type
            Error::NotUltraHdr => 415,  // valid JPEG but no gain map — decode it as plain SDR
            Error::Stopped(_) => 499,   // cancelled
            // malformed: DecodeError, IsoParse, JpegDecode, MpfParse, XmpParse, InvalidMetadata, ...
            _ => 400,                   // Bad Request
        },
    }
}
```

### Encode HDR + SDR into an Ultra HDR JPEG

```rust
use ultrahdr_rs::{
    ColorPrimaries, Encoder, PixelFormat, TransferFunction, new_pixel_buffer,
};

fn encode_hdr_plus_sdr() -> ultrahdr_rs::Result<Vec<u8>> {
    // HDR linear-light, BT.2020 primaries.
    let hdr = new_pixel_buffer(
        1920, 1080,
        PixelFormat::RgbaF32,
        ColorPrimaries::Bt2020,
        TransferFunction::Linear,
    )?;

    // SDR sRGB 8-bit, BT.709.
    let sdr = new_pixel_buffer(
        1920, 1080,
        PixelFormat::Rgba8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )?;

    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr)
        .set_sdr_image(sdr)
        .set_quality(90, 85)            // base, gainmap
        .set_gainmap_scale(4)            // gain map at 1/4 resolution
        .set_target_display_peak(1000.0); // nits
    enc.encode()
}
```

### Encode HDR-only (auto-generate the SDR base)

If you don't supply an SDR image, the encoder tone-maps HDR → SDR using the curves in `ultrahdr_core::color::tonemap` (filmic by default). The same `Encoder` API otherwise:

```rust
use ultrahdr_rs::{
    ColorPrimaries, Encoder, PixelFormat, TransferFunction, new_pixel_buffer,
};

fn encode_hdr_only() -> ultrahdr_rs::Result<Vec<u8>> {
    let hdr = new_pixel_buffer(
        1920, 1080,
        PixelFormat::RgbaF32,
        ColorPrimaries::Bt2020,
        TransferFunction::Pq,         // PQ-encoded HDR, EOTF'd before tone mapping
    )?;
    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr).set_quality(90, 85);
    enc.encode()
}
```

For finer control over the SDR generation, build the SDR yourself with `ultrahdr_core::color::tonemap` (BT.2408 / BT.2446 A/B/C / AgX / Reinhard family / Hable / ACES AP1 / darktable filmic spline) or `zentone::LumaGainMapSplitter`, then pass both to the encoder.

### Apply a gain map directly (math only)

If you've already parsed an Ultra HDR JPEG (or are pulling a gain map out of an AVIF / JXL container), `ultrahdr_core::gainmap::apply_gainmap` does the per-pixel reconstruction. No JPEG codec involved.

```rust
use ultrahdr_core::{
    ColorPrimaries, GainMap, GainMapMetadata, HdrOutputFormat, PixelFormat,
    TransferFunction, Unstoppable, new_pixel_buffer,
    gainmap::apply::apply_gainmap,
};

fn reconstruct(
    sdr_bytes: Vec<u8>,
    sdr_w: u32,
    sdr_h: u32,
    gainmap: GainMap,
    metadata: GainMapMetadata,
) -> ultrahdr_core::Result<()> {
    let sdr = ultrahdr_core::pixel_buffer_from_vec(
        sdr_bytes, sdr_w, sdr_h,
        PixelFormat::Rgba8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )?;
    let _ = new_pixel_buffer; // silence unused-import lint in this snippet

    let _hdr = apply_gainmap(
        &sdr,
        &gainmap,
        &metadata,
        4.0,                              // display boost
        HdrOutputFormat::LinearFloat,     // RgbaF32, linear
        Unstoppable,
    )?;
    Ok(())
}
```

## What's supported

Pixel inputs (gain map math kernels):

- **HDR**: `RgbaF32`, `RgbF32` — linear, sRGB, PQ, or HLG transfer (the descriptor's `TransferFunction` is honored; non-linear inputs are EOTF-decoded first). `RgbaF16`/`RgbF16` additionally with the `f16` feature.
- **SDR**: `Rgba8`, `Rgb8`, `RgbaF32`, `Gray8`, plus `RgbaF16`/`RgbF16` with the `f16` feature.

(Without the `f16` feature, `RgbaF16`/`RgbF16` inputs are rejected with `Error::UnsupportedFormat` — never silently decoded.)

Output formats from `apply_gainmap` (`HdrOutputFormat`):

- `LinearFloat` — linear f32 RGBA, 16 bytes/pixel. 1.0 = SDR white.
- `LinearF16` *(requires the `f16` feature)* — linear f16 RGBA, 8 bytes/pixel. Mirrors libultrahdr's `UHDR_IMG_FMT_64bppRGBAHalfFloat`.
- `Srgb8` — sRGB 8-bit RGBA, clipped to SDR range.

10:10:10:2 packed PQ/HLG (`UHDR_IMG_FMT_32bppRGBA1010102` paired with `UHDR_CT_PQ` / `UHDR_CT_HLG`) and YCbCr P010 input are tracked in [#10](https://github.com/imazen/ultrahdr/issues/10).

Color spaces (`ColorPrimaries`):

- BT.709 / sRGB
- Display P3
- BT.2020 / BT.2100

Transfer functions (`TransferFunction`):

- sRGB (IEC 61966-2-1)
- PQ / ST.2084 (HDR10)
- HLG (BT.2100)
- Linear

Tone mapping curves (in `ultrahdr_core::color::tonemap`, gated by the `tonemap` feature):

- BT.2408 (PQ-domain, YRGB or MaxRGB)
- BT.2446 Methods A, B, C
- AgX (with `AgxLook` presets)
- Reinhard simple, Reinhard extended, Reinhard-Jodie, "tuned" Reinhard
- Hable filmic
- ACES AP1
- Filmic Narkowicz
- Darktable / Blender-style filmic spline (`CompiledFilmicSpline`)
- BT.2390 (with extended min-luminance form)
- An adaptive tone mapper (`AdaptiveTonemapper`) that fits an existing HDR/SDR pair and replays the curve

The streaming tonemapper and the row-streaming gain map encode/decode glue (`RowEncoder`, `RowDecoder`, `StreamEncoder`, `StreamDecoder`, `StreamingTonemapper`) are still present but `#[doc(hidden)]` and slated for removal in a future release. Drive `zentone::experimental::StreamingTonemapper` directly if you need streaming tone mapping.

Container support (`ultrahdr-rs`):

- Read and write XMP (Adobe `hdrgm:` namespace, GContainer directory)
- Read and write ISO 21496-1 APP2 binary (the version-only primary marker plus the full secondary payload)
- MPF (Multi-Picture Format) directory parsing and emission
- ICC profile injection for the primary JPEG's color space

## Comparison with libultrahdr

This is a partial port aimed at the encode/decode and gain-map-application paths a web/server use case actually exercises. Scope differences:

| | `ultrahdr` (this) | `libultrahdr` |
|---|---|---|
| HDR + SDR → Ultra HDR | yes | yes |
| HDR-only (auto SDR) | yes | yes |
| Multi-channel gain map | yes | yes |
| Ultra HDR → HDR reconstruct | yes | yes |
| Display boost parameter | yes | yes |
| Adaptive tone mapping (fit a curve from existing HDR/SDR) | yes | no |
| 10:10:10:2 / P010 pixel formats | tracked in [#10](https://github.com/imazen/ultrahdr/issues/10) | yes |
| In-place metadata edit API | no | yes |
| GPU acceleration | no | yes (OpenGL) |
| Pure Rust, no C deps | yes | C++ |
| WASM build target | yes (`ultrahdr-core`) | no |
| `no_std + alloc` build | yes (`ultrahdr-core`) | no |

Bit-exact `applyGain` and `applyGainCore` parity against libultrahdr and libavif goldens is enforced in `ultrahdr-core/tests/reference_parity.rs` (5 reference parity tests, see CHANGELOG entry for 0.5.0). One documented divergence: libultrahdr's `computeGain` clamps near-black pixels with hardcoded constants; this crate uses configurable `min_boost` / `max_boost` from `GainMapConfig` instead.

## Features

`ultrahdr-core`:

- `std` (default) — enables `std`-dependent transitive features in `enough`, `linear-srgb`, `archmage`, `magetypes`, `zentone`.
- `tonemap` (default) — gates the `zentone` re-exports at the crate root and the `color::tonemap` module. Decoder-only consumers can build with `--no-default-features --features std` to drop the transitive `zentone` dep.
- `tonemap-bt2446a` — gates the `color::audited` module + crate-root re-exports of `Bt2446A` / `CllMeasure` / `LightLevelMethod` / `ContentLightLevel` / `DiffuseWhite` (production-recommended HDR→SDR primitives per the 2026-06-22 audited shootout). Default-off because it pulls `zenpixels-convert` / `archmage` / `magetypes` / `garb` / `libm`.
- `simd` — enables explicit SIMD via `archmage` / `magetypes` (NEON, SSE4, AVX2, AVX-512, WASM SIMD128).
- `f16` — f16 (IEEE 754 half-precision) pixel support via the `half` crate. Default-off. Enables `RgbaF16`/`RgbF16` input and the `HdrOutputFormat::LinearF16` decode output; without it those formats are rejected with `Error::UnsupportedFormat`.
- `resize` — high-quality gain map downsampling via `zenresize`.

`ultrahdr-rs`:

- `simd` — forwards to `ultrahdr-core/simd`.
- `f16` — forwards to `ultrahdr-core/f16`. Enables `RgbaF16`/`RgbF16` input and `decode_hdr_with_format(boost, HdrOutputFormat::LinearF16)`. Default-off.
- `tonemap-bt2446a` — forwards to `ultrahdr-core/tonemap-bt2446a`. Adds `Decoder::decode_full_sdr` (HDR→SDR via the audited-winner Bt2446A curve + `measure_max` peak measurement) and pulls in `zenpixels-convert` at the audited HDR commit. Default-off to keep transitive deps minimal.
- `__pixel-parity` — runs pixel-parity tests against the libultrahdr `ultrahdr_app` subprocess (CI only, requires the binary on `PATH`).
- `zencodec` — opt-in `zencodec` trait integration for the unified codec dispatch in `zencodecs`.

## Compatibility

- MSRV 1.92 (workspace `rust-version`).
- Edition 2024.
- `#![forbid(unsafe_code)]` in both crates.
- CI tests: Linux x86_64, Linux aarch64, Windows x86_64, Windows aarch64 (`windows-11-arm`), macOS Intel, macOS aarch64, plus `i686-unknown-linux-gnu` (32-bit), WASM, and a Gain Map Interop workflow that runs pixel-parity tests against the libultrahdr `ultrahdr_app`.

## Links

- API docs: [`ultrahdr-core`](https://docs.rs/ultrahdr-core) · [`ultrahdr-rs`](https://docs.rs/ultrahdr-rs)
- [`CHANGELOG.md`](https://github.com/imazen/ultrahdr/blob/main/CHANGELOG.md)
- [Ultra HDR Image Format spec (Android)](https://developer.android.com/media/platform/hdr-image-format)
- [ISO/IEC 21496-1](https://www.iso.org/standard/86775.html) (Gain map metadata for image conversion)
- [`libultrahdr`](https://github.com/google/libultrahdr) (reference implementation)

## License & Support
**Imazen Support:** Tier 3 — Best-Effort / Niche · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

Apache-2.0. See [`LICENSE`](https://github.com/imazen/ultrahdr/blob/main/LICENSE).

## AI-Generated Code Notice

Parts of this library were developed with assistance from Claude (Anthropic). The implementation has been tested against reference Ultra HDR images, libultrahdr / libavif goldens, and the libultrahdr `ultrahdr_app` for pixel parity. Not all code has been manually reviewed — please review critical paths before production use.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · **ultrahdr** |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
