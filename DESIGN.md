# Design

This document describes how `neg_process` turns a camera scan of a colour negative—or a scene RAW exposed onto a virtual
negative—into a picture, a print, or a density file. It follows the data from input to output. Implementation details
live in the source files named on each section's `Code:` line; per-change benchmarks and experiments live in commit and
pull-request history. A longer write-up of the method is in this
[guide](https://docs.google.com/document/d/1NsfFPx5c7kxNRUhuGQBKRNnaN0c52SjLsZsyhLCj3OE/edit?usp=sharing).

**Contents**

1. [Overview](#1-overview)
2. [From the scan to film RGB](#2-from-the-scan-to-film-rgb)
3. [The profiles](#3-the-profiles)
4. [Scene conversion](#4-scene-conversion)
5. [Print emulation](#5-print-emulation)
6. [The SP-3000 looks](#6-the-sp-3000-looks)
7. [The virtual negative](#7-the-virtual-negative)
8. [Limits and dependencies](#8-limits-and-dependencies)

# 1. Overview

![A colour negative as a camera recorded it, and its conversion by negicc](samples/negative_to_picture.jpg)

*A Kodak Ektar 100 negative scanned under the RGB LED light (left) and converted by negicc (right).*

`neg_process` reads one scan of a negative—a camera RAW, TIFF, JPEG, linear DNG, or three separate R, G, and B captures
under an RGB LED—and writes one of three outputs:

- **A print** (`-P srgb`, `clay`, `large`, `srgb-g10` / `srgb-linear`, or an ICC profile): the negative rendered as it would
  look on a print paper, a cinema print film, or a built-in SP-3000 look. Kodak Portra Endura (`kodak_portra_endura`) is
  the default unless `--print <material>` selects another.
- **A scene picture** (`--scene` with the same `-P` outputs; omitting `-P` writes corrected camera-linear RGB with the
  film profile embedded): the negative inverted through a chart profile. Automatic exposure comes from the default
  print's search on the same frame, and the scene search finds the colour balance there (4.2). A profile that cannot
  print falls back to the scene with a warning.
- **A density file** (`-P statusm`, `rp180`, or `apd`): film density above the base in a standard measure. Adding
  `--print` also writes a CLF file beside it to render that print in OpenColorIO-compatible tools.

Scans are made under one of two light sources:

- **RGB LED** (`--light_source tri`, also called TriLED): three narrow bands (red, green, and blue). Camera channels are
  used directly after crosstalk correction.
- **White light** (`--light_source d65`): broad-band illumination, decoded through the camera's colour matrix to linear
  Rec.2020.

Each supported film stock has a **profile set** (bundle) per light under `profiles/<Stock>-<Camera>-<Light>/`, holding
seven exposure-bracket ICC profiles, the chart patch measurements, the film's spectral data, and the grey-balance data
needed for print emulation.

**Relation to spektrafilm.** negicc uses published data files from
[spektrafilm](https://github.com/andreavolpato/spektrafilm) (CC BY-SA 4.0): the unmodified print material JSON profiles
and Schott KG3 heat-filter table under `3rd_party/spektrafilm/`, plus the film dye spectra, bases, and precomputed
layer-sensitivity tables stored in each profile set's `film_model` block. All conversion pipelines and implementations—the
scan front end, profile application, neural searches and fits, print emulation engine (ICC/CLF generation, density
matrices, grey balance, neutral-grey correction, print search, SP-3000 looks), and virtual negative—are negicc's own
design and code.

Every output pixel passes once through a single per-pixel chain. Searches and fits operate on downsampled previews (with
clip checks sampling 1 in 16 full-resolution pixels) to choose the chain's parameters without touching output pixels.

```mermaid
flowchart TB
  subgraph front ["Shared front"]
    direction LR
    scan[/"Scan"/] --> deb["Grain-aware debayer or<br/>4-shot pixel-shift merge<br/>formula<br/>RGB LED only"]
    deb --> fl1["Flat field<br/>gain grid<br/>RGB LED: after demosaic"]
    fl1 --> xt["Crosstalk correction<br/>3×3 matrix<br/>RGB LED only"]
    scan --> wb["Daylight white balance<br/>gain per channel<br/>white light only"]
    wb --> fl2["Flat field<br/>gain grid<br/>white light: on the mosaic"]
    fl2 --> wg["Film base balance<br/>gain per channel<br/>white light only"]
    wg --> cam["Demosaic, camera matrix<br/>3×3 matrix<br/>white light only"]
    xt --> base["Film base scaling<br/>3×3 matrix"]
    cam --> base
  end
  subgraph scene ["Scene picture"]
    direction TB
    m1["Exposure, balance<br/>3×3 matrix"] --> k1["Soft knee<br/>formula"]
    k1 --> c1["Input curves<br/>per-channel table, 4096"]
    c1 --> t1["Colour table<br/>3D LUT, 45³"]
    t1 --> s1["To linear sRGB<br/>3×3 matrix"]
    s1 --> sh["Shoulder<br/>formula, ratio-preserving<br/>sRGB, ClayRGB, LargeRGB"]
    sh --> tone["Tone curve<br/>one table, 8193<br/>sRGB, ClayRGB, LargeRGB"]
    tone --> o1["Output curve<br/>formula"]
    o1 --> f1[("Picture")]
    auto(["Auto search"]) -.->|"E, g, b"| m1
    auto -.->|"bracket"| c1
    auto -.->|"bracket"| t1
    fit(["Curve fit<br/>white light only"]) -.->|"E, g, b"| m1
    fit -.->|"curves"| c1
    cm1(["CLUT fit<br/>white light by default"]) -.->|"a*, b*"| t1
    ts(["Tone stage<br/>sRGB, ClayRGB, LargeRGB"]) -.-> tone
  end
  subgraph print ["Print"]
    direction TB
    m2["Input matrix (E = 1)<br/>3×3 matrix"] --> k2["Soft knee<br/>formula"]
    k2 --> c2["Print curves<br/>per-channel table, 65536"]
    c2 --> t2["Print table<br/>3D LUT, 45³"]
    t2 --> s2["To linear sRGB<br/>3×3 matrix"]
    s2 --> o2["Output curve<br/>formula"]
    o2 --> f2[("Print")]
    ps(["Print's search"]) -.->|"A, g, b"| c2
    cm2(["CLUT fit<br/>white light by default"]) -.->|"a*, b*"| t2
  end
  subgraph density ["Density file"]
    direction TB
    ld["Light density<br/>formula"] --> dm["Measure<br/>3×3 matrix"]
    dm --> code["Code values<br/>formula"]
    code --> f3[("File")]
    code -.-> clf[("CLF")]
    ps2(["Print's search"]) -.-> clf
  end
  front --> scene
  front --> print
  front --> density
  classDef mat stroke-width:2px
  classDef tab stroke-width:2px,stroke-dasharray:7 4
  classDef lut stroke-width:5px
  classDef fx stroke-width:2px,stroke-dasharray:2 3
  class xt,cam,base,m1,s1,m2,s2,dm mat
  class c1,c2,tone tab
  class t1,t2 lut
  class deb,wb,wg,k1,sh,o1,k2,o2,ld,code fx
```

*Overview of the pipeline from scan to written file. Solid arrows carry pixels; dotted arrows carry parameters chosen by
searches and fits (rounded nodes), or mark the CLF written beside a density file. Cylinders are output files. The output
curve shown is sRGB.*

| Encoding | Border | Meaning |
|---|---|---|
| 3×3 matrix | solid | Weighted sum of the three input channels. |
| gain grid | thin solid | Coarse per-channel flat-field grid, bilinearly interpolated per sensor position. |
| per-channel table | dashed | Separate 1D interpolated curve per channel (size noted). |
| one table | dashed | Single 8193-entry luminance table indexed by `sqrt(Y)`, with colour differences scaled back. |
| 3D LUT | thick | Interpolated 3D colour cube indexed by all three channels. |
| formula / gain per channel | dotted | Closed-form per-pixel function or channel multiplier. |

Chart-profile table sizes (4096-entry curves, 45³ LUT) come from the ICC files; rendered print profiles use 65536-entry
float input curves with the same 45³ LUT (embedded print ICCs keep 4096-entry curves for ICC v2 `mft2` compatibility).
On CUDA builds, search previews and clip checks run on the GPU; full-resolution debayer/pixel-shift merge
and conversion also run on the GPU for Sony RGGB RGB-LED scans written as sRGB, ClayRGB, LargeRGB, or linear sRGB. All other
inputs and outputs convert on the CPU.

**Differences by light source.** Flat-field division runs on both lights at different points in the decode. Under the
RGB LED, crosstalk correction, film-base scaling, and exposure/balance are folded into a single 3×3 matrix.

| RGB LED only | White light only |
|---|---|
| Grain-aware debayer or 4-shot pixel-shift merge (2.1) | Daylight white balance and film-base balance on the mosaic around the flat field (2.1, 2.3) |
| Crosstalk correction 3×3 matrix (2.4) | LibRaw demosaic with the camera's colour matrix (2.1) |
| | Curve fit for `E`, `g`, `b` and green/blue input-curve slopes (4.3) |
| | Print's own green/blue curve fit (5.5) |
| | CLUT fit enabled by default on prints and scene pictures (4.4) |
| | SP-3000 looks read Portra Endura printing density instead of raw light density (6) |
| | Suggested balance for a density file without `--print` comes from the curve fit (5.9) |

**Per-output chains (RGB LED).** Under white light, the first three rows (for a RAW) start instead with daylight white
balance → flat field (on the mosaic) → film-base balance → demosaic with camera matrix → merged 3×3 matrix.

| Output | Chain |
|---|---|
| Scene picture (`--scene -P srgb`) | formula (debayer) → gain grid → 3×3 matrix → formula (knee) → 1D tables (4096) → 3D LUT (45³) → 3×3 matrix → formula (shoulder) → luminance table (8193) → formula (sRGB curve) |
| Print (`-P srgb`) | formula (debayer) → gain grid → 3×3 matrix → formula (knee) → 1D tables (65536) → 3D LUT (45³) → 3×3 matrix → formula (sRGB curve) |
| Density file | formula (debayer) → gain grid → 3×3 matrix → formula (log) → 3×3 matrix → formula (code) |
| Density file's CLF | 3×3 matrix → 1D tables (4096) → formula (range) → 3D LUT (45³, neutral greys) → 3×3 matrix → 3×3 matrix → formula (range) → 1D tables (4096) → 3×3 matrix (scale) → 3D LUT (45³) → formula (sRGB curve) |

In the CLF, three of the four matrices carry offsets (the scale matrix before the colour 3D LUT does not); the first
four nodes are emitted only when the print search ran, and the range and neutral-greys nodes are omitted for SP-3000
looks. For other scene outputs (`--scene`): `-P clay` (ClayRGB, D65, gamma 2.1992) and `-P large`
(LargeRGB / ROMM RGB, D50, gamma 1.8008) keep linear sRGB unclamped (both below 0 and above 1) through the
ratio-preserving shoulder and tone curve—whose luminance step is read from `[0, 1]`-clamped linear sRGB so every
in-sRGB colour matches `-P srgb`—then convert via the embedded profiles' 3×3 matrix `p⁻¹ s` to target linear RGB with
exact white-point adaptation, clamp to `[0, 1]` in the target space, and encode with the profile's gamma; `-P srgb-g10` (`srgb-linear`)
writes linear sRGB without shoulder, tone curve, or output curve; an ICC output goes from PCS directly through
Little-CMS without curve fit (on a fresh run), shoulder, or tone curve; omitting `-P` writes post-knee RGB with the
chart profile embedded.

**Key symbols.** `E` is overall exposure (gain on all three channels); `g` and `b` are green and blue gains relative to
red (colour balance). A **bracket** is one chart exposure and its profile (`Target 1` to `Target 7`). **PCS** is the
ICC Profile Connection Space (CIE XYZ D50). **APD** is Academy Printing Density, the measure used internally by print
emulation. `A` is print exposure: the film grey density that prints as mid grey.

# 2. From the scan to film RGB

These front-end steps run for every output and were also used to build the profile sets. They produce three channels
proportional to film transmittance, normalised so unexposed film base sits at a fixed level.

## 2.1 Reading the scan

Each scan yields two images:

- A **half-size image** for film-base detection and searches. On RGB-LED Bayer RAWs it reads each 2×2 cell directly
  without demosaicing (R, mean G, B); on X-Trans it averages the colours present in each 2×2 group and interpolates
  missing R/B horizontally. On white-light RAWs it decodes through the camera matrix to linear Rec.2020. For TIFF, JPEG,
  linear DNG, and three-capture inputs it is a 2×2 block average.
- A **full-resolution image** for final pixel conversion.

On RGB-LED single-shot Sony RGGB RAWs, negicc uses its own **grain-aware debayer**. Because narrow-band LEDs isolate the
dye layers and grain is independent per layer, standard edge-directed demosaicing chases grain. Interpolating red and
blue as ratios to green, softening the directional green weights, and falling back to plain interpolation near white
avoids grain-steered artifacts. Four-shot Sony A7R IV pixel-shift sets are merged directly (rejecting `-q 0` or higher).
Other cameras' RAWs, or any scan with `-q 0` or higher, go through LibRaw (default AHD, `-q 3`).

X-Trans RAWs use LibRaw's X-Trans interpolation compiled from a patched copy
(`3rd_party/patches/libraw_xtrans_tile_order.patch`; the submodule is untouched) that enforces deterministic tile
ordering. LibRaw's stock OpenMP loop updates overlapping tiles concurrently, producing nondeterministic border pixels;
the patched task graph waits on neighbouring tiles so output is identical across runs and thread counts while still
running independent tiles in parallel.

Comparison of single-shot RGB-LED demosaics against a 4-shot Sony RGGB pixel-shift capture of the same frame:

| Algorithm | Raw MAE ↓ | Positive PSNR (dB) ↑ | Positive ΔE₀₀ mean / p95 ↓ | R−G zipper ↓ |
| :--- | :---: | :---: | :---: | :---: |
| 4-shot pixel shift (ground truth) | 0.00 | ∞ | 0.00 / 0.00 | 142.4 |
| **Grain-aware colour-ratio** (RGB-LED default) | **80.81** | **40.38** | **1.69 / 6.86** | 56.5 |
| LibRaw DCB (`-q 4`) | 79.60 | 39.85 | 1.76 / 7.21 | 71.7 |
| LibRaw VNG (`-q 1`) | 80.19 | 39.96 | 1.75 / 7.12 | 58.6 |
| PPG / AHD (`-q 2` / `-q 3`) | 80.61 | 40.03 | 1.73 / 6.97 | 55.3 (grain maze) |
| Bilinear (`-q 0`) | 89.15 | 39.16 | 1.90 / 7.87 | 115.0 |

![Crops of a Portra 160 scan through each demosaic, with the difference from the pixel-shift capture](samples/demosaic_comparison.png)

*Two Portra 160 crops at 4× zoom for each demosaic; insets show the difference from the 4-shot reference at 6×.*

Under **white light**, LibRaw decodes RAWs and linear DNGs (`d65` only) to linear Rec.2020 after mosaic-level film-base
balancing (2.3). ICC-tagged TIFF and JPEG inputs convert through their embedded profile, and untagged 8-bit inputs
default to sRGB; untagged 16-bit RGB TIFFs are refused unless `--input_profile` (`srgb`, `srgb-g10`/`srgb-linear`,
`rec2020`, `rec2020-g10`/`rec2020-linear`, `clay`, `large`, or an RGB ICC file path) explicitly declares their colour
space (giving `--input_profile` on a file that already carries an embedded ICC profile is also refused). When a
colour-managed RGB input carries Adobe Camera Raw XMP (`crs:AlreadyApplied="True"`) with invertible tone curves (`Adobe
Standard` base curve and/or monotonic `<crs:Look>` or user `ToneCurvePV2012*` splines), those curves are inverted
automatically in float32 linear ProPhoto RGB before converting to linear Rec.2020; any remaining non-invertible sliders
or unrecognised profiles still trigger a warning.

Under the **RGB LED**, untagged 16-bit TIFFs are accepted as linear camera RGB. **Three separate captures** (RAW, DNG,
or untagged 16-bit TIFF)—one per LED—are also accepted and exposure-scaled to the first capture when shutter and ISO are
present.

Code: `src/input/raw_input.cc`, `src/input/acr_linearize.cc`, `src/input/rgb_input.cc`, `src/preprocess/debayer.h`.

## 2.2 Flat field

`--flat` supplies a coarse per-channel gain grid measured on the empty gate (normalised to 1 at the centre) to remove
light and lens falloff. Each pixel is divided by the interpolated gain at its sensor position, so cropping or rotation
does not affect it. Accepted for single CFA RAWs and 4-shot pixel-shift captures.

Where it runs depends on the decode path:

- **RGB LED, grain-aware debayer or pixel shift:** after demosaic, per pixel (the half-size preview divides while sampling).
- **RGB LED through LibRaw:** on the mosaic before demosaic (with even sensor dimensions, the half-size preview reads
  pre-flat values first so clip detection sees raw sensor levels).
- **White light:** on the mosaic, after daylight white balance and before film-base balance and demosaic.

Code: `src/preprocess/flat_field.h`, `src/input/raw_input.cc`.

**Measured from a RAW of the empty gate.** `--flat` takes a `.npz` from the companion application, or a RAW of the
empty gate, which is measured as that application measures its flat-field frames: the black-subtracted mosaic in
32-pixel half-size blocks, each channel's mean between its 10th and 90th percentiles. A block is open when its median
green is above a tenth of the 16th-brightest block (valid even for a gate under 1% of the sensor): an opaque carrier
mask lies far below that, and a lens's vignetting (under 3.3 stops) above it. A rough gate is the longest run of
columns holding at least half the median open-block count of lines with at least 4 open blocks (so thin border leaks on
either axis do not collapse the count), then of rows within them, then columns refined within those rows. Each edge is
then refined from the middle half of the cross-axis: an opaque mask edge moves to the steepest linear rise (the 50%
penumbra crossing), and a sensor edge rising from the border faster than 6 stops per half-axis within the outer 6
blocks flags a defocused holder or carrier penumbra and places the edge at its steepest linear rise. Where a sensor
edge shows no inter-block rise but the outermost line's blocks drop in P10 / median green below 0.9 of the adjacent
inner line's (a focused mask sliver inside the outermost block), the edge moves to the next block. Blocks within 96
half-size pixels of a detected mask or penumbra edge (and any leading block still rising faster than 4.5 stops per
half-axis) are not measured: they take the nearest measured block carried along a quadratic surface fitted to the
measured blocks' log gains (at most a stop), so the falloff and the cast go on to the frame's edge. The grid is
smoothed by one block and normalised at the centre (or at the measured interior's centre when an off-centre gate leaves
the sensor centre outside it). An image that clips, is too dark, shows no gate, or departs from its smoothed grid by
over 3% at the 99th percentile (a picture, not the empty gate) is refused.

Code: `src/preprocess/flat_field.cc` (`measure_flat_field`), `src/input/raw_input.cc` (`read_flat_field`).

## 2.3 Film base removal

Dividing by the orange mask (unexposed film base) expresses each channel as transmittance relative to bare film,
removing mask-colour and scan-exposure differences between scans and profiles. negicc takes the base from the first
available source:

1. **Unexposed film capture** (`--film_base <file>[:x,y,w,h]`), scaled by the shutter × ISO ratio (single CFA RAW or
   4-shot pixel shift). Most reliable source.
2. **Frame rebate**, detected automatically on single CFA RAWs, pixel-shift captures, linear DNGs, and white-light RGB
   files (TIFF/JPEG) whose frame detection finds physical non-picture strip bounds (film holder/carrier edge, bare
   light/strip end, hard frame end, or 35mm perforations, with a complete frame and strong transverse edges; cropped
   RGB pictures without physical bounds stay on thinnest-film statistics). Rejected if thinner film elsewhere in the
   scan is over half a stop brighter or (under RGB LED) clipped.
3. **Thinnest film in the scan** (brightest 0.5 %), excluding bare light and the film holder. Bare light is detected by
   clipping and border/sprocket geometry under RGB LED, or by being bluer than the orange mask under white light.
4. **Stored profile-set base**, scaled by exposure.

Channels are scaled so the base reads `55000 / 65535` (about `0.839`). On white-light RAWs and linear DNGs, the base is
also used before demosaic as per-channel mosaic gains matching the profile set's base colour, preventing dense regions
from clipping negative through the camera matrix when the lamp colour differs. On white-light C-41 bundles (`R/B > 2.0`),
an RGB file with a pre-neutralized base (`R/B < 1.6`)—or a direct library `tiff:linear` input without an explicit input
profile—is logged with a warning and recorded under `film_base.uncalibrated_rgb` in the sidecar. When such a file
also has no trusted bare film rebate (`no_rebate: true`), damped log-density span pre-conditioning
(`estimate_rgb_span_precondition` / `apply_rgb_span_precondition`, recorded under
`film_base.uncalibrated_rgb.span_precondition`) aligns differential per-channel `P5–P95` optical density spans partway
(base damping `0.50`, smoothly gated to `0` where the smallest channel span is at or below `0.45` stops so flat or night
frames stay untouched, clamped to `[0.75, 1.35]`) toward the bundle's neutral light-density slope ratios
(`bundle_neutral_density_ratios`), anchored at `film_base.rgb` (pixels at or above the base stay unchanged) with a
C¹-smooth high-density knee above `P95` (Δ = 1 stop) before search and conversion, for every output of such a file, a
density file included. The spans are read on the inner 90 % of the frame, with every pixel there taken as picture. A
frame with a channel's `P95` density above `12` stops (samples at or near zero: a clipped channel, a border painted
black) is left untouched; a holder or dark border lighter than that, on more than 5 % of that area, is read as picture
and sets the spans, so the frame should hold the picture alone. Camera RAWs, linear DNGs, TriLED inputs, three
captures, and RGB files whose base is read from a rebate are never pre-conditioned, nor is an ICC-tagged or 8-bit file
whose base reads as an orange mask (`R/B` at or above `1.6`). The test is on the base read from the scan, not on the
film: an ICC-tagged orange-mask picture cropped to a frame with no thin film (grass with no deep shadow, whose thinnest
film is not orange) counts as pre-neutralized and is pre-conditioned. The JSON sidecar records the base and its source
so later runs can reuse a captured base.

Code: `src/preprocess/film_base.cc`, `src/preprocess/frame_detector.cc`, `src/cli/pipeline.cc`,
`src/profiles/profile_bundle.cc`.

## 2.4 Crosstalk correction

Under an RGB LED, each sensor channel sees leakage from the other two LEDs. Crosstalk correction is the inverse of the
3×3 matrix formed by capturing the bare light one LED at a time. It applies only to single-capture RGB-LED scans whose
stated camera model (from LibRaw for RAW/DNG, or TIFF Make/Model tags for TIFF) is on the bundle's `camera_models` list
(scans stating another camera model or no camera model skip it with a warning and use the identity). White-light scans
and three-capture LED sets have no inter-LED crosstalk and do not use it.

`-r`, `-g`, and `-b` override the matrix rows in the profile set's units (because the stored film base was measured
through the profile set's matrix; scaling all rows shifts bracket exposure anchors accordingly).

![Crosstalk terms, measured against computed](samples/crosstalk_measured_vs_computed.png)

*Measured crosstalk cross terms compared with values computed from published camera responses and LED spectra.*

Code: `src/profiles/profile_bundle.cc`, `src/profiles/profile_bundle.h`.

## 2.5 Input matrix and soft knee

Film-base scaling, crosstalk correction (on RGB LED), exposure `E`, and balance gains `g`, `b` combine into one 3×3
matrix per frame. At `E = g = b = 1`, the film base reads `0.839`.

Values thinner than the base (scratches, edge leaks) can exceed the profile's domain. A per-channel **soft knee** clamps
values at or below 0, leaves `0` to `0.95` unchanged, and smoothly compresses values above `0.95` toward `1`:

```
knee(x) = 0                                     x <= 0
knee(x) = x                                     0 < x <= 0.95
knee(x) = 0.95 + 0.05 tanh((x − 0.95) / 0.05)   x > 0.95
```

Internally, the RGB-LED search normalises exposure to the profile set's 1/8 s, ISO 100 reference scale and maps the
result back into the frame's units, so the same reported `E` always means the same picture regardless of scan exposure.

Code: `src/convert/color_chain.h` (`candidate_matrix`, `knee_compress`), `src/search/scene_search.cc`.

## 2.6 Adapting another RGB light (`--light_source tri,...`)

Because film dyes absorb unevenly across a colour band, a narrow-band LED light with different peak wavelengths reads
different dye densities than the light a profile set was built under (for example, deep red near 665 nm reads far more
cyan-dye density than 634 nm). Exposure and balance shifts cannot fix that, because it scales contrast per channel.

For narrow-band lights, density above the film base is approximately linear in the film's three dye amounts `a`:
`D = Q a`. Fitting `Q_p` (profile light) and `Q_s` (scan light) from the profile set's `film_model` dye spectra maps
scan density into the profile light's density via `C = Q_p inv(Q_s)`:

```
D_p = C D_s
T_p[c] = T_s[R]^C[c][R] · T_s[G]^C[c][G] · T_s[B]^C[c][B]
```

This transform runs immediately after decode, flat field, and crosstalk correction—before film-base detection—relative
to sensor clip (which cancels out when ratios are taken to the film base). `--film_base` captures are adapted the same
way. Every downstream stage then sees an ordinary scan under the profile set's light.

Parameters after `--light_source tri,` specify the scan light: `light=` for a built-in preset (`scanlight`: 665, 525,
450 nm; `coolscan`: 650, 540, 450 nm), plus `r_nm=`, `g_nm=`, `b_nm=` and `r_width=`, `g_width=`, `b_width=` to shift
peaks and FWHM widths relative to the preset or profile LEDs.

**Limitations:** relies on datasheet dye spectra rather than roll measurements, accurate LED peak wavelengths, and the
profile LED's spectral shape. Crosstalk is not transformed and must be supplied for the scan's own camera and light via
`-r`, `-g`, `-b` (or avoided using three separate captures).

Code: `src/print/light_adapt.h`, `src/print/light_adapt.cc`, `src/cli/pipeline.cc` (`adapt_scan_light`).

# 3. The profiles

A negative's three dye layers respond differently to exposure, so simple inversion and level stretching leave
exposure-dependent colour casts. Profile sets capture the film's measured response through a specific camera and light
by photographing a colour chart.

![Density against log exposure for the three channels of a film](samples/characteristic_curves.png)

*Characteristic curves measured from a chart's grey scale. The flatter red curve causes greys to shift colour with exposure.*

## 3.1 The chart and exposure brackets

Each stock is photographed on an IT8 target (264 colour patches plus a 24-step grey scale) seven times from −3 EV to
+3 EV. Each capture and its ICC profile form one **bracket**. At conversion time, negicc selects or blends the bracket
whose calibrated range covers the scene (4.2).

## 3.2 Building a profile set

Profile-building tools live outside this repository; the generated profile sets are stored here with a README and
`bundle.json`.

```mermaid
flowchart TB
  subgraph charts ["The seven chart profiles"]
    chart[/"IT8 chart and its<br/>reference colours"/] --> shoot["Photographed on the<br/>film, seven exposures"]
    shoot --> scan["Each negative<br/>scanned"]
    scan --> front["Front steps: flat field,<br/>crosstalk (RGB LED only),<br/>film base"]
    front --> patches["Patch means"]
    patches --> curves["Input curves"]
    curves --> table["Colour table"]
    chart -.-> table
    table --> icc[("Seven ICC<br/>profiles")]
  end
  subgraph kept ["Also kept in the profile set"]
    direction TB
    grey["Grey balance curve,<br/>mid greys, tilts"]
    dyes[/"Film's dye spectra,<br/>light's channels"/] --> dm["Density matrices"]
    bare[/"Bare light, one LED<br/>at a time<br/>RGB LED only"/] --> xt["Crosstalk correction<br/>RGB LED only"]
  end
  patches --> kept
  patches -.->|"grey steps,<br/>Status M (RGB LED)"| kept
```

*How a profile set is built. Parallelograms are external inputs: chart reference data, film dye spectra with the light's
channel sensitivities, and bare-LED captures.*

Alongside the seven ICC v2 profiles, `bundle.json` stores patch means, the reference film base, grey-balance curves,
per-bracket mid greys and tilts, density matrices (5.2), crosstalk correction (RGB LED only), and the stock's
`film_model` block (sourced from spektrafilm's datasheet film profiles, CC BY-SA 4.0). On RGB LED sets, Status M is
optionally calibrated to the chart's grey steps when per-channel factors stay within ±10 %.

Building each bracket profile takes three steps:

1. **Patch extraction:** decode each chart frame through the front-end steps and average each patch.

   ![The patch boxes read on a chart capture](samples/it8.jpg)

   *Patch sampling boxes overlaid on a chart capture (colour and separate channels).*

2. **Input curves:** per-channel 4096-entry curves that linearise the film's grey steps, extended smoothly above chart
   white (placed at `0.75` of the curve range) to retain highlight headroom.

   ![The three input curves of one bracket](samples/trc_curves.png)

   *Portra 400 `Target_3.icc` input curves (RGB LED). Stars mark the bracket's grey steps below chart white at `0.75`.*

3. **Colour table:** a `45 × 45 × 45` 3D LUT mapping linearised values to PCS XYZ, fitted to the chart reference.

   ![A chart profile in a profile inspector: its red input curve and its table's gamut](samples/icc.png)

   *A Portra 400 chart profile inspected for its red input curve (left) and table gamut (right).*

Applying a chart profile alone runs the input matrix, soft knee, input curves, and colour table (the profile's own matrix
and output curves are identities):

```mermaid
flowchart TB
  rgb["Film RGB at E, g, b<br/>3×3 matrix"] --> k["Soft knee<br/>formula"]
  k --> c["Input curves<br/>per-channel table, 4096"]
  c --> t["Colour table<br/>3D LUT, 45³"] --> pcs["PCS colour"]
  classDef mat stroke-width:2px
  classDef tab stroke-width:2px,stroke-dasharray:7 4
  classDef lut stroke-width:5px
  classDef fx stroke-width:2px,stroke-dasharray:2 3
  class rgb mat
  class c tab
  class t lut
  class k fx
```

*Applying a single chart profile (borders match the overview legend). On white light, the curve fit (4.3) modifies the
input curves beforehand.*

## 3.3 Calibrated range

A bracket's patch readings define its calibrated density span. Comparing that span against the scene's inner-90 % green
quantiles (`0.5 %` and `99.5 %`) defines three properties computed per frame:

- **Feasible:** some exposure keeps the full scene span inside the calibrated range.
- **Usable range:** extends the calibrated range by 1.5 stops in highlights and 1.2 stops in shadows (2.7 stops total);
  the search operates inside this window (widened for a pinned `-E`).
- **Admissible:** scene span fits within the bracket's span plus 2.7 stops. When a scene exceeds even that, the usable
  range reflects the compromise between both ends.

Code: `src/search/search_common.cc` (`bracket_enclosure`).

## 3.4 Profile prediction errors

In-sample error checks each profile on all 288 fitted patches; held-out error rebuilds each profile twice leaving out
half the colour patches and evaluates on the excluded half.

| Profile set | Mean ΔE₀₀ | −3 EV | −2 EV | −1 EV | 0 EV | +1 EV | +2 EV | +3 EV |
|---|---|---|---|---|---|---|---|---|
| Portra 400, TriLED | in-sample | 0.79 | 0.56 | 0.53 | 0.55 | 0.54 | 0.59 | 0.69 |
| | held out | 2.70 | 2.04 | 2.38 | 2.62 | 2.75 | 2.92 | 3.08 |
| Portra 400, white | in-sample | 1.08 | 0.74 | 0.69 | 0.75 | 0.68 | 0.73 | 0.80 |
| | held out | 2.65 | 1.95 | 2.05 | 2.10 | 1.80 | 2.21 | 2.44 |
| Portra 160, TriLED | in-sample | 1.09 | 0.82 | 0.59 | 0.56 | 0.62 | 0.67 | 0.70 |
| | held out | 2.35 | 2.09 | 1.96 | 2.30 | 2.65 | 2.67 | 2.82 |
| Portra 160, white | in-sample | 1.32 | 1.10 | 0.81 | 0.69 | 0.75 | 0.77 | 0.80 |
| | held out | 2.45 | 2.10 | 1.91 | 1.84 | 1.77 | 1.96 | 2.25 |
| Ektar 100, TriLED | in-sample | 1.11 | 0.61 | 0.51 | 0.62 | 0.63 | 0.72 | 0.83 |
| | held out | 3.05 | 2.68 | 2.79 | 3.25 | 3.52 | 4.01 | 3.72 |
| Ektar 100, white | in-sample | 1.45 | 0.80 | 0.63 | 0.65 | 0.79 | 0.92 | 1.05 |
| | held out | 3.18 | 2.13 | 1.78 | 1.84 | 2.18 | 2.76 | 3.05 |

![In-sample error per bracket, mean and median, for the three stocks under both lights](samples/profile_accuracy.png)

*In-sample error (mean and median ΔE₀₀) per bracket under RGB LED (left) and white light (right).*

White-light profiles generalise slightly better on held-out chart patches; their larger frame-to-frame cast on real
photographs comes from broad-band dye mixing and is addressed by the curve fit (4.3).

## 3.5 Vision networks

Searches evaluate trial previews with a frozen DINOv3 ViT-S/16 backbone run on a 512 px long-side preview divided into
16 px patch **cells** (32 × 21 for a 3:2 frame). Four lightweight heads read its features:

- **Intent head** (one per stock): predicts per-cell target CIELAB (`L*`, `a*`, `b*`) and uncertainty (spread), trained on
  finished lab scans of that stock. Uncertain cells contribute little to the search score.
- **Neutral head**: predicts per-cell probability that a patch should be neutral grey, used by the white-light curve fit
  and CLUT fit.
- **Tone head**: predicts frame-level tone descriptors (shadow level, highlight level, and tonal range) for the tone
  stage.
- **Skin head**: predicts per-cell skin coverage for `--skin` (4.6).

The neutral and tone heads were trained on lab scans augmented with colour casts and exposure shifts so they respond to
scene content rather than the trial render's current errors. The skin head is an initial model trained on recoloured
digital photographs with segmentation labels (`models/skin_head/README.md`).

Code: `src/search/dinov3_engine.h`, `src/search/search_common.h`; weights live under `models/`.

# 4. Scene conversion

## 4.1 Per-pixel chain

Every pixel of a scene picture (`--scene`) passes through this chain; earlier stages only choose its parameters.

```mermaid
flowchart TB
  rgb["Pixel after the shared front"] --> mat["Exposure, balance<br/>3×3 matrix"]
  mat --> knee["Soft knee<br/>formula"]
  knee --> curves["Input curves<br/>per-channel table, 4096"]
  curves --> table["Colour table<br/>3D LUT, 45³"]
  table --> srgb["To linear sRGB<br/>3×3 matrix"]
  srgb --> sh["Highlight shoulder<br/>formula, ratio-preserving<br/>sRGB, ClayRGB, LargeRGB"]
  sh --> tone["Tone curve<br/>one table, 8193<br/>sRGB, ClayRGB, LargeRGB"]
  tone --> enc["Output curve<br/>formula"]
  enc --> file[("Picture file")]
  auto(["Auto search"]) -.->|"E, g, b"| mat
  auto -.->|"bracket"| curves
  auto -.->|"bracket"| table
  fit(["Curve fit<br/>white light only"]) -.->|"E, g, b"| mat
  fit -.->|"curves"| curves
  cm(["CLUT fit<br/>white light by default"]) -.->|"a*, b*"| table
  ts(["Tone stage<br/>sRGB, ClayRGB, LargeRGB"]) -.-> tone
  classDef mat stroke-width:2px
  classDef tab stroke-width:2px,stroke-dasharray:7 4
  classDef lut stroke-width:5px
  classDef fx stroke-width:2px,stroke-dasharray:2 3
  class mat,srgb mat
  class curves,tone tab
  class table lut
  class knee,sh,enc fx
```

*Per-pixel scene chain (borders match the overview legend). Decisions act at the dotted arrows; the tone curve operates
on luminance and carries colour difference forward (4.5).*

The highlight shoulder and tone curve act in linear sRGB. Chart profiles place chart white at linear sRGB `1.0` while
retaining headroom above it (`0.75` of the input curve range). The **highlight shoulder** rolls the peak channel
`M = max(R, G, B)` smoothly toward a ceiling `y_c` just below white and scales all three channels by `f(M) / M` for
`M <= x_hi`—preserving linear channel ratios and chromaticity—so the brightest `0.5 %` of pixels land near sRGB 242
(disabled when they are already at or below 242). For extreme speculars above `x_hi`, it instead blends along the
constant-hue line toward the neutral ceiling `(y_c, y_c, y_c)` so luminance rises monotonically to `y_c` rather than
darkening the lower channels. It is always measured at the final settings after curve and CLUT fits. Prints omit the
shoulder because the paper curve rolls off highlights naturally.

Output encoding rules for `-P clay`, `-P large`, `srgb-g10` / `srgb-linear`, custom ICC profiles, and omitted `-P` are
summarised in section 1.

Code: `src/convert/color_chain.h` (`convert_pixel`, `convert_pixel_wide`), `src/cli/pipeline.cc`,
`src/output/image_writer.cc`, `src/convert/render_gpu.cu`.

## 4.2 The Auto search

The Auto search chooses the bracket, exposure `E`, and colour balance `g`, `b` by matching small previews of the inner
90 % of the frame against the intent head's predictions (3.5).

### Score

Each cell's error is weighted by the intent head's predicted spread:

```
score = mean over cells and L*, a*, b* of ((render − prediction) / spread)²
```

Because the network's lightness prediction drifts with the preview it sees, the search locks a single lightness target
early and updates only `a*` and `b*` predictions during iteration.

### Optimising E, g, and b

For a given bracket and prediction, a fast optimiser sweeps `E` over the usable range (scoring `L*`), then fits `g` and
`b` on a downsampled cell grid rather than rendering full previews. Two soft penalties discourage clipping (above `2.5 %`
of grid channels) and pull `E` toward the calibrated range centre (disabled if the usable range is inverted on wide
scenes). After each full preview, the discrepancy between the full preview and the fast grid estimate is tracked as an
offset so the iteration converges to the actual preview score.

### Search steps

```mermaid
flowchart TB
  br["Brackets and their<br/>calibrated ranges"] --> meter["Meter each bracket"]
  meter --> target["Predict, average:<br/>the lightness target"]
  target --> screen["Optimise E, g, b<br/>for each bracket"]
  screen --> best["Best two brackets"]
  best --> loop
  subgraph loop ["Loop, for each of the two"]
    render["Measure the shoulder,<br/>render a preview"] --> predict["Network predicts<br/>the colours"]
    predict --> score["Score the preview"]
    score --> opt["Optimise E, g, b,<br/>with the penalties"]
    opt --> render
  end
  score --> keep["Keep the best step"]
  keep --> win["Lower score wins"]
  win --> checks["Checks: clipping,<br/>highlights, shadows"]
  checks --> out(["Bracket, E, g, b"])
```

*Auto search loop. Each candidate keeps its lowest-scoring step; post-loop checks may switch brackets or pull back highlights.*

1. **Bracket filtering:** drop brackets with much shorter grey scales (retaining at least three) and compute ranges (3.3).
2. **Metering and lightness target:** meter each admissible bracket so the geometric mean renders at mid grey (`L*` 50),
   render it clamped to its usable range, and average the network predictions to lock the lightness target. (With `-E`
   pinned, only the deepest metered bracket is predicted at that `E`.)
3. **Screening:** optimise `E`, `g`, `b` per metered bracket on the grid and rank by penalised score.
4. **Tournament:** run the iterative preview loop on the top two brackets (`E` bounded within ±0.5 stops of screening)
   until convergence or `--dino_iters` (default 8). The lower preview score wins.
5. **Clip fallback:** if the winner clips more than `0.03 %` at white, try the next denser bracket and adopt it if it at
   least halves clipping without shifting lightness or score substantially.
6. **Highlight pullback:** on bright frames that still crowd white, gently darken feasible brackets below their
   calibrated range (or re-run infeasible brackets with highlight-preserving penalties). Dark and backlit frames are left
   alone.
7. **Final shoulder:** recompute the shoulder if final settings moved.
8. **Shadow alternative:** check screened brackets for reduced black clipping while staying near the winner's highlight
   clipping; the tone stage's clip check (4.5) picks between the winner and the alternative.

On profile sets, `--target`, `-E`, `--gain_g`, and `--gain_b` pin individual values while searching the rest (on a
single ICC file, giving a gain disables search). `--brightness`, `--tint`, and `--warmth` adjust the result afterwards
without re-searching, except `--brightness` when a scene is held at the print's exposure (below).

### Holding a scene at the print's exposure

When `--scene` runs with `-P` and automatic exposure and gains, it takes its exposure from the default print's search
(`kodak_portra_endura`, 5.6) rather than searching exposure independently:

1. **Bracket position `t`:** interpolate `t` between the brackets whose mid-grey print exposures `A_mid` (5.5) bracket
   the print's `A`. Inside the bracket span, `E = 1`.
2. **Beyond the brackets:** clamp `t` to the first or last bracket and carry the remainder in `E = 10^(A − A_mid)`.
3. **Interpolated profile:** blend the bracketing profiles' input curves and colour tables in linear light at `t`.
4. **Balance search (colour only):** lock the lightness target from the intent prediction at `t` (with `E` and the
   bootstrap gains), then optimise `g` and `b` with `E` and `t` fixed. Steps are ranked on `a*` and `b*` alone so
   holding `E` cannot push balance cool just to match `L*`.
5. **The shade's grey:** deep shadows fall near the dark end of higher brackets, where chart coverage is sparse and
   olive or colour casts appear. After the search (so the balance search does not undo it), densities below the
   bracket's mid grey scale smoothly toward the grey balance of lower brackets calibrated at those densities, leaving
   mid tones and highlights unchanged.
6. **Curve fit** (white light, `--fit_curves` auto/on): refits `g`, `b`, and green/blue slopes with `E` held fixed,
   evaluating through the shade-adjusted profile.
7. **CLUT fit** (4.4): runs with a tighter colour prior (`0.25` instead of `4` cells) on white light.

Passing `--target` alone holds `t` at that bracket and sets `E = 10^(A − A_mid)` there. Passing `--brightness` on this
mode solves `E` on the profile at `t`, re-searches `g` and `b` at that `E`, and rebuilds the curve and CLUT fits (the
tone curve stays the one planned before knobs). Sidecar reuse (`--tint` / `--warmth`) requires matching
`auto.print_exposure` metadata and bracket flag.

**Limitations:** the search is not guaranteed to reach a single global optimum, and its bracket/fallback thresholds are
empirical constants.

Code: `src/search/scene_search.cc`, `src/search/search_common.cc`, `src/search/print_search.cc`,
`src/search/dinov3_engine.cc`, `src/convert/preview_renderer.cc`.

## 4.3 White-light curve fit

Broad-band white light mixes the film's three dye layers in ways a 3×3 matrix cannot fully invert, leaving colour casts
that vary between shadows and highlights. After the Auto search, the curve fit uses the neutral head (3.5) to locate
likely greys, adjusts `g`, `b`, and linear slopes on the green and blue input curves (in stops below the film base,
clamped below the densest cell), and re-meters `E` (plus shoulder) to preserve median lightness. On scenes held at the
print's exposure (4.2), `E` stays fixed.

It runs on white-light scene pictures written as sRGB, ClayRGB, LargeRGB, or linear sRGB (not custom ICC or omitted `-P`), and on
white-light density files without `--print` only to compute the suggested balance. White-light prints run their own
equivalent fit (5.5).

Each cell is weighted by the square of its neutral probability (`p²`). Their sum is the frame's **neutral evidence**,
pulling neutral anchors toward grey by `evidence / (evidence + 12)`. The search's intent field provides an independent
check on overall green–magenta balance with a slight lean toward magenta. A guard avoids ending more than `0.5` `a*`
units greener than the search result (except in deep shadows, where magenta casts can still shift greener).

When a white-light C-41 RGB file is classified as uncalibrated (`film_base.uncalibrated_rgb`: pre-neutralized base
`R/B < 1.6`, or a direct library `tiff:linear` input), `uncalibrated_rgb_curve_fit_options()` enables opt-in safety guards
on both scene and print curve fits (default `0` = off on all calibrated RAWs, linear DNGs, and ICC-tagged orange-mask
scans): a redward hinge bounding the guard's means at `max(auto_a, 0) + 4.0` (so strong green casts can still neutralize
unimpeded while excess redward blowups are capped), and post-fit fallbacks to Auto's gains with no curves if
single-channel white or black grid clipping rises by more than `2%` (`clip_guard`), post-fit data loss remains above `25`
with less than 20% reduction (`loss`), or export intent colour loss worsens by more than `4` (`intent_ab`).

**Limitations:** the prior (`12`), magenta lean, and guard thresholds are empirical constants, and deep shadows often
lack neutral cells.

Code: `src/search/fit_curves.cc`, `src/search/fit_curves.h`.

## 4.4 The CLUT fit

Global gains and curve slopes cannot fix casts that depend on both hue and lightness (for example, cool shadows beside
a neutral wall). The **CLUT fit** shifts `a*` and `b*`—preserving `L*`—toward the intent field held from the search. It
runs on pictures (both `--scene` and prints, excluding omitted `-P`) after the search and curve fit and before the tone
stage.

For each grid cell, it computes a target shift from the intent prediction `mu`, render colour `r`, and relative chroma
scale `s` (clamped to `[0, 1]` so the picture keeps its own saturation spread):

```
target = mu − r + (1 − s)(r − rbar)
target = (1 − q) · target − q · r       where neutral head gives q = p² (if curve fit ran)
```

Cells are weighted by `1 / sigma²` and smoothed in two stages: a local-linear curve over `L*`, followed by a Gaussian
kernel over `(L*, a*, b*)`. Each part is shrunk toward zero where support is sparse by `n / (n + prior)` (prior `4`
cells normally, or `0.25` for the colour part on white-light scenes held at the print's exposure).

The resulting shift is baked into the 3D LUT by passing each node through the pre-fit ratio-preserving shoulder,
shifting in Lab, and inverting the peak through a C¹ bijection that matches the shoulder up to slope `0.20` and
transitions smoothly to unit slope above it (avoiding both a cliff at the ceiling and ceiling blow-up). Prints, ICC
profiles, and CLFs therefore all carry it. The final shoulder is then re-measured on the moved picture without
rebuilding the table.

**Activation:** `--fit_clut auto` (default) enables it on all white-light pictures (scenes, papers, and SP-3000 looks)
and leaves it off on RGB LED. `--fit_clut on` forces it on either light (refused for density files without `--print`);
`off` disables it.

**Limitations:** fitted on half-size preview cells rather than full resolution; kernel widths, priors, and neutral
weighting are empirical constants.

Code: `src/search/fit_clut.cc`, `src/search/print_search.cc`.

## 4.5 The tone stage

The tone stage sets black level, white level, and contrast on sRGB, ClayRGB, and LargeRGB scene pictures (both lights; not prints
or custom ICC outputs). After the search and fits, it queries the tone head (3.5) and builds a single 8193-entry
luminance curve that moves shadows the full way to the predicted target and highlights/tonal range half way, keeping
mid-tones anchored. Colour differences in linear sRGB are scaled by `f'(Y) / f'(Y')` (capped at 8) to roughly preserve
`a*` and `b*` without a per-pixel Lab conversion.

**Clip check:** before writing, the curve is tested on a sample of the frame. If either end would gain more than
`0.5 %` clipping over the untoned picture, the highlight and range moves step down (`3/4`, `1/2`, `1/4`, `0`); shadows
stay at full strength unless black clipping exceeds the allowance. `--tone_stage` controls priority when no step holds
both ends (default protects shadows; `highlights_first` protects highlights; `least_total` minimises total clipping).
The search's shadow alternative (4.2, step 8) is adopted only if it clips no more at either end (before and after tone)
and less at one.

`--brightness`, `--tint`, and `--warmth` apply beneath the saved tone curve without re-planning it.

Code: `src/search/tone_stage.cc`, `src/convert/color_chain.h` (`apply_tone`).

## 4.6 The skin stage

`--skin` selectively adjusts skin lightness, saturation, and hue—or pulls hue and saturation toward Portra 400 lab-scan
skin—on the finished picture (`-P srgb`, `clay`, `large`, or `srgb-g10`). It runs last on both scenes and prints, and does
nothing unless requested.

![A white-light scan of two hands as a print, its skin mask, and the print with the skin adjusted](samples/skin_hands.jpg)

*A white-light scan converted to a print (left), its `mask_out` overlay (centre), and the adjusted print with
`--skin lightness=0.8,portra=0.5` (right). Photo: DanielE on discuss.pixls.us ("Negative inversion challenge! Skin tones
and greens"), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); this figure shares that licence.*

![The hands' overlay with green paint, the corrected mask, and the print adjusted through it](samples/skin_hands_corrected.jpg)

*The same scan after correcting missed areas (arm corner, shaded hair edge, pale highlight) with `mask_in`.*

**Building the mask.** Because the ViT-S/16 backbone sees 512 px images, small faces fall below a single cell. Working
on a copy capped at 2048 px on the long side, the stage combines:

1. **Multi-scale detections (*where*):** the whole frame, a 3×3 overlapping grid of half-frame tiles (primary), and up
   to 16 quarter-frame tiles where detection is uncertain. Large solid regions detected by the whole frame survive an
   erosion check so wide close-up limbs are not dropped by zoomed-in tiles.
2. **Per-image skin model (*what*):** linear fits of `a*` and `b*` against `L*` (with spread) learned from confident
   skin pixels. Disconnected confident regions (e.g., sun vs shade) fit their own lines. Colour alone never adds pixels
   outside detected regions.
3. **Edge refinement (*edges*):** in the uncertain boundary band, a geodesic colour-cost path compares distance to
   confident skin versus non-skin so the mask snaps to natural outlines rather than spilling onto similarly coloured
   backgrounds. Small holes are closed and edges feathered.

If no confident skin-hue cells exist (e.g., black-and-white film), the output is left unchanged with a warning.

**Settings** (weighted by mask strength; pixels outside the mask are untouched, and non-clipped channels are clamped
before hitting 0 or white):

- `lightness=<stops>`: applies `gain = 2^stops` via `1 - (1 - x)^gain` on the max channel while preserving channel
  ratios, leaving white anchored.
- `saturation=<x>`, `hue=<degrees>`: scales chroma by `1 + x` and rotates hue in CIELAB at constant `L*`, backing off
  toward the original colour if needed to avoid clipping.
- `portra[=<strength>]`: compares the skin cells' mean hue and chroma against the Portra 400 intent head's prediction
  for this frame and adds that shift (scaled by strength) to `hue` and `saturation`. Lightness is unchanged.
- `mask_out=<file>` / `mask_in=<file>`: writes or reads a green-overlay preview (`.tif` or `.jpg`) for manual edits.

**Manual mask corrections.** Open the `mask_out` overlay in any editor, save a copy, and re-run with `mask_in`:

```bash
neg_process ... --skin lightness=0.8,portra=0.5,mask_out=mask.tif -o print.tif scan.NEF
# Pure green: rough fill trimmed to the skin colour underneath (eyes/lips enclosed inside are kept)
# Pure red: erase false positives
# 50% green brush: direct weight override (for shadowed or blown skin that lacks skin colour)
neg_process ... --skin lightness=0.8,portra=0.5,mask_in=painted.tif,mask_out=mask2.jpg -o print.tif scan.NEF
```

![The mask of the two hands, paint on its overlay, the corrected mask, and the adjusted print with each mask](samples/skin_hands_mask_in.jpg)

*Detail showing why shadowed/pale skin uses a 50 % green brush (kept directly as a weight) rather than pure green
(trimmed by skin colour). Same source and licence as above.*

The overlay must match the exact underlying conversion (changing brightness, print material, or crop invalidates it),
though skin parameters can change freely between rounds. TIFF preserves edits exactly; JPEG is smoothed slightly to
suppress grain compression noise.

**Limitations:** the skin head is an initial model trained on digital photos; it has not been extensively evaluated on
groups or diverse lighting, and position-dependent masks cannot be baked into ICC profiles, CLFs, or density outputs.

Code: `src/convert/skin_stage.cc`, `src/search/dinov3_engine.h` (`SkinHead`), `src/cli/pipeline.cc`.

# 5. Print emulation

Print emulation is negicc's own pipeline for turning a negative's densities into a print or print-film look. It loads
published print-material data files—sensitivities, characteristic curves, dye spectra, and base spectra—from
[spektrafilm](https://github.com/andreavolpato/spektrafilm) and [Negs](https://github.com/noahhaasis/negs)
(`3rd_party/spektrafilm/profiles/*.json`, CC BY-SA 4.0) or from a user-supplied JSON file via `--print <file>`, along
with spektrafilm's Schott KG3 filter table for the TH-KG3 printer lamp. All spectral integration, matrix fitting,
grey-balance handling, ICC/CLF generation, and search logic are implemented in negicc.

## 5.1 What it models

![Flower fields printed on Kodak Portra Endura paper and on Kodak Vision 2383 print film](samples/print_materials.jpg)

*The same frame printed on Kodak Portra Endura paper (left) and Kodak Vision 2383 print film (right).*

The chain mirrors darkroom printing: a printer lamp shines through the negative onto three material layers, each layer
forms dye according to its characteristic curve, and the print is viewed under a reference illuminant.

```mermaid
flowchart TB
  neg[/"Negative's densities,<br/>measured from the scan"/]
  lamp["Printer lamp's light<br/>through the negative<br/>(in the 3D LUT)"]
  neg --> lamp
  lamp --> pd["What each paper layer sees:<br/>printing density<br/>(in the 3D LUT)"]
  paper[/"Paper data: sensitivities,<br/>curves, dyes"/] -.-> pd
  pd --> exp["Each layer's exposure<br/>(print exposure and balance in<br/>the curves; pre-flash in both)"]
  exp --> curves["Paper's characteristic curves<br/>(in the curves and the 3D LUT)"]
  paper -.-> curves
  curves --> dyes["Amounts of the three dyes<br/>(in the 3D LUT)"]
  dyes --> refl["Print's reflectance<br/>(transmittance for a print film)<br/>(in the 3D LUT)"]
  refl --> view["Viewing light and observer<br/>(in the 3D LUT)"]
  light[/"Viewing light"/] -.-> view
  view --> colour["Colour, relative to<br/>the paper's white<br/>(in the 3D LUT)"]
  colour --> out["Output picture<br/>(3×3 matrix, formula)"]
```

*Physical model from measured negative density to displayed print colour. Bracketed notes indicate where each step is
encoded in the generated ICC profile.*

![Portra Endura's layer sensitivities, characteristic curves and dye spectra](samples/print_paper_data.png)

*Kodak Professional Portra Endura input data from
[spektrafilm](https://github.com/andreavolpato/spektrafilm)'s `kodak_portra_endura.json` profile (CC BY-SA 4.0).*

### How it is computed

Rather than running spectral math per pixel, negicc compiles the chain into a profile shaped like a chart profile:
three 65536-entry float input curves and one `45³` 3D LUT for rendered conversions (the embedded ICC written on raw
exports without `-P` keeps 4096-entry `mft2` input curves for ICC v2 compatibility).

```mermaid
flowchart TB
  e(["E"]) -.-> scan
  scan["Input matrix<br/>3×3 matrix"] --> knee["Soft knee<br/>formula"]
  knee --> curves
  subgraph curves ["Input curves: table, 65536"]
    direction LR
    c1["Film density"] --> c2["Grey balance"] --> c3["Paper's curve"]
  end
  gb(["g, b"]) -.->|"Film density"| curves
  a(["A"]) -.->|"Grey balance"| curves
  curves --> table
  subgraph table ["Colour table: 3D LUT, 45³"]
    direction LR
    t1["Undo paper's curve,<br/>keep greys grey"] --> t2["Printing density"] --> t3["Dyes, spectrum,<br/>viewing light"] --> pw["Paper's white"]
  end
  table --> srgb["To linear sRGB<br/>3×3 matrix"]
  srgb --> out["Output curve<br/>formula"]
  classDef mat stroke-width:2px
  classDef tab stroke-width:2px,stroke-dasharray:7 4
  classDef lut stroke-width:5px
  classDef fx stroke-width:2px,stroke-dasharray:2 3
  class scan,srgb mat
  class c1,c2,c3 tab
  class t1,t2,t3,pw lut
  class knee,out fx
```

*The compiled print chain (borders match the overview legend). The steep S-shaped paper curve lives in the 65536-entry
float input tables; the smooth colour conversion lives in the fixed `45³` LUT.*

This split is fast and accurate: the `45³` table depends only on the film stock and material and is built once, while
trying a new print exposure `A` or balance `g`, `b` only changes the three 1D curves. Inside the curves, each channel's
density maps through the **grey balance curve** (5.2), subtracts `A`, scales by the bracket's `1 + tilt`, and passes
through the rescaled paper curve. Using one float knot per 16-bit negative code eliminates the chord-interpolation cast
and highlight stepping of a 4096-entry table at dense film codes (where `-log10` is steepest).

During print search (`intent_loss`, `A0` bisection, and the golden-section `A` line search) and `fit_print_curves`'s
`A` re-metering bisection, negicc does not rebuild `3 × 65536` tables on every candidate or bisection step: because the
built-in grey-balance and paper curves are monotone, `PrintContinuum::apply_trc_at` evaluates only the two bracketing
65536-grid knots per sample (using cached `atanh`/`log10` grid values), matching the full 65536-entry tables
bit-for-bit while avoiding repeated table builds and allocations. In `fit_print_curves`, the joint curve fit
(`PrintCellModel`) already evaluates the analytical curve directly per cell, and `PrintTrcEvaluator` precomputes an
`A`-independent prefix minimum once when white-light print curves are active so every `A`-bisection step also evaluates
only the grid samples' bracketing knots; full `3 × 65536` float tables are materialized only for outer preview/clip
passes and the final full-resolution render.

Code: `src/print/print_material.cc`, `src/print/print_icc.cc`.

## 5.2 Density, grey balance, and tilt

Density is `-log10` transmittance relative to unexposed film base. negicc distinguishes:

- **Light density:** what the scanner's own three channels measure.
- **Standard density** (Status M, RP 180, or APD): what a densitometer or printer sees.

Each profile set fits a 3×3 matrix from light density to film dye amounts (scanner-dependent) and 3×3 matrices from dye
amounts to each standard measure (scanner-independent), using the stock's datasheet dye spectra.

- **Grey balance curve:** on IT8-profiled stocks, fitted smoothly through the chart's 24 grey steps across all seven
  brackets (168 points), mapping each channel's light density to the APD of the neutral grey having that density.
- **Mid grey and tilt:** each bracket's 18 % grey step defines its mid grey in APD (`A_mid`). The slope of its grey
  steps against the overall grey balance curve is `1 + tilt`, capturing how a film's channel contrast drifts with
  exposure.

### Unprofiled stocks and synthesised grey-balance curves

When a film stock has no IT8 chart measurements—either one of the thirteen built-in spektrafilm colour negative profiles
under `3rd_party/spektrafilm/films/` (`--film_stock <id>`, `--list_profiles` lists them), a `-p <bundle>` whose
`bundle.json` carries a `film_model` without measured `grey_balance_curves`, an external spektrafilm-format colour
negative JSON passed to `--film_stock <file.json>`, or the no-JSON generic C-41 fallback `--film_stock c41`
(`generic_c41`)—negicc derives the print chain at runtime from the film's datasheet spectral model (`base`, three `dye`
spectra, `log_exposure`, and `neutral` characteristic curves):

1. **Synthesised density matrix:** combines the scanning light spectrum (donor bundle's RGB LEDs under `--light_source
   tri`, or D65 × linear Rec.2020 observer under `--light_source d65`, treating wavelengths past `measured_to_nm` as
   opaque) with the film's three dye spectra on a 27-point `(c, m, y)` grid, fitting `light_to_film` and a synthetic
   neutral-density `film_to_measure` scaled to match the neutral scale of SMPTE APD. Because this scale is derived from
   datasheet dye amounts rather than calibrated SMPTE APD, logs and sidecars mark it as `synthetic_neutral_density` and
   `-P statusm`, `-P rp180`, and `-P apd` density outputs are refused.
2. **Synthesised grey-balance curve:** traces the film's neutral exposure series through the same spectral integration
   to obtain light densities `D_L(e)` and synthetic print densities `A(e)` (with flat toes and shoulder rollovers
   removed), then resamples `D_L(A)` onto the standard `[-0.50, +4.50]` (step `0.01`, 501-point) grid with linear
   extrapolation from the end slopes so every channel is strictly increasing.
3. **Bracketless printing:** unprofiled stocks have no IT8 scene brackets (`targets` empty) and therefore print with
   zero tilt and a synthetic mid-grey anchor (`A_mid` evaluated at `log_exposure = 0`). Scene-only output (`--scene`,
   `--target`, `-E`, `--gain_g`, `--gain_b`, `--tone_stage on`) is refused.
4. **Donor camera/light bundle and film base:** an unprofiled stock borrows the scanning camera/light setup (crosstalk
   matrix, input space, LED spectrum, intent adapter) from the Portra 400 donor bundle for the selected light source
   (recorded in `profile.donor_bundle`). Its unexposed film-base colour is scaled from the donor's measured base by the
   integrated spectral transmittance ratio `T_film / T_donor` so white-light `ChannelBalance` and estimated-base
   conversions start close to the stock's actual orange mask.
5. **No-JSON fallback and curve fit:** when no datasheet JSON exists for a stock, `--film_stock c41` synthesises a
   generic C-41 baseline from the donor's spectral model. Under white light, `--fit_curves` (on by default) fits
   per-frame green and blue density slopes on top of the synthesised curves to absorb batch, lab, camera, or cross-stock
   mismatch; under narrow-band RGB LED, `--fit_curves` is white-light only and refused when forced on.

Code: `src/print/density.cc`, `src/print/grey_balance.cc`, `src/print/film_stock.cc`; measured matrices and curves live
in `bundle.json`.

## 5.3 Print materials and settings

Fifteen materials are built in: thirteen datasheet print profiles (six papers and two cinema print films, Kodak Vision
2383 and 2393, from spektrafilm; five cinema print films, Agfa Print CP30 and Fujifilm Eterna-CP 3513DI, 3514DI,
3521XD, and 3523XD, from Negs) and two SP-3000 looks (section 6). `--print <file>` loads any other spektrafilm-format
`stage: "printing"` JSON file.

From the material data, negicc computes:

- **Print matrix:** combines the paper layer sensitivities under the TH-KG3 printer lamp (3400 K blackbody through a
  Schott KG3 heat filter; falls back to 3200 K if unspecified) with the film's density matrices to map measured film
  density to paper **printing density**.
- **Aim exposure:** layer exposures that print an 18 % grey neutral against paper white, anchored at printing density
  `0.70` (each `+0.30` halves layer exposure).
- **Viewing light:** D50 for papers, Kinoton 75P projector for built-in print films (external files may also specify D55
  or D65).

Settings use `--print <material>,<key>=<value>,...`:

- Papers and print films accept `pre_flash` (`0` to `0.10`) and enlarger filters `filter_y`, `filter_m`, `filter_c`
  (`0` to `170` Kodak CC units).
- SP-3000 looks accept `pre_flash`, `saturation`, and `vividness` (section 6).

Code: `src/print/print_material.cc`, `src/print/sp3000_looks.cc`.

## 5.4 The print ICC and neutral greys

The print ICC is built on demand using negicc's own deterministic maths routines for reproducible LUT output. Paper
curves are rescaled to span the input domain monotonically so the `45³` table can invert them exactly regardless of `A`.

Because each paper layer has a different curve shape away from mid grey, raw prints drift in tint through shadows and
highlights. For every grey level, negicc solves for the channel values that print neutral at that lightness and smoothly
blends the correction into the `45³` table (full strength below chroma 5, fading to zero by chroma 20 so saturated
colours are not pushed into clipping). SP-3000 looks skip this step and preserve their own greys.

Table sampling matches direct chain evaluation closely (well under `1 ΔE₀₀` across chart patches).

## 5.5 Print exposure, curves, pre-flash, and filters

- **Exposure `A` and balance `g`, `b`:** increasing `A` requires a denser negative for mid grey (darker print). `g` and
  `b` are applied after the soft knee so film at the base never triggers knee compression. The input matrix holds `E = 1`.
- **White-light print curves:** on white light (including SP-3000 looks, unless `--fit_curves off`), the print fits its
  own green and blue slopes after the print search using the same neutral-head and intent-field formulation as 4.3,
  applied ahead of `g`, `b`, grey balance, `A`, and tilt. `A` is then re-metered to preserve median lightness. Failures
  fall back cleanly to the search result and record the reason.
- **Pre-flash** (`pre_flash=f`): adds uniform exposure equal to `f` times the mid-grey exposure before the image,
  lifting subtle highlights off paper white.
- **Enlarger filters** (`filter_y`, `filter_m`, `filter_c`): insert yellow, magenta, or cyan colour-head filters into
  the printer lamp before fitting the print matrix. Because densities are relative to the film base, filters do not
  shift grey balance; they change which wavelengths each layer integrates and tighten dye separation.

Code: `src/print/print_icc.cc`, `src/print/print_material.cc`.

## 5.6 The print search

Prints search directly through their own print profile (never through chart profiles), finding `A`, `g`, and `b`:

1. Fix scan exposure `E = 1` so film base sits at its standard level.
2. Meter initial `A` so the frame average prints at mid grey. The library's search can instead meter a frame that is
   the whole image (holder or rebate still in it) from a highlight-aware quantile seed over the inner crop, with the
   holder's samples and those at the film base's level left out, so that the holder does not pull `A` dark nor clear
   film light; `neg_process` does not turn this on for the print's search yet, so its prints meter the frame average
   on every frame.
3. Lock the lightness target from the intent-head prediction at that `A`.
4. Screen `g` and `b` at that `A`.
5. Iterate up to 16 steps: render, predict colours, and solve `A`, `g`, `b` until convergence. A solved move within
   the parameter tolerance ends the loop and is not taken, so the result is a step that was rendered and scored.
6. Keep the best-scoring step within `0.5 %` of the minimum combined black/white clipping.
7. On white light, fit green/blue print curves and re-meter `A` (5.5).
8. Apply the CLUT fit (4.4) if enabled (default on white light).

Because there is no bracket switching and paper curves roll off highlights naturally, prints use no tournament, clip
fallback, highlight pullback, shoulder, or tone stage. Scene-only overrides (`--target`, `-E`, `--gain_g`, `--gain_b`,
`--tone_stage on`) are refused with `--print`. `--brightness`, `--tint`, and `--warmth` solve directly on the print
profile; changing table settings (`saturation`, `vividness`, `pre_flash`, enlarger filters) triggers a fresh search.

Code: `src/search/print_search.cc`, `src/search/fit_curves.cc`.

## 5.7 Paper white

Print materials are displayed using ICC media-relative colorimetry: every colour is scaled so the paper or film base
maps to display white (matching human visual adaptation). Out-of-gamut saturated highlights may still clip a channel in
sRGB.

| Material | Light | Base `Y` | `L*` | `a*` | `b*` |
|---|---|---|---|---|---|
| Agfa Print CP30 (print film) | K75P | 0.802 | 91.8 | −0.35 | +3.44 |
| Fujifilm Crystal Archive Type II | D50 | 0.828 | 92.9 | +0.11 | +0.29 |
| Fujifilm Eterna-CP 3513DI (print film) | K75P | 0.802 | 91.8 | +0.26 | +5.65 |
| Fujifilm Eterna-CP 3514DI (print film) | K75P | 0.828 | 92.9 | +1.01 | +0.08 |
| Fujifilm Eterna-CP 3521XD (print film) | K75P | 0.813 | 92.3 | −0.57 | +5.95 |
| Fujifilm Eterna-CP 3523XD (print film) | K75P | 0.829 | 93.0 | +0.98 | +0.02 |
| Kodak Ektacolor Edge | D50 | 0.787 | 91.1 | +0.21 | +0.00 |
| Kodak Professional Endura Premier | D50 | 0.788 | 91.1 | +0.57 | −2.75 |
| Kodak Professional Portra Endura | D50 | 0.814 | 92.3 | +0.17 | +0.77 |
| Kodak Professional Supra Endura | D50 | 0.828 | 92.9 | +0.10 | +0.34 |
| Kodak Professional Ultra Endura | D50 | 0.623 | 83.1 | +0.60 | −4.11 |
| Kodak Vision 2383 (print film) | K75P | 0.869 | 94.7 | +0.16 | +5.88 |
| Kodak Vision Premier 2393 (print film) | K75P | 0.873 | 94.9 | −0.09 | +1.79 |

*Paper/film base values from the spektrafilm and Negs profile data (computed with the Portra 400 RGB-LED profile set).
Ultra Endura's dark base reflects the upstream profile data as published.*

## 5.8 Film base floor for prints

When a print uses an estimated (non-captured) film base that is darker than the frame's thinnest film (brightest
`0.5 %`), negicc raises the base uniformly—keeping its colour—so thin film does not push past the soft knee and crush
shadows. Pixels a stop or more (`>= 2x`) brighter than the estimated base cannot be film (bare light beside the strip
in a manual `--roi`, sprocket holes, or holder gaps); when a majority of the inner crop is film below that level,
those pixels are excluded from the floor and a warning is logged so bare light does not drag the print's base up and
darken `--scene`. A captured `--film_base` is used unchanged.

Code: `src/search/print_search.cc` (`print_floor_factor`).

## 5.9 Density files and CLFs

Density outputs (`-P statusm`, `rp180`, or `apd`) record density above the film base as 16-bit TIFF or 10-bit DPX
(Cineon for RP 180) without applying exposure, balance, curves, or tone:

```
code = offset + scale × factor × density        16-bit: 1520 + 8000 × ...    10-bit: 95 + 500 × ...
```

`factor` is `1.00`, `0.92`, `0.95` (R, G, B) for APD/ADX and `1` otherwise. Light densities above `4.0` are clamped; 10-bit
DPX saturates earlier. The suggested balance recorded in metadata comes from the curve fit on white light without
`--print`, and from the Auto search otherwise.

With `--print`, negicc writes `<output>.clf` reproducing the print chain (grey balance and tilt, optional fitted curves,
neutral-greys LUT unless SP-3000, print matrix, paper curves, and colour 3D LUT with CLUT fit) for OpenColorIO hosts.
Adding a constant to the frame matrix's three offsets shifts print exposure (`0.30` ≈ 1 stop; positive is lighter).
CLFs match direct prints closely everywhere except film thinner than the base, where direct prints apply the soft knee
and density files retain negative density down to their floor code. CLFs derived from spektrafilm profiles carry the
required CC BY-SA 4.0 notice for their derived tables.

Code: `src/output/image_writer.cc`, `src/print/print_clf.cc`.

## 5.10 White-light scans

![A colour negative scanned with a camera under white light, as the scene and through four prints](samples/camera_scan_prints.jpg)

*A white-light scan converted to the scene, Kodak Portra Endura, Kodak Vision 2383, `sp3000_nega_standard`, and
`sp3000_nega_soft`. Negative scan by jjbraun on discuss.pixls.us
(["Negadoctor color negative"](https://discuss.pixls.us/t/43472), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).*

White-light prints and density files follow the same chain as RGB-LED scans, except linear Rec.2020 stands in for the
CIE observer under D65 when fitting the light-to-dye matrix (since white lamps and cameras are not measured spectrally).
There is no crosstalk matrix; curve and CLUT fits run by default.

**Limitation:** accuracy is bounded by the camera's colour matrix, so scans from different cameras or lamps can diverge
slightly from narrow-band RGB-LED readings.

## 5.11 Spectral data notes

- The print matrix is `paper_dye_to_pd × inv(film_to_measure)`. Any chart-based Status M calibration is undone in the
  print matrix so it affects only Status M output.
- Film spectral data stops at `400–405 nm` (blue) and `680–700 nm` (red). Below the short end values hold constant;
  above the long end film is treated as opaque, which omits part of a paper's far-red sensitivity.

# 6. The SP-3000 looks

![A frame through the two looks that mimic the SP-3000 look, plain and with settings](samples/sp3000_looks.jpg)

*Left to right: `sp3000_nega_standard`, `sp3000_nega_soft`, and each with `saturation=4,vividness=20`.*

`sp3000_nega_standard` and `sp3000_nega_soft` are built-in print materials that use the same print ICC, search, and
output paths as paper profiles, replacing the spectral paper model with five look stages. (Product names belong to their
respective trademark owners; negicc is not affiliated with or endorsed by them.)

Under RGB LED, a look reads each channel's density directly. Under white light, it reads Portra Endura printing density
(scaled to keep greys neutral) to handle broad-band dye mixing.

## 6.1 Look stages

Each node of the look's `45³` table is generated through five stages:

1. **Tone curve** (per channel): maps printing density to tone `T` (`0–991`). `pre_flash` acts here.
2. **Saturation:** a 3×3 matrix scaling each tone away from or toward the three-channel mean.
3. **Colour table:** maps the three tones to output codes (`0–1020`). `vividness` blends between two look tables (start
   and target) instead.
4. **Output stage:** a shared 3D LUT converting output codes to sRGB codes (`0–255`).
5. **To XYZ:** decodes sRGB to XYZ D50.

```mermaid
flowchart TB
  subgraph fill ["Inside the look's table"]
    direction LR
    tn["Tone per channel<br/>per-channel table, 45"] --> sat["Saturation<br/>3×3 matrix"]
    sat --> col["Colour table or vividness blend<br/>3D LUT, 45³"]
    col --> os["Output stage to sRGB codes<br/>3D LUT, 45³"]
    os --> xyz["To XYZ D50<br/>formula, 3×3 matrix"]
  end
  subgraph run ["At conversion"]
    direction LR
    in["Input matrix, knee<br/>3×3 matrix, formula"] --> pc["Print curves<br/>per-channel table, 65536"]
    pc --> pt["Print table<br/>3D LUT, 45³"]
    pt --> out["Output<br/>3×3 matrix, formula"]
  end
  fill -.->|"fills print table"| run
  classDef mat stroke-width:2px
  classDef tab stroke-width:2px,stroke-dasharray:7 4
  classDef lut stroke-width:5px
  classDef fx stroke-width:2px,stroke-dasharray:2 3
  class sat mat
  class pc,tn tab
  class pt,col,os lut
  class xyz fx
```

*Top: the stages that fill the look's own table, which the print table is computed through. None of the top stages runs on
a pixel. Bottom: a look at conversion, the same as a paper.*

The stored table encodes the look at zero settings; non-zero settings add the delta between stages 2–5 at the requested
settings and at zero (saturation `-9` replaces it directly). The paper neutral-greys correction (5.4) is skipped so the
look retains its own grey tone; on white light, curve and CLUT fits still run by default unless disabled with
`--fit_curves off --fit_clut off`.

## 6.2 Saturation and vividness

- **Saturation** (`-9` to `9`, default `0`): moves tones away from or toward their mean by `6 %` per step for `-8` to
  `9`. Saturation `-9` sets all three channels to the mean (monochrome); `g` and `b` are then held fixed during search
  and by `--tint`/`--warmth`.
- **Vividness** (`-50` to `50`, default `0`): blends the start table toward the vivid target table at `0.05` per step
  above `0` and `0.025` per step below (`0` uses the look's own colour table; `20` equals the target table).
- **Pre-flash** (`0` to `0.10`): same highlight-softening pre-exposure as papers (5.5).

## 6.3 Standard vs soft

Both looks share their density axis and output stage but differ in their tone curves, tones, and colour tables. Relative
to standard, `sp3000_nega_soft` lowers mid-grey contrast, lifts black levels slightly, and softens chroma (driven mostly
by the colour tables). Search, knobs, and outputs behave like paper profiles.

Code: `src/print/sp3000_looks.cc` (`build_look`); file layout in `profiles/sp3000_looks/README.md`.

# 7. The virtual negative

![A photograph as its camera rendered it, and printed by negicc from three virtual negatives and on two print materials](samples/virtual_negative.jpg)

*Left to right: camera JPEG; Portra 400, Portra 160, and Ektar 100 on Kodak Portra Endura; Portra 400 on Kodak Vision
2383. Source and licence are in the [README](README.md#a-photograph-on-a-virtual-negative).*

`--material virtual` is negicc's own design and implementation for rendering a digital camera RAW onto a simulated film
negative and printing it through section 5. It uses the stock's `film_model.layer_response` data table (derived from
spektrafilm's datasheet film layer sensitivities and DIR-coupler matrix) together with negicc's own measured grey-scale
curves from the profile set, producing film RGB in the exact units a scan delivers after the front end (base at `n0`).
No neural search runs: film exposure comes from the camera, and print exposure comes directly from the film's mid grey.

```mermaid
flowchart TB
  raw[/"Camera RAW of a scene"/] --> dec["LibRaw: linear ROMM RGB,<br/>camera white balance,<br/>cut at the sensor's clip"]
  raw --> jpg["The camera's own JPEG<br/>inside the RAW"]
  jpg --> anchor["Camera's anchor: the raw level<br/>the camera shows as mid grey"]
  dec --> anchor
  dec --> exp["Scene scaled so the anchor<br/>is the film's mid grey<br/>(--film_exposure moves it)"]
  anchor --> exp
  exp --> layers["Each layer's exposure,<br/>by the colour's chromaticity"]
  bundle[/"Profile bundle: layer response,<br/>measured grey scale,<br/>light matrix"/] -.-> layers
  layers --> dye["Dye of each layer:<br/>the measured grey scale's curves,<br/>with the inter-layer effect"]
  bundle -.-> dye
  dye --> film["Film RGB, as a scan reads it<br/>(base at n0)"]
  film --> print["The print (section 5):<br/>gains 1, A puts the film's<br/>mid grey at L* 50"]
  print --> out["Output picture"]
```

## 7.1 Scene decode and camera anchor

LibRaw decodes the camera RAW to linear ROMM RGB (ISO 22028-2) using as-shot white balance and the camera matrix, clipped at
sensor white (`1.0`). Because a digital RAW has no film base, exposure is anchored using the **camera's anchor**: the raw
level the camera itself rendered as mid grey (`L*` 50), estimated by matching luminance quantiles of the inner RAW
against the embedded JPEG. (If no usable JPEG exists, a fixed fallback offset is used with a warning.)

`--film_exposure` shifts exposure onto the film curves in stops; print exposure compensates so mid grey remains at `L*`
50.

## 7.2 Film exposure and dye formation

1. **Layer exposures:** each pixel is adapted from D50 to the film's reference illuminant (D55, CAT16) and looked up
   bilinearly in the profile set's 49×49 chromaticity table (`film_model.layer_response`, derived from spektrafilm's
   stock sensitivities), normalised so mid-grey neutral gives `1` in every layer.
2. **Characteristic curves (measured grey scale):** rather than using the datasheet's neutral curves—which differ from
   the profiled film—negicc maps the profile set's measured grey balance curves (5.2) as dye amounts along the model's
   red-channel exposure axis. Scene neutrals therefore match what negicc's print chain defines as grey at every
   exposure, printing neutral with gains at `1`.
3. **Inter-layer effect:** applies the 3×3 DIR-coupler matrix from dye amounts to log-exposure inhibition, without
   spatial diffusion. The base curves are pre-compensated so greys remain unchanged while saturated colours separate.
4. **Film RGB:** converts dye amounts to light densities above the base via the inverse of `light_to_film` (5.2) and
   outputs `n0 · 10^(−D)`.

## 7.3 Printing

The virtual negative passes directly into section 5 on `--print`'s material (default `kodak_portra_endura`) with gains
fixed at `1` and print exposure `A` solved by bisection so mid grey renders at `L*` 50 under media-relative paper white.
As with all prints, no tone stage or highlight shoulder runs.

## 7.4 Scope and limitations

- Grain, halation, glare, and spatial coupler diffusion are not modelled.
- Available for stocks whose RGB-LED profile sets include `layer_response`: `portra400`, `portra160`, and `ektar100`.
- Accepts a single camera RAW (not DNG/TIFF/JPEG) and writes `-P srgb`, `clay`, `large`, or `srgb-g10` with its own sidecar
  schema (`negicc.neg_process.virtual/1`). Scan-specific options, `--brightness`, `--tint`, `--warmth`, and `--skin` are
  not supported.

Code: `src/input/virtual_negative.h`, `src/input/camera_anchor.h`, `src/input/raw_input.cc` (`load_scene_raw`),
`src/input/rgb_input.cc` (`jpeg_inner_luminance`), `src/print/print_icc.cc` (`print_a_showing`), `src/cli/pipeline.cc`
(`run_virtual`), `src/profiles/profile_bundle.cc`.

# 8. Limits and dependencies

## Limits

- **Profile sets are batch-specific.** Brackets, mid greys, and tilts reflect the film batch, development, and scan setup
  used to profile them; other labs or batches can differ.
- **Models vs physical measurements.** Density matrices and spektrafilm print profiles are built from datasheet spectra
  rather than densitometer or physical print comparisons. The virtual negative likewise combines spektrafilm's spectral
  sensitivity data with negicc's measured grey-scale curves and has not been validated against film exposed in-camera.
- **Estimated film base.** Without a captured `--film_base` (or rebate), base tint carries into print shadows.
- **Missing `--roi`.** Searching the full scan or default crop includes any bare light visible inside it.
- **Grey drift and mid-grey convention.** Tilt removes the film batch's grey drift; mid grey sits at APD `0.70` (versus
  `0.75` in Cineon). Both are design choices.
- **Initial skin model.** Inspect masks with `mask_out` on important images and refine with `mask_in` when needed (4.6).
- **Reproducibility.** Runs are byte-reproducible on the same build, hardware, and inference backend; rounding can differ
  across compilers, CPUs/GPUs, or ONNX Runtime builds.

## Dependencies

| Component | Source | Location | Changes when |
|---|---|---|---|
| Flat field | Empty-gate capture | `--flat` file | Scanner optics change |
| Crosstalk correction | Three bare-LED captures | `bundle.json` | Camera or LED light changes |
| Film base | Base capture, rebate, or thinnest film | Sidecar JSON | Each roll |
| Chart profiles | Seven IT8 bracket captures | `bundle.json`, `Target_*.icc` | Film is re-profiled |
| Grey balance, mid greys, tilts | Chart grey steps | `bundle.json` | Film is re-profiled |
| Density matrices | Light spectra and film dyes | `bundle.json` | Light or stock changes |
| Film model & layer response (7.2) | spektrafilm film profile data (CC BY-SA 4.0) | `bundle.json` (`film_model`) | Stock changes |
| Print material data & KG3 filter | spektrafilm and Negs data files (CC BY-SA 4.0 / GPL-3.0) | `3rd_party/spektrafilm/` | Materials change |
| Print ICC / CLF | Profile set + print material + negicc engine | Computed on demand | Either changes |
| Bracket, `E`, `g`, `b`, `A` | Current frame | Sidecar JSON, CLF | Each frame |
| Intent, neutral, tone, and skin heads | Trained networks | `models/` | Models are retrained |

Chart measurements enter a print only through the grey balance curve, mid greys, and tilts. Adding a print material
requires only a profile data file; no film profile set needs to be rebuilt.
