# Design

This document describes how `neg_process` turns a camera scan of a colour negative into a picture or a print. It follows
the data in the order it flows, from the scan to the written file. Most sections end with a "Code:" line that names the
source files. A longer write-up of the method is in this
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

*A Kodak Ektar 100 negative as the camera recorded it under the RGB LED light (left), and the picture negicc made from
it (right).*

`neg_process` reads one scan of a negative (a camera RAW, a TIFF, a JPEG or a linear DNG, or three separate R, G and B
captures under an RGB LED) and writes one of three things:

- **a print** (`-P srgb`, `prophoto`, `srgb-g10` / `srgb-linear` or an ICC profile): the negative as it would look
  printed on a paper, a print film or a built-in SP-3000 look; Kodak Portra Endura (`kodak_portra_endura`) unless
  `--print <material>` names another;
- **a picture of the scene** (`--scene` with the same outputs; omitting `-P` writes the corrected camera-linear RGB with
  the film profile embedded): the negative inverted through a film profile. Its exposure is that of the default
  print's search on the same frame, and the scene's own search finds its balance there (4.2). A profile that
  cannot print (a single ICC profile, a bundle without grey balance curves) writes the scene, with a warning;
- **a density file** (`-P statusm`, `rp180` or `apd`): the negative's density in a standard measure. With `--print`, a
  CLF file beside it renders the density file as that print in other programs; without it there is no print.

The scan is made under one of two lights. The **RGB LED light** (`--light_source tri`, "TriLED") has three narrow bands,
red, green and blue, and the camera's raw channels are used as they are. The **white light** (`--light_source d65`) is
broad-band, and the scan is decoded through the camera's colour matrix.

Each film stock has a **profile set** (a "bundle") for each light, in `profiles/<Stock>-<Camera>-<Light>/`. It holds
seven chart profiles, one for each exposure of a photographed chart, the chart measurements, and the curves the print
emulation needs.

Every pixel is converted once, by one chain of per-pixel steps. Everything else in the program is a search that decides
the numbers this chain uses. The searches work on small previews (the tone stage's clip check and the shadow-alternative
check sample one pixel in sixteen of the full-resolution frame) and never touch the output's pixels.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 15, "rankSpacing": 35, "padding": 6}}}%%
flowchart TB
  subgraph front ["Shared front"]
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
    m1["Exposure, balance<br/>3×3 matrix"] --> k1["Soft knee<br/>formula"]
    k1 --> c1["Input curves<br/>per-channel table, 4096"]
    c1 --> t1["Colour table<br/>3D LUT, 45³"]
    t1 --> s1["To linear sRGB<br/>3×3 matrix"]
    s1 --> sh["Shoulder<br/>formula, per channel<br/>sRGB, ProPhoto"]
    sh --> tone["Tone curve<br/>one table, 8193<br/>sRGB, ProPhoto"]
    tone --> o1["Output curve<br/>formula"]
    o1 --> f1[("Picture")]
  end
  subgraph print ["Print"]
    m2["Input matrix (E = 1)<br/>3×3 matrix"] --> k2["Soft knee<br/>formula"]
    k2 --> c2["Print curves<br/>per-channel table, 4096"]
    c2 --> t2["Print table<br/>3D LUT, 45³"]
    t2 --> s2["To linear sRGB<br/>3×3 matrix"]
    s2 --> o2["Output curve<br/>formula"]
    o2 --> f2[("Print")]
  end
  subgraph density ["Density file"]
    ld["Light density<br/>formula"] --> dm["Measure<br/>3×3 matrix"]
    dm --> code["Code values<br/>formula"]
    code --> f3[("File")]
    code -.-> clf[("CLF")]
  end
  base --> m1
  base --> m2
  base --> ld
  auto(["Auto<br/>search"]) -.->|"E, g, b"| m1
  auto -.->|"bracket"| c1
  auto -.->|"bracket"| t1
  fit(["Curve fit<br/>white light only"]) -.->|"E, g, b"| m1
  fit -.->|"curves"| c1
  cm(["CLUT fit<br/>white light by default"]) -.->|"a*, b*"| t1
  cm -.->|"a*, b*"| t2
  ts(["Tone stage<br/>sRGB, ProPhoto"]) -.-> tone
  ps(["Print's<br/>search"]) -.->|"A, g, b"| c2
  ps -.-> clf
  classDef mat stroke-width:2px
  classDef tab stroke-width:2px,stroke-dasharray:7 4
  classDef lut stroke-width:5px
  classDef fx stroke-width:2px,stroke-dasharray:2 3
  class xt,cam,base,m1,s1,m2,s2,dm mat
  class c1,c2,tone tab
  class t1,t2 lut
  class deb,wb,wg,k1,sh,o1,k2,o2,ld,code fx
```

*The program from the scan to the written file, with each step's encoding. Solid arrows carry pixels; dotted arrows
carry the numbers the searches (rounded nodes) decide (and mark the CLF written beside a density file); the curve fit
moves `E`, `g` and `b` as well as the green and blue input curves, the CLUT fit moves the colours in the picture's
colour look-up table (a CLUT) toward the predicted ones, and the shoulder's roll-off is measured at the final settings. Cylinders are the files written. The output curve shown is the sRGB one (below for other outputs).*

| Encoding | Border | What it is |
|---|---|---|
| 3×3 matrix | solid | Each output channel a weighted sum of the three input channels. |
| gain grid | thin solid | A coarse per-channel grid of flat-field gains, bilinearly interpolated at each sensor position. |
| per-channel table | dashed | A 1D curve for each channel, looked up with interpolation; its size given. |
| one table | dashed | The tone curve: one 1D table of 8193 entries looked up on the pixel's luminance (by its square root), with the colour difference added back by a formula. |
| 3D LUT | thick | A cube of colours indexed by all three channels at once, interpolated. |
| formula / gain per channel | dotted | Computed per pixel from a closed-form expression or per-channel multiplier. |

A chart profile's sizes (4096 entries per curve, 45 nodes a side) are read from the profile file; all the shipped
profiles hold these. A print profile's are constants of the code, the same numbers. On a CUDA build with a GPU, the
search's preview and clip passes run on the GPU; the full-resolution debayer or pixel-shift merge (bit-exact with the
CPU) and conversion (to within one 16-bit code) also run on the GPU for Sony RGGB RGB-LED scans written as sRGB, linear
sRGB or ProPhoto. White-light scans, LibRaw `-q` or other-camera RAWs, TIFF/JPEG/DNG/three-capture inputs, density
files, omitted-`-P` outputs and custom ICC outputs convert on the CPU.

**What each light adds.** The flat field (a coarse grid of gains, interpolated at each pixel) runs on both lights at
different places, and every step after the film base scaling runs on both lights, except where a box's last line says
otherwise ("RGB LED only", "white light only", or the output spaces it runs for). Under the RGB LED the crosstalk
correction, the film base scaling and the exposure and balance are multiplied into one 3×3 matrix.

| RGB LED only | White light only |
|---|---|
| Grain-aware debayer, or the pixel-shift merge (formula; 2.1) | Daylight white balance, then film base balance, on the mosaic around the flat field (gain per channel; 2.1, 2.3) |
| Crosstalk correction (3×3 matrix, merged; 2.4) | LibRaw's demosaic with the camera's colour matrix (3×3 matrix; 2.1) |
| | The curve fit: `E`, `g`, `b` and the slopes of the green and blue input curves (reshapes the per-channel table; 4.3) |
| | A density file's suggested balance comes from the curve fit, without `--print` (5.9) |
| | A print fits its own green and blue curves (inside the per-channel table; 5.5) |
| | The CLUT fit, by default: a print's or a scene picture's colours moved toward the intent field (inside the 3D LUT; 4.4) |
| | An SP-3000 look reads the Portra Endura paper's printing density (inside the 3D LUT on a picture, or the frame matrix in a CLF; 6) |

The scene picture's other outputs (`--scene`): `-P prophoto` keeps linear sRGB values below 0 (skipping the lower sRGB
clamp while keeping the upper clamp at 1 after the shoulder), applies a 3×3 matrix to linear ProPhoto and encodes with a
power curve (`gamma` 1.8008); `-P srgb-g10` (or `srgb-linear`) writes linear sRGB with no shoulder, tone curve or output
curve; an ICC output goes from the colour table's PCS colour through Little-CMS, with no curve fit (on a fresh run),
shoulder or tone curve; omitting `-P` writes corrected RGB after the soft knee with the profile embedded.

| Output | Encodings a pixel passes through, in order (RGB LED) |
|---|---|
| Scene picture (`--scene -P srgb`) | formula (debayer) → gain grid → 3×3 matrix → formula (knee) → per-channel table (4096) → 3D LUT (45³) → 3×3 matrix → formula (shoulder, per channel) → one table (8193) with a formula → formula (sRGB curve) |
| Print (`-P srgb`) | formula (debayer) → gain grid → 3×3 matrix → formula (knee) → per-channel table (4096) → 3D LUT (45³) → 3×3 matrix → formula (sRGB curve) |
| Density file | formula (debayer) → gain grid → 3×3 matrix → formula (log) → 3×3 matrix → formula (code) |
| Its CLF | 3×3 matrix → per-channel table (4096) → formula (range) → 3D LUT (45³, neutral greys) → 3×3 matrix → 3×3 matrix → formula (range) → per-channel table (4096) → 3×3 matrix (scale) → 3D LUT (45³) → formula (sRGB curve) |

Under white light, the first three rows (for a RAW) start instead with: gain per channel (white balance) → gain grid (on
the mosaic) → gain per channel (film base) → the demosaic with the camera's 3×3 matrix → the merged 3×3 matrix
(replacing the first three steps). In the CLF, three of the four matrices carry offsets (the scale matrix before the
colour 3D LUT does not); the first four nodes (light density, grey balance, range, neutral greys) are written only when
the print's own search ran, and both the range and the neutral-greys LUT are left out on an SP-3000 look.

A density file's suggested balance is the curve fit's on white light without `--print`, the Auto search's otherwise.

**Symbols used throughout.** `E` is the exposure, a gain on all three channels; `g` and `b` are the green and blue gains
against red, the colour balance. A **bracket** is one capture of the chart at one exposure, and the profile made from it
(`Target 1` to `Target 7`). **PCS** is the colour space ICC profiles connect through: CIE XYZ relative to D50.

**APD** (Academy Printing Density) is the density measure the print emulation works in. `A` is the print's exposure: the
density of the film's grey that prints as the print's mid grey.

# 2. From the scan to film RGB

These steps run for every output, and they were used to build the profiles too. They turn raw sensor values into three
channels that are proportional to how much light the film lets through, scaled so that unexposed film always reads the
same level.

## 2.1 Reading the scan

Two images are made from a scan. A **half-size image** feeds the searches and the film base detection: under the RGB LED
on a Bayer mosaic it is read straight from the sensor, one pixel per 2×2 group of sensor cells (red, the mean of the two
greens, blue), with no demosaicing (on X-Trans it averages the colours present in each 2×2 group and interpolates
missing red or blue from horizontal neighbours). Under white light the half-size image is decoded through the camera
matrix to linear Rec.2020; for a TIFF, JPEG, linear DNG or three-capture TIFFs it is a 2×2 block average. A
**full-resolution image** is what the output is converted from.

Under the RGB LED, a single Sony RGGB RAW is demosaiced by negicc's grain-aware debayer. The three dye layers of the
film are seen almost separately under narrow bands, and film grain is independent in each layer, so the edges an
ordinary demosaic follows are mostly grain.

The debayer therefore interpolates red and blue as ratios to green, weights the green estimates gently so that grain
barely steers them, and falls back to plain interpolation near white. A set of four Sony A7R IV pixel-shift captures is
merged instead (refusing `-q 0` or higher), and other cameras' RAWs go through LibRaw (defaulting to AHD, `-q 3`).
With `-q 0` or higher, LibRaw demosaics at that quality on either light (`0` is bilinear, `3` is AHD, `4` is DCB, `12` is AAHD).

An X-Trans RAW is demosaiced by LibRaw's X-Trans interpolation with its tiles put in order, on either light and for a
scene's RAW (section 7). The interpolation works in overlapping tiles, and each tile reads from the picture what the
tiles before it have written there. LibRaw's own runs the rows of tiles at once, so the order of the tiles changes from
run to run, and with it some pixels along the tiles' borders: some hundreds of a 26 MP frame between two runs. The
build compiles the interpolation from a patched copy (`3rd_party/patches/libraw_xtrans_tile_order.patch`; the
submodule is unchanged) in which each tile waits for the neighbours it reads from: the picture is the one a single
thread gives, on every run and at every thread count, and the tiles that share no pixels run together. A 40 MP X-Trans
RAW on 4 cores takes 5.1 s to interpolate, against 17.9 s on one thread. It is still the slowest demosaic: LibRaw's AHD
on a Bayer RAW of 24 MP takes 0.5 s on the same machine.

**The demosaic against a pixel-shift capture.** Single-shot RGB-LED scans on a Sony RGGB sensor, each compared with a
4-shot pixel-shift capture of the same frame:

| Algorithm | Raw MAE ↓ | Positive PSNR (dB) ↑ | Positive ΔE₀₀ mean / p95 ↓ | R−G zipper ↓ |
| :--- | :---: | :---: | :---: | :---: |
| 4-shot pixel shift (ground truth) | 0.00 | ∞ | 0.00 / 0.00 | 142.4 |
| **Grain-aware colour-ratio** (RGB-LED default) | **80.81** | **40.38** | **1.69 / 6.86** | 56.5 |
| LibRaw DCB (`-q 4`) | 79.60 | 39.85 | 1.76 / 7.21 | 71.7 |
| LibRaw VNG (`-q 1`) | 80.19 | 39.96 | 1.75 / 7.12 | 58.6 |
| PPG / AHD (`-q 2` / `-q 3`) | 80.61 | 40.03 | 1.73 / 6.97 | 55.3 (grain maze) |
| Bilinear (`-q 0`) | 89.15 | 39.16 | 1.90 / 7.87 | 115.0 |

Raw MAE is in 14-bit units; PSNR and ΔE₀₀ are measured on the inverted positive. The grain-aware debayer is about 1.2 dB
better than bilinear and 0.5 dB better than DCB.

![Crops of a Portra 160 scan through each demosaic, with the difference from the pixel-shift capture](samples/demosaic_comparison.png)

*Two crops of a Kodak Portra 160 645 scan through each demosaic, at 4× pixel zoom. Each inset shows the difference from
the 4-shot ground truth, magnified 6×.*

Under the **white light**, LibRaw decodes a RAW (defaulting to AHD, `-q 3`) or a linear DNG (`d65` only) to linear
Rec.2020 through the camera's colour matrix, after the channels have been balanced so that this scan's film base matches
the profile's (2.3). A TIFF or JPEG is converted to linear Rec.2020 through its embedded profile, or taken as sRGB
(8-bit) or linear Rec.2020 (16-bit) without one; a TIFF whose Adobe Camera Raw XMP metadata indicates a baked-in
non-linear tone curve triggers a warning.

Under the **RGB LED**, a 16-bit untagged TIFF is also accepted as linear camera RGB, and **three separate files** (RAWs,
DNGs or 16-bit untagged TIFFs), one captured under each of the red, green and blue lights, can be given (refused on
white light); each gives one channel, scaled to the first capture's exposure when shutter and ISO are recorded.

Code: `src/input/raw_input.cc`, `src/input/rgb_input.cc`, `src/preprocess/debayer.h`.

## 2.2 Flat field

The light and the lens are brighter in the middle than at the edges. The flat field, measured on the empty gate
(`--flat`, for a single CFA RAW or a 4-shot pixel-shift capture; refused on linear DNG, TIFF, JPEG and three-capture
inputs), removes it. It is a coarse grid of gains for each channel, normalised to 1 at the centre by the flat-field
measurement. Each pixel is divided by the gain at its position on the sensor, so a crop or a rotation does not change
which gain it takes. For example, a corner pixel whose gain is 0.8 reads 25 % higher.

Where it acts depends on the decode:

- **RGB LED, default debayer or pixel shift:** on each three-channel pixel as the debayer writes it, after the demosaic.
  The half-size image divides as it samples.
- **RGB LED through LibRaw** (`-q 0` or more, another camera): on the mosaic, before the demosaic. When the sensor
  dimensions are even, the half-size image for the film base is read before the flat and divided as it is read, so its
  clip test sees the recorded levels; otherwise the flat divides the mosaic first.
- **White light:** on the mosaic, after the daylight white balance and before the film base balance and the demosaic.

Code: `src/preprocess/flat_field.h` (`flat_divide`), `src/input/raw_input.cc` (`prepare_white_light_mosaic`,
`analyse_and_flat`).

**Measured from a RAW of the empty gate.** `--flat` takes a `.npz` from the companion application, or a RAW of the
empty gate, which is measured as that application measures its flat-field frames: the black-subtracted mosaic in
32-pixel half-size blocks, each channel's mean between its 10th and 90th percentiles. A block is open when its median
green is above a tenth of the 16th-brightest block (valid even for a gate under 1% of the sensor): an opaque carrier
mask lies far below that, and a lens's vignetting (under 3.3 stops) above it. A rough gate is the longest run of
columns holding at least half the median open-block count of non-empty columns (so a narrow gate survives a border
light leak), then of rows within them. Each edge is then refined from the middle half of the cross-axis: an opaque
mask edge moves to the steepest rise (the 50% penumbra crossing), and a sensor edge rising faster than 6 stops per
half-axis flags a defocused holder or carrier penumbra. Blocks within 96 half-size pixels of a detected mask or
penumbra edge (and any leading block still rising faster than 3.5 stops per half-axis) are not measured: they take the
nearest measured block carried along a quadratic surface fitted to the measured blocks' log gains (at most a stop), so
the falloff and the cast go on to the frame's edge. The grid is smoothed by one block and normalised at the centre (or
at the measured interior's centre when an off-centre gate leaves the sensor centre outside it). An image that clips, is
too dark, shows no gate, or departs from its smoothed grid by over 3% at the 99th percentile (a picture, not the empty
gate) is refused.

Code: `src/preprocess/flat_field.cc` (`measure_flat_field`), `src/input/raw_input.cc` (`read_flat_field`).

## 2.3 Film base removal

The film base is the orange mask of unexposed film. Dividing every pixel by the base turns each channel into a
transmittance relative to bare film. A profile and a scan then agree whatever the mask's colour and whatever exposure
the scan was made at.

negicc takes the base from the first of these sources that is available:

1. **A capture of unexposed film** (`--film_base <file>[:x,y,w,h]`), from the same roll (for a single CFA RAW or a
   4-shot pixel-shift capture). It is read over a given region, or over the brightest group of smooth tiles of the
   base's colour, and scaled by the ratio of the two exposures (shutter time × ISO). This is the most reliable source,
   and the one to use when the others warn.
2. **The rebate**, the unexposed strip beside the frame, which the frame detector finds on a single CFA RAW, a 4-shot
   pixel-shift capture or a linear DNG. It is refused when thinner film elsewhere in the scan is more than half a stop
   brighter than it, or (under the RGB LED) when the sensor clipped it, because clipped film reads the clip rather than
   the base.
3. **The thinnest film in the scan**: the brightest 0.5 % of the film, with bare light and the film holder masked out.
   Under the RGB LED, bare light is recognised by clipping in all three channels and by its shape (it touches the
   border, or is the size of a sprocket hole). Under white light it is recognised by colour: film never lets through
   more blue than its base does, so a part bluer than the orange film is light.
4. **The base stored in the profile set**, scaled by exposure.

Each channel is then multiplied so that the base reads 55000 out of 65535, which is 0.839 on a scale of 0 to 1. For
example, a base read at (30000, 22000, 11000) gets the factors (1.83, 2.5, 5.0).

Under white light (for RAWs and linear DNGs), the base is also used earlier, before the camera's colour matrix mixes the
channels. Each camera channel is given a gain (normalised so the largest is 1) that makes this scan's base the colour of
the profile's base. A lamp warmer or cooler than the profile's then does not push dense areas below zero when the matrix
mixes the channels.

The sidecar (the JSON file written beside the output) records the base and where it came from, and a later run on the
same inputs can reuse a recorded capture.

Code: `src/preprocess/film_base.cc`, `src/preprocess/frame_detector.cc`, `src/cli/pipeline.cc`,
`src/profiles/profile_bundle.cc`.

## 2.4 Crosstalk correction

Each camera pixel sees all three LEDs, not only its own: the green pixel, for example, takes in nearly half as much of
the blue LED as the blue pixel does. The crosstalk correction is a 3×3 matrix that undoes this mixing. It is measured
with three captures of the bare light, one LED at a time: the camera's response to each LED gives one column, and the
correction is the inverse of that matrix.

White light has no separate LEDs to unmix, so there is no crosstalk correction there (and passing `-r`, `-g` or `-b` is
refused). Three separate R, G and B captures under an RGB LED also have no crosstalk between lights, so they default to
the identity matrix.

The matrix holds for the camera it was measured on. The profile set lists the camera models it holds for; a scan from
another stated camera model is converted without it, and the conversion says so (a scan that states no camera model,
such as an untagged 16-bit TIFF under `--light_source tri`, still uses the profile set's matrix).

**Giving your own rows.** `-r`, `-g` and `-b` replace the three rows of the matrix (which must remain invertible). They
must be in the units of the profile set's own matrix, because the set stores its film base as read through that matrix
and the bracket enclosure compares the scan's base with the stored one. Rows of another overall scale shift the
bracket's exposure window and centre anchor by log2 of the scale in stops (rows twice as large shift them by one stop),
which can pull or bound the automatic exposure accordingly.

**Measured, not computed.** The measured matrix is of this camera and this light and needs no spectral data of the
camera. A matrix computed from the camera's published response curves and the LEDs' spectra agrees within 8 % on four of
the six cross terms; the red pixel's two terms differ more.

![Crosstalk terms, measured against computed](samples/crosstalk_measured_vs_computed.png)

*The six cross terms of the crosstalk matrix, measured on the light against computed from published spectra.*

Code: `src/profiles/profile_bundle.cc`, `src/profiles/profile_bundle.h`.

## 2.5 The input matrix and the soft knee

The film base scaling and the crosstalk correction are combined into one 3×3 matrix per frame, together with the
exposure and the colour balance. (The flat field, a division at each pixel, comes before it.) The exposure `E`
multiplies all three channels, which moves the whole picture lighter or darker along the film's curve.

The gains `g` and `b` move green and blue against red, which changes the colour balance. At `E = g = b = 1` the film
base reads 0.839.

Film thinner than the base (for example, a scratch, or light leaking past the frame) reads above that level, beyond what
a profile covers. Instead of clipping it, a soft knee clamps values at or below 0 to 0, leaves values from 0 to 0.95
alone and compresses everything above smoothly towards 1:

```
knee(x) = 0                                          at or below 0
knee(x) = x                                          0 to 0.95
knee(x) = 0.95 + 0.05 tanh((x − 0.95) / 0.05)        above 0.95, never above 0.9999
```

For example, a value of 1.0 becomes 0.988.

On the RGB LED, the search divides the frame's matrix by `e_norm` so its internal exposure works on the 1/8 s, ISO 100
reference scale against the raw patch readings, and divides its result back by `e_norm` into the frame's own units
(where the same reported `E` gives the same picture whatever exposure the scan was made at). On white light the search
works directly in the frame's own units and scales the scene's green points by `e_norm` for the bracket range instead.

Code: `src/convert/color_chain.h` (`candidate_matrix`, `knee_compress`), `src/search/scene_search.cc`.

## 2.6 Another RGB light (`--light_source tri,...`)

A TriLED profile set is made under one RGB light, and its profiles read the film as that light does. The film's dyes do
not absorb evenly across a colour band, so a light with other LEDs reads other densities of the same film. The cyan dye
is the strongest case: it absorbs about half as much again at 665 nm as at the 634 nm of the built-in sets' red LED, so
a deep-red light gives the red channel about 1.5 times the contrast the profiles expect. No exposure or colour balance
corrects that, since both only shift a channel's density and this scales it.

A narrowband light reads a density above the film base that is close to linear in the film's three dye amounts `a`:
`D = Q a`, with `Q` a 3×3 fitted on the profile set's film model, the dyes' spectra through each LED's spectrum (the
fit of section 5.3, with the LEDs in place of the print's layers). With `Q_p` for the profile's light and `Q_s` for the
scan's,

```
D_p = C D_s,   C = Q_p inv(Q_s)
```

and in transmittance relative to bare film `T_p[c] = T_s[R]^C[c][R] T_s[G]^C[c][G] T_s[B]^C[c][B]`. The settings
after `--light_source tri` give the scan's light, and the scan's pixels are converted with `C` as soon as they are
decoded: after the flat field and through the crosstalk correction, before the film base is read. Each pixel is taken relative to the sensor's clip
rather than to the film base, which gives the same picture (a base in the scan maps as every pixel does, so
transmittances relative to it follow `D_p = C D_s`) and needs no base. Everything after it, the film base, the search,
the profiles, a print and a density output, sees a scan made under the profile's light, and `E`, `g` and `b` mean what
they mean there. A film base given as a capture (`--film_base`) is converted the same way.

The scan's light is given as settings after the light's name, `--light_source tri,<key>=<value>,...`: `light=` a
light built in (`scanlight` is 665, 525 and 450 nm), `r_nm=`, `g_nm=` and `b_nm=` an LED's peak wavelength in nm, and
`r_width=`, `g_width=` and `b_width=` its width at half maximum. What is not given is the named light's, and
without one the profile's own LED's, so `tri,r_nm=660` moves the red LED alone. The light's spectra are the profile's
own measured LED spectra moved to those peaks (and scaled to those widths), so a light with the profile's peaks is the
profile's light and the conversion is then left out. For Portra 400 and `tri,light=scanlight` the matrix is

```
        R_s     G_s     B_s
R_p   0.680   0.062   0.003
G_p   0.007   0.930   0.041
B_p   0.003   0.055   0.917
```

On the film model's own colours it gives the profile light's densities within 0.03 for the three built-in sets, where
the scan's densities taken as they are miss by 0.5 to 0.6 in red (`tests/light_adapt_test.cc`). A scan under the profile's light, rewritten as the
other light would record it and converted with the light's settings, gives the picture of the original scan with the same
print search result, on every decode path.

What it rests on, and so what limits it:

* The film model's dye spectra, which come from the stock's datasheet (section 5.2), not from a measurement of the
  roll. The matrix is as right as the cyan dye's slope between the two red wavelengths is.
* The LEDs' peaks as given. One nanometre at 665 nm moves the red entry by about 0.01. A grey scale on the film tells
  the red peak when it is not known: under the right settings its red density rises against its green as a grey scale
  does under the profile's light (by 0.81 on the Portra 400 set's own chart captures, 0.80 by its film model), and a
  red peak 10 nm off changes that ratio by about a tenth. Green and blue move it too little to be read that way.
* The LEDs' shape, taken as the profile's. LEDs of the same peaks and widths with a Gaussian spectrum read densities
  that differ from the converted ones by up to 0.07 on the film model's own colours.
* The crosstalk correction is not converted: it is the camera's response to the light's LEDs, which the film model says
  nothing about. Three captures, one per LED, have none; a single capture needs `-r`, `-g` and `-b` measured on that
  camera under that light (section 2.4).

Code: `src/print/light_adapt.h`, `src/print/light_adapt.cc`, `src/cli/pipeline.cc` (`adapt_scan_light`).

# 3. The profiles

A profile maps the film's RGB to real colour. It is made from a photograph of a colour chart on the film stock, so it
holds the film's response to light as measured, through this camera and this light.

A profile is needed because the three dye layers of a negative do not respond in step. Inverting the scan and stretching
its levels gets the colours wrong, and differently at every exposure:

![Density against log exposure for the three channels of a film](samples/characteristic_curves.png)

*A film's three characteristic curves, measured on a chart's grey steps. The red channel's curve is flatter than the
green and blue ones, so a grey changes colour as the exposure changes.*

## 3.1 The chart and the brackets

The chart is an IT8 target with 288 patches: 264 colours and a grey scale of 24 steps. It is photographed on the film
seven times, from 3 stops under to 3 stops over, and each developed frame is captured on the scanner. Each capture, and
the profile made from it, is a **bracket**.

There are seven because a profile is exact only over the range of tones its chart covered, and a negative's tones fall
on different parts of the film's curves at different exposures. For each frame, the conversion picks the bracket whose
range holds the scene, or mixes the two either side of where the print's exposure falls (4.2).

## 3.2 Building one profile

The profile-building tools are not in this repository; the profile sets they made are, each with a README and a
`bundle.json` that records how it was made. The diagram shows what goes into a profile set and what it keeps.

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
    grey["Grey balance curve,<br/>mid greys, tilts"]
    dyes[/"Film's dye spectra,<br/>light's channels"/] --> dm["Density matrices"]
    bare[/"Bare light, one LED<br/>at a time<br/>RGB LED only"/] --> xt["Crosstalk correction<br/>RGB LED only"]
    grey ~~~ dyes
    dm ~~~ bare
  end
  patches --> grey
  patches -.->|"grey steps,<br/>Status M (RGB LED)"| dm
```

*How a profile set is made. Slanted boxes are data from outside: the chart maker's reference, the film's published
spectra with the light's channels, and captures of the bare light.*

Besides the seven profiles, the profile set (`bundle.json`) keeps the patch readings, the film base it was scaled to,
and the density data the print emulation uses: the grey balance curve, each bracket's mid grey and tilt, and the density
matrices (5.2).

The density matrices are fitted on a model of the film from its dye spectra, seen through the light's channels; on the
RGB LED, Status M is also calibrated on the chart's grey steps when every channel's factor stays within 10 % of 1
(applied on Portra 160 and Portra 400, rejected on Ektar 100; white-light sets carry no grey-step calibration). An
RGB-LED set also keeps its crosstalk correction; a white-light set has none, since its scans go through the camera's
matrix. A bracket's calibrated range (3.3) is not stored; it is computed at each conversion from the kept patches.

The steps of one profile:

1. **Reading the patches.** The chart capture is decoded as a scan is (section 2): flat field, crosstalk correction on
   the RGB LED, and the film base scaling, to the base the profile set records from a capture of unexposed film. Each
   patch gives its mean.

   ![The patch boxes read on a chart capture](samples/it8.jpg)

   *Reading the chart: the box read in each patch, on a capture shown in colour and as its three channels.*

2. **Input curves.** One curve per channel straightens the film's response, fitted from the chart's patches. Below the
   chart's white, a profile's curve passes through its own grey steps; above it, the curve continues, so the profile has
   room above the chart's white, which sits at 0.75 of the curve's range.

   ![The three input curves of one bracket](samples/trc_curves.png)

   *The input curves of Portra 400's `Target_3.icc` (RGB LED). The stars are the bracket's grey steps, below the chart's
   white at 0.75; above it, points from the denser brackets lie along the curves' extension.*

3. **The colour table.** A 45 × 45 × 45 table from the straightened values to colour (PCS XYZ), fitted to the chart
   maker's reference values for the patches.

4. **The file.** The pieces are stored as one ICC v2 input profile: three 4096-entry input curves, then the table.

   ![A chart profile in a profile inspector: its red input curve and its table's gamut](samples/icc.png)

   *A Portra 400 chart profile in a profile inspector: its red input curve (left) and the gamut of its table (right).*

**How a profile is applied.** At conversion a profile is used as it was built, on film RGB scaled the same way. This
diagram shows the profile alone; 4.1 shows the whole chain, where the shoulder and the tone curve sit between the PCS
colour and the output profile.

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

*Applying a chart profile to one pixel, with each step's encoding (borders as in the overview's legend). The profile's
own matrix and output curves are the identity. On white light the curve fit (4.3) reshapes the input curves first.*

## 3.3 A bracket's calibrated range

A bracket covers a range of brightness: from its densest chart patch to its thinnest. For a given frame, that range
fixes which exposures keep the whole scene inside what the bracket was calibrated on. The range is not stored; it is
computed for each frame from the bracket's patches and the scene's brightest and darkest points (the 0.5 % and 99.5 %
points of green on the negative over the inner 90 % of the frame).

Three ideas follow from it:

- A bracket is **feasible** when some exposure keeps the whole scene inside its calibrated range.
- Its **usable range** lets the highlights go 1.5 stops past the calibrated range and the shadows 1.2 stops. The search
  looks for exposures inside it (widened to include a pinned `-E`, and the post-search highlight pullback can nudge `E`
  past it).
- A bracket is **admissible** when the scene's span is at most the bracket's own span plus those 2.7 stops. For example,
  a bracket whose patches span 3 stops of green can hold a scene of up to 5.7 stops.

When the scene is wider still, no exposure keeps both ends within tolerance, and the usable range becomes the set of
compromises between the two ends.

Code: `src/search/search_common.cc` (`bracket_enclosure`).

## 3.4 The profiles' prediction errors

**In short:** under the RGB LED the chart profiles reproduce the chart to a mean of 0.5 to 1.1 ΔE₀₀ on the patches they
were fitted to, and 2 to 4 on patches held out of the fit.

The in-sample error (ArgyllCMS `profcheck` on the 288 patches the table was fitted to) shows how well the table fits its
own data. The held-out error is the better guide to a photograph: each profile was rebuilt twice, each time without half
of the colour patches, and checked on the half it left out. Each profile set's README gives its numbers.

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

*The in-sample error per bracket (mean and median), under the RGB LED (left) and white light (right).*

A white-light profile fits its own patches less closely than a TriLED one, but on held-out patches it is more exact in
18 of the 21 cases. So the chart does not show the larger frame-to-frame cast of white-light conversions; the curve fit
(4.3) corrects that cast.

## 3.5 The networks

The search judges each trial render with a vision network: the frozen DINOv3 ViT-S/16 backbone, which looks at the
preview scaled to 512 pixels on its long side and cut into 16-pixel patches. Each patch is one **cell** of a grid, 32 ×
21 cells for a 3:2 frame. Four small heads read the backbone's output:

- The **intent head**, one per film stock, predicts for each cell the colour (CIELAB) a finished picture would have
  there, and how sure it is (a spread). It was trained on finished scans of photographs on that stock (2,908 for Portra
  400). A cell it is unsure of gets a large spread and counts for little in the search.
- The **neutral head** predicts for each cell the probability that it shows something that should be grey, whatever cast
  the render has. The white-light curve fit uses it.
- The **tone head** (a single frame-pooled MLP reading pooled and token-spread features) predicts eleven tone
  descriptors of a lab scan of the frame, of which the tone stage uses three: how dark the shadows, how bright the
  highlights and how wide the tonal range would be.
- The **skin head** predicts for each cell the share of it that is skin. Only the skin stage (4.6) uses it, on the
  finished picture.

The neutral and tone heads were trained on lab scans of eight colour negative stocks, with casts and level changes added
to their inputs, so that they read the picture's content and not the render's own cast or levels. The skin head is a
first one, trained on digital photographs recoloured and re-exposed the same way, with a person segmenter's labels
(`models/skin_head/README.md`).

Code: `src/search/dinov3_engine.h`, and the Auto solver in `src/search/search_common.h`; the models are in `models/`.

# 4. Scene conversion

## 4.1 The per-pixel conversion

This is the one chain every pixel of a scene picture (`--scene`) goes through. The searches before it only choose its
numbers.

```mermaid
flowchart TB
  rgb["Pixel after the shared front"] --> mat["Exposure, balance<br/>3×3 matrix"]
  mat --> knee["Soft knee<br/>formula"]
  knee --> curves["Input curves<br/>per-channel table, 4096"]
  curves --> table["Colour table<br/>3D LUT, 45³"]
  table --> srgb["To linear sRGB<br/>3×3 matrix"]
  srgb --> sh["Highlight shoulder<br/>formula, per channel<br/>sRGB, ProPhoto"]
  sh --> tone["Tone curve<br/>one table, 8193<br/>sRGB, ProPhoto"]
  tone --> enc["Output curve<br/>formula"]
  enc --> file[("Picture file")]
  auto(["Auto search"]) -.->|"E, g, b"| mat
  auto -.->|"bracket"| curves
  auto -.->|"bracket"| table
  fit(["Curve fit<br/>white light only"]) -.->|"E, g, b"| mat
  fit -.->|"curves"| curves
  cm(["CLUT fit<br/>white light by default"]) -.->|"a*, b*"| table
  ts(["Tone stage<br/>sRGB, ProPhoto"]) -.-> tone
  classDef mat stroke-width:2px
  classDef tab stroke-width:2px,stroke-dasharray:7 4
  classDef lut stroke-width:5px
  classDef fx stroke-width:2px,stroke-dasharray:2 3
  class mat,srgb mat
  class curves,tone tab
  class table lut
  class knee,sh,enc fx
```

*The per-pixel chain of a scene picture, with each step's encoding (borders as in the overview's legend). Dotted arrows
show where each decision acts. The tone curve is one table of luminance: each pixel's luminance is looked up, and its
colour difference carried along (4.5).*

The shoulder and the tone curve act on linear sRGB, so every decision is made on the sRGB render.

The output profile comes last. With `-P srgb` it is the sRGB curve; with `-P prophoto` linear sRGB values below 0 are
kept (skipping the lower sRGB clamp while keeping the upper clamp at 1 after the shoulder), converted through a 3×3
matrix to linear ProPhoto and encoded with ProPhoto's power curve (`gamma` 1.8008); with `-P srgb-g10` (or
`srgb-linear`) the file is linear sRGB, with no shoulder or tone curve. With an ICC file as the output, the colour goes
from the table straight to that profile through Little-CMS, with no curve fit (on a fresh run), shoulder or tone curve;
omitting `-P` writes the corrected RGB after the soft knee with the film profile embedded.

**The highlight shoulder.** A profile renders the chart's white at linear sRGB 1.0 (its input curves put it at 0.75 of
their range, 3.2) and holds colour up to about a third above it (about 1.33 on the grey axis). Rather than clip that
headroom at white, the shoulder rolls each channel off smoothly to a ceiling just below white (sRGB code 252, ramped
down from 255 for mild roll-offs). Where it starts is chosen per frame so that the brightest 0.5 % of the
picture lands near sRGB 242 (and is left off when it already sits at or below 242, or capped at `x_hi = 2.5`). That
0.5 % is measured on the picture as it is written: at the final settings, after the curve fit and the CLUT fit (4.3,
4.4), on every run alike (a fresh one, one with the knobs, one that reuses a record). Prints take no shoulder: the
paper's own curve rolls the highlights off.

Code: `src/convert/color_chain.h` (`convert_pixel`, `convert_pixel_prophoto`), `src/cli/pipeline.cc`,
`src/output/image_writer.cc` (`prophoto_output`), `src/convert/render_gpu.cu`.

## 4.2 The Auto search

The Auto search chooses the bracket, the exposure `E` and the colour balance `g`, `b` for each frame. It does so by
rendering small previews and asking the intent head (3.5) what a finished picture of this content should look like, then
moving the settings until the render agrees with the prediction. It works on the inner 90 % of the frame, so the border
and the film holder do not count.

### The score

For each trial render, every cell's colour is compared with the intent head's prediction for that cell, and each
difference is divided by the head's spread there. The score is the average of the squares:

```
score = mean over cells and over L*, a*, b* of ((render − prediction) / spread)²
```

So a cell the network is sure of counts for much, and one it is unsure of for little. For example, a cell 6 units off in
`a*` with a spread of 3 adds 4 to the sum; the same miss with a spread of 12 adds only 0.25.

The network's idea of lightness follows the picture it is shown. So the search fixes one lightness target per frame,
early on, and from then on lets the network predict only the colour (`a*` and `b*`) again from each render.

### Finding E, g and b for one bracket

For one bracket and a fixed prediction, a fast optimiser first tries `E` across the bracket's usable range, scoring
lightness; then `g` against the green–magenta error and `b` against the blue–yellow error; then refines `g` and `b`
together. It scores a grid of averaged camera values rather than a full preview, which makes it fast.

Two soft penalties steer it: one that grows once more than 2.5 % of the grid's channel values clip at white, and one
that pulls `E` towards the centre of the bracket's calibrated range (turned off when a bracket's usable range is
inverted on a wider scene).

Rendering an average is not the same as averaging a render: a negative's bright grains render dark and its dark grains
bright. So after each full preview, the gap between the preview and the optimiser's quick estimate is remembered, and
the next optimisation aims off by that gap. When the loop settles, the picture itself, not the estimate, matches the
prediction.

### The steps

```mermaid
flowchart TB
  br["Brackets and their<br/>calibrated ranges"] --> meter["Meter each bracket"]
  meter --> target["Predict, average:<br/>the lightness target"]
  target --> screen["Optimise E, g, b<br/>for each bracket"]
  screen --> best["Best two brackets"]
  best --> render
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

*The Auto search. Each loop keeps its best-scoring step; the checks after it may change the bracket.*

1. **Brackets.** In a set of five or more, brackets whose grey scale is much shorter than the widest one's are left out
   (keeping at least three). Each remaining bracket gets its ranges (3.3).
2. **Metering and the lightness target.** Each admissible bracket is metered: the `E` at which the scene's geometric
   mean renders mid-grey (`L*` 50). Each is rendered clamped to its usable range (with fixed bootstrap gains), and the
   network's predictions are averaged (when `-E` is pinned, only the deepest metered bracket is predicted at that `E`).
   The lightness of that average is the frame's lightness target for the rest of the search, so no single bracket sets
   it.
3. **Screening.** Each metered bracket's `E`, `g`, `b` is optimised against that prediction, and the brackets are ranked
   by the optimiser's penalised grid score (the grid intent score plus the clip and centre-pull penalties).
4. **Tournament.** The best two each run a loop: measure the shoulder, render, update the gap, predict, score, optimise,
   with `E` kept within half a stop of where screening put it. A loop stops when the settings stop moving, when the
   score holds still (RGB LED) or stays past its minimum for two consecutive steps (white light), when it diverges, or
   after 8 steps by default (`--dino_iters`). Each loop keeps its best-scoring step, and the lower of the two preview
   scores wins.
5. **Clip fallback.** If the winner clips more than 0.03 % of the frame at white, the next denser bracket is tried, and
   taken if it at least halves the clipping without changing the lightness or the score much.
6. **Highlight pullback.** If a bright frame still has many highlights crowding white, a feasible bracket whose `E` lies
   below its calibrated range is darkened a little (a higher `E`; one already inside is left alone), or on an infeasible
   bracket the search is run again with penalties that favour holding the highlights. Dark and backlit frames are left
   alone.
7. **Final shoulder.** The highlight shoulder is measured once more at the final settings if they moved.
8. **Shadow alternative.** A preview can hide crushed shadows that no average shows, such as a saturated colour with one
   channel going below black. One clip pass per screened bracket counts the shares clipped at black and at white at the
   screened settings. If another bracket would crush less shadow than the chosen bracket's screened settings while
   staying within 0.5 percentage points of the final result's highlight clipping, it becomes an alternative. The tone
   stage's clip check (4.5) later decides which of the two is written.

On a profile bundle, `--target`, `-E`, `--gain_g` and `--gain_b` each fix one value, and the rest is still searched (on
a single ICC profile, giving `--gain_g` or `--gain_b` turns the search off); with a picture output they need `--scene`.
`--brightness`, `--tint` and `--warmth` move the result afterwards without searching again (except `--brightness` on a
scene held at the print's exposure, below).

### The scene at the print's exposure

A scene picture whose exposure and gains are automatic (`--scene` with `-P`, none of `-E`, `--gain_g`, `--gain_b`
given) takes its exposure from the print and searches its balance there, in place of the steps above. With no
`--target` the print also gives its place between the brackets; `--target` alone gives the bracket and keeps the
print's exposure (**A given bracket**, below). The search is the same on white light and on RGB LED. The default print's search (5.6, on `kodak_portra_endura`, its own curve fit
included on white light, since that fit moves `A`, and no CLUT fit) runs on the same frame and makes no print; it gives
the print's mid grey `A`. Then:

1. **The place between the brackets.** Each bracket's own print is the one at that bracket's mid grey `A_mid` (5.5), so
   `A` is placed between the brackets by their own `A_mid`: `t` runs from 1 to 7 over the brackets, linearly between the
   two whose `A_mid` lie either side of `A`. For example, with `A_mid` 0.56 and 0.73 for brackets 3 and 4, an `A` of 0.70
   gives `t` 3.82. Inside that range `E` is 1.
2. **Past the brackets.** An `A` past the first or the last bracket's `A_mid` keeps `t` at that bracket, and `E =
   10^(A − A_mid)` carries the rest. `E` scales the film's transmittance in every channel alike, so it shifts the
   negative's density by `A − A_mid` ahead of the profile, as the print's own `A` does: a density offset, not a change of
   the scene's exposure. For example, an `A` of 1.68 past a last `A_mid` of 1.24 gives `E` 2.75, a darker picture. `E`
   is the value `-E` takes: on both lights `E` 1 puts the film base where the brackets were measured.
3. **The profile at t.** Between two brackets the profile is their two outputs mixed in light, weights `1 − w` and `w`
   with `w` the fraction of `t`: one profile with the two brackets' input tables mixed, identity output curves, and a
   colour table whose nodes hold the mix at the inputs the mixed input tables take to them. It renders the mix within
   the table's interpolation (0.005 of white). At a whole `t` it is that bracket's own profile.
4. **The search held there.** The lightness target is the average of the intent head's predictions at `t` and half a
   stop either side (`t ± 0.5`, held to the brackets' range), at `E` and the bootstrap gains, as the print's own target
   is made (5.6, step 3). On the profile at `t`, with `E` held, screening (step 3 above) finds `g` and `b`, and one loop
   (step 4) refines them: `E` and `t` stay where the print put them, and there is no pull towards a range's centre. The
   loop's best step is the result; its intent field is the one the CLUT fit and the tone stage read.
5. **Colour alone.** The loop ranks its steps on `a*` and `b*` alone, and on both lights it stops as on white light in
   step 4, once the score has passed its minimum: a score that holds still can stop the loop while `g` and `b` are
   still moving.

   ```
   score = mean over cells of (((a* − prediction) / spread)² + ((b* − prediction) / spread)²) / 2
   ```

   With `E` held, raising `g` and `b` also darkens the picture. A score that counts `L*` then prefers an earlier step
   with a cooler balance although its colours are further from the prediction, and leaves greys such as pavement
   green-blue. The loop cannot answer an `L*` miss with `E` held, so `L*` is left out of the ranking. A given `-E` also
   holds `E`, but there the search chooses the bracket, and it keeps the score above.

Then each light has its own parts:

6. **The curves** (white light). The curve fit (4.3) runs as on any scene picture (`--fit_curves` auto, on or off),
   with `E` held: it fits `g`, `b` and the green and blue slopes and keeps the search's median lightness without moving
   `E`. Its cells are rendered through the profile at `t` with the shade's grey in it (step 8), so it fits what that
   leaves. RGB LED has no curve fit.
7. **The CLUT fit** (4.4) runs as on any scene picture: by default on white light, its colour part shrunk at a quarter
   of a cell; on RGB LED only with `--fit_clut on`, at 4 cells as on any RGB-LED picture.
8. **The shade's grey.** On both lights, after the search and before the curve fit and the CLUT fit, the grey
   balance of what lies below the place is taken from the brackets at home there (below).

**The shade's grey.** A bracket's profile is exact where its chart's tones fell, and the chart's greys cover about two
stops around its mid grey. The print places the scene by its mid grey, so on a frame with deep shade the shade's
densities lie at the dark end of the brackets at `t`, where their charts had the fewest tones, and in the middle of
lower brackets. On `2026_10_06_Portra400_A7R4_TriLED_2_raw_0007.ARW`, placed at `t` 3.50, a shaded grey fence
rendered at one exposure and balance and at equal lightness has `a*` 0.1 and −0.1 through brackets 1 and 2, and −3.3,
−6.1 and −6.2 through brackets 3, 4 and 5: an olive cast in the shade that the gains cannot remove without tinting
the sunlit part. So below the place the grey balance comes from the brackets whose chart measured those densities:

- **At home.** A bracket is at home at the density of its chart's mid grey, as mean light density above the film base
  over the three channels (0.26, 0.40, 0.49, 0.69, 0.82, 0.99 and 1.13 for the seven RGB-LED Portra 400 brackets);
  between two brackets' mid greys, their mix in light, as in step 3.
- **The gains.** Along the film's own grey (the bundle's grey balance curve, 5.2), at each density `d` below the
  place's mid grey:

  ```
  gain_c(d) = (c / Y of the grey through the brackets at home at d) / (c / Y of it through the brackets at t)
  ```

  with `c` each of linear sRGB's red, green and blue and `Y` the luminance. A gain is held to 0.5 to 2, smoothed over
  ±0.03 of density, and held constant below the density one bracket's spacing under the first bracket's mid grey (0.12
  here), where that bracket's own dark end would be read. From the place's mid grey up it is 1.
- **The table.** Each node of the profile at `t` whose input lies below the place's mid grey (its mean density over
  the three channels) is scaled by the gains at its density, channel by channel in linear sRGB, and put back at the
  luminance it had. A channel below 0 (a colour outside sRGB) is not scaled up, and a node whose luminance would need
  a scale outside 0.5 to 2 stays as it is. The input tables, and every node at the place's mid grey or above, are
  unchanged, so the exposure, the lightness and the lit part of the picture stay.
- **After the search.** The search (steps 4 and 5) renders through the brackets' own mix, and the shade's grey goes
  into the profile once it has finished. A search that sees it answers the warmer shade with a cooler balance for the
  whole frame: on the frame above `g` fell from 1.06 to 1.02 and `b` from 1.15 to 1.10, half of the correction was
  undone, and 5.5 % of the picture came out at black in red.

On that frame the gains are red 1.13 to 1.15, green 0.96 and blue 0.94 to 0.97 for densities 0.24 to 0.40, and red
1.32, green 0.93 and blue 0.84 at the floor. The shaded fence goes from `a*` −2.8 to 0.0 at the same `L*` 18.3, a
shaded wall from −2.4 to 0.3, and the sky and the clouds do not move; 0.18 % of the picture is at black after the tone
stage, against 0.28 % without it. On `Portra400_A7R4_TriLED_raw_0050.ARW`, a portrait in the shade, the forehead's
`a*` goes from 10.1 to 12.9 at the same lightness. Over twelve RGB-LED frames the share at black was lower on seven,
equal on one and higher on four, the largest rise from 0.24 % to 0.36 %. On white light the direction depends on the
film and the place: on nineteen frames the gains at the floor run from red 0.90 and blue 1.17 (Ektar 100) to red 1.7
and blue 0.63 (red at the limit of 2 on one nearly black frame), the picture moves by a mean of 0.2 to 2.4 ΔE, and the share at black is lower on ten, equal on one and
higher on eight, the largest rise from 0.31 % to 1.11 %, in red, on a dark Ektar 100 frame whose curve fit answers
the cooler shade with a higher `b`. A bundle without grey balance curves, or whose brackets' mid greys do not rise,
gets none. `--target` alone keeps it, on the given bracket;
on the first bracket nothing lies below.

The print's search takes the base a print takes (5.8); the scene converts on its own base. The bracket nearest `t` is the
one the record names, and its place in the profile set holds the profile at `t` with the shade's grey for the rest of
the conversion. A
profile that cannot print, brackets whose `A_mid` do not rise, and `--probe_intent` keep the steps above. The sidecar's
`auto.print_exposure` records `A`, `t`, `E` and the factor its base was raised by, and the auto block's `g` and `b` are
the scene's own. A record is reused (by `--brightness`, `--tint` or `--warmth`) only by a conversion that holds the
scene at the print's exposure, and only when it has `print_exposure` without a print's gains or curves; any other
record, such as one of the scene's own search, is not reused, and the conversion searches again. The recorded command
is `--scene` without values, so running it again runs both searches again.

**A given bracket.** `--target` alone (no `-E`, `--gain_g` or `--gain_b`) holds the scene on that bracket, at the
print's exposure there: `t` is the bracket, and `E = 10^(A − A_mid)` of it puts the print's mid grey at the bracket's
own, as step 2 does past the brackets' range. Steps 4 to 8 follow as above, and so does **Brightness there**. It is
the way to keep the print's exposure and choose another profile: the place the print gives renders the film's toe as
the brackets near it measured it, and a higher bracket renders the same exposure with lighter shadows and more colour.
On one RGB-LED portrait with the face in the shade the print places the scene at `t` 3.59 with `E` 1; with bracket 6
given, `E` is 0.38, the forehead is 7 `L*` lighter (35.4 against 28.1) and its `a*` 12.7 against 10.1. The record's
`print_exposure` has `bracket_given: true`, the recorded command carries `--target`, and a record is reused only by a
run that gives the same bracket, or none when the record has none. A bracket without an `A_mid` keeps the scene's
own search on it, said. With `-E` or a gain given, `--target` is held by the scene's own search as before.

**Brightness there.** The scene's `g` and `b` are what the search finds with `E` held, and they depend on `E`: on the
frames measured, a lighter exposure gives a lower `g` and `b`. The knobs' own solve moves `g` and `b` with `E`
so that one grey stays neutral, which is not the balance the search finds at the new `E`. Where a curve fit or a CLUT
fit runs after the search (white light by default, `--fit_clut on` on RGB LED), their result is the picture's balance,
and it depends on `E` as well. So on a scene held at the print's exposure, on either light, `--brightness` gives the
picture the pipeline makes with the scene held at the new exposure:

1. `--brightness` alone is solved on the profile at `t`, at the search's own result, as on any picture, and gives `E`.
2. The scene's search (steps 4 and 5) runs again with that `E` held, at the same `A` and `t`, and gives `g` and `b`.
3. Where they run, the curve fit (4.3, which holds `E` here) and the CLUT fit (4.4) are made again on that result, as
   after the search, and composed into the profile at `t` in place of the ones made for the picture without the knobs.
4. `--tint` and `--warmth` move that result (on the curves of step 3, re-anchored as on any curves).

The tone curve is still the one of the picture without the knobs (4.5): it is planned on that picture, through its own
fits, and its clip check is made there; the highlight roll-off is measured on the picture as it renders, after step
3's CLUT fit. Such a run always searches, and reuses no record; `--tint` and `--warmth` alone reuse one as before. The
sidecar's `knobs.searched` records the `E` of step 1 and the `g`, `b` and score of step 2 (`null` on any other
picture), `knobs.egb` the final `E`, `g` and `b`, and the recorded command carries `--brightness`. The record's
`input_curves` and `fit_clut` stay those of the picture without the knobs, the base a run of `--tint` or `--warmth`
alone on it takes; the fits of step 3 are said in the log, not recorded.

On one RGB-LED portrait with the face in the shade (`--brightness 0.6`, `E` 1 to 0.85): the knobs' solve alone takes
`g` from 1.26 to 1.18 and `b` from 1.13 to 1.07; the search at that `E` gives 1.22 and 1.09. The face's lightness is the
same either way (`L*` 37 on the forehead), and its `a*` is 11.2 with the searched balance against 9.9 with the solve's.

On one white-light frame (`--brightness 0.6`): `E` 1 to 0.86 either way; the knobs' solve with the curves re-anchored
gives `g` 0.977 and `b` 0.822, the search at that `E` 1.06 and 1.07 and the curve fit after it 0.991 and 0.828, with
steeper curves (`G a` -0.029 against -0.023). The picture is 2.4 dE76 from the knobs' on average (99th percentile
4.4), 0.8 `L*` darker, 1.1 `a*` more magenta and 1.3 `b*` bluer. At the inner crop's white the tone stage leaves
0.14 % clipped against 0.09 % with the knobs' solve, and at black 0.005 % against 0.0003 %. At `--brightness -0.6`:
2.1 dE76 (99th percentile 5.1), 0.6 `L*` lighter, 1.2 `a*` greener; at white 0.05 % against 0.07 %, at black 10.9 %
against 10.8 % (the tone curve of the picture without the knobs lowers its blacks, and the darker picture sits under
it). The run takes 8 to 11 s more than with the knobs' solve, about 30 s on two threads (the search again, 4 to 7 s,
and the fits, 4.5 s).

**Limits.** The search does not always reach the same answer from different starting points. Its thresholds (which
brackets are wide enough, when the fallback and the pullback act, the tolerances of 3.3) are stated values, not derived.

Code: `src/search/scene_search.cc` (`search_conversion_params`, `bracket_profile_at`, `print_exposure_position`,
`search_scene_at_print`), `src/search/search_common.cc` (`SearchFrame::fixed_point`), `src/search/print_search.cc`
(`search_scene_at_print_search`), `src/search/dinov3_engine.cc`, `src/convert/preview_renderer.cc`.

## 4.3 The white-light curve fit

A white-light conversion leaves a colour cast that varies more from frame to frame than a TriLED one. The broad channels
of a white light mix the film's three layers, which a 3×3 matrix cannot fully undo, and the leftover often differs
between shadows and highlights.

The curve fit corrects this after the search. It uses the neutral head (3.5) to find the parts of the frame that should
be grey, adjusts the green and blue gains and the slopes of the green and blue input curves until those parts come out
grey at every lightness, and re-meters `E` (and the highlight shoulder) on the combined profile to keep the search's
median lightness. It runs on white light for scene pictures (`--scene`) with `-P srgb`, `prophoto` or `srgb-g10`
(`srgb-linear`), and for a white-light density file without `--print` only to suggest a balance; it does not run for a
custom ICC output or omitted `-P`. A white-light print, the default picture included, fits its own curves the same way,
on its own render, on every material, the SP-3000 looks included (5.5). On a scene picture held at the print's exposure
(4.2) the fit holds `E`.

**What it adjusts.** The gains move the colour of every tone alike, and `E` is solved to preserve the median lightness.
The slopes steepen or flatten the green and blue curves, measured in stops from the film base (held back to slope 1
below the frame's densest grid cell), so that a cast that changes from shadows to highlights can be taken out. For
example, a slope term of 0.1 makes a value 3 stops below the base's level land 3.3 stops below it.

**How much it trusts the frame.** Each cell counts by the square of its probability of being grey, and the sum of those
weights is the frame's **neutral evidence**: roughly the number of cells that look truly grey. The neutral anchors pull
part of the way to grey, in proportion to the evidence:

```
share of the way to grey = evidence / (evidence + 12)
```

With 12 cells' worth of grey the neutral anchors pull half way; with 36, three quarters; curve slopes are additionally
scaled by the lightness spread of the neutral cells. Even with little or no neutral evidence, the search's intent field
still adjusts the overall green–magenta balance (`g` and re-metered `E`).

**A second opinion.** The search's own prediction of the colours gives an independent estimate of the overall
green–magenta balance, and the fit weighs the two estimates, trusting neither closer than about one unit of `a*`, with a
constant lean of one standard error towards magenta: slightly magenta is preferred to slightly green.

**The guard.** The fit aims not to end more than 0.5 units of `a*` greener than the search's picture. If its free result
exceeds that, it runs again with extra green softly penalised, except in deep shadow, where a magenta cast may still be
corrected towards green.

**Limits.** The half-way point of 12, the lean and the guard are stated values, not derived. The fit removes most of a
uniform cast, but less of one that changes between shadows and highlights, and deep shadows have few grey cells to go
by.

Code: `src/search/fit_curves.cc` (`run_curve_fit`), `src/search/fit_curves.h`.

## 4.4 The CLUT fit

The search and the curve fit set the picture's colour with a few numbers: the gains and, on white light, two curve
slopes. What they leave is a cast that differs between colours and lightnesses: a green foliage that should be warmer, a
blue shadow beside a neutral wall. The CLUT fit moves the picture's colours in `a*` and `b*` toward what the search's
intent field predicts for each part of the frame, keeping `L*`. It runs on a picture: a scene picture (`--scene`, any
output but omitted `-P`) and a print (5.6, step 8), after the search and the curve fit and before the tone stage, which
is planned on the moved picture (4.5).

**What it compares.** The intent field (3.5) gives, for each grid cell of the frame, the colour a lab scan would have
there (`mu`) and how sure it is of it (`sigma`); both are held from the search. The picture's own colour in each cell
(`r`) is read from the search's preview at the final settings, the render the field was trained against, after the
curve fit. The field predicts the lab scan's chroma, and a picture can be more or less saturated than that without a
cast: so the picture's chroma scale `s` against the field's is measured first (a weighted least-squares fit, each
channel's tone curve over `L*` taken out, on the render before the curve fit), and the target keeps the picture's own
chroma about its mean `rbar`:

```
target = mu − r + (1 − s)(r − rbar)            s held within 0 to 1
target = (1 − q) × target − q × r              where the neutral head finds a cell grey (q = p²)
```

The second line holds the cells the neutral head (3.5) finds grey to grey, with the curve fit's weight (`p²`, its
probability squared). It applies where the curve fit made curves; without them (TriLED, `--fit_curves off`, a fit that
fell back) the target is the first line alone. Each cell is weighted by `1 / sigma²`.

**How the cells become a move.** The targets are smoothed in two parts. The first is a tone part: a local-linear curve
over `L*` (a Gaussian kernel, width 8). The second is a colour part: what remains, smoothed by a Gaussian kernel over
`L*` (width 8), `a*` and `b*` (width 5), so that colours near each other move alike. Each part is shrunk where it has
few cells: by `n / (n + 4)`, `n` the kernel's summed weight. For example, a colour with one cell's worth of weight
nearby moves a fifth of the way; with 16, four fifths. On a white-light scene held at the print's exposure (4.2) the
colour part is shrunk by `n / (n + 0.25)` instead, and one cell's worth moves it four fifths of the way. The tone part
keeps 4.

**Where it acts.** The move is composed into the colour table: each node's colour is read as the picture shows it
(after the highlight shoulder, each channel clamped to 0 to 1), moved, and taken back to the value that shows the moved
colour; where none does (past the shoulder's ceiling), the channel moves by the change itself. So every output of the
picture carries the CLUT fit, the print ICC and a density file's CLF included (5.4, 5.9), and the tone stage, the
shoulder and the output curve act on the moved picture. `--brightness`, `--tint` and `--warmth` act on it as on any
picture, except `--brightness` on a scene held at the print's exposure, which makes the CLUT fit again at its
exposure (4.2, **Brightness there**). The shoulder a node is read through is the one measured before the CLUT fit, at
the settings the curve fit ends at (the sidecar's `fit_clut.composed_for.roll_off_x_hi`; a reused record composes for
it again), and the tone stage's plan is made with it; the shoulder the picture is written with is measured again on
the moved picture (4.1), so that it follows the highlights as the CLUT fit left them. The table is not composed again
for that one.

**When it runs.** `--fit_clut auto` (the default) runs it on every white-light picture: every print, the SP-3000 looks
and `--scene`. On TriLED it is off by default, as the curve fit is (4.3). `--fit_clut on` runs it under
either light; `off` runs it nowhere. A density file without `--print` has no picture, and there `on` is refused.

**Limits.** The cells are those of the search's preview, a half-size render; at full size the same cells differ a
little (about 0.2 in `a*` on average), so the CLUT fit of a full-size picture differs from one made on its own full-size
cells by up to 0.35 ΔE00 on average and 0.8 at the 99th percentile. The widths, the prior of 4 cells and the `p²` weight
are stated values, not derived, and so is the quarter cell of the scene at the print's exposure. Colours the shoulder
rolls off past its ceiling and channels below black are moved by the change itself, not through the curve. The move near
black follows the field's dark cells, which can leave the deepest shadows slightly tinted.

Code: `src/search/fit_clut.cc` (`ClutFit`, `clut_fit_profile_table`, `compose_clut_fit`),
`src/search/print_search.cc` (`clut_fit_print_at_kept`).

## 4.5 The tone stage

The tone stage sets the contrast and the black and white levels. It asks the tone head (3.5) how dark the shadows, how
bright the highlights and how wide the tonal range of a lab scan of this frame would be, and fits one lightness curve
that moves the picture towards that, while holding the mid-tones where they are. It runs after the search (and, on white
light, after the curve fit) on scene pictures written as sRGB or ProPhoto, under both lights (not on prints or single
ICC profiles).

**How far it moves.** The shadows go all the way to the predicted level; the highlights and the tonal range go half way.
For example, if the render's darkest 2 % sit at `L*` 16 and the head predicts 4, the target is 4; if its brightest 2 %
sit at 77 and the head predicts 91, the target is 84.

The curve changes lightness only. Each pixel's colour difference in linear sRGB is scaled by `f'(Y) / f'(Y')` (capped at
8) and added back to the new luminance, which holds `a*` and `b*` to first order without a per-pixel Lab conversion
(saturated colours shift slightly, and sRGB output clamping can clip them).

**The clip check.** Before the picture is written, the curve is tried on a sample of the frame. If it would clip more
than 0.5 % more of the inner frame at white or at black than the picture without it, the highlight and range moves are
scaled back in steps (three quarters, a half, a quarter, none) until both ends hold; at any reduced step where the black
end still exceeds the allowance, the shadow move is scaled down with them.

The shadow move is kept at full strength as long as the black end holds. `--tone_stage` chooses which end gives way when
no step holds both: by default the shadow move stays; `highlights_first` protects the highlights; `least_total` keeps
the least clipping in total.

**The shadow alternative** from the search (4.2, step 8) goes through the same stages. It replaces the search's result
only if it clips no more than the result at either end, before and after the tone stage, and less at one.

`--brightness`, `--tint` and `--warmth` act under the tone curve: the curve is chosen on the picture without them. So
raising the brightness can clip highlights that the curve lifts.

**Limits.** How far each end moves was chosen by comparing pictures, not derived.

Code: `src/search/tone_stage.cc`, `src/convert/color_chain.h` (`apply_tone`).

## 4.6 The skin stage

`--skin` adjusts the picture's skin and nothing else: its lightness, its saturation and its hue, or all three toward the
skin of Portra 400 lab scans. It runs last, on the finished picture, so it is the same step on a scene picture and on a
print, on white light and on TriLED, and after the tone stage; it needs `-P srgb`, `srgb-g10` or `prophoto`. Without
`--skin` nothing of it runs and the output is unchanged.

![A white-light scan of two hands as a print, its skin mask, and the print with the skin adjusted](samples/skin_hands.jpg)

*A white-light camera scan converted with `--film_stock portra400 --light_source d65 --roi auto -P srgb`. Left the
print, in the middle the overlay `mask_out` writes, right the print with `--skin lightness=0.8,portra=0.5`. The mask is
40.7 % of the picture, from the whole frame, nine half-frame tiles and three quarter-frame tiles. Three small places
of the arm on the right are still left out: a corner at the frame's edge, the hair in shadow along its lower edge and
a pale highlight; **Corrections by hand** below takes such places in. No
channel is newly at white or black.
Picture: DanielE on discuss.pixls.us ("Negative inversion challenge! Skin tones and greens"),
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); converted and adjusted here, and this figure is
under the same licence.*

![The hands' overlay with green paint, the corrected mask, and the print adjusted through it](samples/skin_hands_corrected.jpg)

*The same picture with its mask corrected by hand. Left the overlay with paint over the three places left out, in
the middle the overlay after `mask_in` read the paint (**Corrections by hand** below), right the print with
`--skin lightness=0.8,portra=0.5` through the corrected mask, 41.6 % of the picture: the whole arm is lifted alike.*

To correct a mask: write it with `mask_out=mask.jpg`, open `mask.jpg` in any editor, paint pure green where skin was
missed and pure red where the mask is wrong, save it under another name, and run the same command again with
`mask_in=<that file>`. Skin the green fill does not take, because it has not skin's colour (deep shadow, a highlight),
is painted with a green brush of 50 % opacity along its outline. Nothing else changes between the two runs:

```bash
neg_process ... --skin lightness=0.8,portra=0.5,mask_out=mask.jpg -o print.tif scan.NEF
neg_process ... --skin lightness=0.8,portra=0.5,mask_in=painted.jpg,mask_out=mask2.jpg -o print.tif scan.NEF
```

The stage in order:

1. a copy of the finished picture, at most 2048 pixels on its long side, is made for the mask;
2. the network looks at it: once whole, then in nine half-frame tiles, then in up to sixteen quarter-frame tiles where
   the answer so far is unsure. Each look gives, per 16-pixel cell of its 512-pixel input, the share that is skin;
3. the looks are joined to one field, the *where*;
4. this picture's skin colours are fitted from the pixels the field is sure of, the *what*;
5. in the band the field leaves undecided, the picture's own edges decide;
6. holes are closed, the edge is softened, and a painted overlay (`mask_in`), if given, corrects the result;
7. the settings are applied at full size, each pixel by its mask weight, and held back where a channel would newly
   reach white or black.

**Finding the skin.** The finished picture goes once more through the backbone, and the skin head (3.5) gives the share
of each cell that is skin. The network sees the frame at 512 pixels, and the head knows people at the size they have in
ordinary photographs: a face a fortieth of the frame is smaller than one cell there, and is not found. A larger input
does not help (one pass at 1024 or 1536 pixels found less on a frame of two small figures, at 1536 nothing); the same
head on a window of the picture does. So the stage looks closer, each look one more pass on a window of the frame's
shape:

- nine *half-frame tiles*, three by three and half over each other. Their field leads; the whole frame's counts beside
  it only where it is sure (not below a cell share of 0.5, whole from 0.8), which keeps the middle of a large face and
  drops what coarse cells spill over an edge;
- *quarter-frame tiles*, of a seven by seven grid, only those in whose middle half the field so far has a trace of skin
  and no more (a peak from 0.1 to below 0.6), at most sixteen. They add to the field and never take away: a tile
  that sees a part of a large arm and nothing around it does not know it for skin, and on one portrait a rule that let
  these tiles decide dropped a shaded part of an upper arm.
- the *whole frame again, for large places*. A half-frame tile that holds a stretch of a limb and little else does
  not know it for skin either: on a frame of two hands close up, the tile at the frame's corner gave a forearm a
  share of 0.09 where the tile below it, with the hand in view, gave 0.42 and the whole frame 0.43, and the
  tiles' weights favoured the one that was wrong. What the whole frame spills over the edge of a face is a rim about
  one of its cells wide; a forearm is not. So where the whole frame gives a share of 0.3 or more and the looks gave
  less, the whole frame's share counts if the place is still there after being worn down by one whole-frame cell
  on every side. On 31 pictures this changed two: that frame, and one where it added 0.24 % of the picture at a
  shoulder; the fourteen without people still get no mask.

Tiles are taken only while one is at least 384 pixels of the mask's copy on its long side, so a picture under 768
pixels gets none and one under 1536 only the first nine. Even a cell of a quarter-frame tile is far coarser than the
edge of a face against hair, so the mask has three parts:

- *where*: the cells' shares of all the looks, enlarged smoothly to the mask's size;
- *what*: this picture's own skin colours. From the pixels of the cells that are surely skin and have a skin hue, `a*`
  and `b*` are fitted as straight lines over `L*`, with the spread about them: a skin range as a minilab scanner
  has one, but fitted to each picture instead of fixed. A pixel counts as skin-coloured within two spreads of the
  lines and not at all beyond three and a half. Skin in another light does not lie on those lines: on one TriLED
  portrait a forearm in the sun was 4.5 spreads from the lines a face in open shade had set. So a part of the *where*
  that does not touch the rest and has a cell at least 60 % skin also gets lines of its own, fitted to its own
  pixels, and a pixel's colour counts by the better of the two; the part's own lines count only for colours of a
  skin hue.

- *edges*: the picture's own edges, in the band the cells leave undecided. A road in evening light has the colour of
  the leg that stands on it, and the cells reach a little past the leg. For each pixel of the band the stage takes
  the cheapest path to a pixel that is surely skin (a cell share from 0.3 to 0.8, and skin's colour) and the cheapest
  to one that is surely not (beyond the cells, or not of skin's colour), a path costing the colour change along it
  beyond half a CIELAB unit a step, which is what grain leaves. A pixel whose way to skin costs more than its way out,
  by 1 to 4 units, leaves the mask over that span: the road reaches more road for nothing and the leg only across the
  leg's outline. Where neither is clearly dearer nothing changes, so skin on which the cells stop short keeps what
  the other two parts give it. No edge detector and no threshold on gradients is involved, and what a person painted
  as skin is not cut.

Deep inside skin the cells decide alone, so the shadowed parts of a face (the side of the nose, the lips, the eye
sockets) move with the skin around them. Toward the region's edge the colour part trims the mask against hair, clothes
and background, and the edges against what has skin's colour. Holes smaller than about 1 % of the picture's long side
are closed and the edge is softened. A colour alone never puts a pixel in the mask: sand, wood or a wall of skin's
colour stays out unless the cells there say skin. The mask is made on a copy of the picture 2048 pixels on its long
side and read between its pixels at full size. The looks cost a pass of the backbone each, ten to twenty-six in all:
2.6 to 5.4 s for the stage on four processor threads, against 0.7 to 1.4 s with the one pass, on the five frames below.

A picture in which no cell is surely skin, or none of those has a skin hue (black-and-white film, say), gets no mask and
is written unchanged, with a warning.

**The settings**, each multiplied by the mask's weight at the pixel:

- `lightness=<stops>` is a gain of `2^stops` on the three channels with a shoulder toward white: on the pixel's largest
  channel `x`, `y = 1 - (1 - x)^gain`, and the other two keep their ratio to it. Near black that is the gain itself;
  white stays white. A lift therefore clips nothing, and a cut leaves highlights their white.
- `saturation=<x>` scales the chroma by `1 + x` and `hue=<degrees>` turns the hue (plus toward yellow, minus toward
  pink), both in CIELAB at the pixel's own `L*`. A colour the output cannot hold keeps as much of the move as fits: the
  move is taken back toward the unmoved value until no channel passes black or white.
- `portra[=<strength>]` sets hue and saturation for you. The Portra 400 intent head (3.5) predicts, for the cells at
  least half skin, the colour skin has in the lab scans it learned from; the setting is the turn of hue and the change
  of chroma that take this picture's skin there, times the strength. It adds to `hue` and `saturation` and does not
  move lightness. On the Portra Endura print of one test portrait it came to +9° and +37 %.
  Because the target is predicted for each picture, the move differs with the skin and with what the conversion made
  of it. At full strength on four white-light scans (chroma and hue angle in CIELAB, mean over the skin cells):

  | Picture | Skin as converted | Portra target | Move |
  |---|---|---|---|
  | light skin, warm window light | 21.3, 59.0° | 17.5, 54.6° | -18 % saturation, 4.5° toward pink |
  | light skin, two people outdoors | 24.9, 64.5° | 22.9, 60.7° | -8 %, 3.8° toward pink |
  | light skin, mother and newborn indoors | 11.3, 58.9° | 11.8, 56.5° | +4 %, 2.3° toward pink |
  | light skin, a bearded man indoors | 14.2, 60.8° | 15.3, 63.4° | +8 %, 2.6° toward yellow |

  So the setting is a correction toward one rendering and not a fixed boost: skin the conversion left dull gains
  saturation, skin it left strong and yellow loses some, and most turn toward pink. Lightness stays as it was.
  Clipping was unchanged in all four. The table is measured; whether each result pleases has not been judged by eye.
- `mask_out=<file>` also writes the mask to that file (a `.tif` or a `.jpg`) as a green overlay: the picture as it is
  before the move, 2048 pixels on its long side, each pixel taken half way to green by its mask weight. A file that
  is the picture, its sidecar or an input, however named (`./`, `..`, a link), is refused before the conversion.
- `mask_in=<file>` reads such an overlay back with a person's corrections painted on it (below).

**Corrections by hand.** The head can still miss a figure or take in something that is not skin, so the mask can be
corrected: write the overlay with `mask_out`, paint on it in any editor, and give it back with `mask_in`. The stage
compares the file with the overlay it would write itself, pixel by pixel:

- *green paint* says skin is here. The painted place counts as cells surely skin and is trimmed at its edge by the
  colours of the skin under it, like the rest of the mask, so a rough fill is enough: a fill that runs over hair, a
  shirt or the background does not put them in the mask. Seeds whose lightness is an outlier among the fill's are
  dropped before the fit (brown hair has a skin hue but is far darker than the skin it frames), and what the colours
  leave out inside the fill but skin encloses on every side (eyes, lips) is taken back in;
- *red paint* says there is no skin here, and the place gets no weight;
- a pixel on the way from the picture to green carries a weight. Where that differs from the stage's own, it is a
  correction made in an earlier round and is kept as it is. The overlay `mask_out` writes after corrections shows the
  corrected mask, so it can be painted on again and corrections add up;
- anything else (another colour of paint, a retouch) is not read, and the stage's own mask stays there.

The corrections are read from the difference to the picture, so the overlay must be of this picture as it is converted
now: after a change of the conversion (brightness, the print, the crop) it is refused, and a new one is to be written.
The skin settings themselves can change freely between rounds, as the overlay shows the picture before the move. A TIFF
gives the corrections back exactly. A JPEG does not keep the overlay's values (on film its errors follow the grain: up
to 92 of 255 on one of two frames saved again at quality 75 to 90), so it is read through a blur of 2 pixels of the
overlay, which left errors of 15 or less on those; the edges of corrections kept from a JPEG soften by that much each
round. The file can have any size.

![The mask of the two hands, paint on its overlay, the corrected mask, and the adjusted print with each mask](samples/skin_hands_mask_in.jpg)

*The right half of the frame at the top of this section (the paint was drawn by a script). 1: the overlay `mask_out`
wrote, with three places of the arm left out: a corner at the frame's edge, the hair in shadow along the arm's lower
edge and a pale highlight. They are skin without skin's colour, so a rough fill of pure green, which the stage trims
to the skin's colour, does not bring them in (tried: of 6.1 % of the picture painted so, 5.0 % was kept, all of it
mask already, and the three places stayed out). 2: the three painted at half strength, each pixel taken half way to
green as the overlay itself draws full weight. Paint of that kind is a weight and is kept as it is, not trimmed by
colour, so it has to follow the outline. 3: the overlay after the run that read it with `mask_in`, the arm whole
(1.8 % of the picture kept from the paint; the mask 41.6 % against 40.7 %). Below: the print with
`--skin lightness=0.8,portra=0.5` through the stage's own mask, where the hair's band and the corner stay darker
beside the lifted skin, and through the corrected one. Clipping is the same with either (at white 0.0032 % of the
picture, at black none). Same picture and licence as above.*

```bash
neg_process ... --skin lightness=0.8,portra=0.5,mask_out=mask.tif -o print.tif scan.NEF
# skin that has skin's colour: paint it pure green, roughly; the fill is trimmed to the skin under it
# skin that has not (deep shadow, a highlight): paint it with a green brush of 50 % opacity, along its outline
# save as painted.tif
neg_process ... --skin lightness=0.8,portra=0.5,mask_in=painted.tif,mask_out=mask2.jpg -o print.tif scan.NEF
```
The Portra setting reads its target on the whole frame's cells that are at least half skin (the head's, or after a
correction the mask's), so it moves nothing for a figure smaller than about a thirtieth of the picture's long side,
found by a closer look or painted in.

Pixels with no mask weight are not written, so the picture outside the mask is the conversion's, value for value. The
sidecar's `skin` block records the settings, the moves applied, the head, the closer looks taken, the mask's share,
what was read from a corrected overlay, the skin's colour before the move and the picture's clipping at both ends
before and after. A channel that was not at white or at black before the move is not put there by it, to the code.

**Limits.** The skin head is a first one: trained on digital photographs with a segmenter's labels and checked on one
film portrait, where the mask holds 95.9 % of the segmenter's skin and 0.008 % of everything else (print) and 93.3 % and
under 0.001 % (scene); with the one pass alone it held 96.4 % and 0.12 %, and 93.7 % and 0.011 %. Five TriLED frames
with people (Portra 400, as prints and as scenes) were looked at, not measured against a segmenter: two portraits and a
child's full figure are masked as before; of two people small on a road the one pass took parts of the limbs with a
bag and the road beside them, and the looks take the limbs, both faces and a hand, without the bag; a child 0.02 of
the picture's long side tall in the face, not found by the one pass, is found (face and arms; a hand held up beside
the face only faintly). The rules for the looks and the edge step's numbers were set on these seven pictures, so
they are not a test of them. A figure smaller again, of which the half-frame tiles show no trace, is still missed, and
`mask_in` adds it. On nineteen white-light pictures from other people's films, none used to set the rules, the mask was
looked at on the finished previews: two dark-skinned people are masked (face; face, neck, chest, arm and hand), one
with part of a brown leather bag; a man on a wooden floor of his skin's colour is masked without the floor; fourteen
pictures without people get no mask (`models/skin_head/README.md`). On ten public white-light camera scans, also not
used to set the rules, seven with people are masked and three without get none; a man's beard is taken as skin with
his face (red paint through `mask_in` removes it), and of two hands close up three small places of a forearm are
left out (above).
Groups have not been tried. A lift of the skin leaves
hair and clothes where they were; how large a lift still looks natural has not been judged. Corrections by hand were
tried on those frames with paint made by a script, not by people with an editor. Because the mask depends on position,
the stage cannot be part of a colour table, an ICC profile or a CLF, and is refused for a density output.

Code: `src/convert/skin_stage.cc`, `src/search/dinov3_engine.h` (`SkinHead`), `src/cli/pipeline.cc` (`skin`).

# 5. Print emulation

## 5.1 What it models

![Flower fields printed on Kodak Portra Endura paper and on Kodak Vision 2383 print film](samples/print_materials.jpg)

*The same frame printed on Kodak Portra Endura paper (left) and on Kodak Vision 2383 print film (right).*

In a darkroom, a printer lamp shines through the negative onto a print material: a paper, or a print film for cinema.
Each of the material's three layers responds to its own part of the light, by its characteristic curve, and forms a dye.
The finished print is then looked at under a viewing light.

The print emulation follows that chain, starting from the film's densities as the scan measured them, and ending with
the colour an eye adapted to the paper would see.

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

*How the emulation transfers the negative's density to a print seen under a viewing light. The slanted boxes are the
data it starts from: the film's measured densities, the paper's published data, and the viewing light. None of the steps
runs on its own: each line in brackets names where it is encoded, as the next diagram shows.*

Step by step:

1. **The negative's densities.** The scan gives the film's density in each of the light's three channels. Through the
   film's measured dye spectra, negicc knows what those densities mean in dye amounts.
2. **What the paper sees.** The paper's layers are sensitive to different wavelengths than the scanner's channels.
   negicc converts the film's density into the density each paper layer would read under the printer lamp: the
   **printing density**.
3. **The exposure.** The print's exposure decides which density of the negative prints as mid grey; the colour balance
   shifts the three layers against each other, as a printer's filters do. A pre-flash adds a little uniform light.
4. **The curves and the dyes.** Each layer's characteristic curve turns its exposure into an amount of dye.
5. **The print and its viewing.** The three dyes and the paper base give the print's reflectance at every wavelength
   (transmittance for a print film). Multiplied by the viewing light (D50 for a paper, a cinema projector for a print
   film) and seen through the CIE observer, that gives the colour.
6. **The paper's white.** The colour is shown relative to the paper's own white, as the eye adapts to it (5.7).

![Portra Endura's layer sensitivities, characteristic curves and dye spectra](samples/print_paper_data.png)

*One paper's data, as the emulation uses it: Kodak Professional Portra Endura's layer sensitivities, the characteristic
curves that turn exposure into dye, and the dyes' spectra. Data:
[spektrafilm](https://github.com/andreavolpato/spektrafilm)'s `kodak_portra_endura` profile, CC BY-SA 4.0.*

### How it is computed

The whole chain is written into one ICC profile per print material, shaped like the chart profiles: three input curves
and a 45 × 45 × 45 colour table. The conversion then runs a print exactly as it runs a chart profile (4.1).

```mermaid
flowchart TB
  e(["E"]) -.-> scan
  scan["Input matrix<br/>3×3 matrix"] --> knee["Soft knee<br/>formula"]
  knee --> c1
  subgraph curves ["Input curves: one per-channel table, 4096"]
    direction LR
    c1["Film density"] --> c2["Grey balance"] --> c3["Paper's curve"]
  end
  gb(["g, b"]) -.-> c1
  a(["A"]) -.-> c2
  c3 --> t1
  subgraph table ["Colour table: one 3D LUT, 45³"]
    direction LR
    t1["Undo paper's curve,<br/>keep greys grey"] --> t2["Printing density"] --> t3["Dyes, spectrum,<br/>viewing light"]
    t3 --> pw["Paper's white"]
  end
  pw --> srgb["To linear sRGB<br/>3×3 matrix"]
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

*The same chain as the computer runs it, with each step's encoding (borders as in the overview's legend): the three
steps in a frame are folded into one table. The rounded nodes are where the print's settings act: the print's search
moves the colour balance `g` and `b` on the film's density and the print exposure `A` on the grey balance, and holds the
scan's exposure `E` where the film base reads its normal level.*

The split is chosen for speed and accuracy. The paper's S-shaped curve would be sampled badly by a table of 45 points,
so it goes into the input curves, which have 4096 entries per channel.

The table then holds only the colour, which changes slowly. The table depends only on the paper and the film, not on the
frame, so it is computed once; the search only rewrites the three curves for each exposure and balance it tries, which
takes about 5 ms.

In the curves, each channel's density goes through the film's **grey balance curve** (5.2), which gives the density of
the film's grey with that density. The print exposure `A` is subtracted, and the result is scaled by the bracket's tilt
(5.2): `(grey balance − A) × (1 + tilt)`. That is the grey's distance from the print's mid grey, the same in all three
channels on a grey. The paper's curve turns it into a table coordinate.

Code: `src/print/print_material.cc`, `src/print/print_icc.cc`.

## 5.2 Density

The print emulation works in density, the logarithm of how much light the film stops. A pixel at a quarter of the base's
level has density 0.60 above the base (−log10 0.25). Density is measured in two ways:

- **Light density** is what the scanner's own three channels see.
- **A standard measure** (Status M, RP 180 or APD) is what a densitometer, or a film printer, would read.

Going from one to the other needs the film's dyes. Each profile set holds a 3×3 matrix from light density to the amounts
of the film's three dyes (which depends on the scanner's light) and one 3×3 matrix per standard measure from dye amounts
to that measure (which does not), all fitted on a model of the film made from its published dye spectra. A scanner with
another light needs only the first.

**The grey balance curve.** The chart's grey steps, read in all seven brackets (168 points), show how the film's three
channels relate on a grey. A smooth curve through them gives, for a density in one channel, the APD of the grey that has
that density. It lets the print know what "grey" means on this film at every density.

**Each bracket's mid grey and tilt.** The chart's 18 % grey step gives each bracket's mid grey in APD. The slope of a
bracket's grey steps against the grey balance curve is `1 + tilt` (so **tilt** is the offset from 1): how the film's
channels drift apart as exposure changes, which some stocks do more than others.

Code: `src/print/density.cc` (`density_encode_in_place`); the matrices and curves are in `bundle.json`.

## 5.3 The print matrix and the print material

Ten print materials are built in. Eight are spektrafilm print profiles, used as published: six papers (such as Kodak
Portra Endura) and two print films (Kodak Vision 2383 and 2393); `--print <file>` takes another such profile. The other
two are the SP-3000 looks (section 6).

From the material, negicc computes what it needs:

- **The printing density.** Each paper layer's spectral sensitivity, under the TH-KG3 printer lamp (a 3400 K lamp behind
  a heat filter, as spektrafilm defines it; an external profile that omits the lamp falls back to a 3200 K blackbody),
  gives a 3×3 matrix from the film's dye amounts to the density each layer reads. Combined with the film's matrices,
  this is the **print matrix**: from the film's measured density to the paper's printing density. The lamp is bare
  unless the enlarger's filters are set (5.5).
- **The aim.** The exposure of each layer that prints an 18 % grey, neutral against the paper's white. Mid grey on the
  negative is placed at printing density 0.70, and prints at the aim.
- **The viewing light.** D50 for papers; for the built-in print films, the Kinoton 75P cinema projector (external
  profiles also accept D55 and D65, and an external print film without a viewing light defaults to D55).

From there, a printing density becomes a colour as in the diagram above. A layer reading printing density 0.70 is
exposed at its aim; each 0.30 of density above that (one stop) halves its exposure. Its curve gives a dye amount, the
dyes and the base give the print's spectrum, and the viewing light and the observer give XYZ.

**Settings.** A material takes settings in the same value: `--print <material>,<key>=<value>,...`. The papers and print
films take `pre_flash` and the enlarger's filters `filter_y`, `filter_m` and `filter_c` (5.5); the SP-3000 looks take
`pre_flash`, `saturation` and `vividness` (section 6). Unknown keys and
values out of range are refused before the run starts. There is one print per output, and a second `--print` is refused.

### The looks that mimic the SP-3000 look

`sp3000_nega_standard` and `sp3000_nega_soft` are print materials of another kind, chosen with `--print` like a paper.
Section 6 describes them.

Code: `src/print/print_material.cc` (`load_spektrafilm_print`), `src/print/sp3000_looks.cc`.

## 5.4 The print ICC

The print ICC is the whole chain written as a profile (the "How it is computed" diagram in 5.1). It is computed when a
print asks for it, from the material and the profile set; nothing of it is stored. Every machine computes the same
table, because the few maths functions whose last digits differ between C libraries are negicc's own.

The colour table holds only colour and the curves hold the paper's tone, as described in 5.1. To make that work in every
channel, the paper's curve is rescaled so that it spans the table fully and always falls steadily; so it can be undone
exactly in the table whatever the print exposure.

### Neutral greys

Away from mid grey, each paper layer follows its own curve, and the dye mix that looks neutral changes with density. So
a grey on the film would print with a cast that drifts along the tones: on Portra 400 under the RGB LED, up to `a*` +8
in Ultra Endura's deepest shadows and −5 in Vision 2383's.

The table removes that drift. For each material, negicc solves, at every grey level, the three channel values that print
a true grey of the same lightness, and moves each table node towards them.

The correction is whole on near-greys and fades out on saturated colours (fully applied below a chroma of 5, not at all
above 20), because a per-channel correction would otherwise shift saturated colours and could push them into clipping.
Where the solve cannot reach a grey (deep shadows on some papers), the last reachable correction is held. A material
that cannot be corrected prints without it, with a warning. The SP-3000 looks keep their own greys (section 6).

### The table's accuracy

The table is a sampled copy of the chain, so it differs from the chain by the sampling alone; this says nothing of how
close the chain is to a real print (8).

On the RGB-LED profile sets, every chart patch of every bracket printed through the table and directly by the chain
differs by 0.06 to 0.14 ΔE00 on average per material (at most 0.5). On the white-light sets the difference is at most
0.8 ΔE00, with a median under 0.1.

## 5.5 The print's exposure and its curves

The print's exposure `A` is the film density that prints as mid grey: a larger `A` means a denser negative is needed for
mid grey, so the print comes out darker, as with a longer exposure in the darkroom. It is applied after the grey balance
curve, so it moves a grey along the grey axis and keeps it grey. Each bracket's own print is the one at that bracket's
mid grey.

The tilt is taken from the two brackets whose mid greys are nearest above and below `A`, blended in between. When `A`
changes, only the three input curves are computed again; the table stays.

The colour balance `g` and `b` is applied in the curves too, after the soft knee, so film at the base's density never
passes the knee whatever the balance. The input matrix carries the exposure `E` alone (held at 1 in the frame's units).

**The print's own curves on white light.** A white-light print has the crossover the curve fit takes out of a scene
(4.3): its `g` and `b` shift each channel's whole density range alike, so they cannot take out a cast that changes from
shadows to highlights. So after its search (5.6) the print fits a slope on its green and blue light signal, on its own
render, in the curve fit's form and with its constants (4.3): in stops below the film base, the light at the print's
`E` (1) and its own `g` and `b`, a slope `1 + a` (`k` is 0), held past the frame's densest grid cell; red is the
reference and has no curve, and at and above the base the curve is the identity. The curve is the first thing the
print's curves do to the light: before the print's gains, the grey balance curve, `A` and the tilt, so moving `A` does
not move it. For example, a blue slope `a` of −0.2 takes a blue value 2 stops below the base 0.4 stops back up.

The fit takes nothing from the scene's search or fit. It reads, at the search's result, the frame's grid cells through
the print's own tables at its `A`, `g` and `b`, the print's intent field there (its lightness held from the search) and
the neutral head on the same render; both are held, not predicted again for each trial. It solves the two slopes with
`g` and `b` in one solve, each trial at the `A` that keeps the grid's median lightness at the search's, by the curve
fit's rule: the cells the neutral head finds neutral come out grey at every lightness, pulled by the weight of that
evidence, and the intent field is a second opinion on the overall magenta-green balance (4.3). `A` is then metered again
on the print's real tables, to the same median lightness. A fit that finds too few cells or no start, breaks the
curve's shape or needs an `A` outside its range falls back to the search's print, and its record says why. A fit whose
solver stops without settling is kept, as the scene's fit keeps it, and its record says it did not converge. The
SP-3000 looks fit their curves as the papers do (6.1). With `--fit_curves off`, a fallback or on TriLED the print is the
search's.
The print ICC carries the curve in its input curves, and a density file's CLF in its grey balance curve node (5.9). The
print sidecar's `input_curves` block records it in the curve fit's form, its exposure the print's `E`, 1.

**Pre-flash** (`pre_flash=f`, 0 to 0.10) is a uniform exposure on the paper before the picture, `f` times the exposure
that prints mid grey. It lifts the lightest tones off the paper's white and lowers the physical paper white a little
(before media-relative scaling maps it back to display white). For example, with `f` = 0.05, a part of the print that
would get 1 % of the mid-grey exposure gets 6 %. The print's search measures its exposure with the flash in.

**The enlarger's filters** (`filter_y`, `filter_m`, `filter_c`, each 0 to 170, default 0) put a colour head's yellow,
magenta and cyan filters in the printer lamp, as spektrafilm's enlarger has them: each an edge shaped like the error
function (yellow passes light above 516 nm, magenta below 500 nm and above 610 nm, cyan below 607 nm), set in Kodak CC
units, where 100 is a density of 1.0 in the band the filter holds back. The print matrix (5.3) is then fitted under the
filtered lamp. Nothing else changes: a layer's printing density is read relative to the film base's, so the filters do
not shift the print's balance, which stays the search's `g` and `b`; they change which wavelengths each layer reads,
and so how much of each film dye it sees. With spektrafilm's filters for Portra 400 on Portra Endura, yellow 52.53 and
magenta 51.57, the paper's red layer reads 0.98 of the film's cyan dye and 0.095 of its magenta, against 0.85 and 0.18
under the bare lamp: the filters hold back the green light through which that layer also saw the magenta dye. The
default is the bare lamp, so a print without the keys is the print it was.

Code: `src/print/print_icc.cc` (`PrintContinuum`), `src/print/print_material.cc` (`apply_print_preflash`,
`enlarger_filter_transmittance`, `compute_print_matrices`).

## 5.6 The print's search

A print is searched on its own profile, not on the chart profiles. Every preview goes through the print profile exactly
as the conversion will render it, so the search judges the picture that is written. It finds the print's exposure `A`
and colour balance `g`, `b`:

1. **The scan's exposure is fixed** where the film base reads its normal level, so the print sees the negative's own
   density above its base, as the brackets were measured, whatever exposure the scan was made at.
2. **The first exposure** is metered: the `A` at which the frame's average prints at mid grey.
3. **The lightness target** is the average of the intent head's predictions at that exposure and half a stop either
   side.
4. **The colour balance** is screened at that exposure. Equal gains print the film's grey as grey, but the frame's light
   need not be neutral.
5. **The loop.** Each step renders the print, predicts the colours again, and solves `A` (searching up and down its
   range) with the best `g` and `b` at each `A`. It stops when the score or the settings stop changing, after at most 16
   steps.
6. **The step kept.** Of the steps whose clipping (at black and at white together) is within half a percent of the
   least, the one with the best score is kept.
7. **The print's own curves** (white light, every material, SP-3000 looks included): the green and blue slopes
   fitted at the step kept, with its `g` and `b`, and `A` metered again (5.5).
8. **The CLUT fit** (white light by default, the SP-3000 looks included): the print's colours moved toward the
   intent field at the step kept, composed into the print's table (4.4).

There is no tournament, clip fallback or highlight pullback: there is no bracket to change, and the print's white is the
paper's. The conversion then renders the print with no shoulder and no tone stage, since the paper's curve gives the
tone.

A print is made by its own search: `--target`, `-E`, `--gain_g`, `--gain_b`, `--tone_stage on`, a recorded tone curve
(or any `--tone_stage` other than `auto` on a density output) and recorded `--fit_curves` curves are refused with
`--print`, and running the recorded command again (the print's curve fit and CLUT fit included) reproduces it. `--fit_curves off`
leaves a white-light print without its own curves. The default print of a picture output (no `--print`, no `--scene`) is
the same print on `kodak_portra_endura`, its curve fit included, and its recorded command names the material. There the
scene picture's own options, and any `--tone_stage` other than `auto`, are refused with a message that they need
`--scene`: they set the scene picture, and do not switch the output to it. A scene picture's recorded command gives
`--scene`; with its settings automatic, `--scene` alone, since its exposure comes from this print's search (4.2).
`--brightness` moves the print's `A`, and `--tint` and `--warmth` its colour balance, solved on the print profile with
its curves. A setting that changes the table (`saturation`, `vividness`, `pre_flash`, the enlarger's filters) has the
search run again on the changed print.

Code: `src/search/print_search.cc` (`search_print_continuous`), `src/search/fit_curves.cc` (`fit_print_curves`).

## 5.7 The print's white

The paper is not a perfect white: Portra Endura's base reflects 81 % under D50. An eye looking at a print adapts to the
paper, and sees it as white. So the print is shown relative to its paper, as ICC media-relative colorimetry defines:
every colour is scaled so that the paper base becomes the display's white. For Portra Endura that is a factor of 1 /
0.814 = 1.23, so the 18 % grey shows at about 22 %.

The paper's tint is then not shown, and mid grey shows neutral. A saturated light colour can still exceed white in one
sRGB channel, and that channel is cut.

| Material | Light | Base `Y` | `L*` | `a*` | `b*` |
|---|---|---|---|---|---|
| Fujifilm Crystal Archive Type II | D50 | 0.828 | 92.9 | +0.11 | +0.29 |
| Kodak Ektacolor Edge | D50 | 0.787 | 91.1 | +0.21 | +0.00 |
| Kodak Professional Endura Premier | D50 | 0.788 | 91.1 | +0.57 | −2.75 |
| Kodak Professional Portra Endura | D50 | 0.814 | 92.3 | +0.17 | +0.77 |
| Kodak Professional Supra Endura | D50 | 0.828 | 92.9 | +0.10 | +0.34 |
| Kodak Professional Ultra Endura | D50 | 0.623 | 83.1 | +0.60 | −4.11 |
| Kodak Vision 2383 (print film) | K75P | 0.869 | 94.7 | +0.16 | +5.88 |
| Kodak Vision Premier 2393 (print film) | K75P | 0.873 | 94.9 | −0.09 | +1.79 |

*The papers' bases, computed with the Portra 400 TriLED profile set. Ultra Endura's base is as spektrafilm gives it, two
to two and a half times as dense as the others'; it has not been checked against a data sheet.*

## 5.8 The film base of a print

A print's lightness is set relative to the film base (5.6, step 1). A base estimate darker than the film's thinnest
areas would push thin film past the knee and cut the print's shadows. So when the base is not a capture, it is raised
until it is no darker than the picture's thinnest film (the brightest 0.5 % of the frame), keeping its colour.

For example, if that part of the frame reads 1.1 times the base in red, the base is raised by 10 % in all three
channels. A captured base is taken as it is.

Code: `src/search/print_search.cc` (`print_floor_factor`).

## 5.9 The density file and its CLF

The density file is the film as measured: each pixel's density above the film base, in Status M, RP 180 or APD, with no
exposure, balance, curves or tone applied. It is written as a 16-bit TIFF or a 10-bit DPX (Cineon when RP 180). The
search's balance is recorded in it as a suggestion.

```
code = offset + scale × factor × density        16-bit: 1520 + 8000 × ...        10-bit: 95 + 500 × ...
```

The factor is 1.00, 0.92 and 0.95 for red, green and blue in APD (the ADX encoding), and 1 otherwise. For example, a
green APD of 1.0 in a 16-bit file is written as 1520 + 8000 × 0.92 = 8880. Light densities above 4.0 are clamped before
the measure matrix, and 10-bit DPX codes saturate below that (at density 1.856 for Status M, RP 180 and APD red, or
2.017 and 1.954 for APD green and blue).

**The CLF** (`<output>.clf`) renders the density file as the print in any program that reads CLF through OpenColorIO. It
carries the same chain as the print ICC: the grey balance curve (with tilt) at the search's exposure and balance (on
white light after the print's own fitted curves; 5.5), the neutral-greys correction (not on an SP-3000 look), the print
matrix, and the material's curves and colour as a 1D and a 3D table, the CLUT fit (4.4) in the 3D table. (Only on a bundle without grey balance curves does
it fall back to a single frame matrix carrying per-channel contrast slopes.)

Each CLF fits the one file it is named after. To print lighter or darker, add a constant to the three offsets of its
frame matrix: a positive constant raises the printing density, so each layer gets less light and less dye and the print
is lighter; a negative one makes it darker; 0.30 is a stop. For spektrafilm materials, its tables derive from
spektrafilm's print profiles and carry their licence notice (CC BY-SA 4.0); SP-3000 look CLFs carry the look's own
description and non-default settings instead.

**Where the CLF and the picture differ.** On film thinner than its base: the picture takes it through the soft knee,
while the density file keeps it down to its lowest code. Elsewhere they agree closely: on two RGB-LED frames printed on
all eight materials, the CLF differs from the picture print by 0.11 to 0.23 ΔE00 on average (0.36 to 0.68 at the 95th
percentile). The two sample the neutral-greys correction on different grids.

Code: `src/output/image_writer.cc`, `src/print/print_clf.cc` (`frame_print_clf`).

## 5.10 White-light scans

![A colour negative scanned with a camera under white light, as the scene and through four prints](samples/camera_scan_prints.jpg)

*A white-light camera scan converted by negicc, left to right: the scene; Kodak Portra Endura; Kodak Vision 2383;
`sp3000_nega_standard`; `sp3000_nega_soft`. The negative scan is by the forum user jjbraun, from the discuss.pixls.us
Play Raw thread ["Negadoctor color negative"](https://discuss.pixls.us/t/43472), licensed [CC BY-SA
4.0](https://creativecommons.org/licenses/by-sa/4.0/). The strip is negicc's conversion of that file, shared under the
same licence (CC BY-SA 4.0).*

A white-light scan makes prints and density files as a TriLED scan does. What differs is how the film's density is read.
Nothing of the white lamp or the camera is measured spectrally, so linear Rec.2020 is taken as what it is defined to be:
the CIE observer under D65.

The matrix from light density to the film's dyes is fitted for that; the rest of the chain, from the grey balance curve
on, is computed from the white-light reading of the chart, as for TriLED. There is no crosstalk correction; the print
fits its own green and blue curves (5.5), on every material, and its colours are moved toward the intent field (4.4).

**Limits.** The result is only as good as the camera's colour matrix. Read under both lights, the same chart patches
differ by 0.03 to 0.09 in APD (root mean square), 1.5 to 2 times the best a 3×3 fitted to the chart could do.

Printed through their own profiles, the same chart negatives read under the two lights differ by about 4 to 5 ΔE00 on
average, and by about 3 on the grey steps.

**Scans from other cameras.** Two scans posted on the pixls.us forum, made with cameras and lamps the profiles were not
made with, serve as white-light examples:

- [Fête du Travail](https://discuss.pixls.us/t/45538/1), posted by jonathanBieler (Canon EOS R), converted as a scene
  with `--film_stock portra400 --light_source d65 --roi auto --scene -P srgb`;
- [Negative inversion challenge! Skin tones and greens](https://discuss.pixls.us/t/59155/1), posted by DanielE (Nikon
  D810), printed on Kodak Portra Endura (`--print kodak_portra_endura -P srgb`) and, through a density file and its CLF,
  on Kodak Vision 2383 (`-P apd --print kodak_2383`, then `oiiotool scan.tif --ociofiletransform scan.tif.clf`).

On the second scan, the CLF print and `--print kodak_2383 -P srgb` differ by 0.23 ΔE00 on average (0.54 at the 95th
percentile), most of it in the thinnest film, at or near its base, which the two handle differently (5.9).

## 5.11 Derivations

- **The print matrix** is the paper's matrix from dye amounts times the inverse of the film's matrix to the measure.
  This holds because both start from the same dye amounts. Where Status M was calibrated on the chart, the calibration
  is undone in the print matrix, so it belongs to the Status M readout alone.
- **The density matrices' accuracy** against the film model: on the RGB-LED sets, root-mean-square errors up to 0.010 in
  density (worst 0.10); on the white-light sets up to 0.018 (worst 0.22). These are errors against the model, not
  against the film.
- **Outside the data.** The film's spectral data stops at 400–405 nm at the blue end and 680–700 nm at the red end (Ektar
  100 at 680 nm, Portra 160 at 695 nm, Portra 400 at 700 nm). Below the first wavelength, the film is held at its first
  value, where a paper's blue response is a few percent (1–4 %). Above the last wavelength, the film is taken as opaque,
  as spektrafilm takes it; that drops a substantial share of a paper's red-layer response (12–36 % on Portra 400,
  20–42 % on Portra 160 and 50–57 % on Ektar 100 across the built-in materials).

# 6. The SP-3000 looks

![A frame through the two looks that mimic the SP-3000 look, plain and with settings](samples/sp3000_looks.jpg)

*Left to right: `sp3000_nega_standard`; `sp3000_nega_soft`; `sp3000_nega_standard,saturation=4,vividness=20`;
`sp3000_nega_soft,saturation=4,vividness=20`.*

Two built-in print materials mimic the SP-3000 look: `sp3000_nega_standard` and `sp3000_nega_soft`. A look is chosen
with `--print` like a paper, and it prints through the same print ICC, search and outputs. What differs is how it turns
a printing density into colour.

Product names mentioned here are trademarks of their owners; negicc is not affiliated with or endorsed by them.

**What a look is given.** Under the RGB LED, a look reads each channel's density on its own, since each narrow band
already sees mostly one dye. Under white light, whose channels mix the dyes, it reads the printing density that the
Kodak Portra Endura paper would read, scaled so that greys stay grey.

## 6.1 The stages of a look

A look turns the three printing densities into a colour in five stages:

1. **Tone curve**, per channel: printing density → a coordinate of the look's table (0 to 1) → a tone `T` (0 to 991).
   `pre_flash` acts here, on the curves.
2. **Saturation**: a 3×3 matrix on the three tones.
3. **Colour table**: the three tones → three output codes (0 to 1020), a 3D table. **Vividness** replaces this table by
   a blend of two other tables of the look, a start and a target.
4. **Output stage**: the three output codes → three sRGB codes (0 to 255), a 3D table, the same for both looks.
5. **To XYZ**: the sRGB codes are decoded and taken to XYZ D50 through the sRGB colorants.

So saturation acts on the tones and vividness on the output codes; neither is applied in sRGB, which appears only as the
output stage's result.

```mermaid
flowchart TB
  subgraph run ["At conversion: what a pixel passes through"]
    in["Input matrix, knee<br/>3×3 matrix, formula"] --> pc["Print curves<br/>per-channel table, 4096"]
    pc --> pt["Print table<br/>3D LUT, 45³"]
    pt --> out["Output<br/>3×3 matrix, formula"]
  end
  subgraph fill ["Inside the look's table: how each node is filled"]
    tn["Tone per channel<br/>per-channel table, 45"] --> sat["Saturation<br/>3×3 matrix"]
    sat --> col["Colour table or vividness blend<br/>3D LUT, 45³"]
    col --> os["Output stage to sRGB codes<br/>3D LUT, 45³"]
    os --> xyz["To XYZ D50<br/>formula, 3×3 matrix"]
  end
  xyz -.-> pt
  classDef mat stroke-width:2px
  classDef tab stroke-width:2px,stroke-dasharray:7 4
  classDef lut stroke-width:5px
  classDef fx stroke-width:2px,stroke-dasharray:2 3
  class sat mat
  class pc,tn tab
  class pt,col,os lut
  class xyz fx
```

*Top: a look at conversion, the same as a paper. Bottom: the stages that fill the look's own table, which the print
table is computed through. None of the bottom stages runs on a pixel.*

**What is applied, and when.** The look's file holds its tone curves and a 45³ table from their coordinates to XYZ: the
look at zero settings, used as it is. With a setting, each node becomes its stored colour plus the change the settings
make there (stages 2 to 5 at the settings, minus the same at zero); at saturation −9, the look at the settings alone.

The look's greys are its own: the neutral-greys correction of the papers (5.4) is not applied. On white light, by
default, the curve fit (5.5) and the CLUT fit (4.4) then move a look's greys and colours as they do a paper's: the
fit takes the greys the neutral head finds toward neutral, and the CLUT fit takes the colours toward the search's
prediction. `--fit_curves off --fit_clut off` prints the look alone, with its own greys and colours. Under the RGB LED
neither runs by default.

## 6.2 Saturation and vividness

**Saturation** (−9 to 9, default 0) strengthens or weakens the colour. It moves each channel's tone away from, or
towards, the mean of the three, by 6 % per step from −8 to 9; equal tones (a grey) stay as they are. For example, at
saturation 4 the tones (600, 500, 400) become (624, 500, 376): the spread around 500 grows from ±100 to ±124.

Saturation −9 is its own case, not one more step: every channel becomes the mean of the three, so no colour difference
is left and the print depends on the tone alone. The colour balance `g` and `b` then cannot change the colour, so the
print's search holds them and searches only the exposure.

**Vividness** (−50 to 50, default 0) blends the look's start table towards its target table, the more vivid one, with a
weight of 0.05 per step above 0 and 0.025 per step below.

A weight of 1 is the target table itself; 0 is the start table. So vividness 20 gives a weight of 1, the vivid
rendering; 50 gives 2.5, past it in the same direction; −20 gives −0.5, away from it. At vividness 0 the look's own
colour table is used, not the blend.

**Pre-flash** (0 to 0.10) is the same uniform exposure as on a paper (5.5): it softens the highlights.

## 6.3 Standard and soft

The two looks share their density axis and their output stage, and differ in everything else: the tone curves (by up to
0.08 of the coordinate), the tones (by up to 29), and the colour, start and target tables (by 40 to 48 output codes on
average, up to 290).

On a grey ramp, the soft look has about 14 % less contrast at mid grey (`L*` rising 156 per unit of printing density
against 182), blacks at `L*` 1 rather than 0.1, and about 7 % less chroma in its table's colours.

Swapping parts between the looks shows where this lives: the soft colour tables alone lower the mid-grey contrast to 151
and the mean chroma by 2.8 of the 3.5, while the soft curves and tones alone raise the contrast to 191; the lifted
blacks come about equally from both.

**Search, knobs and outputs** are those of a paper (5.6), with the search run again for each setting (at saturation −9,
`--tint` and `--warmth` hold `g` and `b` at 1 and only `--brightness` moves `A`).

Code: `src/print/sp3000_looks.cc` (`build_look`); the file layout is in `profiles/sp3000_looks/README.md`.

# 7. The virtual negative

![A photograph as its camera rendered it, and printed by negicc from three virtual negatives and on two print materials](samples/virtual_negative.jpg)

*Left to right: the camera's own JPEG; Portra 400, Portra 160 and Ektar 100, each printed on Kodak Portra Endura;
Portra 400 printed on Kodak Vision 2383. The photograph's source and licence are in the
[README](README.md#a-photograph-on-a-virtual-negative).*

`--material virtual` takes a photograph of a scene, one camera RAW, in place of a scan of film. The scene is exposed on
the film stock's film as a virtual negative: the values a scan of that film would read after the front (section 2), the
film base at its usual level. From there the print (section 5) runs as it does for a scan, with the same knee, print
profile and output encoding. Nothing is searched: the film's exposure comes from the camera, the print's from the film.

```mermaid
flowchart TB
  raw[/"Camera RAW of a scene"/] --> dec["LibRaw: linear ProPhoto,<br/>camera white balance,<br/>cut at the sensor's clip"]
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

## 7.1 The scene and the camera's anchor

LibRaw decodes the RAW to linear ProPhoto RGB with the white balance as shot and the camera's colour matrix, the
highlights cut at the sensor's white, with no brightening: 1.0 is the sensor's clip. The picture is turned as the camera
recorded it was held.

A scan's exposure is held by its film base. A photograph has none, so what holds it is the **camera's anchor**: the raw
level the camera itself rendered as mid grey (L\* 50), in stops below the clip. It is read from the JPEG the camera wrote
into the RAW. The two pictures' luminance is compared as quantiles (0.5 % to 99.5 %, over the inner area, 5 % cut from
each side), so they need no alignment: the cameras' typical tone curve is slid along the RAW's stops until it lays the
RAW's quantiles on the JPEG's. The anchor goes on the film's mid grey.

Measured on 32 scene RAWs of 30 camera models (the Play Raw category of discuss.pixls.us): the anchors' median is 3.71
stops below the clip, 27 of 31 within half a stop of it. The farthest are 1.75 stops below (a dynamic-range mode that
underexposes the RAW) and 1.23 above (an infrared frame). A fixed level for every camera therefore fails on some: rendered
at the anchor, a frame's lightness quartiles lie 1.3 L\* from its JPEG's on average (3.9 at most); at the fixed 3.71
stops, 4.0 (19.4 at most). Metering each frame for a mean level was worse than both. A RAW with no JPEG that can be read
gets the fixed level, with a warning.

`--film_exposure` exposes the film that many stops over or under the camera's exposure. The print is exposed for it
(7.3), so mid grey stays where it is; what changes is where the scene falls on the film's curves.

## 7.2 The film

**The layers' exposures.** A colour exposes the film's three layers by its spectrum, which a camera's RGB does not hold.
[spektrafilm](https://github.com/andreavolpato/spektrafilm) reconstructs a spectrum from the colour and integrates it
under the stock's layer sensitivities; the result depends on the colour's chromaticity alone, times its level. The
bundle holds it as a table (`film_model.layer_response`): 49 × 49 chromaticities under the film's reference illuminant
(D55), each with the three layers' exposures for unit X + Y + Z, normalised so that a neutral at the scene's mid grey
gives 1 in each layer. A pixel is adapted from D50 to D55 (CAT16), looked up bilinearly, and scaled by its level.
The 49 × 49 table against spektrafilm's own 192 × 192: 0.0009 in log10 exposure at the 99th percentile of a frame's
pixels, 0.0065 at most. A 3 × 3 matrix in the table's place: 0.0126 on average, 1.33 at most.

**The dye.** Each layer's curve turns its exposure into an amount of dye. The film model has such curves, but its neutral
is not the film the profiles were measured on: at mid grey it is 0.107 denser in green and 0.164 in blue than the
bundle's measured grey, and would print with a cast. So the curves are the bundle's measured grey scale (the grey
balance curves, 5.5) as dye amounts, laid along the model's neutral scale in the red light channel as the exposure
axis: at exposure *h* the film's grey is the measured grey whose red density is the model's at *h*. A grey of the scene
then has the densities the print calls grey, at every exposure, and prints neutral with the print's gains at 1.

**The inter-layer effect.** The dye a layer forms holds back the development of every layer (the film's DIR couplers).
spektrafilm models it as a 3 × 3 matrix from the dye formed to a loss of log exposure, spread across the picture; negicc
applies the matrix without the spread. The curves before the effect are those that give the measured grey scale back on
a grey, so a grey is unchanged and a colour's layers move apart. Without it the 12 frames' mean chroma was 8.1 against
spektrafilm's 13.4; with it 12.8.

**The film RGB.** The three dye amounts become the scanning light's densities above the base (the inverse of
`light_to_film`, 5.2), and the value a scan would read is n0 · 10^−D, with n0 the level every scan's film base is
brought to (2.3).

On Portra 400 the scene's mid grey lies 0.603, 0.716 and 0.766 above the base (R, G, B), and the film holds up to 1.73,
2.04 and 2.20. Film that got no light reads near the base rather than at it, because the base is not on the measured
grey scale: Portra 400 −0.001, −0.019 and −0.010; Portra 160 −0.001, −0.009 and +0.024; Ektar 100 −0.001, −0.012 and
+0.115.

## 7.3 The print

The print is the print of section 5 on `--print`'s material (Kodak Portra Endura without it), its gains at 1. Its
exposure *A* (5.5) is the one at which the film's mid grey shows at L\* 50, found by bisection through the print profile.
The rule a scan's bracket uses, *A* = the grey's own density, would show it at L\* 54, because a print is shown relative
to its paper's white (5.7) and an 18 % grey on Portra Endura is 22 % of that white. On Portra 400 and Portra Endura *A*
is 0.7653 against 0.7313. No tone stage and no highlight shoulder run, as on every print.

## 7.4 What was measured

- **Grey scale.** From 8 stops under mid grey to 6 over, printed on Portra Endura: mid grey at L\* 49.9 to 50.0 on the
  three stocks; |a\*| and |b\*| at most 1.35 (Portra 400), 2.02 (Portra 160) and 0.45 (Ektar 100), each at the print's
  black, and under 0.9 from 4 stops under mid grey up. Black is L\* 5.4, 4.8 and 7.0; 6 stops over is L\* 99.9.
- **Against spektrafilm.** 12 scene RAWs of 11 camera models, Portra 400 on Portra Endura, against spektrafilm 0.3.4 at
  its defaults (grain, halation, glare and couplers on) exposed at the same anchor, as block means on a 48-wide grid:
  ΔE00 2.0 on average (1.1 to 2.9 by frame). negicc is 1.6 L\* lighter on average: 4.8 lighter where spektrafilm's
  print is above L\* 75 (ΔE00 3.5 there), because negicc shows the paper's white as the display's white (5.7) and
  spektrafilm shows it at L\* 87; 0.5 to 1.7 lighter below that. With the lightness set equal the colours differ by
  ΔE00 1.4: chroma 12.5 against 13.3, hue 3° apart on average. The L\* range from the 5th to the 95th percentile is
  49 against 48. Pixels with a channel at 254 or more of 255: none in either; at 1 or less: 0.01 % against 0.06 %; at
  250 or more: 0.69 % against none.
- **By stage.** spektrafilm's film dye amounts were taken from inside its pipeline and printed by negicc, balanced at
  mid grey. Against negicc's own film through the same print: ΔE00 0.9 (0.6 to 1.2 by frame), so the virtual negative
  is close to spektrafilm's film; what is left is the measured grey scale in place of the model's curves and the
  inter-layer effect without its spread. Against spektrafilm's own print of that film (grain, halation and glare
  off): ΔE00 2.3 (1.6 to 3.1), so the difference lies in the print, which is the print of section 5 that every scan
  gets. spektrafilm with grain, halation and glare off against its defaults: ΔE00 0.5.
- **The print's difference, in parts.** That ΔE00 2.3, one film through both prints, is 1.6 in lightness alone and
  1.5 in colour alone. Each part below was measured by changing negicc's print in an experiment; the print itself is
  unchanged.
  - *The paper's white.* Both prints' paper white is L\* 92. negicc shows it as the display's white (5.7);
    spektrafilm's output compression lowers it to L\* 87. With negicc's white left at L\* 92: ΔE00 2.1; above
    L\* 75 negicc is then 1.0 L\* lighter, from 5.6.
  - *The print matrix.* negicc fits it to the paper's response under the bare lamp (5.3). spektrafilm's lamp has its
    enlarger's yellow and magenta filters in it, and negicc's own fit on those exposures gives another matrix: the red
    layer reads 1.00 of the cyan dye and 0.09 of the magenta, against 0.85 and 0.18. With that matrix in negicc's
    print: ΔE00 2.1, colour alone 1.3; reds from 1.5 to 0.8, the blues' hue from 6° off to 4°. Inside spektrafilm's
    print, in place of its spectral exposure of the paper, negicc's matrix costs ΔE00 1.2, the filtered lamp's 0.75,
    and a matrix fitted to these frames 0.4, which is what any 3×3 leaves.
  - *Both changes:* ΔE00 1.7, lightness alone 0.95, colour alone 1.3.
  - *The greys' tone.* One grey scale through both prints, the two changes in: negicc is 0.5 to 1.3 L\* lighter from
    1 to 4 stops under mid grey, and shows mid grey at L\* 50.0 against 49.2. With negicc's lightness mapped onto
    spektrafilm's by that grey scale: ΔE00 1.4.
  - *What is left,* ΔE00 1.4, is colour (1.3 alone). It is largest below L\* 30 (1.6; a\* +0.9, b\* +1.1): negicc
    holds its greys neutral (5.4) and spektrafilm's shadows carry a green-blue cast, a\* down to −1.7 on its grey
    scale. The rest is a matrix in place of a spectral exposure.
  - *Not a cause:* negicc's correction of the greys and its tilt. Without the correction the two are farther apart
    (ΔE00 3.0), without the tilt 2.4.
- **With the enlarger's filters.** The matrix is a setting since (5.5). The same 12 frames by `neg_process` with
  `--print kodak_portra_endura,filter_y=52.53,filter_m=51.57`, spektrafilm's filters for this pair, against
  spektrafilm at its defaults: ΔE00 1.6 (1.0 to 2.8 by frame), from 2.0 under the bare lamp; colour alone 1.0 from
  1.4; chroma 13.1 from 12.5, against spektrafilm's 13.3; lightness as before (1.5 L\* lighter). More saturated
  colours leave sRGB: 0.21 % of the pixels have a channel at 0, from 0.05 % (1.94 % on the worst frame, a blue dusk,
  from 0.20 %), nearly all in red; none has all three at 0 and none a channel at the 16-bit white, as before. The
  two renders differ from each other by ΔE00 0.8 (0.5 to 1.5 by frame). Not measured: the filters on a scan.
- **Against the prototype.** The same 12 frames by `neg_process` against the numpy prototype the design was measured
  with (spektrafilm's own table and layer exposures): ΔE00 0.40 on average, 0.61 at most by frame; the anchors agree
  within 0.02 stops.
- **Clipping at black.** With `-P srgb`, 0.05 % of the pixels of the 12 frames have one channel at 0 (0.32 % on the
  worst frame, none on 8): the red or the blue of a saturated colour that lies outside sRGB. No pixel has all three at
  0. On one frame the three stocks give 0.03 % (Portra 400), 0.07 % (Portra 160) and 1.75 % (Ektar 100), all in blue.
- **Clipping at white.** No pixel of the 12 frames has a channel at the 16-bit white. One high-key frame, 0.41 % of
  its pixels at the sensor's clip, has 8.2 % at 250 of 255 or more; the other 11 have none.
- **Time.** A 51 MP frame on 4 cores: 1.65 s exposing the film and 1.7 s printing (6.5 s and 6.7 s on one thread), in a
  run of 6 s with the decode and the write. A 26 MP X-Trans frame takes 6.2 s, 4.3 s of it the decode (2.1).

## 7.5 What it leaves out

Grain, halation, the film's glare and the spread of the inter-layer effect across the picture are not modelled; a
comparison with spektrafilm with its grain, halation and glare off differed from its defaults by ΔE00 0.5. The stocks
are the three whose RGB-LED bundles hold a layer response: `portra400`, `portra160`, `ektar100`. The input is one RAW a
camera wrote: a linear DNG, a TIFF or a JPEG is refused, as is every option of a scan (the light, the film base, the
crop, the search's and the fits'), and `--brightness`, `--tint`, `--warmth` and `--skin`. The output is `-P srgb`,
`srgb-g10` or `prophoto`. The record, `<output>.json`, has its own schema (`negicc.neg_process.virtual/1`).

Code: `src/input/virtual_negative.h` (`make_virtual_film`, `VirtualFilm::expose`), `src/input/camera_anchor.h`
(`fit_camera_anchor`), `src/input/raw_input.cc` (`load_scene_raw`), `src/input/rgb_input.cc` (`jpeg_inner_luminance`),
`src/print/print_icc.cc` (`print_a_showing`), `src/cli/pipeline.cc` (`run_virtual`), `src/profiles/profile_bundle.cc`
(`layer_response`); tests in `tests/virtual_negative_test.cc` and `tests/camera_anchor_test.cc`.

# 8. Limits and dependencies

## Limits

- **The profiles hold for one chart.** The brackets, mid greys and tilts hold for the film batch, development and scan
  the profile set was built from; film from another lab may differ.
- **The densities are a model's.** The density matrices come from datasheet spectra and have not been checked against a
  densitometer.
- **The print material is a model.** Its curves, dyes and sensitivities are spektrafilm's, and no print has been
  compared with a real one.
- **A print on an estimated base** keeps the estimate's colour in its shadows. The remedy is a capture of the roll's
  unexposed film (`--film_base`), or, on white light, a scan with the rebate in view beside the frame.
- **A print without `--roi`** searches the RAW's inset crop, or the whole scan, with whatever bare light lies in it; it
  says so.
- **The tilt removes the film's own drift** of its greys from shadows to highlights. Whether a print should keep that
  drift has not been judged.
- **Mid grey at printing density 0.70, printed as an 18 % grey.** A Cineon scan puts an 18 % card at 0.75; both are
  stated values.
- **The skin stage finds skin with a first head** trained on digital photographs and checked on a few film frames (4.6);
  its mask is worth a look (`--skin ...,mask_out=<file>`) on pictures that matter, and can be corrected by hand
  (`mask_in`).
- **The virtual negative is a model on a model** (7). Its colours are spektrafilm's layer sensitivities and spectral
  reconstruction, its tones the measured grey scale; it has been compared with spektrafilm, not with film exposed in a
  camera. The camera's anchor was measured on 32 frames, and nothing was measured on a many-core machine or a Jetson.
- **Reproducibility.** A re-run reproduces a print to the byte on the same build, machine and backend. Another compiler,
  processor or inference backend can round differently.

## Dependencies

| Quantity | Made from | Kept in | Changes when |
|---|---|---|---|
| Flat field | a capture of the empty gate | the `--flat` file | the scanner is rearranged |
| Crosstalk correction | three captures of the bare light | `bundle.json` | the camera or the light changes |
| Film base | a base capture, the rebate or the thinnest film | the sidecar | every roll |
| Chart profiles | the chart on the film, seven brackets | `bundle.json`, `Target_*.icc` | the film is profiled again |
| Density matrices | the light's spectrum and the film's dyes | `bundle.json` | the light or the stock changes |
| Layer response (7.2) | spektrafilm's layer sensitivities for the stock | `bundle.json` | the stock changes |
| Grey balance, mid greys, tilts | the chart's grey steps | `bundle.json` | the film is profiled again |
| Print ICC | the above and the print material | computed when needed | either changes |
| Bracket, `E`, `g`, `b`, `A` | the frame | the sidecar, the CLF | every frame |
| Intent, neutral and tone heads | trained networks | `models/` | they are retrained |

The chart enters a print only through the grey balance curve, the mid greys and the tilts. A scanner with another light
needs a new light matrix and crosstalk correction. A new print material is one file, and no profile set changes for it.
