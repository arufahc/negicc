# Design

This document describes how `neg_process` turns a camera scan of a colour negative into a picture or a print. It
follows the data in the order it flows. Each section says what goes in, what comes out and how it is computed, and
names the code as `file`: `function`.

A longer write-up of the method is in this
[guide](https://docs.google.com/document/d/1NsfFPx5c7kxNRUhuGQBKRNnaN0c52SjLsZsyhLCj3OE/edit?usp=sharing).

**Contents**

1. [Overview](#1-overview)
2. [From the scan to film RGB](#2-from-the-scan-to-film-rgb): reading the scan, flat field, film base, crosstalk,
   the input matrix
3. [The profiles](#3-the-profiles): the chart, building a profile, a bracket's range, accuracy, the networks
4. [Scene conversion](#4-scene-conversion): the per-pixel conversion, the Auto search, the white-light curve fit,
   the tone stage
5. [Print emulation](#5-print-emulation): density, the print material, the print ICC, the print's search, its white,
   the density file and its CLF, white light
6. [The SP-3000 looks](#6-the-sp-3000-looks)
7. [Limits and dependencies](#7-limits-and-dependencies)

# 1. Overview

![A colour negative as a camera recorded it, and its conversion by negicc](samples/negative_to_picture.jpg)

*A Kodak Ektar 100 negative as the camera recorded it under the RGB LED light (left), and the picture negicc made
from it (right).*

`neg_process` reads one scan of a negative: a camera RAW, a TIFF, a JPEG or a linear DNG. It writes one of three
outputs:

| Output | Options | What it is |
|---|---|---|
| A picture of the scene | `-P srgb`, `prophoto`, `srgb-g10` or an ICC profile | The negative inverted through a film profile. |
| A print, as a picture | `--print <material> -P srgb` | The negative as it would look printed on a paper or a print film. |
| A density file | `-P statusm`, `rp180` or `apd` | The negative's density above its film base, in a standard measure. With `--print`, a CLF beside it renders the file as that print. |

**Two lights.** The scan is made under one of two lights:

- The **RGB LED light** (`--light_source tri`, "TriLED") has three narrow bands: one red, one green and one blue LED.
  The camera's raw channels are used directly.
- The **white light** (`--light_source d65`) is broad-band. The scan is decoded through the camera's colour matrix to
  linear Rec.2020.

**Profile sets.** Each film stock has one profile set (a "bundle") per light, in `profiles/<Stock>-<Camera>-<Light>/`.
A bundle holds:

- seven chart ICC profiles, one per exposure bracket of a chart (section 3);
- the chart measurements they were built from;
- the matrices and curves the print emulation computes its print ICCs from (5.4).

**The stages, and which run for each output:**

| Stage | Section | Picture, TriLED | Picture, white light | Print as a picture | Density file |
|---|---|---|---|---|---|
| From the scan to film RGB | 2 | yes | yes | yes | yes |
| Auto search on the chart profiles | 4.2 | yes | yes | no | yes, recorded only |
| White-light curve fit | 4.3 | no | yes | no | white light without `--print`: for the suggested balance only |
| Tone stage | 4.4 | yes (`srgb`) | yes (`srgb`) | no | no |
| The print's search on the print profile | 5.6 | no | no | yes | with `--print`: once |
| Conversion | 4.1, 5.4 | chart profile | chart profile | print profile | density, then CLF |

**One conversion per pixel.** Every pixel is converted once, by one chain of per-pixel stages (the colour pipeline
part of `negicc_core.h`). The searches only decide the numbers that chain uses. They render small previews and never
touch the output's pixels.

## Notation

| Symbol | Meaning |
|---|---|
| `v` | A pixel's camera RGB after black subtraction and flat field, in 16-bit units (white light: linear Rec.2020). |
| `X` | The crosstalk correction, a 3×3 (the identity on white light). |
| `f` | The film base: `X v` of unexposed film at the scan's exposure. |
| `n0` | `normalization_target / 65535` = 55000 / 65535 = 0.839: the level the film base lands on. |
| `E`, `g`, `b` | The exposure (a gain on all three channels), and the green and blue gains relative to red. |
| bracket | One capture of the chart at one exposure, and the ICC profile built from it (`Target 1` … `Target 7`). |
| PCS | The ICC profile connection space: CIE XYZ relative to D50. |
| `μ`, `σ` | The intent field: for each cell of the network's grid, a predicted CIELAB mean and its spread. |
| `p` | The neutral head's probability that a cell shows a neutral surface. |
| `D_light` | Density above the film base as the light's three channels see it: `−log10` of transmittance. |
| `M`, `F`, `L` | The density matrix of a measure, `M = F L`. `L` goes from light density to the film's dye amounts; `F` from dye amounts to the measure. |
| APD | Academy Printing Density (SMPTE ST 2065-2), the measure the print emulation works in. |
| `G_c` | The film's grey balance curve: light density in channel `c` → APD of the film's grey with that light density. |
| `A` | The print's mid grey as green APD: the printing exposure. `A_mid` is a bracket's own. |
| `t_c` | A bracket's tilt: the slope of its grey scale relative to `G_c` (`grey_relative.b` in the bundle). |
| `P`, `Q` | The print matrix (a measure's density → the print material's own density), and its part from dye amounts. |

# 2. From the scan to film RGB

These steps run for every output, and for building the profiles too. They turn raw sensor values into three channels
proportional to the film's transmittance, scaled so that unexposed film reads `n0`.

## 2.1 Reading the scan

LibRaw opens a RAW, and its black level is subtracted per channel (`np_input.cc`: `load_raw`,
`subtract_cfa_black_in_place`). Two images are made from it:

| Image | Used by | How it is made (RGB LED, default `-q -1`) |
|---|---|---|
| Half-size | the searches and the film base | One pixel per 2×2 Bayer quad, `(R, (G1 + G2) / 2, B)`, straight from the mosaic with no demosaic. It is a view into the mosaic, not a copy (`negicc_core.h`: `RgbView::from_cfa_half`). |
| Full resolution | the output | A single Sony RGGB RAW goes through the grain-aware debayer (`cpu_grain_aware_debayer`). Four Sony A7R IV pixel-shift captures are merged instead (`cpu_pixel_shift_merge`). Other RAWs go through LibRaw's `dcraw_process` to camera RGB. |

**The grain-aware debayer.** Under the RGB LED the three layers of the film are seen almost separately. Film grain is
independent in the three layers, so the gradients an edge-directed demosaic follows are mostly grain. The debayer
therefore works on colour ratios:

- green is the blend of the two Hamilton-Adams estimates, each weighted by `1 / (4096 + gradient²)`;
- red and blue are interpolated as ratios `(R + 16) / (G + 16)`;
- where a channel is within 64 of white, it falls back to bilinear.

**Other qualities.** With `-q 0` or more, LibRaw's `dcraw_process` demosaics a single RAW at that quality (4 is DCB),
and the half-size image is LibRaw's half-size decode, a copy (`read_half_size`). A pixel-shift set is always merged.
Wherever LibRaw demosaics a single RAW, the frame it cuts (a `--roi`, or the RAW's inset crop) is demosaiced with two
CFA periods of the image around it and cut afterwards, so its edge pixels are interpolated from real neighbours
(`load_raw`).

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

Raw MAE is in 14-bit LSB; PSNR and ΔE₀₀ are measured on the inverted positive. The grain-aware debayer is about
1.2 dB better than bilinear and 0.5 dB better than LibRaw's DCB.

![Crops of a Portra 160 scan through each demosaic, with the difference from the pixel-shift capture](samples/demosaic_comparison.png)

*Two crops of the same Portra 160 frame through each demosaic, at 4× zoom. Each inset shows the difference from the
pixel-shift capture, magnified 6×.*

**White light.** The scan goes through LibRaw (`np_input.cc`: `prepare_white_light_mosaic`, `decode_white_light`).
The camera's daylight white balance and the flat field are applied on the mosaic; the channels are multiplied by
gains that put this scan's film base on the profile's (2.3); LibRaw demosaics to linear Rec.2020 through its camera
matrix, with no rescaling. A linear DNG takes this path with its own colour data.

**TIFF and JPEG.** Under white light a TIFF or JPEG is converted to linear Rec.2020 through its embedded profile
(`to_linear_rec2020`); without one, 8-bit samples are taken as sRGB and 16-bit samples as linear Rec.2020. With
`--light_source tri`, a TIFF is taken as the camera's linear RGB and goes through the crosstalk correction (2.4); one
with an embedded profile or 8-bit samples is refused.

**Three captures.** Three files are read as three captures, one under each of the red, green and blue lights, in
that order (`np_input.cc`: `load_rgb_input`). They need an RGB-LED profile set or a single ICC profile (`-p`). Each
file gives its own light's channel: a RAW or DNG demosaiced by LibRaw to camera RGB, or a 16-bit linear TIFF with no
embedded profile. When all three record shutter and ISO, green and blue are scaled to the first capture's exposure.
Each channel already comes from its own light, so `X` is the identity unless `-r`, `-g` or `-b` give one.

## 2.2 Flat field

The flat field removes the falloff of the light and the lens. It is measured on the empty gate and given with `--flat`
(an `.npz` from the profile-building tools). It is a coarse grid of per-channel gains in half-size sensor coordinates,
normalised to 1 at the centre.

Every decode is divided by the gain, bilinearly interpolated at the pixel's sensor position, before any crop or
rotation (`negicc_core.h`: `flat_divide`):

```
v_c(x, y) = round(v_raw_c(x, y) / gain_c(x, y))
```

Where the division happens:

- the half-size view divides as it samples;
- the full-resolution debayer divides as it writes;
- the white-light decode divides the mosaic;
- a RAW that LibRaw demosaics under the RGB LED (`-q 0` or more, or another camera's RAW) has its mosaic divided in
  place before LibRaw reads it (`FlatField::apply_cfa`);
- a film base capture is divided by the same flat.

## 2.3 Film base removal

The film base is the orange mask of unexposed film. Dividing by it makes each channel a transmittance relative to bare
film. A profile and a scan then agree, whatever the mask's colour or the scan's exposure.

The base `f` is taken from the first of these sources that is available (`pipeline.cc`; `film_detector.cc`:
`detect_film_base`):

| # | Source | When it is used |
|---|---|---|
| 1 | A capture of unexposed film, `--film_base <file>[:x,y,w,h]` | When given. |
| 2 | The rebate: unexposed film beside the frame | A single RAW or linear DNG whose frame detector finds the rebate, and the rebate is not refused. |
| 3 | The thinnest film in the scan | Otherwise; always for an RGB file and three captures. |
| 4 | The bundle's base, scaled by exposure | When nothing above gives one. |

### 1. A capture of unexposed film

The capture is decoded as the half-size view and flat-fielded. It is read over the given region, or over a region
found by tiles: the brightest group of smooth tiles of the base's colour. On white light, whose lamp may be warmer than
the profile's, only tiles less orange than the base are left out. The reading is taken through `X` and scaled by the
scan's exposure over the capture's (shutter × ISO). A capture that records no shutter speed or ISO is refused.

- **On TriLED** it is a Sony CFA RAW.
- **On white light** it is any RAW, decoded as the scan is, and read twice, as the scan's own base is
  (`np_input.cc`: `read_white_light_film_base_capture`). The first reading sets the camera channels' balance (below).
  The second, on the decode balanced by it and over the same region or kept tiles, is the base the conversion takes.
  Without a region or tiles, both readings are the thinnest film, with bare light masked as on a white-light scan.

**Recorded and reused.** The sidecar's `film_base` block records the capture's readings: the base the conversion
takes (`film_base_rgb`), the readings at the capture's exposure, and `capture.exposure_scale`, the scan's exposure over
the capture's. `--film_base auto` (the default) reuses a capture recorded in the output's sidecar from the same
inputs, read under the same light and, on white light, with the same bundle (`capture.read_with.bundle`). Another
record is left with a warning.

**The frame detector on TriLED.** The capture also gives the frame detector its film base, in place of the detector's
own estimate (`film_detector.cc`: `classify_film_base`), read without the flat field as the detector reads the mosaic,
and capped at the detector's clip level. When the detection with this base finds no frame, it is said and the
detector reads its own base (`detect_film_frame_given_base`).

### 2. The rebate

The frame detector's patch of unexposed film beside the frame; the base is the median of its inner part (15 % inset on
each side). It is read on a single RAW or linear DNG, with `--roi auto` or a given `--roi`. It is refused when the
thinnest film in the scan outshines it by more than 0.5 stop, or, on TriLED, when the sensor clipped it (more than
0.1 % of its pixels at 98 % of the white level in a channel): clipped film reads the clip, not the base. neg_process
then warns, and suggests a capture or a shorter scan.

### 3. The thinnest film

The 99.5th percentile per channel of the film pixels of the half-size image (reduced to 512 pixels on the long side),
with bare light and the black holder masked out. Bare light is told from thin film differently on the two lights:

- **On TriLED**, by clipping and shape: what the sensor clipped in all three channels, in parts that reach the image
  border or are the size of a sprocket hole. Colour cannot tell them apart here: the base is nearly neutral in the
  camera's channels.
- **On white light**, by colour: a clipped part whose blue is above the film's, with the bright light connected to it,
  or a neutral part bluer than the orange film. Film transmits no more blue than its base.

On TriLED, when that percentile is itself at the clip, the base read from it is the clip, and neg_process warns as
for a clipped rebate.

### 4. The bundle's base

The base stored in the bundle, scaled by the scan's exposure over the base capture's.

### The scale

Each channel is scaled so that the base reads 55000 in 16 bits (`profile_bundle.cc`: `compute_station_merged_matrix`):

```
s_c = normalization_target / f_c × ρ          ρ = (shutter × ISO of the base capture) / (that of the scan)
```

`ρ` is 1 for a base read on this scan or scaled to it (sources 1 to 3); it is used only for the bundle's base
(source 4). After the scale the film base reads `n0` in [0, 1].

**Worked example.** A base read at `f = (30000, 22000, 11000)` gives `s = (1.833, 2.5, 5.0)`. Each channel of the
base then reads 55000.

**The white-light balance before the camera matrix.** On white light the base is also used on the camera channels,
before the matrix mixes them (`negicc.h`: `film_base_balance_gains`):

```
K_c = (C⁻¹ f_profile)_c / (C⁻¹ f)_c,   divided by the largest of the three
```

`C` is LibRaw's camera-to-Rec.2020 matrix. A lamp of another colour than the profile's then gives the base the
profile's colour before the channels are mixed, so dense areas are not pushed below zero.

## 2.4 Crosstalk correction

Each camera pixel sees all three LEDs. For example, the green pixel takes in nearly half as much of the blue LED as the
blue pixel does. `X` undoes that mixing.

**How it is measured.** Three captures of the bare light are made, one LED at a time. `M[:, j]` is the mean camera
RGB over a central disc under LED `j`. Each column is divided by its diagonal entry, and `X = M⁻¹`. It is stored in
`bundle.json` as `crosstalk_profile.crosstalk_correction_matrix`; `-r`, `-g` and `-b` replace it. White light has no
separate LEDs to unmix, and there `X` is the identity.

**Which cameras it holds for.** `X` holds for the camera it was measured on. `bundle.json` lists the camera models it
holds for (`camera_models`, as LibRaw reads a RAW's model):

- a scan that states a model not on the list takes the identity in place of the bundle's rows (rows given with `-r`,
  `-g` and `-b` are kept), and the conversion says so;
- a scan that states no model, or a bundle without the list, is not compared and takes `X`;
- a white-light bundle has no `X`, lists no models and is not compared.

**The units of `-r`, `-g`, `-b`.** Rows given with `-r`, `-g` and `-b` are in the units of the profile set's own
correction matrix. The set stores its film base as read through that matrix, and the automatic exposure compares the
scan's film base with the stored one. So rows of another overall scale move the automatic exposure, by log2 of the
scale in stops: rows twice as large move it by one stop. Rows that leave the matrix not invertible are refused.

**Measured, not computed.** The measured matrix is used rather than one computed from the camera's published response
curves and the LEDs' spectra: it is of this camera and this light, and it needs no spectral data of the camera. The two
agree within 8 % on four of the six terms; the red pixel's two terms differ more.

![Crosstalk terms, measured against computed](samples/crosstalk_measured_vs_computed.png)

*The six off-diagonal crosstalk terms, measured on the light against computed from published spectra.*

## 2.5 The input matrix and the soft knee

The steps above, with the exposure and the gains, make one 3×3 per frame (`negicc_core.h`: `candidate_matrix`,
`knee_compress`):

```
M_frame = diag(s) X                                        the merged matrix
x       = diag(E, E g, E b) M_frame v / 65535              film RGB; the base reads n0 at E = g = b = 1
knee(x) = x                                                for 0 ≤ x ≤ 0.95
        = min(0.9999, 0.95 + 0.05 tanh((x − 0.95) / 0.05))   for x > 0.95;   0 for x ≤ 0
```

- `E` multiplies all three channels. In density, that is a shift along the film's exposure axis.
- `g` and `b` shift the green and blue channels against red: the colour balance.
- The knee compresses film thinner than the base, which the profile's input range does not cover, instead of clipping
  it. For example, `x = 1.0` becomes `0.95 + 0.05 tanh(1) = 0.988`.

**The reference unit.** The searches work as if the frame had been scanned at 1/8 s, ISO 100 on the bundle's base.
With `e_norm = M_frame[1][1] / M_ref[1][1]`:

- a TriLED search's exposure is `E × e_norm`, so the same search exposure gives the same rendering whatever the scan's
  exposure;
- a white-light search scales the scene's range by `e_norm` instead (`multi_target_optimizer.cc`: `frame_scale`).

The result is reported in the frame's units (`auto.e`, `-E`).

# 3. The profiles

A profile maps film RGB (2.5, after the knee) to colour in the PCS. It is made from a photograph of a chart on the
film stock, so it holds the film's response to light as measured, through this camera and this light.

A profile is needed because the three dye layers of a negative do not respond in step. Inverting the scan and
stretching it gets the colours wrong, and differently at every exposure:

![Density against log exposure for the three channels of a film](samples/characteristic_curves.png)

*A film's three characteristic curves, measured on a chart's grey steps: density above the base against log
exposure. The red channel's curve has a lower slope than the green and blue, so a grey changes colour with exposure.*

## 3.1 The chart and the brackets

An IT8 chart has 288 patches: 264 colours and a grey scale of 24 steps, `gs0` to `gs23`. It is photographed on the
film at seven exposures, from −3 EV to +3 EV. Each developed frame is then captured on the scanner. One such capture,
and the profile made from it, is a **bracket**.

Why seven: a negative's tones fall on different parts of the film's curves at different exposures, and one bracket's
profile is exact only over the range its chart covers. So the conversion picks, for each frame, the bracket whose range
holds the scene (4.2).

## 3.2 Building one profile

The profile-building tools are not in this repository. Each bracket's profile is made in four steps.

**1. Patch reading.** The capture is decoded as in 2.1:

- under the RGB LED, the half-size image straight from the CFA, one pixel per 2×2 quad;
- under white light, LibRaw's `dcraw_process` at half size, output linear Rec.2020.

The flat field is applied at decode, then the crosstalk correction (camera RGB only). Each patch's mean is taken over
its box on the chart. Each channel is then scaled by `normalization_target / f_c × ρ` (2.3). Here the base is the mean
over a rectangle of a separate capture of unexposed film, divided by the flat's mean gain there and corrected for
crosstalk, and `ρ` is the base capture's exposure over the chart capture's. The profile's own matrix is the identity,
because the correction is applied before it.

![The patch boxes read on a chart capture](samples/it8.jpg)

*Reading the chart: the box read in each patch, on a capture shown in colour and as its three channels.*

**2. Input curves.** The film's curve per channel (density above base against log exposure, monotone) is fitted
jointly over all seven brackets. A profile's input curve has 4096 entries and maps a corrected value to a linear scene
value:

- below the chart's white, it is a monotone interpolation through the grey steps;
- above it, the film curve extends it and a highlight roll-off compresses it.

The chart's white sits at 0.75 of the output range, so the table has headroom above white: linear sRGB up to about
1.33 on the grey axis.

![The three input curves of one bracket](samples/trc_curves.png)

*The input curves of Portra 400's `Target_3.icc` (RGB LED). Stars are the bracket's grey steps, below the chart's
white at 0.75; above it, points from the denser brackets (`Target 4` to `Target 7`) along the curves' extension.*

**3. The 3D table.** ArgyllCMS `colprof` fits a 45 × 45 × 45 table (PCS XYZ) to the patches, after the input curves.
The reference XYZ is the chart maker's data file, adapted to D50 (Bradford) when it is given under another illuminant.

**4. The file.** The pieces are merged into one ICC v2 input profile, RGB → PCS XYZ D50, as an A2B0 `lut16`: three
4096-entry input curves, an identity matrix, the 45³ table and identity output curves.

![A chart profile in a profile inspector: its red input curve and its table's gamut](samples/icc.png)

*A Portra 400 chart profile in a profile inspector: the A2B0 `lut16` tag, its red input curve (left) and the gamut of
its table (right).*

## 3.3 A bracket's calibrated range

A bracket's range is not stored. It is computed at conversion from the bracket's stored patches
(`multi_target_optimizer.cc`: `bracket_enclosure`). With:

- `g_min`, `g_max`: the smallest and largest green value of the bracket's patches;
- `g_lo`, `g_hi`: the scene's green 0.5 % and 99.5 % points over the inner 90 % of the frame;
- `ρ_b`: the reference exposure (1/8 s, ISO 100) over the bracket's capture exposure;

```
e_min = g_min / g_lo × ρ_b      e_max = g_max / g_hi × ρ_b      e_centre = sqrt(e_min e_max)
usable range: e_min / 2^1.5 … e_max × 2^1.2
```

What the numbers mean:

- Every `E` between `e_min` and `e_max` keeps the whole scene inside the calibrated range. The bracket is
  **feasible** when `e_min ≤ e_max`.
- The usable range lets the highlights exceed the calibrated range by 1.5 stops and the shadows by 1.2.
- A bracket is **admissible** for the frame when the scene's span `log2(g_hi / g_lo)` is at most the bracket's span
  over all its patches, `log2(g_max / g_min)`, plus 2.7 stops (1.5 + 1.2).
- When the scene exceeds a bracket by more than the two tolerances together, the usable range is inverted: no `E`
  keeps both ends within tolerance, and the range is the set of compromises between them.

**Worked example.** A bracket whose patches span 3 stops of green holds a scene of up to 5.7 stops. A scene of
6.2 stops is not admissible for it; the search may still use it when no bracket is admissible (4.2, step 2).

## 3.4 The profiles' prediction errors

**In short:** under the RGB LED the chart profiles reproduce the chart to a mean of 0.5 to 1.1 ΔE₀₀ on the patches
they were fitted to, and 2 to 4 on patches held out of the fit.

Two measures are given, each the CIEDE2000 difference between the profile's prediction and the chart's reference:

- **In-sample**: ArgyllCMS `profcheck` on all 288 patches the table was fitted to, as stored in `bundle.json`
  (`targets[i].profcheck_output`, the "Fitted" columns of each profile set's README). It shows how well the table fits
  its own data.
- **Held out**: the mean error on colour patches left out of the fit. Each profile is rebuilt twice, each time without
  alternate halves of the 264 colour patches; the grey steps stay in. This is the better guide to a photograph.

Per bracket, in-sample as mean / maximum, held out as mean:

| Profile set | Error | −3 EV | −2 EV | −1 EV | 0 EV | +1 EV | +2 EV | +3 EV |
|---|---|---|---|---|---|---|---|---|
| Portra 400, TriLED | in-sample | 0.79 / 5.1 | 0.56 / 5.6 | 0.53 / 3.7 | 0.55 / 3.3 | 0.54 / 4.5 | 0.59 / 4.2 | 0.69 / 3.0 |
| | held out | 2.70 | 2.04 | 2.38 | 2.62 | 2.75 | 2.92 | 3.08 |
| Portra 400, white | in-sample | 1.08 / 7.5 | 0.74 / 4.6 | 0.69 / 3.6 | 0.75 / 10.6 | 0.68 / 6.6 | 0.73 / 12.8 | 0.80 / 4.5 |
| | held out | 2.65 | 1.95 | 2.05 | 2.10 | 1.80 | 2.21 | 2.44 |
| Portra 160, TriLED | in-sample | 1.09 / 10.7 | 0.82 / 14.0 | 0.59 / 4.4 | 0.56 / 3.7 | 0.62 / 3.6 | 0.67 / 3.4 | 0.70 / 3.4 |
| | held out | 2.35 | 2.09 | 1.96 | 2.30 | 2.65 | 2.67 | 2.82 |
| Portra 160, white | in-sample | 1.32 / 18.2 | 1.10 / 19.4 | 0.81 / 4.2 | 0.69 / 5.2 | 0.75 / 5.9 | 0.77 / 5.4 | 0.80 / 3.0 |
| | held out | 2.45 | 2.10 | 1.91 | 1.84 | 1.77 | 1.96 | 2.25 |
| Ektar 100, TriLED | in-sample | 1.11 / 14.2 | 0.61 / 9.8 | 0.51 / 2.3 | 0.62 / 8.2 | 0.63 / 2.0 | 0.72 / 3.8 | 0.83 / 4.1 |
| | held out | 3.05 | 2.68 | 2.79 | 3.25 | 3.52 | 4.01 | 3.72 |
| Ektar 100, white | in-sample | 1.45 / 14.1 | 0.80 / 6.8 | 0.63 / 2.8 | 0.65 / 3.4 | 0.79 / 3.1 | 0.92 / 4.1 | 1.05 / 4.1 |
| | held out | 3.18 | 2.13 | 1.78 | 1.84 | 2.18 | 2.76 | 3.05 |

![In-sample error per bracket, mean and median, for the three stocks under both lights](samples/profile_accuracy.png)

*The in-sample error per bracket (mean and median over the 288 patches), under the RGB LED (left) and white light
(right).*

**Reading the table.**

- On the patches it was fitted to, a white-light profile is less exact than a TriLED one.
- On held-out patches it is more exact in 18 of the 21 cells, by up to 1.41 (Ektar 100, 0 EV), and less exact by at
  most 0.13 in the other three (−3 EV on Portra 160 and Ektar 100, −2 EV on Portra 160).
- So the chart does not show the larger frame-to-frame cast of a white-light conversion. The curve fit (4.3) corrects
  that cast.

## 3.5 The networks

The search judges a render with a vision network: the frozen DINOv3 ViT-S/16 backbone (`models/dinov3-small`). Its
input is the preview, scaled so that its longer side is 512 pixels (enlarged when smaller), each side rounded to whole
16-pixel patches. One patch is one **cell** of the grid: 32 × 21 cells for a 3:2 frame. Three heads read the backbone's
tokens (the DINOv3 part of `negicc.h`):

| Head | Model | Predicts | Used by |
|---|---|---|---|
| Intent | `models/dinov3-small_<stock>`, one per film stock | per cell, the CIELAB `μ` a finished picture would have, and its spread `σ` | the search (4.2) |
| Neutral | `models/neutral_head` | per cell, `p`: the probability the cell should render grey, whatever cast the render has | the curve fit (4.3) |
| Tone | `models/tone_head` | from the pooled features: the shadow level `L2`, highlight level `L98` and tonal range `L90 − L10` of a lab scan of the frame | the tone stage (4.4) |

**The intent head** is a small MLP on the layer 9 and 12 tokens.

- Its targets are, per cell, the mean CIELAB of photographs on that stock in their finished positive scans (2,908 for
  Portra 400), resampled in linear light to the network's input and averaged over the cell's 16 × 16 pixels.
- `σ` has no target. It is learned with a heteroscedastic Huber loss on the standardised residual
  `r = |lab − μ| / σ`: the loss is `H(r) + log σ`, with `H` Gaussian (`r² / 2`) within one `σ` and linear beyond, so a
  few badly predicted cells do not dominate.
- After training, `σ` is calibrated per channel on the validation photographers: multiplied by 1.24 to 1.45 (each
  adapter's `metadata.json`, `sigma_scale`), with the mean unchanged.

**The neutral and tone heads** were trained on lab scans of eight colour negative stocks. The neutral head saw colour
casts added to its inputs; the tone heads saw exposure, contrast and level changes added. So they read the content,
not the render's own cast or levels.

# 4. Scene conversion

## 4.1 The per-pixel conversion

With `-P srgb` or `-P srgb-g10`, every output pixel goes through these stages once (`negicc_core.h`: `convert_pixel`):

```
x     = knee(diag(E, E g, E b) M_frame v / 65535)              2.5
y_c   = in_c(x_c)                                               the bracket's input curves (4096 entries, linear)
XYZ   = 1.99997 × clut(y)                                       tetrahedral interpolation of the 45³ table: PCS D50
rgb   = C⁻¹ XYZ, clamped at 0                                   linear sRGB, up to about 1.33 (C: the sRGB colorants)
rgb'  = shoulder(rgb), clamped to [0, 1]                        shoulder: -P srgb, not a print; clamp: both
rgb'' = tone(rgb')                                              -P srgb, with a tone curve (4.4)
out   = sRGB curve (linear for srgb-g10), quantised to 16 bits
```

`C` is the colorant matrix of the embedded sRGB profile. The tone curve is the tone stage's after a search, or a
recorded one (`--tone_stage curve:…`, or a previous run's on a knob run).

**Other outputs.**

- With `-P <ICC profile>`, a pixel takes the first three stages (`convert_pixel_pcs`) and then goes from XYZ to the
  profile through Little-CMS, perceptual intent. There is no `C⁻¹`, shoulder or tone.
- Without `-P`, the output is the corrected camera RGB, the first stage alone (the matrix and the knee,
  `convert_pixel_corrected`), with the bracket's ICC profile embedded.

**The highlight shoulder** compresses what the profile's headroom holds above the chart's white, instead of clipping
it. Per channel, in stops `t = log2(x)`, it is the identity up to a knee `t_k`, then:

```
s(t) = C − (C − s_k) (1 − (t − t_k) / (t_hi − t_k))^2         in encoded sRGB, s_k = sRGB(2^t_k)
```

- It reaches the ceiling `C` = 0.988 (code 252) at `x_hi` and stays there.
- `t_k` is solved so that the join has a continuous slope.
- `x_hi` is chosen per frame so that the 99.5 % point of each pixel's largest channel, `max(R, G, B)`, lands on
  sRGB 242 (`shoulder_x_hi_anchored`); it is at most 2.5.
- For `x_hi` between 1 and 1.1 the ceiling ramps in from 1.

The tone stage (4.4) changes lightness only. A print (5.4) takes neither the shoulder nor the tone stage.

### The wide-gamut output

`-P prophoto` is the `-P srgb` picture with the colours sRGB cannot hold kept. Every decision (the search, the curve
fit, the shoulder, the tone plan and its clip checks, the shadow alternative) is made on the sRGB render. Only the
written stages change (`convert_pixel_prophoto`):

```
rgb   = C⁻¹ XYZ, unclamped                                     linear sRGB
rgb'  = shoulder(rgb), clamped at 1 only                        the shoulder is the identity below its knee
rgb'' = Y'(c) + s(c) (rgb' − Y(c)),  c = max(rgb', 0)            the tone step of the sRGB value c
p     = P⁻¹ C rgb'', clamped to [0, 1]                          linear ProPhoto (P: its profile's colorants)
out   = p^(1/γ), quantised to 16 bits                           γ = 461/256, the profile's curve
```

- `C` and `P` are the colorants of the two embedded profiles, Elle Stone's sRGB V2 and `LargeRGB-elle-V2-g18`
  (ProPhoto primaries). Both sum to the PCS white, so `P⁻¹ C` maps white to white.
- Where no channel is below 0, the result decodes to the same colour as the sRGB output, within 16-bit quantisation.
- Where sRGB clamps a channel at 0, the tone step is the sRGB picture's (`apply_tone` with `c`), and only the clamped
  channel moves: the colour is the one sRGB clipped, at the sRGB picture's lightness.

### Where the full-size steps run

On a USE_CUDA=1 build with a CUDA device, the debayer or pixel-shift merge and the conversion to `-P srgb` or
`srgb-g10` run on the device (`pipeline.cc`: `Backend`; `gpu_passes.cu`); the rest runs on the CPU. The device's
debayer and merge give the CPU's values exactly; its conversion can differ by one 16-bit code, from last-place
rounding of `powf`, `tanhf` and `cbrtf`. The sidecar's `used.full_size` records where each step ran.

## 4.2 The Auto search

The search chooses the bracket and `(E, g, b)` (`multi_target_optimizer.cc`: `search_conversion_params`). It works on
the half-size image of the frame's inner 90 % crop.

The frame is the one the output writes, on every decode path:

1. the given `--roi`, or `--roi auto`'s;
2. else, unless `--no_crop`, the RAW's inset crop: the crop the camera records, such as an aspect ratio set in it (for
   three captures, the first capture's), placed after the sensor's margins (`np_input.cc`: `inset_crop`);
3. else the whole image.

### The score

A render's preview goes to the intent head, which predicts `(μ_i, σ_i)` for each cell `i`. The render's own colour per
cell is read the way the head's targets were made (`dinov3.cc`: `trained_cells_lab`): the preview resampled in linear
light by area average to the network's input size, CIELAB per pixel, averaged over the cell. The residual is the mean
squared z-score:

```
z2 = 1 / (3N) Σ_i Σ_{k∈L,a,b} ((lab_ik − μ_ik) / σ_ik)^2
```

Under a Gaussian model per cell this is the negative log-likelihood, so cells the network is unsure of (large `σ`)
count for little. For example, a cell 6 units off in `a*` with `σ` = 3 adds `2² = 4`; the same miss with `σ` = 12 adds
only 0.25.

The network's lightness follows the picture it is shown. So the search fixes one lightness target per frame (step 2
below) and lets only `a*` and `b*` be predicted again from each render.

### The (E, g, b) optimiser

The optimiser is a coordinate descent against a fixed field (`dinov3.cc`: `optimize_target_for_intent`). To be fast,
it scores the grid of patch-averaged camera RGB rendered at each candidate (`intent_loss`), not a full preview
(`intent_cells` gives the same cells for the correction below):

1. `E` over 13 points across its window (plus a start, and ±0.03 and ±0.06 around it, those inside the window); then
   ±1 and ±2 steps of `max(0.01, window / 40)` (0.02 for an empty window) around the best. Scored on the `L*` loss
   plus the penalties.
2. `g` over a grid, scored on the `a*` loss; then `b` over a grid, scored on the `b*` loss.
3. `g` and `b` refined by ±0.02 on the sum of the `a*` and `b*` losses, starting from that sum at step 2's `g` and
   `b`.

**The penalties:**

- clipping: `15 ((clip − 2.5) / 2)^2` once more than 2.5 % of the cells' channels clip white;
- exposure: `5 log2(E / e_centre)^2` toward the bracket's centre. There is none for a bracket whose usable range is
  inverted: there the intent field alone places `E` between the two ends.

**The correction.** Rendering an average is not the average of the render: a negative's bright grains render dark and
its dark grains bright. So after each preview of a bracket, the difference between the preview's cells and the
optimiser's cells at the same parameters is kept, and the bracket's next optimisation aims at `μ` minus that
difference (`SearchFrame::update_correction`). At the fixed point the picture itself, not the optimiser's reading of
it, matches the field.

### The steps

1. **Brackets and their ranges.** In a set of five or more brackets, those whose grey scale (`gs0` to `gs23`) spans
   less than 0.75 of the widest one's are left out, keeping at least three (`filter_admissible_targets`). This is a
   width test of the bracket alone, not the admissibility of 3.3. Each remaining bracket gets its calibrated and usable
   range (3.3), and whether it is admissible. With `--target` the given bracket alone is kept, admissible or not.

2. **Metering and the lightness target.**
   - Each admissible bracket (every bracket of step 1 when none is admissible) is metered: the `E` at which the scene's
     log-average renders at `L*` 50 with gains 1.10 and 1.15, found by bisection (`exposure_for_lightness`). A bracket
     that cannot render a neutral `L*` 50 within 0.25 ΔE is not metered.
   - Every metered bracket is rendered at its metered `E`, clamped to its usable range, and the predicted fields are
     averaged: the **bootstrap field**. Its `L*` is the frame's lightness target for the rest of the search.
   - When no bracket meters, the bracket whose range the scene fills best renders it alone, at its `e_centre`. "Best"
     is the lowest `|fill − 0.85| + 0.5` per stop of overflow, an admissible bracket when there is one.
   - With `-E`, one render makes the field, at the given `E`: the deepest metered bracket's (its metered `E` furthest
     inside its usable range), or the best-fit one's when none meters.

3. **Screening.** Each metered bracket's `(E, g, b)` is optimised against the bootstrap field over its usable range,
   from gains 1.22 and 1.15. (When none metered, every bracket of step 2, from its `e_centre`.) Each aims at the field
   minus its own correction: that of its bootstrap render, or, when one render made the field, that of a render at the
   `E` it is screened from with the bootstrap's gains. The brackets are ranked by that loss.

4. **Tournament.** The best two run a fixed-point loop (`SearchFrame::fixed_point`), with `E` held within ±0.5 stop of
   its screened value. Each step measures the shoulder's `x_hi`, renders the preview, updates the correction, predicts
   a field, puts the lightness target in its `L*`, measures the residual, and optimises the next `(E, g, b)`.
   - A loop stops when `|ΔE| + |Δg| + |Δb| ≤ 0.02`; on TriLED also when the residual changes by 1.5 % or less; on
     white light when the residual has passed its minimum.
   - It has diverged when the residual grows by more than 25 % and by more than 1.5.
   - It stops after 8 steps (`--dino_iters`).
   - Each loop keeps its lowest-residual step. The lower residual wins, whichever way each loop ended.

5. **Clip fallback.** When the winner white-clips more than 0.03 % of the crop (a channel at 16-bit code 65400 or
   above), the next denser bracket, if it was screened and is admissible, runs the loop of step 4 (or keeps its
   tournament run). It is taken if it:
   - at least halves the clipping;
   - moves the median `L*` by no more than −4.5 to +0.5;
   - has a residual no more than 10 % higher.

   A bracket given with `--target` stays.

6. **Highlight pullback.** A bright frame with highlights crowding the top was rendered too bright. The test: median
   `L*` ≥ 58 with ≥ 2.2 % of the crop above sRGB 242 in a channel, or median `L*` ≥ 48 with ≥ 7.5 % above 242 (or, on
   `Target 4` and denser brackets, ≥ 11 % above 235). Then:
   - **On a feasible bracket** with `E` below `e_min`, `E` is raised toward `e_min` by at most 0.15 stop.
   - **On an infeasible bracket**, steps 2 to 4 run again with the same lightness target, on the same brackets (the
     bootstrap field is made again; when no bracket metered, the first field is kept). The pull toward the centre is
     replaced by the penalties `4.5 d_hi² + 1.2 d_sh² + 0.8 slack²`: `d_hi` and `d_sh` are the stops of `E` below
     `e_min` or above `e_max`, and `slack` the stops by which the scene overflows the bracket.
   - The runs are ranked by their residual plus the same penalties.
   - When the winner puts the median `L*` more than 7.5 below the first choice's (on a frame with median `L*` ≥ 58;
     4.5 otherwise), its `E` is lowered, which brightens it, by 0.038 stop per `L*` of the excess, once.
   - The result is taken if the share of the crop above 242 grows by no more than 0.5 percentage point, the median
     `L*` stays at 48 or within 6 of the first choice's, and it moves to a denser bracket or raises `E` by more than
     2 %.

   Dark and backlit frames are left alone. The pullback does not run after the clip fallback took the next bracket,
   with `-E`, or on a one-bracket set.

7. **Final shoulder.** `x_hi` is measured once more at the final parameters.

8. **Shadow alternative.** The preview can crush shadows that no statistic of the cells shows: a colour with one
   saturated channel going below black, or a dark area's chroma noise. This step reads it from the render.
   - One clip pass per screened bracket, at its screened parameters, counts the shares of the inner crop with a
     channel clipped white and with a channel clipped black.
   - Among the brackets whose white share is within the tone stage's clip allowance (0.5 % of the crop) of the
     result's, the one with the lowest black share is picked (the first in screening order on a tie).
   - If that is another bracket, and the result's bracket is not as low, the picked bracket runs the loop of step 4
     and has its roll-off measured: the **alternative**. The tone stage's clip check decides, after the full-size
     decode, whether the conversion takes it (4.4).
   - The step does not run with `--target` or `-E`, with one bracket, or where no alternative could be kept: an output
     other than sRGB, the tone stage off, a density output or a print.

The sidecar records the winning step's field as `intent_field` (`μ` and `σ` per cell): its `a*` and `b*` as that step
predicted them, and its `L*` the lightness target of step 2.

### Given values

- **On a bundle**, under either light, `--target`, `-E`, `--gain_g` and `--gain_b` are held and the rest is searched.
  With all four given, the search runs only for the curve fit (white light) and the tone stage.
- **A single ICC profile** (`-p file.icc`) has no chart readings to meter with. There, `-E` or nothing runs the
  single-bracket solver (`solve_dinov3_intent`), and a given gain turns the search off.
- `--brightness`, `--tint` and `--warmth` move the result afterwards, in stops of the reference grey's luminance and in
  its `a*` and `b*`.

### Where the passes run

Every preview and clip pass of the search, the print's search, the curve fit and the tone plan goes through one
renderer (`negicc.h`: `PreviewRenderer`; `renderers.cc`): the GPU's on a USE_CUDA=1 build with a CUDA device
(`GpuRenderer`), else the CPU's. `--dino_backend cpu` keeps the passes, the network and the full-size steps on the
CPU. Both run the same per-pixel pipeline (`negicc_core.h`) with fused multiply-add off; their last-place rounding of
`powf`, `tanhf` and `cbrtf` differs, so a preview can differ by one code. The sidecar's `auto.renderer` records where
the search ran, and a run reuses a sidecar only when its search ran where this run's would.

`--check_renderer` runs every pass on the CPU and, with a device, on the GPU too from the same inputs. It fails before
anything is written when the two renders differ by more than small stated tolerances, or a value is not finite.

**Limits.** The search does not always reach the same answer from different starts. The thresholds of steps 1, 5 and
6 and the tolerances of 3.3 are stated values, not derived.

## 4.3 The white-light curve fit

A white-light conversion leaves a cast that differs more from frame to frame than a TriLED one does. The broad
channels mix the film's layers, which a 3×3 cannot undo.

After the search, the fit corrects the green and blue gains and the slopes of the green and blue input curves, so that
what the frame shows as neutral comes out grey (the input curves part of `negicc_core.h`; `multi_target_optimizer.cc`:
`run_white_light_fit`).

When it runs (`--fit_curves`):

- on white light with `-P srgb` or `srgb-g10`;
- for a white-light density file without `--print`, where it gives the suggested balance only;
- never on a print (5.10).

### The curve

On the green and blue input of the bracket's profile, below the pivot `ref` (the film base through the input matrix
and the knee):

```
u     = log2(x / ref) ≤ 0
f(u)  = u (1 + a)                              held at slope 1 below the densest cell (slope hold)
x'    = ref 2^f(u)
```

- `a` is the channel's bend, the slope term the fit solves. For example, `a = 0.1` makes the channel 10 % steeper in
  stops below the base: a value 3 stops under the base moves to 3.3 stops under.
- The curve's form also has a bend around the median cell's `u`, which the fit holds at 0.
- The fitted curve is composed into the bracket's input tables (stage "profile tables": `apply_input_curves`), so the
  one conversion applies it, and `E` is metered again on the combined profile.

### The anchors

Every cell that Auto's render puts between `L*` 2 and 92 is an anchor, weighted by `p²`:

```
m = Σ_i p_i²         ω_i = p_i² / m   (plus 10⁻³ spread evenly, so m = 0 is defined)
ā = Σ_i ω_i a*_i     b̄ = Σ_i ω_i b*_i
k_a = 50 cov_ω(L*, a*) / (var_ω(L*) + 25)          (likewise k_b)
```

- `m` is the frame's **neutral evidence**: a count of cells, each weighted by `p²`, so a cell certain to be neutral
  counts 1.
- A neutral surface has `a* = b* = 0` at every lightness. So the gains move `ā` and `b̄`, and the slopes remove the
  trends `k_a` and `k_b` (the drift of `a*` or `b*` per 50 `L*`).

The targets grow with the evidence:

```
w          = m / (m + 12)
target ā   = (1 − w) ā_Auto          target b̄ = (1 − w) b̄_Auto
target k_a = (1 − w s) k_a_Auto,   s = var_ω(L*) / (var_ω(L*) + 36)       (likewise k_b)
```

With no evidence the targets are Auto's own values. With `m` = 12 the fit moves half way to grey; with `m` = 36,
three quarters. `s` shrinks the slope correction when the anchors cover a narrow range of lightness.

### The intent term

The search's intent field gives a second estimate of the overall magenta-green balance:

```
ν_i  = (1 / σ_a,i²) / Σ_j (1 / σ_a,j²)          over every fit cell
s_a  = Σ_i ν_i (a*_i − μ_a,i)
dL   = (Σ_i ν_i L*_i − Σ_i ω_i L*_i) / 50 × (var_ω(L*) + 25) / max(var_ω(L*), 25)
intent term = (s_a − (k_a − target k_a) dL − SE) / sqrt(SE² + 1)
anchor term = (ā − target ā) / σ_anc,            σ_anc² = (144 + m) / (m + 12)
```

- `SE` is the standard error of `s_a`, from sums over 4 × 4 blocks of cells (neighbouring cells are not independent),
  detrended in `L*`.
- `dL` is the gap between the field's and the anchors' mean lightness, per 50 `L*`, so a change of slope is not read
  as a shift of `a*`. Its factor undoes the damping by `var_ω(L*) + 25` in `k_a`, and stops at 2 when the anchors span
  little lightness, so a slope measured over a narrow span is not amplified.
- Subtracting `SE` leans the target toward magenta by one standard error.
- The 1 under the root, and the 1 that `σ_anc` approaches, are each estimate's systematic error in `a*`.

### The solve

One Levenberg-Marquardt solve over four numbers: the green and blue gains and the green and blue slope terms
(`multi_target_optimizer.cc`: `fit_input_curves_joint`). Its residuals:

- the anchor term;
- the anchors' `b̄` against its target;
- the two trends `k_a` and `k_b` against theirs, weighted by `0.5 sqrt(var_ω(L*) / (var_ω(L*) + 100))`;
- the intent term;
- a ridge on the slope terms.

The `a*` and `b*` terms are divided by 1.5. `E` is solved again at every step, so the median lightness stays where Auto
put it.

**The never-greener guard.** The fit may not end greener than Auto's render. It runs freely first. Only if its result
is greener does it run again, with the excess green penalised (weight 4).

| Parameter | Value | Purpose |
|---|---|---|
| Anchor range | `L*` 2 to 92 | Clipped blacks and whites carry no colour. |
| Evidence half-mass | 12 | The anchors pull at half strength when `m` = 12; a correction resting on little neutral surface is mostly ignored. |
| Slope span | 6 `L*` | A slope measured over a narrow range of lightness is shrunk toward Auto's. |
| Slope hold | on | Beyond the densest cell the curve stops bending. |
| Head systematic error | 1 `a*` | Neither estimate of the overall `a*` is trusted closer than this; with much evidence a disagreement is split. |
| Magenta lean | 1 standard error | Slightly magenta is preferred to slightly green. |
| The guard | on; tolerance 0.5 `a*` | A result up to 0.5 `a*` greener than Auto's counts as not greener. |
| Guard's shadow exemption | full below `L*` 10, fading out by 20 | A magenta cast in deep shadow can still be corrected toward green. |

**Bounds.**

- the slope term within 0.35;
- the curve within 2.2 stops of the profile's own;
- the green gain within 0.75 stop and the blue within 1.25 stops of Auto's;
- the median `L*` 18 to 85;
- at least 8 cells in range;
- on a frame that is the whole image (`--roi auto` fell back, or a given `--roi` covers it), holder-dark cells, and
  cells at the base's level when the base is a rebate, are left out.

**Limits.** The half-mass 12, the slope span, the systematic error, the lean and the guard's weight are stated
values, not derived. The fit removes most of a uniform cast but little of a cast that differs between shadows and
highlights; deep shadows have few anchors. The guard is a penalty, not an exact bound, and costs accuracy where Auto's
own render is magenta. The intent term's weights include cells above `L*` 92.

## 4.4 The tone stage

The tone stage sets the contrast and the black and white levels (`tone_stage.cc`). It is one lightness curve per
frame. It moves the render toward the tone heads' prediction while holding the mid-tone.

It runs after every search with `-P srgb` (or `prophoto`, planned on the sRGB render), on both lights
(`--tone_stage`), on one network inference of the final render's preview.

### The curve

```
f(L)  = black + (white − black) h(g(L / 100)),   g(x) = x^gamma,   h(x) = x^c / (x^c + (1 − x)^c)
targets: L2'  = L2  + 1.0 (L2_pred − L2)
         L98' = L98 + 0.5 (L98_pred − L98)
         R'   = R   + 0.5 (R_pred − R)       R = L90 − L10
         L50' = L50
```

**Worked example.** The render's 2 % point is at `L*` 16 and the head predicts 4: the target is `L*` 4, all the way.
Its 98 % point is at 77 and the head predicts 91: the target is 84, half way.

The four numbers (black, white, gamma, contrast `c`) are solved so that `f` of the render's percentiles meets the
targets. The solve has a weak prior toward the identity and a term holding the rise above `L98` to the input's; it
starts from three white points and keeps the lowest cost.

The curve is applied per pixel to display linear sRGB (`negicc_core.h`: `apply_tone`). Luminance `Y` goes to `Y'`
through `f` on `L*`, and the colour difference is carried along:

```
out = Y' + (v − Y) f'(Y) / f'(Y')          f' the derivative of CIELAB's cube root; ratio at most 8
```

This holds each pixel's `a*` and `b*` to first order.

| Parameter | Value | Purpose |
|---|---|---|
| Shadow move | 1.0 | All the way to the predicted shadow level. |
| Highlight move | 0.5 | Half way to the predicted highlight level. |
| Range move | 0.5 | Half way to the predicted tonal range. |
| Clip allowance | 0.5 % of the inner crop, at each end | Beyond it at either end, the moves are scaled back (below). |
| Clip check | inner crop 90 %; the 2 × 2 at the origin of every 8 × 8 block | The share at white (a channel at the 16-bit maximum) and at black (a channel at 0), each against its own share before the stage. |
| Curve limits | black ±15, white 80 to 110, gamma 0.7 to 1.45, contrast 0.7 to 1.5 | The range of each number; a recorded curve (`--tone_stage curve:`) outside it is refused. |

### The clip check

Before the export is converted, each candidate curve is tried on a sample of the frame, through the conversion kernel.

- **The sample** is the 2 × 2 pixels at the origin of every 8 × 8 block that lie in the inner crop, the area the curve
  is planned on. A demosaiced image can clip on some phases of the 2 × 2 colour mosaic and not on others; one pixel
  per block could miss it, and the 2 × 2 covers every phase.
- The sample is converted once up to the tone curve (`tone_clip_sample`), and each candidate's table is applied to
  those values with the rest of the kernel (`tone_clip_shares`).
- **Each end is compared with its own share before the stage.** Falling black clipping does not pay for rising white
  clipping, nor the reverse.
- **The shares tried.** The highlight and range moves are scaled by 1, 0.75, 0.5, 0.25 or 0, in that order, until
  both ends hold. At each share the curve keeps the whole shadow move, unless the black end then fails; only then is
  the shadow move scaled with the rest. So a curve that lifts the shadows keeps the lift.

**When no share holds both ends,** `--tone_stage` says which end gives way:

| Value | Rule |
|---|---|
| `auto`, `on` | Keep the last share, with the shadow lift. |
| `highlights_first` | Keep the largest share whose white end holds; else lower the shadow lift at the last share, through the same shares, until white holds; else keep the least white clipping. |
| `least_total` | Keep the curve whose shares at the two ends together are least, among every curve the other two try (on a tie, the larger share, then the larger lift). |

**The record.** The sidecar's `tone_stage` block records the rule used (`fallback`), the clip shares before and
after the stage (`clip`), and the shares kept (`moves`). With `-P prophoto` the shares after count ProPhoto's codes,
while the sample, the check and the plan are the sRGB render's.

Where both shares kept are 0, the moves are nothing: the stage applies no curve, and the export is exactly the
conversion without the stage. The sidecar records `applied` false, and the replay converts with `--tone_stage off`.

### Under the knobs and the shadow alternative

`--brightness`, `--tint` and `--warmth` act under the tone curve. The curve is chosen, and clip-checked, on the
picture without them, then applied after them. So raising the brightness can clip highlights that the curve lifts. A
replay applies the recorded curve.

When the search found a shadow alternative (4.2, step 8), it goes through the stages after the search as the result
does, and both go through the clip check. The alternative replaces the result only if, at white and at black, before
and after the stage, each of its shares is no higher than the result's and at least one is lower. The sidecar records
the choice as `auto.shadow_alternative`.

**Limits.** The moves were chosen by comparing pictures, not derived.

# 5. Print emulation

## 5.1 What it models

![Flower fields printed on Kodak Portra Endura paper and on Kodak Vision 2383 print film](samples/print_materials.jpg)

*The same frame printed on Kodak Portra Endura paper (left) and on Kodak Vision 2383 print film (right).*

A print is made by shining a printer lamp through the negative onto a print material: a paper, or a print film for
cinema. Each of the material's three layers responds to its part of the light by a characteristic curve and forms a
dye. The print is then looked at under a viewing light.

The emulation models that chain, starting from the film's measured densities:

1. **The reading of the film.** The scan gives the film's density in the light's three channels, `D_light`. The
   light's spectrum fixes what those channels see: the three measured LED spectra for TriLED; for white light, the
   CIE 1931 observer under D65 as linear Rec.2020.
2. **The film's curves.** The chart's grey steps give the film's grey balance curve `G_c`: for a light density in one
   channel, the density of the film's grey in APD. Each bracket also gives its mid grey and its tilt `t_c`.
3. **The printing density.** A standard measure's response curves (APD, RP 180, Status M) give `F`. The print
   material's spectral sensitivity under its printer lamp gives `Q`. Together they take the film's density to the
   density the print material's layers read.
4. **The print material.** A spektrafilm print profile gives each layer's curve (dye amount against log exposure), the
   dyes' spectra and the base.
5. **The viewing condition.** The print's spectrum under its viewing light (D50 for a paper, the K75P projector for a
   print film), through the CIE 1931 2° observer, gives XYZ, shown relative to the paper's white.

The print's exposure is one number, `A`: the APD of the film's grey that prints as the print's mid grey. Steps 1 to 5
are combined into one ICC profile per print material (5.4). The print's own search (5.6) finds `A` and the gains for
each frame on that profile. The density file and its CLF (5.9) carry the same chain for other tools.

The code is `print_emulation.cc`. A profile set holds nothing of a print material, and a print material holds nothing
of a film.

### The whole transfer

```mermaid
flowchart TB
  qe(["E"]) -.-> mat
  qgb(["g, b"]) -.-> dl
  qa(["A"]) -.-> alpha
  scan["Scan of the negative"] --> mat["Input matrix and knee"]
  subgraph curves ["Input curves: 4096 entries a channel, rewritten for each A, g, b"]
    dl["Light density D_light"]
    gbc["Grey balance curve G_c"]
    alpha["alpha = (G_c − A)(1 + t_c)"]
    pap["Paper_c(alpha)"]
    dl --> gbc --> alpha --> pap
  end
  mat --> dl
  subgraph table ["45 × 45 × 45 table: one per material"]
    inv["Paper_c⁻¹, neutral greys"]
    pd["Printing density<br/>0.70 + Q L (psi ∘ alpha)"]
    loge["Log exposure<br/>aim − (pd − 0.70)"]
    dye["Characteristic curves:<br/>dye amounts"]
    spec["Spectrum<br/>10^−(dyes + base)"]
    xyz["Viewing light × observer:<br/>XYZ, to D50"]
    inv --> pd --> loge --> dye --> spec --> xyz
  end
  pap --> inv
  lamp(["Q: paper sensitivity<br/>under TH-KG3"]) -.-> pd
  flash(["pre_flash"]) -.-> dye
  xyz --> white["Relative to the paper's white"]
  white --> out["Output profile"]
```

*The print emulation from scan to output. The rounded nodes are what enters from outside the chain: the search's
`E`, `g`, `b` and `A`, the material's `Q`, and a pre-flash, which reshapes the material's curves. The input curves
are rewritten for every `A`, `g` and `b` the search tries; the table stays the same.*

How to read the figure:

- **The scan** goes through the input matrix at `E` alone. The print's search holds `E` where the film base reads
  `n0` (5.6), so the print sees the negative's own density above its base.
- **The light density** is `−log10` of the film's transmittance in each channel. The gains `g` and `b` divide the
  transmittance here, after the knee, so film at the base's density never passes the knee (5.5).
- **The grey balance curve** turns a light density into the APD of the film's grey with that density. Subtracting `A`
  measures it from the print's mid grey; the tilt `(1 + t_c)` follows how the film's channels drift with exposure.
- **`Paper_c`** is the dye amount the layer takes on a grey at `alpha`, scaled to [0, 1]. The input curves end there,
  so the S-shaped paper curve sits in the 4096-entry curves, which sample it finely.
- **The table** undoes `Paper_c` to get `alpha` back, and holds the colour: the matrix `Q L` mixes the channels as the
  paper's layers read the film's dyes, then each layer's curve, the dyes' spectra, the viewing light and the observer
  give XYZ.
- **XYZ** is adapted from the viewing light to D50 (Bradford) for a print film; a paper is viewed under D50.
- **The output** is the PCS XYZ, made relative to the paper's white (5.7) and converted to the output space: sRGB,
  ProPhoto or an ICC profile.

![Portra Endura's layer sensitivities, characteristic curves and dye spectra](samples/print_paper_data.png)

*One material's data, as the emulation reads it: Kodak Professional Portra Endura's layer sensitivities (left), the
characteristic curves that turn log exposure into dye (middle), and the dyes' spectra (right). Data:
[spektrafilm](https://github.com/andreavolpato/spektrafilm)'s `kodak_portra_endura` profile, CC BY-SA 4.0.*

## 5.2 Density

A pixel's density above the film base, in the light's channels and in a measure (`print_emulation.cc`:
`density_encode_in_place`):

```
T       = M_frame v / 65535 / n0                    transmittance against bare film (E = g = b = 1, no knee)
D_light = −log10(max(T, 0.0001))
D       = M D_light                                 the measure's density,  M = F L  (Status M: M = F L diag(φ))
```

**Worked example.** A pixel at a quarter of the base's level has `T = 0.25` and `D_light = 0.60` in that channel.

**The two matrices.**

- `L` takes the density the light sees to the film's three dye amounts. It depends on the light's spectrum and the
  film's dyes. A scanner with another light replaces `L` alone.
- `F` takes the dye amounts to the measure. It depends on the film's dyes and the measure's response, not on the
  light.

Each is a least-squares 3×3 with no offset, fitted on 3000 sample colours of a model of the film: its dye amounts along
its neutral scale between log exposure −1.5 and 1.0, with a log-normal colour variation. They are stored in
`bundle.json` as `density_matrices.light_to_film` and `density_matrices.<measure>.film_to_measure`.

Status M alone is calibrated on the chart. `φ` (`light_density_factors`) holds the chart's grey scale to the film
model's Status M, with one factor on the green and one on the blue LED density, applied when within 0.10 of 1.

**The grey balance curve.** `G_c(d)` is the APD of the film's grey that has light density `d` in channel `c`
(`density_matrices.grey_balance_curves`). It is made from the grey steps of all seven brackets (168 points):

1. the red and the blue light density are fitted as a cubic in the green (least squares);
2. the cubic is carried on by its tangent past the end steps;
3. the result is taken through `M` to APD.

It is stored as 501 points per channel, light density −0.5 to 4.5 in steps of 0.01.

**A bracket's mid grey and tilt.**

- The chart's 18 % grey step `gs10` of each bracket, through the APD matrix, gives the bracket's mid grey as green
  APD, `A_mid` (`bracket_mid_apd`).
- The bracket's grey steps, against the curve, give its tilt `t_c`: the slope of its grey scale relative to the curve
  (`density_matrices.brackets.targets.<bracket>.grey_relative.b`).

The film's channels change their relation with exposure, more on some stocks than on others. A per-bracket tilt
follows that:

![Each bracket's tilt in the profile set](samples/slopes_across_brackets.png)

*Each bracket's tilt `t_c` per channel, across the seven brackets of each profile set.*

## 5.3 The print matrix and the print material

A print material is a spektrafilm print profile, read as published. Eight are built in
(`3rd_party/spektrafilm/profiles/`): six papers and two print films. `--print <file>` takes another
(`load_spektrafilm_print`). The two SP-3000 looks are built in as table materials (section 6).

From a spektrafilm print profile, negicc computes four things.

**The observer.** The CIE 1931 2° observer under the profile's `viewing_illuminant`:

- D50 on the six papers, K75P (the Kinoton 75P cinema projector) on the two print films;
- D55 and D65 are taken too;
- a profile that names none takes D50 for a paper and D55 for a print film (its `support`);
- a profile that names another light is refused.

**The aim.** Each layer's log exposure that prints an 18 % grey, neutral against the paper's white: `Y` 0.18 with
the paper's chromaticity. The paper's white is the white the print is shown relative to (5.7).

**`Q`.** The 3×3 from the film's dye amounts to the print's own density: what its layers read, with their sensitivity
under the profile's `reference_illuminant`.

- The printer lamp is TH-KG3 on all eight: a 3400 K blackbody through a Schott KG3 heat filter, as spektrafilm defines
  it. A profile that names no lamp takes a 3200 K blackbody; one that names another lamp, the empty name included, is
  refused.
- `Q` is fitted by least squares with no offset, on the film model's neutral scale between log exposure −1.5 and 1.0,
  each point with 27 colour variations (each dye amount times `exp(0.184 z)`, `z` = −1, 0, 1).
- The film is taken as opaque beyond the longest wavelength its data is measured at (700 nm on Portra 400, 695 nm
  on Portra 160, 680 nm on Ektar 100), as spektrafilm takes it. Below the first measured wavelength (400 or 405 nm)
  the film's dyes and base keep their values there; that part of the response is small (1.1–5.5 % of a layer's
  through Portra 400's mid grey).

**The print matrix** `P = Q L M⁻¹` for each measure, so that `P M = Q L`. For a measure without `φ`, `P = Q F⁻¹`.

**The print of a printing density.** For a printing density `pd`, per layer `c` and wavelength `λ`:

```
logE_c = aim_c − (pd_c − 0.70)                        0.70: the printing density that prints as mid grey
δ_c    = curve_c(logE_c)                              dye amount, held at the curve's ends
τ(λ)   = 10^−(Σ_c δ_c dye_c(λ) + base(λ))             the print's transmittance or reflectance
XYZ    = Σ_λ τ(λ) light(λ) observer(λ) / Σ_λ light(λ) ȳ(λ)
```

For example, a printing density of 0.70 in every layer exposes each layer at its aim and prints the 18 % grey. A
printing density 0.30 higher (one stop more density on the negative) exposes each layer 0.30 lower in log exposure:
half the light.

### The print's material and its settings

`--print` takes one value: a material, then its settings, `--print <material>,<key>=<value>,...`
(`split_print_value`).

- The material is a built-in id, or the path of a spektrafilm print profile: a name with a slash, or one ending in
  `.json`.
- A value that names an existing file is that file, with no settings. Otherwise the material is the text before the
  first comma, so a path that holds a comma takes no settings.
- **One print per output**: a second `--print` is refused. A run reuses `<output>.json` of a run whose `--print`
  value gives the same print however it is written (`same_print_value`).

**Kinds of print material.** Each kind registers its settings in one place, its `PrintKind` (`PrintKey`: name,
type, range, default, help, effect). One parser checks every `--print` value against it before the run starts
(`apply_print_settings`), and `--help`, the listing (`--print` alone) and the sidecar are made from it.

| kind | key | type | range | default | applied by |
|---|---|---|---|---|---|
| spektrafilm print material (built in, or by path) | `pre_flash` | number | 0 to 0.10 | 0 | `apply_print_preflash` |
| SP-3000 look (`sp3000_emulation.cc`) | `saturation` | whole | −9 to 9 | 0 | the look's build (section 6) |
| | `vividness` | whole | −50 to 50 | 0 | the look's build (section 6) |
| | `pre_flash` | number | 0 to 0.10 | 0 | `apply_print_preflash` |

### The looks that mimic the SP-3000 look

`sp3000_nega_standard` and `sp3000_nega_soft` are print materials of another kind, the table materials
(`sp3000_emulation.cc`). In place of dyes and spectra, a table material has a curve per layer and a 45³ table to XYZ.
They share everything else in this section: `--print`, the settings parser, the print ICC, the search and the CLF.
Section 6 describes them.

## 5.4 The print ICC

The chain is written as an ICC profile shaped like the chart profiles (ICC v2, RGB → PCS XYZ D50, A2B0 `lut16`: three
4096-entry input curves, a 45³ table, identity output curves). The conversion then runs it as it runs them
(`print_emulation.cc`: `print_profile`, `print_table`, `bracket_print_curves`).

For the profile's input `x` (2.5, after the knee) in channel `c`:

```
dL_c    = −log10(unknee(x_c) g_c / n0)                light density; (g_r, g_g, g_b) = (1, g, b), applied after the knee
alpha_c = (G_c(dL_c) − A) (1 + t_c(A))                APD above the print's mid grey; equal in all channels on a grey
pd      = 0.70 + Q L (ψ ∘ alpha),   ψ = M⁻¹ (1, 1, 1)   M for APD; ψ ∘ alpha is the light density of that grey
XYZ     = the print of pd (5.3), adapted from its viewing light to D50 (Bradford) for a print film
```

A print film's adaptation aims at the PCS white as the profile encodes it in s15Fixed16 (`kPcsWhite`: X 63190/65536,
Z 54061/65536), the white its header and `wtpt` carry, rather than at the rounded figures (0.9642, 1, 0.8249). So the
table meets the PCS at the white the profile states.

### What goes in the curves, and what in the table

A 3D table samples a paper's S-curve badly. So the curve goes in the input curves, and the table keeps only the
colour:

```
in_c(x)          = Paper_c((G_c(dL_c) − A) (1 + t_c(A)))       the profile's input curve (4.1)
table(a)         = the chain above, from alpha_c = Paper_c⁻¹(a_c)
Paper_c(alpha_i) = 0.75 curve_c(aim_c − η_c alpha_i) / top_c + 0.25 (1 − i / (N − 1)),   η = P (1, 1, 1),  P for APD
```

- `Paper_c` is the dye amount layer `c` takes on a grey `alpha` above the mid grey, on the grid
  `alpha_i = −1.5 + 0.005 i` (`N` = 661, from −1.5 to 1.8).
- It is scaled to [0, 1] per channel (`top_c` is the channel's largest value), with a 0.25 linear ramp across the
  grid, and held strictly decreasing.
- So it spans the full table in every channel, keeps a positive slope across the toe and the shoulder where `Q L`
  mixes the channels under white light, and inverts the same way for every `A`.
- The table therefore holds no bracket and no `A`. One table serves every print of the material, and two prints
  differ only in their curves.

### Neutral greys

Away from mid grey each layer follows its own curve, and the paper's neutral dye triple changes with density. So a film
grey (equal `alpha`) would print with a cast that changes along the ramp: on Portra 400 under RGB LED, up to `a*` +8
in Ultra Endura's deepest shadows and −5 in Vision 2383's.

The table removes it (`print_neutral`, `neutral_alpha`), for the built-in spektrafilm materials and a spektrafilm
print profile given by path. For each material, one curve per channel, `N_c`, on `Paper_c`'s grid, is solved through
the whole chain (the `Q L` mixing, each layer's curve, the dyes, the viewing light, CIELAB against the paper's white):

```
N_c(alpha_i)  = u_c  with  L*(print(u)) = L*(print(alpha_i, alpha_i, alpha_i)),  a*(print(u)) = b*(print(u)) = 0
s             = Σ_c w_c alpha_c,   w_c = dL*/dalpha_c at mid grey, summed to 1        the colour's grey level
chroma        = |(a*, b*)(print(alpha)) − (a*, b*)(print(s, s, s))|                  its distance from that grey
k             = 1 at chroma ≤ 5,  0 at chroma ≥ 20,  linear between
alpha_c'      = alpha_c + k (N_c(alpha_c) − alpha_c)                                 each table node, before 0.70 + Q L
```

In words: `N_c` gives, for each grey level, the three `alpha` that print a true grey of the same lightness. A node of
the table moves toward that triple in proportion to how close to grey it already is.

- **The solve.** Newton's method on the three unknowns: Jacobian by differences of 1e-4 in `alpha`, steps of at most
  0.2 in any channel, at most 50 steps, tolerance 1e-4 in `L*`, `a*` and `b*`. It goes from `alpha` = 0 outward on
  each side, each grid point starting from the last one's solution. `N_c(0)` = 0: mid grey, already neutral (5.3),
  does not move.
- **The reach.** The first point on each side that the solve cannot meet inside the grid ends that side; past it,
  the correction of the last reachable point is held, and `N_c` is held non-decreasing.
- On Portra 400 under RGB LED the reach runs from `alpha` −0.455 (Ultra Endura, 1.5 stops under mid grey) or −1.27
  (Vision 2383) in the shadows, to +0.64 to +1.37 in the highlights. When the solve cannot meet mid grey itself,
  nothing is reachable: `N_c` is the identity and the material prints uncorrected.
- **The share.** A per-channel curve alone would also move saturated colours: their channels sit far apart on their
  curves, so each would take the correction of a grey at its own level, which is no balance of that colour, and an
  outer channel could be pushed into clipping.
- So the correction is scaled by the colour's chroma relative to the print of its own grey level: whole on
  near-neutrals (C\*ab ≤ 5), none on saturated colours (from C\*ab 20). Lowering the 5 corrects fewer near-greys
  fully; raising the 20 lets the correction reach more saturated colours, and with it the clipping.
- **When it does not apply.** A print whose mid grey has no lightness slope gives no grey level to measure chroma
  from, and prints uncorrected; so does a bundle whose APD matrix cannot be inverted. A material printed uncorrected
  gives one warning. The sidecar records whether the greys are held (`profile.print.neutral_greys`, and
  `print.neutral_greys` in a density file): `held`, or `not held: ` and why.
- **Where it lives.** The correction depends on the material and the film alone, not on `A` or the frame, so it is
  part of the table. It acts on the table's nodes, so it is sampled on the 45-point grid like the rest of the table.

The print's search (5.6) runs on this table, the one the picture is made through.

### The table's sampling error

The print ICC is sampled from the chain above, so the two differ by the sampling alone. The comparison says nothing
of how close the chain is to a real print (7, Limits).

- **RGB-LED profile sets.** Every chart patch of every bracket (288 in each of seven) is printed twice at its
  bracket's `A_mid` with gains 1: through the print ICC as the conversion runs it, and directly by the chain. ΔE00
  between the two averages 0.06 to 0.14 per print material over the three stocks; the 95th percentile is at most 0.24
  and the largest 0.5.
- **White-light profile sets.** The table's sampling error on the chart is at most 0.8 ΔE00 (median under 0.1).

### Computed, not stored

Nothing of the print ICC is stored. `neg_process` computes it when a print asks for it, from the material and the
bundle's film: the neutral solve takes 5–30 ms, and the table about 0.6 s on one thread and 0.05 s on 16. The
chain's `10^−d`, cube root and `hypot` are negicc's own arithmetic (`exp10_neg`, `print_cbrt`, `print_hypot`), not
the C library's, whose last bits differ between machines; so every machine computes the same table, CLF and paper
white.

## 5.5 The print's exposure and its curves

`A` is the printing exposure. It is applied after the grey balance curve, so it moves a grey along the grey axis and
keeps it grey. A bracket's own print is the one at `A = A_mid` of that bracket.

- `t_c(A)` is linear in `A` between the two brackets whose `A_mid` enclose it, and held beyond the end ones. At a
  bracket's own `A_mid` it is that bracket's tilt (`print_tilt_at`).
- For a new `A`, only the three input curves are computed again and written into the profile
  (`PrintContinuum::set_curves_at`, about 5 ms). The table stays.
- The gains `g` and `b` are applied in the curves too, after the knee, so film at the base's density never passes the
  knee whatever the gains. The input matrix carries `E` alone.

**Pre-flash** (`--print <material>,pre_flash=f`, 0 to 0.10, default 0) is a uniform exposure on the print material
before the picture: `f` times each layer's exposure that prints the 18 % grey.

```
logE_c' = log10(10^logE_c + f · 10^aim_c)
```

- The material's curves are read this way on their own grid when it is loaded, so its colour, its paper curve and
  table, its paper white and the CLF's curve all take the flash.
- `aim` stays where it was, so the print's search measures `A` with the flash in.
- The flash lifts the print's lightest tones off the paper's white and lowers that white a little. For example, with
  `f` = 0.05, an area of the negative that would give the paper 1 % of the mid-grey exposure gets 6 %.
- The sidecar records it (`profile.print.settings.pre_flash`, and `print.settings.pre_flash` in a density file).

## 5.6 The print's search

A print is searched on its own profile, not on the chart profiles (`multi_target_optimizer.cc`:
`search_print_continuous`). Its lightness is searched continuously in `A`, its colour in `g` and `b`. Every render
goes through the print profile exactly as the conversion renders the print: the table with neutral greys (5.4),
relative to the paper's white (5.7), the curves written for each `A`, `g` and `b` tried, the matrix at `E` alone.

1. **E is held** where the frame's film base reads `n0` (search units `E = e_norm`; the result's `E` is 1). The print
   is then the negative's own density above its base, as the brackets were measured, whatever the scan's exposure.
2. **A0 is metered** as the scene's search meters a bracket: the `A` at which the frame's log-average cell (at
   `g = b = 1`) prints at `L*` 50, by bisection over the curve's green APD range.
3. **The lightness target** is the mean of the fields predicted from the print at `A0 − h`, `A0` and `A0 + h`, with
   `h = log10(2) / 2` (half a stop of printing exposure). Its `L*` is held for the rest of the search.
4. **g and b are screened** at `A0` against that field, minus the correction of the render at `A0`, on the
   optimiser's grids. `g = b = 1` is the film's own neutral (a grey on the curve prints grey), but the frame's light
   need not be.
5. **The fixed point over (A, g, b).** Each step renders the print at its `A`, updates the optimiser's correction,
   predicts `a*` and `b*` from the render (`L*` is the target) and measures the residual.
   - It then solves `A`: from the current `A`, steps of 0.1 APD downhill to bracket the minimum, then golden section
     to 0.001, with `g` and `b` optimised at each `A` (`E` pinned).
   - It stops when the residual changes by 1.5 % or less, or one step after the parameters move by 0.02 or less (`A`
     counted in stops, `ΔA / log10 2`); at most 16 steps (`ParamSearchOptions::print_max_steps`).
6. **The step kept.** Each step's render also gets one clip pass (`SearchFrame::highlight_clip`): the shares of the
   inner crop with a channel black-clipped and with a channel white-clipped.
   - Of the visited steps whose sum of the two shares is within 0.5 percentage point (`kToneClipAllowance`) of the
     least, the search keeps the one with the lowest residual (the first visited on a tie).
   - The pass reads `g` and `b` in the matrix, as the scene's clip passes do, not in the curves after the knee.
   - The choice does not change the search's path.

**Settings change the result.** A setting that changes the table (`saturation`, `vividness`, `pre_flash`) has `A`,
`g` and `b` searched again on the adjusted print. On an SP-3000 look at saturation −9, `g` and `b` are held at 1 and
only `A` is searched (section 6).

**What a print does not do.** There is no tournament, clip fallback or highlight pullback: there is no bracket to
change, and the print's white is the paper's, not a chart's. The conversion renders the print at the search's `A`, `g`
and `b`, with no highlight shoulder and no tone stage: the paper's curve gives the tone and rolls the highlights off to
its white.

**Given values and knobs.** A print is made by its own search: `--target`, `-E`, `--gain_g`, `--gain_b` and
`--tone_stage` are refused with `--print`, and re-running the sidecar's `cli_equivalent` repeats the search exactly on
the same build, machine and backend. `--brightness` moves the print's `A`, and `--tint` and `--warmth` its `g` and
`b`, with `E` held: they are solved on the print profile by Newton on (`A`, `ln g`, `ln b`) (`solve_print_knobs`). A
density output with `--print` applies them the same way before its CLF is built.

The bracket a print records is the one nearest its final `A` (`profile.bundle_target`, `profile.print.bracket_a_mid`;
a density file's `print.bracket`). A picture output with `--print` needs a bundle with grey balance curves (5.10).

**The record.** The sidecar's `profile.print` records `a`, the nearest bracket's `A_mid`, the tilt at `a`, and the
search: the metered `A0`, the lightness target, how the fixed point went, the film base's factor (`β`, 5.8), and the
shares of the crop past the knee, past the cut and at white. The shares describe the print at the search's result,
before any knobs.

## 5.7 The print's white

The table's lightest node is the paper's base under its viewing light, against a perfect white (`Y` = 1). The print is
shown relative to its paper, as the ICC defines media-relative colorimetry (`print_emulation.cc`: `to_paper_white`):

- each of X, Y and Z of every node is scaled by the PCS white's over the paper base's;
- so the base becomes the display's white, in the preview the search sees and in the output;
- the PCS white is D50 as an ICC profile stores it, (63190, 65536, 54061) / 65536 (`kPcsWhite`), which the sRGB
  profile's colorants sum to, so the base is written at 65535 in all three channels.

**Worked example.** Portra Endura's base has `Y` = 0.814 under D50. Every node's `Y` is multiplied by 1 / 0.814 =
1.23, so the base prints at `Y` = 1 and the 18 % grey at about 0.22.

The paper's tint is then not shown, as an eye adapted to the paper does not see it, and mid grey, solved with the
paper's chromaticity (5.3), shows neutral. A saturated light colour can still have an sRGB channel above 1, which is
cut (`profile.print.search.above_white_pct`).

**Where the scaling is made.** The print ICC stays absolute as computed; the scaling is made when the print is
prepared.

- With no output space, the embedded profile carries the scaled table and the paper's XYZ in its `wtpt`: a
  media-relative profile in the ICC's sense.
- With an output space (`-P srgb`), the file embeds that space's profile, and the paper's XYZ is recorded in the
  sidecar (`profile.print.white`, `paper_white_xyz`).

**The papers' whites** (the print ICCs computed for the Portra 400 TriLED set):

| Material | Light | `Y` of the base | `L*` | `a*` | `b*` |
|---|---|---|---|---|---|
| Fujifilm Crystal Archive Type II | D50 | 0.828 | 92.9 | +0.11 | +0.29 |
| Kodak Ektacolor Edge | D50 | 0.787 | 91.1 | +0.21 | +0.00 |
| Kodak Professional Endura Premier | D50 | 0.788 | 91.1 | +0.57 | −2.75 |
| Kodak Professional Portra Endura | D50 | 0.814 | 92.3 | +0.17 | +0.77 |
| Kodak Professional Supra Endura | D50 | 0.828 | 92.9 | +0.10 | +0.34 |
| Kodak Professional Ultra Endura | D50 | 0.623 | 83.1 | +0.60 | −4.11 |
| Kodak Vision 2383 (print film) | K75P | 0.869 | 94.7 | +0.16 | +5.88 |
| Kodak Vision Premier 2393 (print film) | K75P | 0.873 | 94.9 | −0.09 | +1.79 |

Ultra Endura's base density is as spektrafilm's profile gives it, two to two and a half times the other papers'. It
has not been checked against a data sheet.

## 5.8 The film base of a print

A print's level is relative to the film base (5.6, step 1). A base darker than the film's thinnest areas would push
thin film past the knee and cut the shadows.

So on a scan with `--print`, under either light, a base that is not a capture (the rebate, the thinnest film or the
bundle's) is held no darker than the picture's thinnest film (`multi_target_optimizer.cc`: `print_floor_factor`). Its
level is multiplied, with its colour kept, by:

```
β = max(1, max_c  P99.5{ (X v)_c / f_c }  over the inner crop)
```

- `X` is the identity on white light.
- 99.5 % is the base detector's own percentile (`kBasePercentile`).
- **Worked example.** If the thinnest 0.5 % of the crop reads 1.1 times the base in red, `β` = 1.1 and the base is
  raised by 10 % in all three channels.

**The crop** is the picture's frame:

1. the given `--roi`, or `--roi auto`'s unless it fell back to the whole image;
2. else, with no `--roi`, the frame detector's crop, when the detection succeeded (`ok`) with a confidence of at least
   0.5 and its two scales onto the half-size image agree within 2 %;
3. else the search's frame (4.2): the RAW's inset crop, or the whole scan.

A TIFF, a JPEG and three captures run no frame detection without `--roi auto`, so there the floor reads the search's
frame.

The raised base serves the whole conversion, the density file included, so its CLF still prints the picture's print.
The sidecar records the base as found and `β` (`film_base.print_floor.factor`). A captured base is taken as it is.

## 5.9 The density file and its CLF

The density file is the film as measured: no exposure, gains, curves or tone stage are applied, and the search's
balance is recorded (`suggested_balance`). The code values:

```
code = offset + scale × κ_c D_c        10 bits (.dpx): 95 + 500 κ D        16 bits (.tif): 1520 + 8000 κ D
```

- `κ` is 1.00, 0.92, 0.95 for APD (ADX, SMPTE ST 2065-3) and 1 otherwise. RP 180 in a DPX is a Cineon file.
- **Worked example.** A green APD of 1.0 in a 16-bit ADX file is written as 1520 + 8000 × 0.92 = 8880.
- A transmittance below 0.0001 is held there (density 4.0) and counted.
- The file carries the matrix, the light's spectrum, the film base and the encoding as JSON, in a TIFF's
  `ImageDescription` or a DPX's user data.

### The CLF

The CLF (`<output>.clf`) renders the file as the print. Its nodes, in order:

1. with the print's own search, four nodes that carry the grey balance curve and the neutral-greys correction (below;
   two on an SP-3000 look, which takes no neutral-greys correction);
2. a matrix for the frame;
3. the print material's nodes (`print_clf_nodes`): density → log exposure; the curve per layer (4096-point LUT1D); dye
   amounts → linear sRGB (45-point LUT3D: XYZ under the viewing light adapted to D65 with Bradford, as the print ICC
   adapts a print film's viewing light to the PCS's D50); the sRGB curve.

On the file's code `q` (code over the largest code), the frame's matrix computes:

```
D             = (q × largest code − offset) / (scale κ)
print density = 0.70 + S P (D + balance − grey)
balance       = M (0, −log10 g, −log10 b)
grey          = M (n + log10 E)                    n: the light density of the curve's grey at green APD A
S_c           = (γ_green / γ_c) (1 + t_c(A)),   γ_c = Σ_j M_cj dn_j/dA      (S_green = 1)
```

`dn_j/dA = 1 / G_j'(n_j)`, a central difference of one table step. The slopes are the curve's tangent at `A` times
`1 + t_c`, the slope of `(G_c − A)(1 + t_c)`, as in the print ICC's curves. Multiplied by `S`, the film's grey scale has
equal contrast in the three channels.

**With the print's own search** (`--print`), the density run searches the print (5.6). Its CLF carries the whole of
the film's grey balance curve at that search's `A`, `E`, `g` and `b`, as the print ICC's curves do, and the
neutral-greys correction, as the print ICC's table does (5.4). They are four nodes before the frame's matrix, which
keeps its form with slopes 1 and the grey at 0:

```
d_c           = (M_m⁻¹ D)_c − log10 E − log10 gain_c      Matrix negicc.print.light_density, onto the curve's range
α_c           = (G_c(d_c) − A)(1 + t_c(A))               LUT1D negicc.print.grey_balance_curve, 4096 points
r_c           = (α_c + 1.5) / 3.3                         Range negicc.print.alpha_range: Paper_c's grid onto [0, 1]
α'            = α + k (N(α) − α)                          LUT3D negicc.print.neutral_greys, 45 points a side
print density = g_d + P M_a (ψ ⊙ α'),  ψ = M_a⁻¹ (1, 1, 1)  the frame's matrix
```

- `M_m` is the measure's density matrix (the file's), `M_a` the bundle's APD matrix, and `P` the material's APD print
  matrix. `gain` is (1, `g`, `b`), and `g_d` the material's grey density (0.70).
- The Range holds `α` at the ends of `Paper_c`'s grid, −1.5 and 1.8, as the picture's `Paper_c` does. The LUT3D gives
  the corrected `α` itself, so the frame's matrix after it is unchanged.
- The curve's range is its table's, `start` to `start + step (n − 1)`; outside it the LUT1D holds its end values, as
  the picture's curves do. A grey of the film prints as the picture prints it, all along the curve.
- A CLF without the print's own search (a bundle without the grey balance curve) has no `α` and carries no
  correction; such a bundle makes no picture print either.
- The file's metadata records the search's balance (`print.balance`).
- The print CLF is relative to the paper's white, like the print ICC.

**Where the CLF and the picture differ.** On film thinner than its base. The picture takes it through the soft knee
(2.5), which the print ICC's curves undo only up to `unknee(x)` = 0.95 + 0.05 atanh(0.998) ≈ 1.12 (0.13 below the
base's light density at `E = g = b = 1`). The density file keeps it down to its lowest code (density −0.19 in Status M
and RP 180; −0.19, −0.21 and −0.20 in APD, through its channel factors).

**How close the CLF comes to the picture.** Two RGB-LED frames (tri_1004_0026, tri_1006_0014) printed on the eight
built-in materials make 16 prints. The CLF evaluated on the density file differs from the picture print, over the
inner 90 %, by:

- ΔE00 0.109 to 0.230 on average (median 0.180; largest on tri_1006_0014 on Vision 2393);
- 0.362 to 0.681 at the 95th percentile (median 0.464; largest on tri_1006_0014 on Ultra Endura).

The CLF samples the neutral-greys correction on its own 45-point grid of `α`, while the picture samples it on the print
table's nodes, so the two interpolate different quantities between nodes.

**Using a CLF.** A CLF fits the one file it is named after: its first matrix holds that file's code scale, measure
and channel factors. To print lighter or darker, add a constant to the three offsets of the frame's matrix; 0.30 is a
stop. The CLF's tables derive from spektrafilm's print profiles and carry their licence notice (CC BY-SA 4.0).

## 5.10 White-light scans

![A colour negative scanned with a camera under white light, as the scene and through four prints](samples/camera_scan_prints.jpg)

*A white-light camera scan converted by negicc, left to right: the scene; Kodak Portra Endura; Kodak Vision 2383;
`sp3000_nega_standard`; `sp3000_nega_soft`. The negative scan is by the forum user jjbraun, from the discuss.pixls.us
Play Raw thread ["Negadoctor color negative"](https://discuss.pixls.us/t/43472), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The strip is negicc's conversion of that file, shared
under the same licence (CC BY-SA 4.0).*

A white-light scan makes the print as a picture, and the density file with its CLF, as a TriLED scan does: the print's
own search (5.6) runs on the white-light decode, and the CLF takes that print's `A`, `E` and gains (5.9). What differs:

- **No crosstalk correction.** `D_white = −log10(max(s ⊙ v / 65535 / n0, 0.0001))` per Rec.2020 channel. The search
  reads `M_frame` itself, so `E = 1` puts the film base at `n0`.
- **`L` for white light.** No spectrum of the light or the camera is measured. Linear Rec.2020 is taken as what it is
  defined to be: the CIE 1931 observer under D65, through the Rec.2020 matrix. `L` is fitted on the same 3000 film
  samples seen that way. `F` is the narrow-band set's. The grey balance curve, the brackets' `A_mid` and tilts, and
  the print ICCs are computed from the white-light reading of the chart, as for TriLED.
- **No curve fit on a print.** The fit (4.3) composes into the chart profiles, which a print does not use; any
  `--fit_curves` but `auto` with `--print` is refused. A density file without `--print` still runs the fit, which
  changes no pixel and gives the file's suggested balance; with `--print` its suggested balance is the scene search's
  own.

| Parameter | Value | Purpose |
|---|---|---|
| Light assumed | D65, CIE 1931 2°, linear Rec.2020 | Stands in for the light's and the camera's spectra. |
| `F` | the narrow-band set's | It depends on the film and the measure alone. |
| Film base | a capture, else the rebate, else the thinnest film, held no darker than the picture's thinnest film (5.8) unless it is a capture | `--film_base` with a capture, on either light. |

**Limits.** The assumption is only as good as the camera's colour matrix.

- Over the 2016 chart patches of each stock read under both lights, the APD of a white-light reading is 0.03 to 0.09
  RMS from the narrow-band reading: 1.5 to 2 times the best a 3×3 fitted to the chart could do.
- The rows of `F L` are about twice as long as those of the LED's `M`, so the scan's noise is about twice as large in
  the file.
- A broad channel compresses high densities, which a 3×3 cannot undo.

**The white-light print against the RGB-LED print.** The same chart negatives were read under both lights, and each
reading printed through its own light's print ICC at the RGB-LED bracket's `A_mid`, with gains 1, relative to the
paper's white. They differ by 4.1 to 4.6 ΔE00 on average per print material over the three stocks (3.7 to 5.2 per
stock), and by 2.9 to 3.3 on the grey steps alone. The largest differences, up to 30 on a patch, are in the two densest
brackets.

**Scans from other cameras.** Two scans posted on the pixls.us forum, each made with a camera and lamp the profiles
were not made with, serve as white-light examples:

- [Fête du Travail](https://discuss.pixls.us/t/45538/1), posted by jonathanBieler (Canon EOS R), converted as a scene
  with `--film_stock portra400 --light_source d65 --roi auto -P srgb`;
- [Negative inversion challenge! Skin tones and greens](https://discuss.pixls.us/t/59155/1), posted by DanielE (Nikon
  D810), printed on Kodak Portra Endura (`--print kodak_portra_endura -P srgb`) and, through a density file and its
  CLF, on Kodak Vision 2383 (`-P apd --print kodak_2383`, then `oiiotool scan.tif --ociofiletransform scan.tif.clf`).

On the second scan the CLF print and `--print kodak_2383 -P srgb` differ by 0.23 ΔE00 on average (0.54 at the 95th
percentile). They differ most at black: 1.2 % of the picture has a channel at black through the print ICC and 0.8 %
through the CLF. All of the difference is in the thinnest film, at or near its base, which the two handle differently
(5.9).

## 5.11 Derivations

**The print matrix.** With `φ` the measure's `light_density_factors` (1 unless Status M was calibrated on the chart):

```
P = Q F⁻¹ + Q L diag(φ⁻¹ − 1) L⁻¹ F⁻¹ = Q L M⁻¹
```

- For RP 180, APD, white-light sets and uncalibrated Status M the second term vanishes, and `P = Q F⁻¹`.
- For a calibrated Status M file it undoes `φ`, so the chart calibration belongs to the Status M readout alone and the
  APD slopes apply once.
- The standard measures' response curves are not shipped, so `P` is not fitted against them.

**The density matrices' accuracy** on the film model (`fit_rms_density`, `fit_max_density`) for the RGB-LED profile
sets, over the three stocks and densities up to about 2.2 above the base. These are errors against the model, not the
film:

| Measure | RMS (density) | Worst (density) |
|---|---|---|
| Status M | up to 0.004 | up to 0.04, in green |
| RP 180 | up to 0.004 red and green, 0.010 blue | up to 0.10, in blue |
| APD | up to 0.010 red, 0.002 green and blue | up to 0.08, in red |

On the white-light profile sets, whose `L` reads the film through the CIE observer and the Rec.2020 matrix (5.10), the
matrices fit the model less closely: RMS up to 0.012 (Status M), 0.018 (RP 180) and 0.016 (APD), and the worst up to
0.15, 0.22 and 0.20, each largest in green.

The datasheets give no base density below about 400 nm or above about 700 nm, and the nearest measured value is held
there. RP 180 blue and APD red respond partly outside that range (`response_outside_film_data`). The print material's
own density, `Q`, takes the film as opaque above that range and holds it below (5.3).

**The spectral data**, all on 380 to 780 nm at 1 nm:

| Data | Used for | Kept in |
|---|---|---|
| The light's three LED spectra | `L` | `bundle.json` `light_source` |
| The film's dye spectra, base and neutral scale | `L`, `F`, `Q` | `bundle.json` `film_model` (spektrafilm's film profile) |
| Status M, RP 180 and APD response curves | `F` | not shipped |
| The print material's sensitivity, curves, dyes and base | `Q`, the print | the spektrafilm print profile |
| The CIE 1931 2° observer, D50, D55, D65 | the print | `print_emulation.cc` |
| The Kinoton 75P projector (colour-science's table) | the print films' viewing light | `3rd_party/colour/kinoton_75p.h` |
| The Schott KG3 filter (spektrafilm's table) | the TH-KG3 printer lamp | `3rd_party/spektrafilm/kg3.h` |

The camera has no spectral data here; the crosstalk correction stands in for its response curves.

# 6. The SP-3000 looks

![A frame through the two looks that mimic the SP-3000 look, plain and with settings](samples/sp3000_looks.jpg)

*Left to right: `sp3000_nega_standard`; `sp3000_nega_soft`; `sp3000_nega_standard,saturation=4,vividness=20`;
`sp3000_nega_soft,saturation=4,vividness=20`.*

Two built-in print materials mimic the SP-3000 look: `sp3000_nega_standard` ("SP-3000 Nega Standard look") and
`sp3000_nega_soft` ("SP-3000 Nega Soft look"). They are print materials like the papers. They take the same `--print`
value, run the same print search and write the same outputs (`sp3000_emulation.cc`). What differs is what turns a
printing density into colour: a curve per channel and a 45³ table, in place of dyes, spectra and a viewing light. Their
data is one file per look in `profiles/sp3000_looks/`, built into `neg_process`.

Product names mentioned here are trademarks of their owners; negicc is not affiliated with or endorsed by them.

```mermaid
flowchart LR
  pd["Printing density<br/>per channel"] --> curve["Curve per channel<br/>(pre_flash acts here)"]
  curve --> tone["Tone T<br/>of the coordinate"]
  tone --> sat["saturation:<br/>3 × 3 S on T"]
  sat --> col["Colour table<br/>(vividness blends it)"]
  col --> outst["Output stage<br/>to sRGB code"]
  outst --> xyz["XYZ D50,<br/>relative to the lightest node"]
```

*A look's stages in the order they act. The curve and the 45³ table are what the print ICC holds; with settings, each
node of the table is computed through the stages from `T` to XYZ.*

## 6.1 What a look is given

A look reads one printing density per channel, as a paper does (5.3), with mid grey at 0.70. How that density is made
from the film depends on the bundle's light (`table_print_matrices`):

- **RGB LED** (a `camera_raw_rgb` bundle): `P = diag(1 / ψ) M⁻¹`, with `ψ = M_APD⁻¹ (1, 1, 1)`. Then `P M ψ =
  (1, 1, 1)` and no matrix mixes the channels: the look reads `pd_c = 0.70 + alpha_c`, each channel's `alpha` (5.4)
  on its own. Under
  the narrow-band LEDs each channel's density is close to one dye's: on Portra 400 the red channel reads magenta at
  0.09 of cyan.
- **White light** (a `rec2020_linear` bundle): `P = diag(n) Q L M⁻¹`, the print matrix of the paper
  `kodak_portra_endura` (5.3), with each row scaled by `n_r = 1 / (Q L ψ)_r`. Then `P M ψ = (1, 1, 1)` again, and a
  grey stays grey: the look reads the printing density that paper reads, computed once per bundle.
- Why a paper on white light: the white-light channels (linear Rec.2020, the CIE observer under D65) mix the dyes. On
  Portra 400 the red channel reads magenta at 0.58 of cyan. Read directly, as on the RGB LED, reds would lose chroma
  and turn orange, skin would turn yellow-green and blue skies purple-grey. The paper unmixes them as printing does.

On both lights `η = P (1, 1, 1)` is (1, 1, 1) for APD, so a grey's printing density is the same in all three channels.

## 6.2 The stages

As the code applies them, for one pixel:

1. **Printing density to log exposure.** `logE_c = −(pd_c − 0.70)`: the look's aim is 0, so mid grey sits at log
   exposure 0.
2. **The curve** per channel turns log exposure into the table's coordinate, from 0 to 1. `pre_flash` acts here, on
   the curves (6.4).
3. **The table** turns the three coordinates into XYZ D50, by tetrahedral interpolation, as a CLF's LUT3D is read.
4. **The white.** The table is made relative to its lightest node, as a paper's is to its base (5.7). It is viewed
   under D50, so a print film's adaptation does not apply.

**The greys are the look's own.** The neutral-greys correction (5.4) is not applied to a look. The sidecar's
`neutral_greys` says `the material's own`, and the CLF carries no neutral-greys nodes.

**What the table holds.** Each node of the table is the look at that node's tones, through four parts in order:

| Part | From | To |
|---|---|---|
| Tone `T` | the node's coordinate, per channel | a tone per channel |
| Saturation `S` | the three tones | three tones (a 3×3; the identity at saturation 0) |
| Colour table | the three tones | an output code per channel |
| Output stage | the output codes | sRGB codes 0 to 255 |

The sRGB codes are decoded and taken to XYZ D50 through the colorants of the sRGB profile `neg_process` embeds in its
outputs. At saturation 0 and vividness 0 the table is the look as stored, and nothing is computed.

## 6.3 Saturation and vividness

**Saturation** `k` (whole, −9 to 9, default 0) is a 3×3 `S_k` on the tone, between the curves and the colour table:

```
S_k = 1 + 0.04 k on the diagonal, −0.02 k off it        every row sums to 1
S_k = 1/3 everywhere, at k = −9
```

Every row sums to 1, so a grey (three equal tones) stays the same grey. A colour's difference from its mean tone is
multiplied by `1 + 0.06 k`.

**Worked example.** At `k` = 4 the diagonal is 1.16 and the rest −0.08. The tones (600, 500, 400) become (624, 500,
376): the spread around 500 grows from ±100 to ±124, 1.24 times. The grey (500, 500, 500) stays (500, 500, 500).

**At saturation −9** every row of `S` is the same, 1/3 each: every channel becomes the mean of the three. No colour
difference is left, and the print depends on the mean tone alone.

**Vividness** `v` (whole, −50 to 50, default 0) changes the colour table. With `v` other than 0, the colour table is
replaced by a blend of two other tables of the look, a start `V0` and a target `V1`:

```
C_v = clip(V0 + w (V1 − V0), 0, 1020),   w = 0.05 v for v ≥ 0,   0.025 v for v < 0
```

- `v` = 20 gives `w` = 1: the target table, the more vivid rendering.
- `v` = 50 gives `w` = 2.5, past the target in the same direction.
- `v` = −20 gives `w` = −0.5, away from the target.
- At `v` = 0 the colour table itself is used.

Vividness acts after `S`, on the tones `S` gives.

**The table at the settings** (`build_look`). With settings, each node is the look's stored node plus the change the
settings make there:

```
adj  = XYZ(output(clip(C_v(clip(S_k T_n, 0, 1023)), 0, 1023)))       the look at its settings
base = XYZ(output(clip(colour(T_n), 0, 1023)))                       the same at zero settings
node = max(plain + adj − base, 0)                                    plain: the stored node
node = adj                                                           at k = −9
```

`T_n` is the node's tone; the lookups in the colour table, the blend and the output stage are tetrahedral; the
sRGB codes are held to 0 to 255. At
saturation −9 the node is `adj` alone, which depends on the mean tone only: two nodes of the same mean tone print the
same grey.

Building the table takes 26 ms on one thread and 2 ms on 16, and half that at saturation −9. It runs on the program's
threads (AGENTS.md).

## 6.4 Pre-flash, the search and the outputs

**Pre-flash** (`pre_flash`, 0 to 0.10, default 0) is the papers' pre-flash (5.5) on the look's curves: with the aim at
0, `logE_c' = log10(10^logE_c + f)`. It softens the highlights and lowers the white a little. The print's search
measures `A` with the flash in.

**The search.** A look joins the print's search (5.6) as a paper does. Its print ICC is built the same way (5.4):
`Paper_c` from the look's curves, in the input curves; the look's table as the 45³ table. So the search finds `A`, `g`
and `b` on the picture the look prints, `E` is held where the base reads `n0`, and a setting that changes the table
has `A`, `g` and `b` searched again.

**When the gains are held.** The gains `g` and `b` act on the layers before `S`.

- When every row of `S` is the same, `S` gives one tone in all three channels whatever the layers' balance, so `g`
  and `b` change no colour, only lightness, which `A` already sets.
- The print's search then holds `g` and `b` at 1 and searches `A` alone; the record's `search.gains` says so.
- Of all the settings only saturation −9 does this: the rule's rows are equal only at `k = −50/3`, outside its range,
  and vividness acts after `S`.
- With the gains held, `--brightness` moves `A` alone, along the neutral direction that prints at `L*` 50, and
  `--tint` and `--warmth`, which have no colour to move, leave the knobs `limited`.

**The outputs.** A look prints as a picture (`--print sp3000_nega_standard -P srgb`) or as a density file with its CLF
(`-P apd --print sp3000_nega_soft`). The CLF's nodes are the look's curve and table in the material's place (5.9);
its description names the look and every setting that is not at its default.

# 7. Limits and dependencies

## Limits

- **The profiles hold for one chart.** The brackets, mid greys and tilts hold for the film batch, development and scan
  the profile set was built from; film from another lab may differ.
- **The densities are a model's.** `L` and `F` come from datasheet spectra and have not been checked against a
  densitometer.
- **The print material is a model.** Its curves, dyes and sensitivity are spektrafilm's, the lamp is a blackbody, and
  no print has been compared with a real one.
- **A print on an estimated base** keeps the estimate's colour in its shadows. The remedy is a capture of the roll's
  unexposed film (`--film_base`); on white light also a scan with the rebate in view beside the frame (the base is read
  from the rebate the frame detector finds on the whole scan, whatever `--roi` crops), as the warning says.
- **A print without `--roi`** searches the RAW's inset crop, or the whole scan when there is none, with whatever bare
  light lies in it; it says so.
- **The tilt removes the film's own drift** of its greys from shadows to highlights (`t_c` in the print ICC's curves,
  and with it the slopes `S` in the CLF). Whether a print should keep that drift has not been judged.
- **Mid grey at 0.70, printed as an 18 % grey.** A Cineon scan has an 18 % card at 0.75; both are stated values.
- **Reproducibility.** A re-run reproduces a print to the byte on the same build, machine and backend. Another
  compiler, CPU architecture or inference backend can round differently.

## Dependencies

| Quantity | From | Stored in | Changes when |
|---|---|---|---|
| Flat field | a capture of the empty gate | `--flat` file | the scanner is rearranged |
| `X`, crosstalk correction | three captures of the bare light | `bundle.json` | the camera or the light changes |
| `f`, film base | a base capture, the rebate or the thinnest film | the sidecar, the density file | every roll |
| Chart profiles, patches | the chart on the film, seven brackets | `bundle.json`, `Target_*.icc` | the film is profiled again |
| `L` | the light's spectrum (or D65 Rec.2020) and the film's dyes | `bundle.json` `light_to_film` | the light or the stock changes |
| `F` | the film's dyes and the measure's response | `bundle.json` `film_to_measure` | the stock changes |
| `G_c`, `A_mid`, `t_c` | the chart's grey steps | `bundle.json` `density_matrices` | the film is profiled again |
| `Q`, `P` | the print material, the lamp, the film model | computed when loaded | a print material is added |
| Print ICC table | the above and the print material | computed when a print asks for it | either changes |
| Bracket or `A`, `E`, `g`, `b` | the frame | the sidecar, the CLF's first matrix | every frame |
| Intent, neutral and tone heads | trained networks | `models/` | they are retrained |

`L`, `F` and `Q` come from spectra alone; the chart enters the print only through `G_c`, the mid greys and the tilts.
A scanner with another light replaces `L` and `X`. A new print material is one file, and no profile set changes for it.
