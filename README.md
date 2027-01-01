# negicc

`neg_process` turns a camera scan of a colour negative into a positive. Give it the RAW file and the film stock: it
reads the film base, chooses exposure, colour balance and contrast automatically, and writes a 16-bit TIFF—printed on
Kodak Portra Endura paper by default, on another darkroom paper or motion-picture print film with `--print`, or
rendered directly as the scene with `--scene`.

![sample conversion](samples/sample.png)

Built-in profiles are included for Kodak Portra 400, Portra 160 and Ektar 100 under both white light and a narrow-band
RGB LED (profiled with a Sony A7R IV, a [Shoebox Photos BCS](https://www.shoeboxphotosbcs.com) RGB LED and a D65 white
LED panel). Under white light, scans from other cameras and lamps work too, and print emulation also supports built-in
datasheet film stocks, external spektrafilm JSON files and a generic `c41` fallback. You can try it online without
building anything at [negicc-web](https://negicc-web-dmin4o4cra-uc.a.run.app) (upload a RAW, DNG, TIFF or JPEG).

## How it works

![A colour negative as a camera recorded it, and its conversion by negicc](samples/negative_to_picture.jpg)

*Left: a Kodak Ektar 100 negative as a camera recorded it under a narrow-band RGB LED. Right: the picture negicc made from it.*

The three dye layers of a colour negative do not respond to light in step with each other, so simply inverting and
stretching a scan leaves exposure-dependent colour casts. Give `neg_process` the scan and film stock; it detects the
film base, optionally finds the frame (`--roi auto`), uses Meta's DINOv3 vision model to predict scene colours, neutral
surfaces and tones for automatic search, and writes a small JSON sidecar beside the output so conversions can be
repeated or tweaked (`--brightness`, `--tint`, `--warmth`) without re-searching.

Every picture conversion—scene mode, datasheet print emulation and SP-3000 looks—runs each pixel once through the same
core pipeline after the shared scan front end (flat field, crosstalk removal or linear Rec.2020 decode, film-base
scaling, 3×3 input matrix and soft knee): **per-channel 1D tone-response curves (TRC)** followed by a **`45 × 45 × 45`
3D colour lookup table (cLUT)** into PCS XYZ and the output colour space. Modes differ only in how those tables are
obtained: **scene mode** uses TRCs (4096 entries) and a cLUT profiled directly from IT8 chart scans, whereas **print
emulation** and **SP-3000 looks** compute their TRCs (65536 float entries) and cLUT at runtime from the film's grey
balance, dye spectra and the chosen print material or look ([DESIGN.md](DESIGN.md#1-overview)).

## Scene mode and film profiles

![IT8 colour target capture showing colour and per-channel patch sampling boxes](samples/it8.jpg)

*An IT8 colour target captured on negative film, with patch sampling boxes overlaid on the colour image and separate R, G and B channels.*

`--scene` bypasses print emulation and renders the negative directly through the film stock's measured IT8 ICC profiles
(`portra400`, `portra160`, `ektar100`, or a custom `-p` profile). It gives the most accurate colours and deeper shadow
separation, followed by a ratio-preserving highlight shoulder, white-light curve and colour-table fits (under
`--light_source d65`), and an automatic luminance tone curve (`--tone_stage`).

- **How the ICC profiles were generated:** an IT8 target (264 colour patches plus a 24-step grey scale) was photographed
  on each stock across **7 exposure brackets** (−3 EV to +3 EV). Each developed frame was scanned with flat-field
  correction, crosstalk removal (RGB LED) or camera daylight white balance and colour matrix to linear Rec.2020 (white
  light), and film-base normalisation, then fitted into an ICC v2 profile (`Target_1.icc`–`Target_7.icc`) with
  per-channel 1D grey-linearising input curves (retaining highlight headroom above chart white) and a `45 × 45 × 45` 3D
  colour table ([DESIGN.md](DESIGN.md#3-the-profiles)).
- **7 brackets — automatic or manual override:** `neg_process` picks or blends the matching bracket automatically—anchoring
  `--scene` exposure to the default print's search and solving colour balance there—or you can override the bracket
  manually with `--target` (0-based index `0`–`6` or target name, e.g. `"Target 4"`) alongside optional `-E`,
  `--gain_g`, `--gain_b` and `--tone_stage off` ([DESIGN.md](DESIGN.md#4-scene-conversion)).
- **Measured grey balance shared with print emulation:** the 24 grey steps across all 7 brackets (168 neutral patches)
  also fit a smooth measured grey-balance curve (plus per-bracket mid-grey and contrast tilt) stored in `bundle.json`.
  Print emulation uses this measured grey balance so neutral greys stay neutral across exposure without colour
  crossover; unprofiled datasheet stocks and `c41` synthesise grey-balance curves from datasheet models instead
  ([DESIGN.md](DESIGN.md#52-density-grey-balance-and-tilt)).
- **TriLED wavelength adaptation and crosstalk:** the built-in RGB LED profiles assume LEDs peaking at **634, 518 and
  462 nm** and a Sony A7R IV. For another RGB LED light, specify its preset or wavelengths/FWHM widths with
  [`--light_source tri,...`](#adapting-another-rgb-light---light_source-tri) to adapt scan densities via the stock's dye
  spectra; for a single-shot capture with another camera or light, also supply its 3×3
  [crosstalk correction matrix](#crosstalk-correction-matrix--r--g--b) (`-r`, `-g`, `-b`). Three separate R, G and B
  captures need no crosstalk matrix.

```bash
# Automatic scene conversion.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --scene -P srgb -o scene.tif scan.RAW

# Manual bracket, exposure and gains, skipping the automatic tone curve.
bin_out/neg_process --film_stock portra400 --light_source tri --scene --target 4 -E 1.15 --gain_g 0.98 --gain_b 1.04 --tone_stage off -P srgb -o scene.tif scan.ARW
```

## Print emulation

![Flower fields printed on Kodak Portra Endura paper and on Kodak Vision 2383 print film](samples/print_materials.jpg)

*Flower fields on Kodak Portra Endura paper (left) and on Kodak Vision 2383 print film (right).*

By default, picture outputs render the frame as a print on Kodak Portra Endura paper (`kodak_portra_endura`), or on any
material selected with `--print <material>`. Thirteen datasheet print materials are built in—six darkroom papers and two
print films (Kodak Vision 2383 and 2393) from [spektrafilm](https://github.com/andreavolpato/spektrafilm), plus five
print films (Agfa Print CP30 and Fujifilm Eterna-CP 3513DI, 3514DI, 3521XD, 3523XD) from
[Negs](https://github.com/noahhaasis/negs)—alongside two SP-3000 looks. Run `--print` alone to list all materials and
their settings. Datasheet materials are modelled from published datasheets rather than compared against physical prints.

Papers and print films accept optional settings via `--print <material>,<key>=<value>,...`:

- `pre_flash` (`0` to `0.1`, default `0`): uniform pre-exposure that softens highlights.
- `filter_y`, `filter_m`, `filter_c` (`0` to `170`, default `0`): enlarger yellow, magenta and cyan filter values (Kodak
  CC units) that subtly increase colour saturation without shifting overall colour balance. On Kodak Portra Endura,
  spektrafilm's pairs are `filter_y=52.53,filter_m=51.57` (Portra 400), `53.21,59.97` (Portra 160), and `60.74,74.44`
  (Ektar 100).

![Two photographs printed from a virtual Portra 400 negative with a bare lamp and with the enlarger's filters](samples/print_filters.jpg)

*Each pair: the bare lamp, then `filter_y=52.53,filter_m=51.57`. Two photographs on a virtual Portra 400 negative
([below](#a-photograph-on-a-virtual-negative)), printed on Kodak Portra Endura ([credits](#sample-image-credits)).*

For external grading, `-P statusm`, `-P rp180` or `-P apd` writes raw density above film base as 16-bit TIFF or 10-bit
DPX, and adding `--print` writes a companion `.clf` for OpenColorIO ([Density output](#density-output--p-statusm-rp180-apd)).

### Choosing `--print` or `--scene`

| Choose `--print` (default) when | Choose `--scene` when |
| :--- | :--- |
| you want the look of a photographic print | you want the most accurate colours |
| the picture has bright skies, lights or snow (gentle highlight roll-off) | the picture depends on detail in deep shadow (more shadow separation) |
| you want another paper, a print film or an SP-3000 look | you want to edit further, or set bracket, exposure and gains yourself |

Accurate colour without crossover (such as green shadows and magenta highlights) depends on matching the scanning light
to the profile—see [Scanning lights and calibration](#scanning-lights-and-calibration).

## The SP-3000 looks

![A frame through the two looks that mimic the SP-3000 look, plain and with settings](samples/sp3000_looks.jpg)

*Left to right: `sp3000_nega_standard`; `sp3000_nega_soft`; `sp3000_nega_standard,saturation=4,vividness=20`;
`sp3000_nega_soft,saturation=4,vividness=20`.*

Two built-in print materials mimic the SP-3000 look: `sp3000_nega_standard` and `sp3000_nega_soft`. Each accepts:

- `saturation` (−9 to 9, default 0): strengthens or weakens colour while keeping greys neutral.
- `vividness` (−50 to 50, default 0): moves colours toward or away from a more vivid rendering.
- `pre_flash` (0 to 0.1, default 0): uniform pre-exposure that softens highlights.

```bash
bin_out/neg_process --film_stock portra400 --light_source tri --print sp3000_nega_standard -P srgb -o look.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --print sp3000_nega_soft,saturation=4,vividness=20 -P srgb -o look.tif scan.ARW
```

## White light

![A colour negative scanned with a camera under white light, as the scene and through four prints](samples/camera_scan_prints.jpg)

*Left to right: the scene; Kodak Portra Endura; Kodak Vision 2383; `sp3000_nega_standard`; `sp3000_nega_soft` ([credits](#sample-image-credits)).*

Under white light (`--light_source d65`), scans from any camera and white lamp work: the lamp's colour is removed via
the film base in the scan, and `--fit_curves` and `--fit_clut` (both on by default) compensate for lamp and camera
differences. If you export 16-bit TIFFs through Photoshop CC or Adobe Camera Raw instead of passing the RAW directly,
see [Adobe Camera Raw and Photoshop CC TIFFs](#adobe-camera-raw-and-photoshop-cc-tiffs).

## A photograph on a virtual negative

![A photograph as its camera rendered it, and printed by negicc from three virtual negatives and on two print materials](samples/virtual_negative.jpg)

*Left to right: the camera's own JPEG; Portra 400, Portra 160 and Ektar 100, each printed on Kodak Portra Endura;
Portra 400 printed on Kodak Vision 2383 ([credits](#sample-image-credits)).*

With `--material virtual`, a camera RAW of a real scene is exposed onto a virtual negative (`portra400`, `portra160` or
`ektar100`) matched to the camera's exposure and printed through the same print pipeline as a film scan. Grain,
halation and glare are not modelled ([DESIGN.md](DESIGN.md#7-the-virtual-negative)).

![Four photographs as their cameras rendered them, and each printed by negicc from a virtual Portra 400 negative](samples/virtual_scenes.jpg)

*Top: the cameras' own JPEGs. Bottom: the same RAWs on Portra 400, printed on Kodak Portra Endura ([credits](#sample-image-credits)).*

See [Virtual negative CLI examples](#virtual-negative---material-virtual) below.

## Skin adjustment

`--skin` detects skin in the finished picture and adjusts only those pixels: `lightness` in stops, `saturation`
(e.g. `0.15` for +15 %), `hue` in degrees (positive toward yellow, negative toward pink), and `portra` (`0` to `1`),
which moves skin hue and saturation toward Portra 400 lab scans without changing lightness. It works on both prints and
scene outputs (`-P srgb`, `clay`, `large`, `srgb-g10`); pictures without skin are left unchanged.

![A white-light scan of two hands as a print, its skin mask, and the print with the skin adjusted](samples/skin_hands.jpg)

*A white-light camera scan converted with `--film_stock portra400 --light_source d65`: the print, the skin mask from
`mask_out`, and the print with `--skin lightness=0.8,portra=0.5` ([credits](#sample-image-credits)).*

To inspect or refine the mask, pass `mask_out=<file>` (`.tif` or `.jpg`) to write a green overlay, paint green over
missed skin and red over false positives in any editor, and pass the edited file back with `mask_in=<file>`
([DESIGN.md](DESIGN.md#46-the-skin-stage)).

![The hands' overlay with green paint, the corrected mask, and the print adjusted through it](samples/skin_hands_corrected.jpg)

*The overlay with green paint over missed areas, the resulting mask from `mask_in`, and the adjusted print ([credits](#sample-image-credits)).*

```bash
# Skin 0.8 stop lighter and half way to Portra's skin colour; also write the mask overlay to check it.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    -P srgb --skin lightness=0.8,portra=0.5,mask_out=mask.jpg -o print.tif scan.RAW

# The same with the overlay corrected by hand (painted.jpg: mask.jpg with green and red paint on it).
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    -P srgb --skin lightness=0.8,portra=0.5,mask_in=painted.jpg,mask_out=mask.jpg -o print.tif scan.RAW

# Skin lightness, saturation and hue by hand, reusing print.tif.json.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    -P srgb --skin lightness=1,saturation=0.15,hue=3 -o print.tif scan.RAW
```

## Download

Each [release](https://github.com/arufahc/negicc/releases) provides self-contained archives with `.sha256` checksums
(`latest` tracks `master`):

- `neg_process-linux-x86_64.tar.gz`: Linux x86_64 (glibc 2.38+, e.g. Ubuntu 24.04+).
- `neg_process-macos-arm64.tar.gz`: macOS 15+ on Apple Silicon (keep `libonnxruntime.1.dylib` beside `neg_process`).

The macOS binary is ad-hoc signed and not notarized. After unpacking a browser download, clear the quarantine attribute:

```bash
shasum -a 256 -c neg_process-macos-arm64.tar.gz.sha256
tar -xzf neg_process-macos-arm64.tar.gz
xattr -dr com.apple.quarantine neg_process-macos-arm64
neg_process-macos-arm64/neg_process --version
```

## Build

```bash
sudo apt-get install build-essential cmake git python3 python3-pip  # plus libjpeg-dev for LIBRAW_JPEG=1
pip install torch transformers onnx                                 # only needed for `make dinov3_model`
git clone --recursive https://github.com/arufahc/negicc.git && cd negicc
make dinov3_model && make -j8 neg_process                          # add USE_CUDA=1 for an NVIDIA GPU
```

All dependencies—LibRaw, Little-CMS 2, zlib, libtiff, libjpeg-turbo and ONNX Runtime—are built from `3rd_party/`
([3rd_party/README.md](3rd_party/README.md)) and linked into the binary. Budget about 0.5 GB of RAM per `-j` job on top
of ~4 GB for the initial ONNX Runtime build; later builds reuse it.

- `STATIC=1`: also links the compiler runtime statically (used for Linux releases).
- `ORT_DIR=<folder>` (and optional `ORT_LIB_DIR=<folder>`): link against a prebuilt ONNX Runtime release instead of
  building it from source (recommended on aarch64 / Jetson).
- `USE_CUDA=1`: enable NVIDIA GPU support; set `CUDA_ARCH` to your GPU's compute capability without the dot (87 default
  for Jetson Orin, 86 for RTX 30, 89 for RTX 40).
- `make test`: build and run the C++ unit tests.

On macOS (Apple Silicon), install GNU make and libomp via Homebrew and point `ORT_DIR` at an `onnxruntime-osx-arm64`
release archive matching the version pinned in [3rd_party/README.md](3rd_party/README.md):

```bash
brew install make libomp
git submodule update --init 3rd_party/libraw 3rd_party/lcms2 3rd_party/zlib 3rd_party/argparse 3rd_party/json \
    3rd_party/libtiff 3rd_party/libjpeg-turbo
gmake -j8 ORT_DIR=bin_out/onnxruntime-osx-arm64-1.30.0 neg_process
```

`neg_process` makes no network connections and disables ONNX Runtime telemetry.

## Quick start

With `-P srgb` (or another picture output) and no `--print` or `--scene`, `neg_process` writes a Kodak Portra Endura
print. Wide-gamut outputs `-P clay` (ClayRGB, D65) and `-P large` (LargeRGB / ROMM RGB, D50) embed matching ICC v2
profiles for colour-managed editors.

```bash
# List built-in profile sets, datasheet film stocks and print materials.
bin_out/neg_process --list_profiles
bin_out/neg_process --print

# White light, 35mm, any camera: auto-crops the frame and prints on Kodak Portra Endura.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm -P srgb -o out.tif scan.RAW

# Narrow-band RGB LED, with an unexposed film base capture and a flat field.
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW --flat flat.ARW -P srgb -o out.tif scan.ARW

# Sony 4-shot pixel shift: pass all four RAWs.
bin_out/neg_process --film_stock ektar100 --light_source tri --film_base base.ARW --flat flat.npz -P srgb -o out.tif ps1.ARW ps2.ARW ps3.ARW ps4.ARW

# Scene output (no print emulation).
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --scene -P srgb -o scene.tif scan.RAW
```

Next to `out.tif`, `neg_process` writes `out.tif.json` with the chosen settings and reproducing command. Re-running with
the same `-o` path and `--tint` (green/magenta `a*`), `--warmth` (blue/yellow `b*`) or `--brightness` (stops) reuses
the sidecar and skips the search:

```bash
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    --tint -2 --warmth 3 --brightness 0.25 -P srgb -o out.tif scan.RAW
```

## Scanning lights and calibration

Both `--print` and `--scene` rely on the film's measured profile, so colour accuracy without crossover assumes one of:

- **White light (`--light_source d65`):** any camera and white lamp; `--fit_curves` and `--fit_clut` (on by default)
  compensate for lamp and camera differences.
- **Matching RGB LED (`--light_source tri`):** narrow-band LEDs matching the profiling light—**634 nm (18 nm FWHM),
  518 nm (31 nm FWHM) and 462 nm (22 nm FWHM)**—with a Sony A7R IV or your camera's crosstalk matrix.
- **Another RGB LED (`--light_source tri,...`):** pass your LED wavelengths/widths for spectral density adaptation, plus
  `-r`, `-g`, `-b` for a single-shot capture (three separate R, G and B captures need no crosstalk matrix).

### Tri-colour LED array (`--light_source tri`)

Under a narrow-band RGB LED, a single RAW, a 4-shot pixel-shift set, or three separate R, G and B frames (one per LED,
which default to the identity crosstalk matrix) all work:

```bash
# Three separate captures, one under each LED (red, green, blue); no crosstalk matrix needed.
bin_out/neg_process --film_stock portra400 --light_source tri --roi auto --film_format 35mm \
    -P srgb -o out.tif red.ARW green.ARW blue.ARW
```

### Adapting another RGB light (`--light_source tri,...`)

Scanning under LEDs with different wavelengths changes how much density each dye reads, causing colour crossover that
exposure or white balance cannot fix. Pass your light's preset or wavelengths and FWHM widths after `--light_source tri,`
so scan densities are adapted to the profiling light via the stock's dye spectra before conversion
([DESIGN.md](DESIGN.md#26-adapting-another-rgb-light---light_source-tri)):

| Key | Sets |
| :--- | :--- |
| `light` | Built-in preset: `scanlight` (665, 525, 450 nm) or `coolscan` (650, 540, 450 nm). |
| `r_nm`, `g_nm`, `b_nm` | LED peak wavelength in nm (400 to 720). |
| `r_width`, `g_width`, `b_width` | LED FWHM width in nm (2 to 120). |

Unspecified keys fall back to the named preset, or to the profile set's own LEDs.

```bash
# Three captures, one per LED, under a scanlight (665, 525 and 450 nm).
bin_out/neg_process --film_stock portra400 --light_source tri,light=scanlight --roi auto --film_format 35mm \
    -P srgb -o out.tif red.RAF green.RAF blue.RAF

# Linear 16-bit RGB TIFF from a Nikon Coolscan (650, 540 and 450 nm; crosstalk stays off automatically).
bin_out/neg_process --film_stock portra400 --light_source tri,light=coolscan -P srgb -o out.tif coolscan_linear.tif

# Custom LED peak wavelengths and FWHM widths in nm.
bin_out/neg_process --film_stock portra400 --light_source tri,r_nm=660,g_nm=530,b_nm=455,r_width=20,g_width=30,b_width=20 \
    --roi auto --film_format 35mm -P srgb -o out.tif red.RAF green.RAF blue.RAF

# Only the red LED differs from the profile set's.
bin_out/neg_process --film_stock portra400 --light_source tri,r_nm=660 -P srgb -o out.tif scan.tif
```

### Nikon Coolscan film scanners

Nikon Coolscan scanners (LS-4000, LS-5000, Coolscan V / LS-50, LS-8000, LS-9000) illuminate colour negatives
sequentially with narrow-band RGB LEDs onto a monochrome linear CCD, so there is no Bayer crosstalk.

1. **Export an unmanaged linear 16-bit RGB TIFF** (positive / raw scan of the negative, gamma 1.0, no inversion, no
   colour balance, and no embedded ICC profile — `--light_source tri` refuses ICC-tagged or 8-bit TIFFs):
   - **VueScan:** enable *Output → Raw file* as a 48-bit RGB TIFF (linear, with colour management and curves disabled).
   - **Nikon Scan:** scan in 14/16-bit positive mode with Nikon CMS off and gamma 1.0 (if you already have a Nikon Scan
     TIFF with an embedded gamma ICC profile such as `LS4000LS40_N`, either linearize and strip its ICC profile for
     `--light_source tri,light=coolscan`, or convert it as-is under `--light_source d65` so its ICC profile is applied).
2. **Convert with `--light_source tri,light=coolscan`** (adapts 650, 540 and 450 nm LEDs; crosstalk stays off
   automatically with no `-r`, `-g`, `-b` flags needed):

```bash
# Cropped frame (default Kodak Portra Endura print emulation).
bin_out/neg_process --film_stock portra400 --light_source tri,light=coolscan \
    -P srgb -o out.tif coolscan_linear.tif

# Uncropped frame with visible film border (automatic crop and film base).
bin_out/neg_process --film_stock portra400 --light_source tri,light=coolscan \
    --roi auto --film_format 35mm -P srgb -o out.tif coolscan_linear.tif

# Scene output, or fine-tuning a single LED peak for a specific scanner unit.
bin_out/neg_process --film_stock portra400 --light_source tri,light=coolscan,r_nm=645 \
    --scene -P srgb -o out_scene.tif coolscan_linear.tif
```

### Crosstalk correction matrix (`-r`, `-g`, `-b`)

In a single-shot RGB LED capture, each sensor channel sees leakage from the other two LEDs. The crosstalk correction
matrix is the inverse of the 3×3 matrix formed by capturing the bare light one LED at a time. A bundle's crosstalk
matrix applies only when the scan states a matching camera model; scans from other cameras, scans with no stated camera
model (such as linear scanner TIFFs), and three separate R, G and B captures all default to the identity matrix.
Wavelength adaptation does not transform sensor crosstalk.

Pass the three rows of the invertible 3×3 matrix with `-r`, `-g` and `-b` under `--light_source tri` (not allowed under
`--light_source d65`), keeping row scale close to the profile set's matrix so the bracket exposure window stays aligned
([DESIGN.md](DESIGN.md#24-crosstalk-correction)). Combine with `--light_source tri,...` when both camera and LED
wavelengths differ from the profiling setup:

```bash
# Custom crosstalk matrix under the profiling light.
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    -r 1.0143 -0.0823 -0.0266 \
    -g -0.1861 1.1618 -0.5193 \
    -b 0.0349 -0.3236 1.1457 \
    -P srgb -o out.tif scan.ARW

# Single-shot scan with both another RGB LED light and your camera's crosstalk matrix under that light.
bin_out/neg_process --film_stock portra400 --light_source tri,light=scanlight --film_base base.ARW \
    -r 1.0143 -0.0823 -0.0266 \
    -g -0.1861 1.1618 -0.5193 \
    -b 0.0349 -0.3236 1.1457 \
    -P srgb -o out.tif scan.ARW
```

### Flat field (`--flat`)

`--flat` corrects light and lens unevenness across the frame in sensor coordinates (single RAW or pixel shift). Pass
either:

- **A RAW of the empty gate** taken with the same camera, lens, light and sensor size (no film in the carrier; expose
  the brightest channel near two thirds of white, slower than 1/60 s to average out LED flicker). Clipped, dark,
  closed-gate or textured frames are refused ([DESIGN.md](DESIGN.md#22-flat-field)). Measurements are recorded in
  `used.flat_field.measured`.
- **A `.npz` flat field** containing `gain.npy` (float32 `[grid_h, grid_w, 3]`, normalised to 1 at the centre) and
  `info.npy` (JSON with `block`, `shape: [half_h, half_w]` and optional `id`):

  ```python
  np.savez_compressed("flat.npz", gain=gain.astype(np.float32),
                      info=json.dumps({"block": 32, "shape": [half_h, half_w], "id": "flat_20261219"}))
  ```

## Workflows

### Print emulation (`--print`)

```bash
# Kodak Portra Endura with pre-flash, or with enlarger filters (spektrafilm's Portra 400 pair).
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print kodak_portra_endura,pre_flash=0.02 -P srgb -o print_flash.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print kodak_portra_endura,filter_y=52.53,filter_m=51.57 -P srgb -o print_filters.tif scan.ARW

# Motion-picture print film (Kodak Vision 2383).
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print kodak_2383 -P srgb -o print_2383.tif scan.ARW

# White-light SP-3000 look with tint and warmth adjustment.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    --print sp3000_nega_standard --tint 1.5 --warmth -2 -P srgb -o look.tif scan.RAW

# Print an unprofiled built-in datasheet stock, an external spektrafilm JSON file, or the generic C-41 fallback.
bin_out/neg_process --film_stock kodak_portra_800 --light_source d65 --roi auto --film_format 35mm \
    -P srgb -o print.tif scan.RAW
bin_out/neg_process --film_stock path/to/stock.json --light_source d65 --roi auto --film_format 35mm \
    -P srgb -o print.tif scan.RAW
bin_out/neg_process --film_stock c41 --light_source d65 --roi auto --film_format 35mm \
    -P srgb -o print.tif scan.RAW
```

### Density output (`-P statusm`, `rp180`, `apd`)

For external colour grading, `-P statusm` (Status M), `-P rp180` (SMPTE RP 180 printing density) or `-P apd` (Academy
Printing Density, with SMPTE ST 2065-3 channel factors) writes the negative's density above the film base without baking
in exposure, colour balance, curves or tone. The `-o` extension picks the format: `.tif`/`.tiff` writes 16-bit TIFF
(ADX16 for `apd`), and `.dpx` writes 10-bit DPX (Cineon for `rp180`, ADX10 for `apd`). Requires a profiled stock bundle
with built-in density matrices (`portra400`, `portra160` or `ektar100`, TriLED or white light; unprofiled datasheet
stocks and `c41` do not support density output).

Adding `--print <material>` also writes a companion `<output>.clf` file reproducing the print chain in any
OpenColorIO-capable tool; `--brightness`, `--tint` and `--warmth` are accepted with `--print` and adjust only the CLF
without changing the density file ([DESIGN.md](DESIGN.md#59-density-files-and-clfs)):

```bash
# 16-bit ADX16 TIFF, 10-bit Cineon DPX, or 16-bit Status M TIFF (raw density above film base).
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW -P apd -o scan_adx16.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW -P rp180 -o scan_cineon.dpx scan.ARW
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto -P statusm -o scan_statusm.tif scan.RAW

# 16-bit ADX16 density file plus a companion CLF for Kodak Vision 2383 (applied with OpenColorIO).
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    -P apd --print kodak_2383 -o scan_apd.tif scan.ARW
oiiotool scan_apd.tif --ociofiletransform scan_apd.tif.clf -o print_2383_clf.tif
```

### Virtual negative (`--material virtual`)

Exposes a camera RAW (`portra400`, `portra160` or `ektar100`) onto a virtual negative and prints it (`-P srgb`, `clay`,
`large` or `srgb-g10`):

```bash
# Default Kodak Portra Endura print on Portra 400.
bin_out/neg_process --material virtual --film_stock portra400 -o print.tif photo.ARW

# One stop overexposed on film, printed on Kodak Vision 2383.
bin_out/neg_process --material virtual --film_stock portra400 --film_exposure 1 \
    --print kodak_2383 -o print_2383.tif photo.ARW

# Printed with enlarger yellow and magenta filters in the lamp.
bin_out/neg_process --material virtual --film_stock portra400 \
    --print kodak_portra_endura,filter_y=52.53,filter_m=51.57 -o print_filters.tif photo.ARW
```

### Adobe Camera Raw and Photoshop CC TIFFs

Converting the camera RAW directly is still preferred, but if you export a 16-bit RGB TIFF through Adobe Camera Raw,
Photoshop CC or Lightroom Classic (for example, to keep ACR's demosaic, chroma noise reduction or lens profile):

1. **Set White Balance to `Daylight`** (~5500 K, Tint 0) rather than `As Shot` or eyedropper/auto white balance on the
   orange rebate. Leaving `As Shot` on an orange-masked negative pushes ACR near 2800 K, which neutralises the orange
   mask and switches ACR from the camera's D65 matrix onto its tungsten matrix—shifting colours (especially greens in
   `--scene`) and triggering the uncalibrated white-light warning.
2. **Leave tone sliders at zero** (`Contrast`, `Highlights`, `Shadows`, `Whites`, `Blacks`, `Clarity`, `Dehaze` and
   parametric curves all `0`) and **do not invert the negative**.
3. **Keep the embedded ICC profile and XMP metadata** on export (16-bit ProPhoto RGB, Display P3, Adobe RGB or sRGB; do
   not strip metadata). When `crs:AlreadyApplied="True"` is present, `neg_process` automatically linearises baked-in
   `Adobe Standard` / `Adobe Color` base curves and monotonic `ToneCurvePV2012*` curves before conversion
   ([DESIGN.md](DESIGN.md#21-reading-the-scan)), so default exports work without building a custom linear camera
   profile. To minimise colour-twist differences relative to direct RAW, select **`Adobe Neutral`** (or a linear camera
   profile with a `Linear` tone curve).
4. **Keep the film border (rebate) visible** if you want `--roi auto` and automatic rebate film-base detection, then
   convert under `--light_source d65`:

```bash
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 6x6 \
    -P srgb -o out.tif acr_export.tif
```

## Options

Run `bin_out/neg_process --help` for the full list. Common options:

| Option | Meaning |
| :--- | :--- |
| `--film_stock`, `--light_source tri\|d65` | Built-in profile set or datasheet film stock (`--list_profiles`), `c41` (generic C-41 print fallback), or a spektrafilm colour-negative `.json` file (datasheet stocks, JSON files and `c41` are print emulation only). |
| `--light_source tri,<key>=<value>,...` | Adapt another RGB scanning light (`light=scanlight` or `light=coolscan`, or `r_nm=`, `g_nm=`, `b_nm=`, `r_width=`, `g_width=`, `b_width=`; [details](#adapting-another-rgb-light---light_source-tri)). |
| `--input_profile srgb\|srgb-g10\|rec2020\|rec2020-g10\|clay\|large\|<icc>` | Explicit input colour profile for an untagged RGB TIFF or JPEG under `--light_source d65` (required for untagged 16-bit RGB TIFFs under `d65`; refused if the file already has an embedded ICC profile). |
| `--material c41\|virtual` | `c41` (default) for a negative scan; `virtual` to expose a scene RAW onto a virtual negative ([examples](#virtual-negative---material-virtual)). |
| `--film_exposure <stops>` | With `--material virtual`: over- or underexpose the film (−5 to 5 stops). |
| `-p`, `--film_profile` | Path to a profile set JSON/directory, or a single ICC profile. |
| `-P srgb\|clay\|large\|srgb-g10\|<icc>` | Output picture colour space (printed on Kodak Portra Endura unless `--print` or `--scene` is given). |
| `-P statusm\|rp180\|apd` | Write negative density above film base as 16-bit TIFF or 10-bit DPX instead of a picture ([details](#density-output--p-statusm-rp180-apd)). |
| `--print <material>[,<key>=<value>...]` | Print material and settings (default `kodak_portra_endura`); `--print` alone lists all materials. |
| `--scene` | Output the scene directly through the IT8 profiles, with no print emulation. |
| `-o`, `--output` | Output file path (`<output>.json` is written beside it unless `--no-metadata`). |
| `--roi auto [h\|v]` or `--roi x y w h [rot [hflip [vflip]]]` | Frame crop: automatic or manual in sensor pixels. |
| `--film_format 35mm\|645\|6x6\|6x7\|6x9\|auto` | Film format for `--roi auto` (default `35mm`). |
| `--film_base auto\|scan\|<file>[:x,y,w,h]` | Film base: automatic, from the scan, or from an unexposed frame capture. |
| `--flat <file>` | Flat-field calibration: a RAW of the empty gate or a `.npz` ([details](#flat-field---flat)). |
| `--target N`, `-E`, `--gain_g`, `--gain_b` | With `--scene`: manually override bracket (0-based index `0`–`6` or target name), exposure or channel gains; unset values stay automatic. |
| `--brightness`, `--tint`, `--warmth` | Adjust exposure, green/magenta and blue/yellow balance after the search (reuses `<output>.json`). |
| `--fit_curves auto\|off\|on` | White-light curve fit (default `auto`: on for white light). |
| `--fit_clut auto\|on\|off` | Colour-table fit toward predicted colours (default `auto`: on for white light). |
| `--tone_stage auto\|off\|on\|highlights_first\|least_total` | Scene tone curve for contrast (with `--scene`). |
| `--skin lightness=<stops>,saturation=<x>,hue=<degrees>,portra[=<strength>],mask_out=<file>,mask_in=<file>` | Selective skin-tone adjustment and optional mask export/correction ([Skin adjustment](#skin-adjustment)). |
| `--rot`, `--hflip`, `--vflip` | Output orientation. |
| `-q`, `--quality` | Demosaic: −1 automatic (grain-aware on Sony RGB LED, else AHD 3), or a LibRaw quality (0 bilinear, 4 DCB, 12 AAHD). |
| `-r`, `-g`, `-b` | Rows of the 3×3 crosstalk correction matrix for single-shot `--light_source tri` ([details](#crosstalk-correction-matrix--r--g--b); default: profile set's matrix only on listed cameras, else identity). |
| `--dino <head>:<file>,...` | Custom models for the `intent`, `neutral`, `tone` or `skin` head. |
| `--dino_backend auto\|cpu\|gpu` | Execution backend for the vision model and search. |

## Licences

negicc is GPL-3.0 ([COPYING](COPYING)). The DINOv3 backbone built into `neg_process` is under the
[DINOv3 License](models/dinov3-small/LICENSE.md); other bundled data and code keep their own terms, listed in
[3rd_party/README.md](3rd_party/README.md) and [3rd_party/spektrafilm/README.md](3rd_party/spektrafilm/README.md).

Product names mentioned here are trademarks of their owners; negicc is not affiliated with or endorsed by them.

## Sample image credits

The following sample figures are derived from [discuss.pixls.us](https://discuss.pixls.us) Play Raw threads and are
shared under the same licence as their source RAW files:

- **Print filters (`samples/print_filters.jpg`):** negicc conversions of
  ["Beaver Moon, Whidbey Island, 2024"](https://discuss.pixls.us/t/63202) by RecktalBrown and
  ["Blue, I mean, black hour"](https://discuss.pixls.us/t/62353) by lphilpot —
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **White light (`samples/camera_scan_prints.jpg`):** negicc conversions of
  ["Negadoctor color negative"](https://discuss.pixls.us/t/43472) by jjbraun —
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Virtual negative (`samples/virtual_negative.jpg`, `samples/virtual_scenes.jpg`):** camera JPEGs and negicc
  conversions of ["Drama in Yosemite Valley"](https://discuss.pixls.us/t/63564) by LaurentFromSF,
  ["New York landmarks"](https://discuss.pixls.us/t/63470) by Dave_W,
  ["A Lone Flower in the Morning Dew"](https://discuss.pixls.us/t/61795) and
  ["Architectural Dissonance"](https://discuss.pixls.us/t/63305) by bazdesh, and
  ["Blue, I mean, black hour"](https://discuss.pixls.us/t/62353) by lphilpot —
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Skin adjustment (`samples/skin_hands.jpg`, `samples/skin_hands_corrected.jpg`):** negicc conversions and skin
  adjustments of ["Negative inversion challenge! Skin tones and greens"](https://discuss.pixls.us/t/59155) by DanielE —
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
