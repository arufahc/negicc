# negicc

`neg_process` turns a camera photo of a colour negative into a positive. Give it the RAW file and the film stock. It
chooses the exposure, colour balance and contrast itself and writes a 16-bit TIFF: the frame printed on Kodak Portra
Endura paper by default, another darkroom paper or motion-picture print film with `--print`, or the scene itself with
`--scene`.

![sample conversion](samples/sample.png)

Profiles are included for Kodak Portra 400, Portra 160 and Ektar 100, each for white light and for a narrow-band RGB
LED. They were made with a Sony A7R IV, a [Shoebox Photos BCS](https://www.shoeboxphotosbcs.com) RGB LED and a D65
white LED panel. Under white light, scans from other cameras and lamps work too. You can try it without building
anything at [negicc-web](https://negicc-web-dmin4o4cra-uc.a.run.app): upload a RAW, DNG, TIFF or JPEG.

## From negative to picture

![A colour negative as a camera recorded it, and its conversion by negicc](samples/negative_to_picture.jpg)

*Left: a Kodak Ektar 100 negative as a camera recorded it under a narrow-band light. Right: the picture negicc made from it.*

Give `neg_process` the RAW file and the film stock. It reads the film base from the scan and chooses the exposure, colour
balance and contrast automatically; with `--roi auto` it also finds the frame. Next to the picture it writes a small JSON
sidecar with everything it decided, so a conversion can be repeated or adjusted.

Every picture conversion—scene mode, datasheet print emulation and SP-3000 looks—runs each pixel once through the same
core structure after the shared scan front end (flat field, crosstalk removal or linear Rec.2020 decode, film-base
scaling, 3×3 input matrix and soft knee): **per-channel 1D tone-response curves (TRC)** followed by a **`45 × 45 × 45`
3D colour lookup table (cLUT)** into PCS XYZ and the output colour space. The difference between modes is how those
tables are obtained: **scene mode** uses TRCs (4096 entries) and a cLUT profiled directly from IT8 chart scans, whereas
**print emulation** and **SP-3000 looks** compute their TRCs (65536 float entries) and cLUT at runtime from the film's
grey balance, dye spectra and the chosen print material or look ([DESIGN.md](DESIGN.md#1-overview)).

## Scene mode and film profiles

`--scene` converts a negative directly through the film stock's measured IT8 ICC profiles (`portra400`, `portra160`,
`ektar100`, or a custom `-p` profile) with no print emulation—giving the most accurate colours and deeper shadow
separation, followed by a ratio-preserving highlight shoulder, white-light curve/colour-table fits (under
`--light_source d65`), and an automatic tone curve (`--tone_stage`).

- **How the ICC profiles were generated:** an IT8 target (264 colour patches + 24-step grey scale) was photographed on
  each stock across **7 exposure brackets** (−3 EV to +3 EV). Each frame was scanned with flat-field correction,
  crosstalk removal (RGB LED) or camera daylight WB and colour matrix to linear Rec.2020 (white light), and film-base
  normalisation, then fitted into an ICC v2 profile (`Target_1.icc`–`Target_7.icc`) with 1D grey-linearising input
  curves (retaining highlight headroom) and a `45 × 45 × 45` 3D colour table ([DESIGN.md](DESIGN.md#3-the-profiles)).
- **7 brackets (automatic or manual):** `neg_process` picks or blends the matching bracket automatically—anchoring
  `--scene` exposure to the default print's search and solving colour balance there—or you can override the bracket
  manually with `--target` (0-based index `0`–`6` or target name, e.g. `"Target 4"`) along with optional `-E`,
  `--gain_g`, `--gain_b` and `--tone_stage off`.
- **Measured grey balance for print emulation:** the 24 grey steps across all 7 brackets (168 neutral patches) also fit
  a measured grey-balance curve (plus per-bracket mid-grey and contrast tilt) stored in `bundle.json`, which print
  emulation uses to keep greys neutral across exposure without crossover (unprofiled datasheet stocks and `c41`
  synthesise grey-balance curves from datasheet models instead;
  [DESIGN.md](DESIGN.md#52-density-grey-balance-and-tilt)).
- **TriLED wavelength adaptation and crosstalk:** the built-in RGB LED profiles assume LEDs at **634, 518 and 462 nm**
  and a Sony A7R IV. For another RGB LED light, pass its preset or peak wavelengths/FWHM widths with
  [`--light_source tri,...`](#another-rgb-light---light_source-tri) (`light=scanlight` or `r_nm`/`g_nm`/`b_nm`,
  `r_width`/`g_width`/`b_width`) to adapt scan densities via the stock's dye spectra. For a single-shot capture with
  another camera or light, also supply its 3×3
  [crosstalk correction matrix](#setting-the-crosstalk-correction-matrix--r--g--b) (the inverse of bare-light
  single-LED captures) via `-r`, `-g`, `-b`; three separate R, G and B captures need no crosstalk matrix.

```sh
# Scene mode: automatic, and with manual bracket, exposure and gains.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --scene -P srgb -o scene.tif scan.RAW
bin_out/neg_process --film_stock portra400 --light_source tri --scene --target 4 -E 1.15 --gain_g 0.98 --gain_b 1.04 --tone_stage off -P srgb -o scene.tif scan.ARW

# TriLED with another RGB light (wavelength adaptation) and custom crosstalk matrix.
bin_out/neg_process --film_stock portra400 --light_source tri,r_nm=660,g_nm=530,b_nm=455 --film_base base.ARW \
    -r 1.0143 -0.0823 -0.0266 -g -0.1861 1.1618 -0.5193 -b 0.0349 -0.3236 1.1457 -P srgb -o out.tif scan.ARW
```

## Print emulation

![Flower fields printed on Kodak Portra Endura paper and on Kodak Vision 2383 print film](samples/print_materials.jpg)

*Flower fields on Kodak Portra Endura paper (left) and on Kodak Vision 2383 print film (right).*

Picture outputs render the frame as a print on Kodak Portra Endura paper (`kodak_portra_endura`) by default, or on any
material named with `--print <material>`. Thirteen datasheet print materials are built in: six darkroom papers and two
print films (Kodak Vision 2383 and 2393) from [spektrafilm](https://github.com/andreavolpato/spektrafilm), plus five
print films (Agfa Print CP30 and Fujifilm Eterna-CP 3513DI, 3514DI, 3521XD, 3523XD) from
[Negs](https://github.com/noahhaasis/negs), alongside two SP-3000 looks. Run `--print` alone to list them and their
settings. The datasheet materials are modelled from datasheets rather than compared against physical prints.

Use `--scene` to write the scene directly through the film's profiles, with no print emulation.

```sh
bin_out/neg_process --film_stock portra400 --light_source tri -P srgb --film_base base.ARW -o print.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --print kodak_2383 -P srgb --film_base base.ARW -o print.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --scene -P srgb --film_base base.ARW -o scene.tif scan.ARW
```

Papers and print films accept optional settings via `--print <material>,<key>=<value>,...`:

- `pre_flash` (0 to 0.1, default 0): uniform pre-exposure that softens highlights.
- `filter_y`, `filter_m`, `filter_c` (0 to 170, default 0): enlarger yellow, magenta and cyan filter values (Kodak CC
  units). They subtly increase colour saturation without shifting overall colour balance. On Kodak Portra Endura,
  spektrafilm's pairs are `filter_y=52.53,filter_m=51.57` (Portra 400), `53.21,59.97` (Portra 160), and `60.74,74.44`
  (Ektar 100).

```sh
bin_out/neg_process --film_stock portra400 --light_source tri --print kodak_portra_endura,filter_y=52.53,filter_m=51.57 -P srgb --film_base base.ARW -o print.tif scan.ARW
```

![Two photographs printed from a virtual Portra 400 negative with a bare lamp and with the enlarger's filters](samples/print_filters.jpg)

*Each pair: the bare lamp, then `filter_y=52.53,filter_m=51.57`. Two photographs on a virtual Portra 400 negative
([below](#a-photograph-on-a-virtual-negative)), printed on Kodak Portra Endura.*

The RAW files are from the discuss.pixls.us Play Raw threads
["Beaver Moon, Whidbey Island, 2024"](https://discuss.pixls.us/t/63202) by the forum user RecktalBrown and
["Blue, I mean, black hour"](https://discuss.pixls.us/t/62353) by lphilpot, both licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The strip is negicc's conversion of those files,
shared under the same licence (CC BY-SA 4.0).

For grading, `-P statusm`, `-P rp180` (e.g. 10-bit Cineon `.dpx`) or `-P apd` (e.g. 16-bit ADX16 `.tif`) writes the
negative's raw density above film base instead ([Density output](#density-output--p-statusm-rp180-apd)). Adding
`--print` writes a companion `.clf` file that applies the print in any OpenColorIO-capable tool:

```sh
bin_out/neg_process --film_stock portra400 --light_source tri -P apd --print kodak_2383 --film_base base.ARW -o scan.tif scan.ARW
oiiotool scan.tif --ociofiletransform scan.tif.clf -o print.tif
```

### `--print` or `--scene`

**`--print`** (the default, on Kodak Portra Endura) emulates a printing material. Highlights roll off gently, while deep
shadows compress toward the paper's black.

**`--scene`** renders the scene directly through the film's colorimetric profile. It gives the most accurate colours and
keeps more separation in deep shadows, with less highlight roll-off.

**Scanning-light caveat.** Both `--print` and `--scene` rely on the film's measured profile, so accurate colour without
colour crossover (e.g. green shadows and magenta highlights) assumes one of the following:

- **Matching RGB LED light:** your narrow-band RGB light matches the profiling light's spectrum — **634 nm (18 nm FWHM),
  518 nm (31 nm FWHM) and 462 nm (22 nm FWHM)** — with the matching camera or its crosstalk matrix.
- **Your own RGB LED light:** pass your scanning light's spectrum with
  [`--light_source tri,...`](#another-rgb-light---light_source-tri) (`light=` or `r_nm`/`g_nm`/`b_nm` and
  `r_width`/`g_width`/`b_width`) **and** supply the
  [crosstalk correction matrix](#setting-the-crosstalk-correction-matrix--r--g--b) (`-r`, `-g`, `-b`) for your camera +
  light combination (three separate R, G and B captures need no crosstalk matrix).
- **White light (`--light_source d65`):** works with any camera and white lamp; `--fit_curves` and `--fit_clut` (both on
  by default) compensate for lamp and camera differences.

| Choose `--print` when | Choose `--scene` when |
| :--- | :--- |
| you want the look of a photographic print | you want the most accurate colours |
| the picture has bright skies, lights or snow | the picture depends on detail in deep shadow |
| you want another paper, a print film or an SP-3000 look | you want to edit the picture further, or set the exposure and gains yourself |

```sh
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto -P srgb -o print.tif scan.RAW
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --scene -P srgb -o scene.tif scan.RAW
```

## The SP-3000 looks

![A frame through the two looks that mimic the SP-3000 look, plain and with settings](samples/sp3000_looks.jpg)

*Left to right: `sp3000_nega_standard`; `sp3000_nega_soft`; `sp3000_nega_standard,saturation=4,vividness=20`;
`sp3000_nega_soft,saturation=4,vividness=20`.*

Two print materials mimic the SP-3000 look: `sp3000_nega_standard` and `sp3000_nega_soft`. Each accepts:

- `saturation` (−9 to 9, default 0): strengthens or weakens colour while keeping greys neutral.
- `vividness` (−50 to 50, default 0): moves colours toward or away from a more vivid rendering.
- `pre_flash` (0 to 0.1, default 0): uniform pre-exposure that softens highlights.

```sh
bin_out/neg_process --film_stock portra400 --light_source tri --print sp3000_nega_standard -P srgb -o look.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --print sp3000_nega_soft,saturation=4,vividness=20 -P srgb -o look.tif scan.ARW
```

## White light

![A colour negative scanned with a camera under white light, as the scene and through four prints](samples/camera_scan_prints.jpg)

*Left to right: the scene; Kodak Portra Endura; Kodak Vision 2383; `sp3000_nega_standard`; `sp3000_nega_soft`.*

A colour negative scanned with a camera under white light, shown as the scene and through four prints.

The negative scan is by the forum user jjbraun, from the discuss.pixls.us Play Raw thread
["Negadoctor color negative"](https://discuss.pixls.us/t/43472), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The strip is negicc's conversion of that file, shared
under the same licence (CC BY-SA 4.0).

## A photograph on a virtual negative

![A photograph as its camera rendered it, and printed by negicc from three virtual negatives and on two print materials](samples/virtual_negative.jpg)

*Left to right: the camera's own JPEG; Portra 400, Portra 160 and Ektar 100, each printed on Kodak Portra Endura;
Portra 400 printed on Kodak Vision 2383.*

With `--material virtual`, a camera RAW of a real scene is exposed onto a virtual negative of the chosen film stock and
printed through the same print pipeline as a film scan.

![Four photographs as their cameras rendered them, and each printed by negicc from a virtual Portra 400 negative](samples/virtual_scenes.jpg)

*Top: the cameras' own JPEGs. Bottom: the same RAWs on Portra 400, printed on Kodak Portra Endura.*

See the [CLI examples below](#a-photograph-on-a-virtual-negative---material-virtual).

The RAW files are from discuss.pixls.us Play Raw threads, each licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/):
["Drama in Yosemite Valley"](https://discuss.pixls.us/t/63564) by the forum user LaurentFromSF,
["New York landmarks"](https://discuss.pixls.us/t/63470) by Dave_W,
["A Lone Flower in the Morning Dew"](https://discuss.pixls.us/t/61795) and
["Architectural Dissonance"](https://discuss.pixls.us/t/63305) by bazdesh, and
["Blue, I mean, black hour"](https://discuss.pixls.us/t/62353) by lphilpot. The figures hold the cameras' own JPEGs
from those files and negicc's conversions of them, shared under the same licence (CC BY-SA 4.0).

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

All dependencies — LibRaw, Little-CMS 2, zlib, libtiff, libjpeg-turbo and ONNX Runtime — are built from `3rd_party/`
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

## Use

```bash
bin_out/neg_process --list_profiles

# White light, 35mm, any camera. The frame is found automatically; output is a Kodak Portra Endura print.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm -P srgb -o out.tif scan.RAW

# Narrow-band RGB LED, with an unexposed film base capture and a flat field.
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW --flat flat.ARW -P srgb -o out.tif scan.ARW

# Sony 4-shot pixel shift: pass all four RAWs.
bin_out/neg_process --film_stock ektar100 --light_source tri -P srgb -o out.tif ps1.ARW ps2.ARW ps3.ARW ps4.ARW

# Scene output, with no print emulation.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --scene -P srgb -o scene.tif scan.RAW

# Manual scene bracket, exposure and gains; --tone_stage off skips the automatic tone curve.
bin_out/neg_process --film_stock portra400 --light_source tri --scene --target 4 -E 1.15 --gain_g 0.98 --gain_b 1.04 --tone_stage off -P srgb -o out.tif scan.ARW
```

Next to `out.tif`, `neg_process` writes `out.tif.json` with the chosen settings and the command to reproduce them;
re-running with `--tint`, `--warmth` or `--brightness` adjusts the result without repeating the search. Wide-gamut
output spaces `-P clay` (ClayRGB, D65) and `-P large` (LargeRGB / ROMM RGB, D50) embed matching V2 ICC profiles for
colour-managed editors.

Under white light the lamp's colour is removed via the film base in the scan, so your lamp does not need to match the
profiling panel. Under a narrow-band RGB LED, a single RAW, a pixel-shift set, or three separate R, G and B frames
(which default to the identity crosstalk matrix) all work.

## Options

Run `bin_out/neg_process --help` for the full list. Common options:

| Option | Meaning |
| :--- | :--- |
| `--film_stock`, `--light_source tri\|d65` | Built-in profile set or datasheet film stock (`--list_profiles`), `c41` (generic C-41 print fallback), or a spektrafilm colour-negative `.json` file (datasheet stocks, JSON files, and `c41` are print emulation only). |
| `--material c41\|virtual` | `c41` (default) for a negative scan; `virtual` to expose a scene RAW onto a virtual negative ([below](#a-photograph-on-a-virtual-negative---material-virtual)). |
| `--film_exposure <stops>` | With `--material virtual`: over- or underexpose the film (−5 to 5 stops). |
| `--light_source tri,<key>=<value>,...` | Specify another RGB scanning light (`light=scanlight`, or `r_nm=`, `g_nm=`, `b_nm=`, `r_width=`, `g_width=`, `b_width=`; [below](#another-rgb-light---light_source-tri)). |
| `-p`, `--film_profile` | Path to a profile set JSON/directory, or a single ICC profile. |
| `-P srgb\|clay\|large\|srgb-g10\|<icc>` | Output picture colour space (printed on Kodak Portra Endura unless `--print` or `--scene` is given). |
| `-P statusm\|rp180\|apd` | Write negative density above film base as 16-bit TIFF or 10-bit DPX instead of a picture ([below](#density-output--p-statusm-rp180-apd)). |
| `--print <material>[,<key>=<value>...]` | Print material and settings (default `kodak_portra_endura`); `--print` alone lists all materials. |
| `--scene` | Output the scene directly, with no print emulation. |
| `-o`, `--output` | Output file path (`<output>.json` is written beside it unless `--no-metadata`). |
| `--roi auto [h\|v]` or `--roi x y w h [rot [hflip [vflip]]]` | Frame crop: automatic or manual in sensor pixels. |
| `--film_format 35mm\|645\|6x6\|6x7\|6x9\|auto` | Film format for `--roi auto` (default `35mm`). |
| `--film_base auto\|scan\|<file>[:x,y,w,h]` | Film base: automatic, from the scan, or from an unexposed frame capture. |
| `--flat <file>` | Flat-field calibration: a RAW of the empty gate or a `.npz` ([Flat field](#flat-field)). |
| `--target N`, `-E`, `--gain_g`, `--gain_b` | With `--scene`: manually override bracket (0-based index `0`–`6` or target name), exposure or channel gains; unset values stay automatic. |
| `--brightness`, `--tint`, `--warmth` | Adjust exposure, green/magenta and blue/yellow balance after the search. |
| `--fit_curves auto\|off\|on` | White-light curve fit (default `auto`: on for white light). |
| `--fit_clut auto\|on\|off` | Colour-table fit toward predicted colours (default `auto`: on for white light). |
| `--tone_stage auto\|off\|on\|highlights_first\|least_total` | Scene tone curve for contrast (with `--scene`). |
| `--skin lightness=<stops>,saturation=<x>,hue=<degrees>,portra[=<strength>],mask_out=<file>,mask_in=<file>` | Selective skin-tone adjustment and optional mask export/correction. |
| `--rot`, `--hflip`, `--vflip` | Output orientation. |
| `-q`, `--quality` | Demosaic: −1 automatic (grain-aware on Sony RGB LED, else AHD 3), or a LibRaw quality (0 bilinear, 4 DCB, 12 AAHD). |
| `-r`, `-g`, `-b` | Rows of the 3×3 crosstalk correction matrix for single-shot `--light_source tri` ([below](#setting-the-crosstalk-correction-matrix--r--g--b); default: profile set's matrix). |
| `--dino <head>:<file>,...` | Custom models for the `intent`, `neutral`, `tone` or `skin` head. |
| `--dino_backend auto\|cpu\|gpu` | Execution backend for the vision model and search. |

### Flat field

`--flat` corrects light and lens unevenness across the frame in sensor coordinates (single RAW or pixel shift). Pass either:

- **A RAW of the empty gate** taken with the same camera, lens, light and sensor size (no film in the carrier; expose
  the brightest channel near two thirds of white, slower than 1/60 s to average out LED flicker). Clipped, dark,
  closed-gate or textured (non-empty-gate) frames are refused; see [DESIGN.md](DESIGN.md) for the measurement method.
  Measurements are recorded in `used.flat_field.measured`.
- **A `.npz` flat field** containing `gain.npy` (float32 `[grid_h, grid_w, 3]`, normalised to 1 at the centre) and
  `info.npy` (JSON with `block`, `shape: [half_h, half_w]` and optional `id`):

  ```python
  np.savez_compressed("flat.npz", gain=gain.astype(np.float32),
                      info=json.dumps({"block": 32, "shape": [half_h, half_w], "id": "flat_20261219"}))
  ```

## How it works

The three dye layers of a colour negative do not respond to light in step with each other, so simply inverting and
stretching a scan leaves exposure-dependent colour casts. negicc combines the 7-bracket IT8 profiles and measured grey
balance ([above](#scene-mode-and-film-profiles)) with Meta's DINOv3 vision model—which predicts scene colours, neutral
surfaces and tones—so the search can choose the right bracket, exposure and colour balance automatically. See
[DESIGN.md](DESIGN.md) for the full pipeline, measurements and limitations.

## Command-line usage

With `-P srgb` (or another picture output) and no `--print`, each example writes a Kodak Portra Endura print; add
`--scene` for the scene picture.

### Tri-colour LED array (`--light_source tri`)

```bash
# Single RAW under a narrow-band RGB LED array, with auto crop, film base capture and flat field.
bin_out/neg_process --film_stock portra400 --light_source tri --roi auto --film_format 35mm \
    --film_base base.ARW --flat flat.npz -P srgb -o out.tif scan.ARW

# Three separate captures, one under each LED (red, green, blue); crosstalk defaults to identity.
bin_out/neg_process --film_stock portra400 --light_source tri --roi auto --film_format 35mm \
    -P srgb -o out.tif red.ARW green.ARW blue.ARW

# Sony A7R IV 4-shot pixel shift under a tri-colour LED array.
bin_out/neg_process --film_stock ektar100 --light_source tri --film_base base.ARW --flat flat.npz \
    -P srgb -o out.tif ps1.ARW ps2.ARW ps3.ARW ps4.ARW
```

### Another RGB light (`--light_source tri,...`)

The built-in TriLED profiles were made under LEDs peaking at **634 nm (18 nm FWHM), 518 nm (31 nm FWHM) and 462 nm
(22 nm FWHM)**. Scanning under LEDs with different wavelengths changes how much density each dye reads, causing colour
crossover that exposure or white balance cannot fix. Pass your light's wavelengths and widths after `--light_source tri,`
so scan densities are adapted to the profiling light via the stock's dye spectra before conversion
([DESIGN.md](DESIGN.md#26-adapting-another-rgb-light---light_source-tri)):

```bash
# Three captures, one per LED, under a scanlight (665, 525 and 450 nm).
bin_out/neg_process --film_stock portra400 --light_source tri,light=scanlight --roi auto --film_format 35mm \
    -P srgb -o out.tif red.RAF green.RAF blue.RAF

# Custom LED peak wavelengths and FWHM widths in nm.
bin_out/neg_process --film_stock portra400 --light_source tri,r_nm=660,g_nm=530,b_nm=455,r_width=20,g_width=30,b_width=20 \
    --roi auto --film_format 35mm -P srgb -o out.tif red.RAF green.RAF blue.RAF

# Only the red LED differs from the profile set's.
bin_out/neg_process --film_stock portra400 --light_source tri,r_nm=660 -P srgb -o out.tif scan.tif
```

| Key | Sets |
|---|---|
| `light` | Built-in preset: `scanlight` (665, 525, 450 nm). |
| `r_nm`, `g_nm`, `b_nm` | LED peak wavelength in nm (400 to 720). |
| `r_width`, `g_width`, `b_width` | LED FWHM width in nm (2 to 120). |

Unspecified keys fall back to the named preset, or to the profile set's own LEDs. Wavelength adaptation does not
transform sensor crosstalk: three separate R/G/B captures need no crosstalk matrix, while a single-shot capture needs
`-r`, `-g` and `-b` measured for your camera under your light.

### Setting the crosstalk correction matrix (`-r`, `-g`, `-b`)

In a single-shot RGB LED capture, each sensor channel sees leakage from the other two LEDs. The crosstalk correction
matrix is the inverse of the 3×3 matrix formed by capturing the bare light one LED at a time (three separate R/G/B
frame captures have no inter-LED crosstalk and default to identity).

Pass the three rows of the invertible 3×3 matrix with `-r`, `-g` and `-b` under `--light_source tri` (not allowed under
`--light_source d65`), keeping row scale close to the profile set's matrix so the bracket exposure window stays aligned
([DESIGN.md](DESIGN.md#24-crosstalk-correction)). Combine with `--light_source tri,...` when both camera and LED
wavelengths differ from the profiling setup:

```bash
# Custom crosstalk matrix for your camera under the profiling light.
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

### A photograph on a virtual negative (`--material virtual`)

```bash
# A camera RAW of a scene, exposed on Portra 400 and printed on Kodak Portra Endura (the default print).
bin_out/neg_process --material virtual --film_stock portra400 -o print.tif photo.ARW

# The film one stop over, printed on Kodak Vision 2383.
bin_out/neg_process --material virtual --film_stock portra400 --film_exposure 1 \
    --print kodak_2383 -o print_2383.tif photo.ARW

# Printed with an enlarger's yellow and magenta filters in the lamp.
bin_out/neg_process --material virtual --film_stock portra400 \
    --print kodak_portra_endura,filter_y=52.53,filter_m=51.57 -o print_filters.tif photo.ARW
```

Exposes a camera RAW (`portra400`, `portra160` or `ektar100`) onto a virtual negative matched to the camera's exposure
and prints it through the standard print pipeline (`-P srgb`, `clay`, `large` or `srgb-g10`). Grain, halation and glare
are not modelled ([DESIGN.md](DESIGN.md#7-the-virtual-negative)).

### Print emulation (`--print`)

```bash
# List all built-in print materials and their settings.
bin_out/neg_process --print

# Darkroom paper (Kodak Portra Endura, the default print, named), plain and with pre-flash.
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print kodak_portra_endura -P srgb -o print.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print kodak_portra_endura,pre_flash=0.02 -P srgb -o print_flash.tif scan.ARW

# The same paper with an enlarger's yellow and magenta filters in the lamp (spektrafilm's values for Portra 400).
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print kodak_portra_endura,filter_y=52.53,filter_m=51.57 -P srgb -o print_filters.tif scan.ARW

# Motion-picture print film (Kodak Vision 2383).
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print kodak_2383 -P srgb -o print_2383.tif scan.ARW

# Built-in SP-3000 look with saturation (-9..9) and vividness (-50..50).
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print sp3000_nega_soft,saturation=4,vividness=20 -P srgb -o sp3000.tif scan.ARW

# Print a built-in datasheet film stock, an external spektrafilm colour-negative JSON file, or the generic C-41 fallback.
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

### White light (`--light_source d65`) print emulation with tint and warmth

`--tint` shifts green/magenta (`a*`), `--warmth` shifts blue/yellow (`b*`), and `--brightness` shifts exposure in stops.
Re-running with the same `-o` path reuses `<output>.json` so adjustments skip the search:

```bash
# Initial white-light print on Kodak Portra Endura (any camera; frame found automatically).
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    --print kodak_portra_endura -P srgb -o print.tif scan.RAW

# Adjust tint, warmth and brightness on the same print (reuses print.tif.json).
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    --print kodak_portra_endura --tint -2 --warmth 3 --brightness 0.25 -P srgb -o print.tif scan.RAW

# White-light SP-3000 look with tint and warmth adjustment.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    --print sp3000_nega_standard --tint 1.5 --warmth -2 -P srgb -o look.tif scan.RAW
```

### Skin (`--skin`)

`--skin` detects skin in the finished picture and adjusts only those pixels: `lightness` in stops, `saturation`
(e.g. `0.15` for +15 %), `hue` in degrees (positive toward yellow, negative toward pink), and `portra` (`0` to `1`),
which moves skin hue and saturation toward Portra 400 lab scans without changing lightness. Works on both prints and
scene outputs (`-P srgb`, `clay`, `large`, `srgb-g10`); pictures without skin are left unchanged.

![A white-light scan of two hands as a print, its skin mask, and the print with the skin adjusted](samples/skin_hands.jpg)

*A white-light camera scan converted with `--film_stock portra400 --light_source d65`: the print, the skin mask from
`mask_out`, and the print with `--skin lightness=0.8,portra=0.5`. Picture: DanielE on discuss.pixls.us ("Negative
inversion challenge! Skin tones and greens"), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/);
converted and adjusted here, and this figure is under the same licence.*

To inspect or refine the mask, pass `mask_out=<file>` (`.tif` or `.jpg`) to write a green overlay, paint green over
missed skin and red over false positives in any editor, and pass the edited file back with `mask_in=<file>` (see
[DESIGN.md](DESIGN.md) for details).

![The hands' overlay with green paint, the corrected mask, and the print adjusted through it](samples/skin_hands_corrected.jpg)

*The overlay with green paint over missed areas, the resulting mask from `mask_in`, and the adjusted print. Same picture
and licence as above.*

```bash
# Skin 0.8 stop lighter and half way to Portra's skin colour; also write the mask overlay to check it.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    -P srgb --skin lightness=0.8,portra=0.5,mask_out=mask.jpg -o print.tif scan.RAW

# The same with the overlay corrected by hand (painted.jpg: mask.jpg with green and red paint on it).
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    -P srgb --skin lightness=0.8,portra=0.5,mask_in=painted.jpg,mask_out=mask.jpg -o print.tif scan.RAW

# Skin lightness, saturation and hue by hand, on the same print (reuses print.tif.json).
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm \
    -P srgb --skin lightness=1,saturation=0.15,hue=3 -o print.tif scan.RAW
```

## Licences

negicc is GPL-3.0 ([COPYING](COPYING)). The DINOv3 backbone built into `neg_process` is under the
[DINOv3 License](models/dinov3-small/LICENSE.md); other bundled data and code keep their own terms, listed in
[3rd_party/README.md](3rd_party/README.md) and [3rd_party/spektrafilm/README.md](3rd_party/spektrafilm/README.md).

Product names mentioned here are trademarks of their owners; negicc is not affiliated with or endorsed by them.
