# negicc

`neg_process` turns a camera photo of a colour negative into a positive. Give it the RAW file and the film stock. It
chooses the exposure, colour balance and contrast itself and writes a 16-bit TIFF: the frame printed on Kodak Portra
Endura paper unless you choose another darkroom paper or a motion-picture print film, or the scene itself with
`--scene`.

![sample conversion](samples/sample.png)

Profiles are included for Kodak Portra 400, Portra 160 and Ektar 100, each for white light and for a narrow-band RGB
LED. They were made with a Sony A7R IV, a [Shoebox Photos BCS](https://www.shoeboxphotosbcs.com) RGB LED and a D65
white LED panel. Under white light, scans from other cameras and lamps work too. You can try it
without building anything at [negicc-web](https://negicc-web-dmin4o4cra-uc.a.run.app): upload a RAW, DNG, TIFF or
JPEG.

## From negative to picture

![A colour negative as a camera recorded it, and its conversion by negicc](samples/negative_to_picture.jpg)

*Left: a Kodak Ektar 100 negative as a camera recorded it under a narrow-band light. Right: the picture negicc made from it.*

You give `neg_process` the RAW file and the film stock. It reads the film base from the scan and chooses the exposure,
the colour balance and the contrast on its own; with `--roi auto` it also finds the frame. Next to the picture it writes
a small JSON file with everything it decided, so a conversion can be repeated or adjusted.

## Print emulation

![Flower fields printed on Kodak Portra Endura paper and on Kodak Vision 2383 print film](samples/print_materials.jpg)

*Flower fields on Kodak Portra Endura paper (left) and on Kodak Vision 2383 print film (right).*

A picture output renders the frame as if the negative were printed: on Kodak Portra Endura paper
(`kodak_portra_endura`) by default, or on the material `--print <material>` names. Eight materials from
[spektrafilm](https://github.com/andreavolpato/spektrafilm) are built in: six papers, such as Kodak Portra Endura, and
two print films, Kodak Vision 2383 and 2393. `--print` alone lists them. The print finds its own printing exposure and
colour balance and keeps the material's tone curve. On white light it also fits its own green and blue curves
(`--fit_curves`) and moves its colours toward those the vision model predicts for the frame (`--fit_clut`), as the
scene does. The materials are models built from datasheets and have not been
compared with real prints. `--scene` writes the scene instead, through the film's own profiles, with no print. Unless
you set its values, its exposure is the one the print's search finds on the same frame, and the scene's own search
finds its colour balance there.

```sh
bin_out/neg_process --film_stock portra400 --light_source tri -P srgb --film_base base.ARW -o print.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --print kodak_2383 -P srgb --film_base base.ARW -o print.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --scene -P srgb --film_base base.ARW -o scene.tif scan.ARW
```

The papers and print films take settings in the `--print` value, as `--print <material>,<key>=<value>,...`:

- `pre_flash` (0 to 0.1, default 0) is a uniform exposure before the picture, which softens the highlights.
- `filter_y`, `filter_m` and `filter_c` (0 to 170, default 0) are an enlarger's yellow, magenta and cyan filters in the
  printer lamp, in Kodak CC units. At 0 the lamp is bare. The filters change which wavelengths each layer of the
  paper reads through the film, so how the film's dyes mix in the print: with them, saturated colours print more
  saturated. They do not shift the print's colour balance, which the print still finds itself. spektrafilm's own
  values on Kodak Portra Endura are yellow 52.53 and magenta 51.57 for Portra 400, 53.21 and 59.97 for Portra 160,
  and 60.74 and 74.44 for Ektar 100 (its `neutral_print_filters.json` holds the other pairs).

```sh
bin_out/neg_process --film_stock portra400 --light_source tri --print kodak_portra_endura,filter_y=52.53,filter_m=51.57 -P srgb --film_base base.ARW -o print.tif scan.ARW
```

![Two photographs printed from a virtual Portra 400 negative with a bare lamp and with the enlarger's filters](samples/print_filters.jpg)

*Each pair: the bare lamp, then `filter_y=52.53,filter_m=51.57`. Two photographs on a virtual Portra 400 negative
([above](#a-photograph-on-a-virtual-negative)), printed on Kodak Portra Endura.*

The filters' effect is small: over twelve photographs the filtered print differs from the bare one by a mean ΔE2000
of 0.8. In the first frame here the pixels with a channel at 0 rise from 0.2 % to 1.9 % with the filters: the red
channel, in the saturated blue of the water and the sky above it. In the second they stay under 0.1 %. Neither has a
pixel at white.

The RAW files are from the discuss.pixls.us Play Raw threads
["Beaver Moon, Whidbey Island, 2024"](https://discuss.pixls.us/t/63202) by the forum user RecktalBrown and
["Blue, I mean, black hour"](https://discuss.pixls.us/t/62353) by lphilpot, both licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The strip is negicc's conversion of those files,
shared under the same licence (CC BY-SA 4.0).

A profile that cannot print (a single ICC profile given with `-p`, or a profile set without the film's grey balance
curves) writes the scene, with a warning; `--scene` makes that the stated choice.

For grading, `-P apd` (16-bit ADX16 TIFF) or `-P rp180 -o scan.dpx` (10-bit Cineon DPX) writes the negative's density
instead. A density output has no default print: with `--print` a CLF beside it renders that print in any program that
reads CLF through OpenColorIO:

```sh
bin_out/neg_process --film_stock portra400 --light_source tri -P apd --print kodak_2383 --film_base base.ARW -o scan.tif scan.ARW
oiiotool scan.tif --ociofiletransform scan.tif.clf -o print.tif
```

### `--print` or `--scene`

**`--print`** (the default, on Kodak Portra Endura) emulates a printing material. The paper's curve rolls highlights off
gradually, so bright skies and lights keep a soft gradation. The price is in the deep shadows: the paper's black
squeezes them together, so dark detail can merge.

**`--scene`** is the more colour-accurate picture: it shows the colours the film's colorimetric profile measured on a
chart. It keeps deep shadows further apart, but it has no strong highlight roll-off, so bright skies and lights can look
harder.

**Colour casts and crossover.** The profile was measured under one scanning light. If your light has a different
spectrum, the picture can have a colour cast (the whole picture leans to one colour) and a colour crossover (the cast
changes with brightness, for example green shadows and magenta highlights). This affects the scene directly, and also the
print, which starts from the same film measurements. The search balances out an even cast, but not a crossover. On white
light, `--fit_curves` reduces a crossover and `--fit_clut` what is left in single colours; both are on by default.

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

Two print materials mimic the SP-3000 look: `sp3000_nega_standard` and `sp3000_nega_soft`. Each takes three settings in
the `--print` value:

- `saturation` (−9 to 9, default 0) strengthens or weakens the colour, keeping greys grey.
- `vividness` (−50 to 50, default 0) moves the look's colours towards a more vivid rendering, or away from it.
- `pre_flash` (0 to 0.1, default 0) is a uniform exposure before the picture, which softens the highlights.

On white light a look, like a paper, fits its own green and blue curves and moves its colours toward the predicted
ones by default; `--fit_curves off --fit_clut off` prints the look alone.

```sh
bin_out/neg_process --film_stock portra400 --light_source tri --print sp3000_nega_standard -P srgb -o look.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --print sp3000_nega_soft,saturation=4,vividness=20 -P srgb -o look.tif scan.ARW
```

## White light

![A colour negative scanned with a camera under white light, as the scene and through four prints](samples/camera_scan_prints.jpg)

*Left to right: the scene; Kodak Portra Endura; Kodak Vision 2383; `sp3000_nega_standard`; `sp3000_nega_soft`.*

This is negicc's conversion of a colour negative scanned with a camera under white light, shown as the scene and
through each print. The last two are the print materials that mimic the SP-3000 look.

The negative scan is by the forum user jjbraun, from the discuss.pixls.us Play Raw thread
["Negadoctor color negative"](https://discuss.pixls.us/t/43472), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The strip is negicc's conversion of that file, shared
under the same licence (CC BY-SA 4.0).

## A photograph on a virtual negative

![A photograph as its camera rendered it, and printed by negicc from three virtual negatives and on two print materials](samples/virtual_negative.jpg)

*Left to right: the camera's own JPEG; Portra 400, Portra 160 and Ektar 100, each printed on Kodak Portra Endura;
Portra 400 printed on Kodak Vision 2383.*

With `--material virtual` a photograph of a scene (one camera RAW) is exposed on a film stock as a virtual negative and
printed as a scan of that film would be. The first panel is the picture the camera itself made, taken from inside the
RAW: it shows the scene and is not negicc's work. The other four are negicc's prints of the same RAW, each the plain
run for its film and print with no other setting. In the Vision 2383 print 4.2 % of the pixels have a channel at 0 and
in the Ektar 100 print 1.7 %: the blue channel, in the saturated yellow-green of the grass and the trees. In the other
two under 0.1 % do. None has a pixel at white.

![Four photographs as their cameras rendered them, and each printed by negicc from a virtual Portra 400 negative](samples/virtual_scenes.jpg)

*Top: the cameras' own JPEGs. Bottom: the same RAWs on Portra 400, printed on Kodak Portra Endura.*

Four more scenes through the default run, `--material virtual --film_stock portra400`. Each has under 0.1 % of its
pixels with a channel at 0 and none at white. The commands are
[below](#a-photograph-on-a-virtual-negative---material-virtual).

The RAW files are from discuss.pixls.us Play Raw threads, each licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/):
["Drama in Yosemite Valley"](https://discuss.pixls.us/t/63564) by the forum user LaurentFromSF,
["New York landmarks"](https://discuss.pixls.us/t/63470) by Dave_W,
["A Lone Flower in the Morning Dew"](https://discuss.pixls.us/t/61795) and
["Architectural Dissonance"](https://discuss.pixls.us/t/63305) by bazdesh, and
["Blue, I mean, black hour"](https://discuss.pixls.us/t/62353) by lphilpot. The figures hold the cameras' own JPEGs
from those files and negicc's conversions of them, shared under the same licence (CC BY-SA 4.0).

## Download

Each [release](https://github.com/arufahc/negicc/releases) carries two archives, each with its `.sha256` checksum.
`latest` is built from `master`.

- `neg_process-linux-x86_64.tar.gz`: Linux on x86_64 with glibc 2.38 or later (Ubuntu 24.04 or later).
- `neg_process-macos-arm64.tar.gz`: macOS 15 or later on Apple Silicon. ONNX Runtime's library
  (`libonnxruntime.1.dylib`) is in the folder beside `neg_process` and must stay there.

Each unpacks into a folder with `neg_process`, `COPYING` and the licence notices of the third-party code and data in
it, and needs nothing else installed (no Homebrew on macOS).

The macOS binary is not notarized by Apple: it is signed ad hoc, with no developer certificate. A file downloaded with a
web browser is marked as quarantined, and macOS refuses to run a quarantined program that is not notarized. After
unpacking, remove the mark from the folder's files:

```bash
shasum -a 256 -c neg_process-macos-arm64.tar.gz.sha256
tar -xzf neg_process-macos-arm64.tar.gz
xattr -dr com.apple.quarantine neg_process-macos-arm64
neg_process-macos-arm64/neg_process --version
```

Every build runs the macOS archive on GitHub's macOS 15 runner, unpacked away from the build and with the build's
ONNX Runtime and Homebrew's libomp moved away.

## Build

```bash
sudo apt-get install build-essential cmake git python3 python3-pip  # plus libjpeg-dev for LIBRAW_JPEG=1
pip install torch transformers onnx                                 # only needed for `make dinov3_model`
git clone --recursive https://github.com/arufahc/negicc.git && cd negicc
make dinov3_model && make -j8 neg_process                          # add USE_CUDA=1 for an NVIDIA GPU
```

LibRaw, Little-CMS 2, zlib, libtiff and libjpeg-turbo are built from the submodules in `3rd_party/`
([3rd_party/README.md](3rd_party/README.md)). So is ONNX Runtime, which runs the DINOv3 network. It is linked into the
binary, so `neg_process` needs no ONNX Runtime library beside it. The first build fetches its source and the libraries it
builds on, and compiles them with CMake. Later builds reuse it.

The build runs as many jobs as `-j` gives, ONNX Runtime's part included, and one job without `-j`. Choose `-j` by your
memory: each job takes up to about 0.5 GB, on top of about 4 GB. On one x86_64 machine the first build took 13 minutes
with `-j8` (8.3 GB at most) and 6 minutes with `-j32` (20 GB at most).

ONNX Runtime built this way is tested on x86_64 only (Ubuntu 24.04, GCC 13). Nobody has built it on aarch64 yet: not the
author of this build, nor its reviewer. On aarch64, such as a Jetson, you can build with `make ORT_DIR=<folder>` and an
ONNX Runtime release for aarch64 instead. If you build the default on aarch64, compare a few conversions with an
`ORT_DIR` build before you rely on it.

`make STATIC=1 neg_process` also links the compiler's runtime libraries in. The binary then needs only the C library
(glibc 2.38 or later when built on Ubuntu 24.04). The Linux release archive is built this way. `make ORT_DIR=<folder>`
links an ONNX Runtime you already have instead, as a shared library: the folder holds its `include/` and
`lib/libonnxruntime.so`, as ONNX Runtime's release archives unpack (`lib/<arch>/libonnxruntime.so` is taken too).
`ORT_LIB_DIR=<folder>` names the library's folder when it is elsewhere.

On macOS (Apple Silicon), build with Homebrew's GNU make and libomp, and a prebuilt ONNX Runtime: the
`onnxruntime-osx-arm64-<version>` archive from ONNX Runtime's GitHub releases, in the version
[3rd_party/README.md](3rd_party/README.md) pins, unpacked into a folder (here `bin_out/`):

```bash
brew install make libomp
git submodule update --init 3rd_party/libraw 3rd_party/lcms2 3rd_party/zlib 3rd_party/argparse 3rd_party/json \
    3rd_party/libtiff 3rd_party/libjpeg-turbo
gmake -j8 ORT_DIR=bin_out/onnxruntime-osx-arm64-1.30.0 neg_process
```

The binary finds ONNX Runtime and libomp where they were when it was built. `STATIC=1` links Homebrew's static libomp
in instead. The macOS release archive is built so, with ONNX Runtime's library copied beside the binary, which loads it
from its own folder. CUDA and an ONNX Runtime built from its submodule are not supported there. Every pull request
builds it on macOS and runs the unit tests, all but the one that reads Linux's `/proc`.

`make test` builds the C++ unit tests in `tests/` into `bin_out/tests/`, with AddressSanitizer and
UndefinedBehaviorSanitizer, and runs them from the top folder; they read only the profiles and models in this
repository. `make bin_out/tests/<name>` builds one test. Every pull request runs them.

With `USE_CUDA=1`, set `CUDA_ARCH` to your GPU's compute capability without the dot (87, the default, for a Jetson Orin;
86 for an RTX 30 card; 89 for an RTX 40).

`neg_process` makes no network connection. The ONNX Runtime built here has no telemetry code. With `ORT_DIR`,
`neg_process` turns the library's telemetry off before the library starts.

## Use

```bash
bin_out/neg_process --list_profiles

# White light, 35mm, any camera. The frame is found automatically; the picture is the print on Kodak Portra Endura.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm -P srgb -o out.tif scan.RAW

# Narrow-band RGB LED, with a capture of the roll's unexposed film and a flat field.
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW --flat flat.ARW -P srgb -o out.tif scan.ARW

# Sony 4-shot pixel shift: give the four RAWs.
bin_out/neg_process --film_stock ektar100 --light_source tri -P srgb -o out.tif ps1.ARW ps2.ARW ps3.ARW ps4.ARW

# The scene, with no print.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --scene -P srgb -o scene.tif scan.RAW

# The scene with the bracket, exposure and gains set yourself; --tone_stage off converts with them and nothing else.
bin_out/neg_process --film_stock portra400 --light_source tri --scene --target 4 -E 1.15 --gain_g 0.98 --gain_b 1.04 --tone_stage off -P srgb -o out.tif scan.ARW
```

`--target`, `-E`, `--gain_g` and `--gain_b` set the scene's values: they need `--scene`, since a print finds its own.
Each fixes one value and leaves the rest automatic. `--target` alone keeps the exposure the automatic scene takes
from the default print, on that bracket. Next to `out.tif` it
writes `out.tif.json` with everything it decided and the command that reproduces it; `--tint` and `--warmth` then
adjust the result without running the search again. `--brightness` on the automatic scene searches its colour balance
again at the new exposure, and on white light makes its curve fit and CLUT fit again there, so it gives the picture the
scene makes at that exposure. `-P prophoto` keeps the colours sRGB cannot hold,
in a 16-bit ProPhoto TIFF for a colour-managed editor.

Under white light the lamp's colour is taken out with the film base found in the scan, so your lamp does not have to
match the profiles'. Under a narrow-band RGB LED one RAW is enough; pixel-shift sets and three separate R, G and B
frames (which default to the identity crosstalk matrix) also work.

## Options

`bin_out/neg_process --help` describes every option in full. The common ones:

| Option | Meaning |
| :--- | :--- |
| `--film_stock`, `--light_source tri\|d65` | A built-in profile set (`--list_profiles`). |
| `--material c41\|virtual` | What the input is: `c41` (default), a scan of a colour negative developed in C-41; `virtual`, a photograph of a scene (one camera RAW), exposed on `--film_stock`'s film as a virtual negative and printed ([below](#a-photograph-on-a-virtual-negative---material-virtual)). |
| `--film_exposure <stops>` | With `--material virtual`: over- or underexpose the film (−5 to 5 stops); the print is exposed for it. |
| `--light_source tri,<key>=<value>,...` | The RGB light the scan was made under when it is not the profile set's own: `light=scanlight`, or its LEDs' peak wavelengths `r_nm=`, `g_nm=`, `b_nm=` in nm ([below](#another-rgb-light---light_source-tri)). |
| `-p`, `--film_profile` | A profile set's JSON or directory, or a single ICC profile. |
| `-P srgb\|prophoto\|srgb-g10\|<icc>` | The output picture's encoding; the picture is a print on Kodak Portra Endura unless `--print` or `--scene` is given. |
| `-P statusm\|rp180\|apd` | The negative's density above the film base instead of a picture. |
| `--print <material>[,<key>=<value>...]` | Print on a material (default `kodak_portra_endura`); `--print` alone lists them and their settings. |
| `--scene` | The scene, with no print. |
| `-o`, `--output` | The output file; `<output>.json` is written beside it unless `--no-metadata`. |
| `--roi auto [h\|v]` or `--roi x y w h [rot [hflip [vflip]]]` | The frame: found, or given in sensor pixels. |
| `--film_format 35mm\|645\|6x6\|6x7\|6x9\|auto` | The format `--roi auto` looks for (default 35mm). |
| `--film_base auto\|scan\|<file>[:x,y,w,h]` | The film base: from the scan, or from a capture of unexposed film. |
| `--flat <file>` | A flat field: a RAW of the empty gate, or a `.npz` ([Flat field](#flat-field)). |
| `--target N`, `-E`, `--gain_g`, `--gain_b` | With `--scene`: fix the bracket, exposure or gains; the rest stays automatic. |
| `--brightness`, `--tint`, `--warmth` | Adjust the result after the search. |
| `--fit_curves auto\|off\|on` | The white-light curve fit: of the scene with `--scene`, else the print's own green and blue curves (off: none). |
| `--fit_clut auto\|on\|off` | The CLUT fit: the colours in the picture's colour table (a CLUT) moved toward the predicted ones, lightness kept; auto: on white light, on: also RGB LED, off: none. |
| `--tone_stage auto\|off\|on\|highlights_first\|least_total` | The scene's tone curve that sets the contrast (other than auto: with `--scene`). |
| `--skin lightness=<stops>,saturation=<x>,hue=<degrees>,portra[=<strength>],mask_out=<file>,mask_in=<file>` | Adjust the skin and nothing else: any of its settings; `mask_out` writes the mask as a green overlay on the picture, `mask_in` reads one back with corrections painted on it. |
| `--rot`, `--hflip`, `--vflip` | Orientation of the output. |
| `-q`, `--quality` | Demosaic: −1 automatic (grain-aware on Sony RGB LED, else AHD 3), or a LibRaw quality (0 bilinear, 4 DCB, 12 AAHD). |
| `-r`, `-g`, `-b` | Rows of the crosstalk matrix (default: the profile set's). |
| `--dino <head>:<file>,...` | Your own models for the `intent`, `neutral`, `tone` or `skin` head. |
| `--dino_backend auto\|cpu\|gpu` | Where the vision model and the search's passes run. |

### Flat field

`--flat` corrects the light's and the lens's unevenness (vignetting and colour casts across the frame), measured on the
empty gate. It applies to RAW scans (a single RAW or a pixel shift), in sensor coordinates, so it holds whatever the
crop and orientation. Give it either of:

- **A RAW of the empty gate**: the light and the copy lens as they scan, with no film in the carrier, taken by the same
  camera at the same sensor size, exposed so the brightest channel sits near two thirds of white (slower than 1/60 s
  averages out LED flicker). It is measured as the companion application measures its flat-field capture: 64x64-pixel
  blocks, each channel's mean between its 10th and 90th percentiles (dust and scratches are left out), smoothed by one
  block and normalised to 1 at the centre (or the measured interior's centre for an off-centre gate). The open gate is
  found as the blocks whose median green is above a tenth of the 16th-brightest (so gates under half the sensor or
  under 1% of its area are found, and border light leaks do not kill them), with each mask or defocused holder penumbra
  edge located before holding the 96 half-size pixel shadow margin. Over that margin, the nearest measured block is
  carried along the measured blocks' smooth trend, so the falloff and the cast are corrected to the frame's edge. A gate
  open to the edge of the sensor is measured to the edge. The image is
  refused if it clips, if a channel's centre is below 1/64 of the clip, if no open gate is found, or if it is a picture
  rather than the empty gate (its blocks depart from the smoothed field by over 3%: flats measure 0.3 to 0.4%, film
  scans 30 to 55%). What was measured is logged and kept in the sidecar (`used.flat_field.measured`).
- **A `.npz` flat field** (NumPy's format), as the companion application saves it: `gain.npy`, float32
  `[grid_h, grid_w, 3]`, the gain of each block's R, G and B (1 at the sensor centre; the decode is divided by it,
  bilinear between block centres), and `info.npy`, a string of JSON with `block` (the block size in half-size pixels),
  `shape` (`[half_h, half_w]`, the half-size decode it was measured on: half the sensor's height and width) and
  optionally `id`. For example:

  ```python
  np.savez_compressed("flat.npz", gain=gain.astype(np.float32),
                      info=json.dumps({"block": 32, "shape": [half_h, half_w], "id": "flat_20261219"}))
  ```

## How it works

The three dye layers of a negative do not respond to light in step with each other, so inverting the photo and
stretching the histogram gets the colours wrong, and differently at every exposure. negicc measures each film stock
once, as ICC profiles made from an IT8 chart photographed at seven exposures, and judges each frame with Meta's DINOv3
vision model, which predicts the colours, the neutral surfaces and the tones the picture should have. A search then
picks the profile, exposure and colour balance. [DESIGN.md](DESIGN.md) has the whole pipeline, its measurements and its
limits.

## Command-line usage

With `-P srgb` (or another picture output) and no `--print`, each example writes the print on Kodak Portra Endura;
add `--scene` for the scene picture.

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

The built-in TriLED profile sets were made under a light whose LEDs peak at 634, 518 and 462 nm. A light with other
LEDs reads other densities of the same film (a 665 nm red reads the cyan dye about half as much again), which no
exposure or colour balance corrects: the picture's highlights and shadows take opposite casts. Settings after
`--light_source tri` give the scan's light, and the scan is converted to what the profile set's light would have
recorded before anything else reads it, so the print, the scene picture and a density output all follow
([DESIGN.md](DESIGN.md#26-another-rgb-light---light_source-tri)):

```bash
# Three captures, one per LED, under a scanlight (665, 525 and 450 nm).
bin_out/neg_process --film_stock portra400 --light_source tri,light=scanlight --roi auto --film_format 35mm \
    -P srgb -o out.tif red.RAF green.RAF blue.RAF

# The same by the LEDs' peak wavelengths in nm.
bin_out/neg_process --film_stock portra400 --light_source tri,r_nm=660,g_nm=530,b_nm=455 --roi auto \
    --film_format 35mm -P srgb -o out.tif red.RAF green.RAF blue.RAF

# Only the red LED differs from the profile set's.
bin_out/neg_process --film_stock portra400 --light_source tri,r_nm=660 -P srgb -o out.tif scan.tif
```

| Key | Sets |
|---|---|
| `light` | A light built in: `scanlight` (665, 525, 450 nm). |
| `r_nm`, `g_nm`, `b_nm` | An LED's peak wavelength in nm (400 to 720). |
| `r_width`, `g_width`, `b_width` | An LED's width at half maximum in nm (2 to 120). |

What is not given is the named light's, and without one the profile set's own LED's. The crosstalk correction is the
camera's under that light and is not converted: three captures need none, and a single capture takes `-r`, `-g` and
`-b` measured on that camera under that light. The sidecar's `used.scan_light` records the light and the matrix
applied.

### Setting the crosstalk correction matrix (`-r`, `-g`, `-b`)

Each of `-r`, `-g` and `-b` takes three numbers giving one row of the invertible 3×3 matrix applied to camera-linear
RGB under `--light_source tri` (refused under `--light_source d65`). Keep the rows in the overall scale of the profile
set's own matrix so the bracket exposure window stays aligned ([DESIGN.md](DESIGN.md#24-crosstalk-correction)):

```bash
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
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

The scene's colours are laid on the film stock's three layers, turned into the densities a scan of that film would read,
and printed through the same print as a scan. The film is exposed as the camera exposed the picture: the level the
camera's own JPEG inside the RAW shows as mid grey goes on the film's mid grey, and the print shows it at L\* 50. Nothing
is searched. It takes `portra400`, `portra160` or `ektar100`, one RAW a camera wrote (not a linear DNG, a TIFF or a
JPEG), and `-P srgb` (default), `srgb-g10` or `prophoto`; a scan's options are refused. Grain, halation and glare are not
modelled ([DESIGN.md](DESIGN.md#7-the-virtual-negative)).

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

# Motion-picture print film (Kodak Vision 2383), as a picture or as a 16-bit ADX density file + CLF.
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print kodak_2383 -P srgb -o print_2383.tif scan.ARW
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    -P apd --print kodak_2383 -o scan_apd.tif scan.ARW
oiiotool scan_apd.tif --ociofiletransform scan_apd.tif.clf -o print_2383_clf.tif

# Built-in SP-3000 look with saturation (-9..9) and vividness (-50..50).
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW \
    --print sp3000_nega_soft,saturation=4,vividness=20 -P srgb -o sp3000.tif scan.ARW
```

### White light (`--light_source d65`) print emulation with tint and warmth

`--tint` shifts the reference grey in CIELAB `a*` (negative: green, positive: magenta), `--warmth` shifts it in `b*`
(negative: blue, positive: yellow), and `--brightness` shifts its luminance in stops (solved on the print by moving its
mid grey `A` and colour balance). Re-running with the same `-o` path reuses `<output>.json` and adjusts the print
without running the search again:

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

`--skin` finds the skin in the finished picture and changes only that: `lightness` in stops, `saturation` (0.15 is
15 % more), `hue` in degrees (plus toward yellow, minus toward pink), and `portra`, which sets hue and saturation
toward the skin of Portra 400 lab scans (`portra=0.5` goes half way). It works on a scene picture and on a print, with
`-P srgb`, `srgb-g10` or `prophoto`. A picture with no skin is written unchanged.

![A white-light scan of two hands as a print, its skin mask, and the print with the skin adjusted](samples/skin_hands.jpg)

*A white-light camera scan converted with `--film_stock portra400 --light_source d65`: the print, what `mask_out`
shows was taken as skin, and the print with `--skin lightness=0.8,portra=0.5`. Nothing outside the green changes.
Picture: DanielE on discuss.pixls.us ("Negative inversion challenge! Skin tones and greens"),
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); converted and adjusted here, and this figure is
under the same licence.*

`portra` does not push every skin the same way: it moves each picture's skin toward the colour the Portra scans would
give it. Measured on white-light scans at full strength, a skin in warm window light, already saturated, got 18 % less
saturation and 4° toward pink; one the print left dull got 8 % more and 3° toward yellow. Lightness is never moved by
`portra`; use `lightness` for that.

The skin is looked for on the whole frame and then closer, in tiles, so that small figures are found too, and the
mask follows the picture's edges where the ground beside a limb has the limb's colour. That is ten to twenty-six
passes of the network: 3 to 5 s on four processor threads.

`mask_out=<file>` (a `.tif` or a `.jpg`) also writes what was taken as skin, as a green overlay on the picture. To
correct it, paint on that file in any editor, green where skin was missed and red where the mask is wrong, and give it
back with `mask_in=<file>`. A rough green fill is enough: it is trimmed to the skin under it. Skin the fill does not
take (deep shadow, a highlight) is painted with a green brush of 50 % opacity, which is kept as painted. The overlay
written after that shows the corrected mask and can be painted on again. An overlay belongs to the picture as it was
converted: after changing the conversion, write a new one. A TIFF keeps corrections exactly; a JPEG works and softens
their edges a little each round. See DESIGN.md 4.6 for how it works and what has not been measured.

![The hands' overlay with green paint, the corrected mask, and the print adjusted through it](samples/skin_hands_corrected.jpg)

*The hands above with the mask corrected: the overlay with paint over three small places the mask had left out, the
mask after `mask_in` read it, and the print adjusted through it. Same picture and licence as above.*

```bash
# Skin 0.8 stop lighter and half way to Portra's skin colour; also write the mask's overlay to check it.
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
