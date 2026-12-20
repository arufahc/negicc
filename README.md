# negicc

`neg_process` turns a camera photo of a colour negative into a positive. Give it the RAW file and the film stock. It
chooses the exposure, colour balance and contrast itself and writes a 16-bit TIFF. It can also render the frame as a
print on a darkroom paper or a motion-picture print film.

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

`--print <material>` renders the frame as if the negative were printed. Eight materials from
[spektrafilm](https://github.com/andreavolpato/spektrafilm) are built in: six papers, such as Kodak Portra Endura, and
two print films, Kodak Vision 2383 and 2393. `--print` alone lists them. The print finds its own printing exposure and
colour balance and keeps the material's tone curve. The materials are models built from datasheets and have not been
compared with real prints.

```sh
bin_out/neg_process --film_stock portra400 --light_source tri --print kodak_portra_endura -P srgb \
    --film_base base.ARW -o print.tif scan.ARW
```

For grading, `-P apd` (16-bit ADX16 TIFF) or `-P rp180 -o scan.dpx` (10-bit Cineon DPX) writes the negative's density
instead, with a CLF beside it that renders the same print in any program that reads CLF through OpenColorIO:

```sh
bin_out/neg_process --film_stock portra400 --light_source tri -P apd --print kodak_2383 --film_base base.ARW -o scan.tif scan.ARW
oiiotool scan.tif --ociofiletransform scan.tif.clf -o print.tif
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
(glibc 2.38 or later when built on Ubuntu 24.04). The release archive is built this way. `make ORT_DIR=<folder>` links
an ONNX Runtime you already have instead, as a shared library: the folder holds its `include/` and
`lib/<arch>/libonnxruntime.so`.

With `USE_CUDA=1`, set `CUDA_ARCH` to your GPU's compute capability without the dot (87, the default, for a Jetson Orin;
86 for an RTX 30 card; 89 for an RTX 40).

`neg_process` makes no network connection. The ONNX Runtime built here has no telemetry code. With `ORT_DIR`,
`neg_process` turns the library's telemetry off before the library starts.

## Use

```bash
bin_out/neg_process --list_profiles

# White light, 35mm, any camera. The frame is found automatically.
bin_out/neg_process --film_stock portra400 --light_source d65 --roi auto --film_format 35mm -P srgb -o out.tif scan.RAW

# Narrow-band RGB LED, with a capture of the roll's unexposed film and a flat field.
bin_out/neg_process --film_stock portra400 --light_source tri --film_base base.ARW --flat flat.ARW -P srgb -o out.tif scan.ARW

# Sony 4-shot pixel shift: give the four RAWs.
bin_out/neg_process --film_stock ektar100 --light_source tri -P srgb -o out.tif ps1.ARW ps2.ARW ps3.ARW ps4.ARW

# Set the bracket, exposure and gains yourself; --tone_stage off converts with them and nothing else.
bin_out/neg_process --film_stock portra400 --light_source tri --target 4 -E 1.15 --gain_g 0.98 --gain_b 1.04 --tone_stage off -P srgb -o out.tif scan.ARW
```

`--target`, `-E`, `--gain_g` and `--gain_b` each fix one value and leave the rest automatic. Next to `out.tif` it
writes `out.tif.json` with everything it decided and the command that reproduces it; `--brightness`, `--tint` and
`--warmth` then adjust the result without running the search again. `-P prophoto` keeps the colours sRGB cannot hold,
in a 16-bit ProPhoto TIFF for a colour-managed editor.

Under white light the lamp's colour is taken out with the film base found in the scan, so your lamp does not have to
match the profiles'. Under a narrow-band RGB LED one RAW is enough; pixel-shift sets and three separate R, G and B
frames (`-r 1 0 0 -g 0 1 0 -b 0 0 1`) also work.

## Options

`bin_out/neg_process --help` describes every option in full. The common ones:

| Option | Meaning |
| :--- | :--- |
| `--film_stock`, `--light_source tri\|d65` | A built-in profile set (`--list_profiles`). |
| `-p`, `--film_profile` | A profile set's JSON or directory, or a single ICC profile. |
| `-P srgb\|prophoto\|srgb-g10\|<icc>` | The output picture's encoding. |
| `-P statusm\|rp180\|apd` | The negative's density above the film base instead of a picture. |
| `--print <material>[,<key>=<value>...]` | Print on a material; `--print` alone lists them and their settings. |
| `-o`, `--output` | The output file; `<output>.json` is written beside it unless `--no-metadata`. |
| `--roi auto [h\|v]` or `--roi x y w h [rot [hflip [vflip]]]` | The frame: found, or given in sensor pixels. |
| `--film_format 35mm\|645\|6x6\|6x7\|6x9\|auto` | The format `--roi auto` looks for (default 35mm). |
| `--film_base auto\|scan\|<file>[:x,y,w,h]` | The film base: from the scan, or from a capture of unexposed film. |
| `--flat <file>` | A flat field: a RAW of the empty gate, or a `.npz` ([Flat field](#flat-field)). |
| `--target N`, `-E`, `--gain_g`, `--gain_b` | Fix the bracket, exposure or gains; the rest stays automatic. |
| `--brightness`, `--tint`, `--warmth` | Adjust the result after the search. |
| `--fit_curves auto\|off\|on` | The white-light curve fit. |
| `--tone_stage auto\|off\|on\|highlights_first\|least_total` | The tone curve that sets the contrast. |
| `--rot`, `--hflip`, `--vflip` | Orientation of the output. |
| `-q`, `--quality` | Demosaic: −1 automatic, or a LibRaw quality (4 is DCB). |
| `-r`, `-g`, `-b` | Rows of the crosstalk matrix (default: the profile set's). |
| `--dino <head>:<file>,...` | Your own models for the `intent`, `neutral` or `tone` head. |
| `--dino_backend auto\|cpu\|gpu` | Where the vision model and the search's passes run. |

### Flat field

`--flat` corrects the light's and the lens's unevenness (vignetting and colour casts across the frame), measured on the
empty gate. It applies to RAW scans (a single RAW or a pixel shift), in sensor coordinates, so it holds whatever the
crop and orientation. Give it either of:

- **A RAW of the empty gate**: the light and the copy lens as they scan, with no film in the carrier, taken by the same
  camera at the same sensor size, exposed so the brightest channel sits near two thirds of white (slower than 1/60 s
  averages out LED flicker). It is measured as the companion application measures its flat-field capture: 64x64-pixel
  blocks, each channel's mean between its 10th and 90th percentiles (dust and scratches are left out), the open gate
  found and the carrier mask and its shadow (96 half-size pixels) held at the nearest measured block, smoothed by one
  block and normalised to 1 at the centre. A gate open to the edge of the sensor is measured to the edge. The image is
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

## Licences

negicc is GPL-3.0 ([COPYING](COPYING)). The DINOv3 backbone built into `neg_process` is under the
[DINOv3 License](models/dinov3-small/LICENSE.md); other bundled data and code keep their own terms, listed in
[3rd_party/README.md](3rd_party/README.md) and [3rd_party/spektrafilm/README.md](3rd_party/spektrafilm/README.md).

Product names mentioned here are trademarks of their owners; negicc is not affiliated with or endorsed by them.
