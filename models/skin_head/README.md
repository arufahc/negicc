# Skin head

Predicts, for every 16x16 patch of a preview, the share of the patch that is skin. `neg_process --skin` uses it to
find the picture's skin (the skin stage, `src/convert/skin_stage.h`): the shares say where the skin is, the picture's
own skin colours, fitted to the pixels of the patches the head is sure of, trim that to the skin's edges, and the
stage's settings (lightness, saturation, hue, the Portra setting) act through the mask the two make.

**This is a first head.** It was trained on digital photographs with a segmenter's labels and checked on one film
frame. A head trained and checked on film scans, with people of every skin lightness and with frames without people,
is planned to replace it; until then, check the mask (`--skin ...,mask`) on pictures that matter.

- Input: the [N, 768] patch tokens of the frozen DINOv3 ViT-S/16 backbone (layers 9 and 12, the tokens the intent
  adapters of `../dinov3-small_*` and the neutral head read), standardised with the stored `mean` and `std`.
- Model: Linear(768, 256), GELU (exact, erf), Linear(256, 1); share = sigmoid(output). 197,121 parameters, the
  neutral head's shape, in the same file layout under its own magic.
- Training data: 1,600 photographs of COCO val2017 (1,300 with a person of at least 3 % of the picture, 300 with no
  person), each also as a recoloured and re-exposed copy (exposure -2.5 to +1 stops, a cast of up to 0.3 stop a
  channel, saturation 0.5 to 1.15, contrast 0.75 to 1.35 about mid grey, black lifted by up to 0.03), so that the head
  reads what is in the picture and not how it is rendered: 2,341,504 cells. Labels: the share of each cell that
  MediaPipe's selfie multiclass segmenter calls body skin or face skin, run on each person's box and kept inside that
  person's COCO outline. Cells on people the segmenter was not run on (crowds, people under 1.5 % of the picture) are
  left out.
- Training: cross-entropy on the share, Adam 1e-3 with a cosine fall, batch 2048, weight decay 1e-4, 14 epochs, on
  260,000 cells with skin and 260,000 without from the photographs not held out; the epoch with the lowest loss on a
  tenth of them kept aside. Plain numpy (`train_skin_head.py`); three seeds, seed 0 shipped.

## What was measured

On the 320 held-out photographs (229,990 cells each as shot and recoloured), the three seeds:

| | mean abs error, all cells | mean abs error, cells part skin (2 to 50 %) | overlap at half (cells at least half skin, head against teacher) |
|---|---|---|---|
| as shot | 0.0158 to 0.0159 | 0.053 to 0.055 | 0.736 to 0.742 |
| recoloured | 0.0158 to 0.0160 | 0.051 to 0.054 | 0.730 to 0.740 |

The reference is the segmenter, a model itself: these are agreement with it, not with outlines drawn by hand.

On one film frame (a 6 x 6 Portra 400 portrait scanned on white light), through `neg_process --skin` as built here:

| output | the mask holds of the segmenter's skin | of everything else | of the frame |
|---|---|---|---|
| print on Kodak Portra Endura | 96.4 % | 0.12 % | 9.1 % |
| print on Kodak 2383 | 95.9 % | 0.05 % | 8.9 % |
| scene | 93.7 % | 0.01 % | 8.6 % |

On two TriLED frames without people (`test_imgs` of the companion application: an IT8 chart with skin-coloured
patches, and a close-up of printed bar codes) no cell reaches half skin, no mask is made and the picture is written
unchanged.

Not measured: film frames other than that one, people of other skin lightness on film, groups and small figures,
TriLED frames with people, black-and-white film (a picture with no skin hue gets no mask by design).

## Files

- `skin_head.bin`: the weights for `neg_process`, which embeds it (Makefile `EMBED_FILES`) and runs it in plain C++
  (`SkinHead` in `src/search/dinov3_engine.h`). Format: magic `SKH1`, uint32 in_dim and hidden, then float32 mean,
  std, w1[hidden][in_dim], b1, w2, b2, little-endian (the neutral head's layout).
- `build_training_set.py`: builds the cells, labels and tokens from the photographs.
- `train_skin_head.py`: trains the head on them and writes `skin_head_seed<k>.bin` and `training.json`.
- `metadata.json`: the settings, the figures above and the file's checksum.

```bash
python3 models/skin_head/build_training_set.py --annotations instances_val2017.json \
    --teacher selfie_multiclass_256x256.tflite --out sets --part 0 --parts 2    # and --part 1
python3 models/skin_head/train_skin_head.py --sets sets --out heads
```

## Using it in neg_process

```bash
neg_process ... -P srgb --skin lightness=0.8,portra=0.5        # the built-in head
neg_process ... -P srgb --skin lightness=0.8,mask              # also <output>.skin_mask.tif
neg_process ... -P srgb --skin hue=3 --dino skin:path/to/skin_head.bin   # another head of the same format
```

The head runs once, on the finished picture, only with `--skin` (1 to 2 s for the whole stage on a 31 megapixel
picture with 4 threads, the backbone's pass included). The sidecar's `skin` block records the head's file with its
size and CRC-32, the cells at least half skin, the mask's share of the picture, the skin's colour, the moves applied
and the picture's clipping before and after.

## Provenance

Trained with the scripts here from COCO val2017 (annotations CC BY 4.0; the photographs under their own Flickr
licences, read for training and not kept) and the labels of MediaPipe's selfie multiclass segmenter (Apache 2.0). The
head holds no photograph and no part of the segmenter.
