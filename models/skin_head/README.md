# Skin head

Predicts, for every 16x16 patch of a preview, the share of the patch that is skin. `neg_process --skin` uses it to
find the picture's skin (the skin stage, `src/convert/skin_stage.h`): the shares say where the skin is, the picture's
own skin colours, fitted to the pixels of the patches the head is sure of, trim that to the skin's edges, and the
stage's settings (lightness, saturation, hue, the Portra setting) act through the mask the two make.

**This is a first head.** It was trained on digital photographs with a segmenter's labels and checked on one film
frame against a segmenter, and by eye on five more. A head trained and checked on film scans, with people of every
skin lightness and with frames without people, is planned to replace it; until then, check the mask
(`--skin ...,mask_out=<file>`) on pictures that matter, and
correct it by hand where it is wrong (`mask_in`).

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
| print on Kodak Portra Endura | 95.9 % | 0.008 % | 8.8 % |
| print on Kodak 2383 | 95.5 % | 0.003 % | 8.7 % |
| scene | 93.3 % | under 0.001 % | 8.4 % |

That is with the stage's closer looks and its edge step (below). With the head's one pass on the whole frame alone the
three were 96.4 % and 0.12 %, 95.9 % and 0.05 %, 93.7 % and 0.01 %.

On two TriLED frames without people (`test_imgs` of the companion application: an IT8 chart with skin-coloured
patches, and a close-up of printed bar codes) no cell reaches half skin, no mask is made and the picture is written
unchanged.

**The head and the size of people.** The head sees the frame at 512 pixels on its long side and learned people at the
size they have in ordinary photographs. A face a fortieth of the frame's long side is 12 pixels there, less than one
cell, and the head does not find it: on a frame of a child on a slide no cell passed 0.14. The same head finds that
child on a window a quarter of the frame wide (cells up to 0.7). A larger input is not a way round it: one pass at
1024 pixels gave a peak of 0.37 on a frame of two small figures where the 512 pass gave 0.67, and at 1536 pixels 0.21
and no mask. So the stage looks at the whole frame, at nine half-frame tiles, and at up to sixteen quarter-frame tiles
where a trace of skin is undecided (`skin_field` in `src/convert/skin_stage.cc`), each a pass at 512 pixels.

On five TriLED frames with people (Portra 400, each as a print and as a scene; looked at, with no segmenter to
compare against):

| frame | cells at least half skin, whole frame | closer looks | mask, share of the picture | what the mask holds |
|---|---|---|---|---|
| a woman's portrait, face in open shade and an arm in the sun | 104 to 107 of 992 | 9 + 6 | 11.6 to 11.7 % | face, neck, shoulder, both arms and the hand |
| a small child close up, in the sun | 25 of 800 | 9 + 7 | 3.5 % | face and both hands |
| a small child's full figure, overcast | 9 to 10 of 1024 | 9 + 4 | 1.4 % | face and hands |
| two people small on a road | 1 to 3 of 992 | 9 + 7 | 1.1 % | the adult's face, arm, leg and feet, the child's face and hand |
| a child on a slide, the face 0.02 of the picture's long side | 0 of 800 | 9 + 1 | 0.08 % | face and both arms; a hand held up only faintly |

With the one pass alone the fourth frame's mask held parts of the limbs together with the adult's bag and the road
beside arm and leg, and missed both faces; the fifth frame had no mask. The road went with the edge step: it has the
leg's colour in evening light, and only the leg's outline separates them.

On the first of these the sunlit forearm lay outside the skin colours the shaded face set, and only a third of it was
in the mask, until parts of the mask that do not touch got colours of their own (`skin_stage.cc`).

The rules for the looks and the edge step's numbers were set on these frames and the portrait above, seven pictures in
all, so the tables describe them and do not test them.

On nineteen finished white-light pictures other people made with the companion web application (Portra 400, Portra
160 and Ektar 100 profiles, 35 mm and 6 x 6), none of them used to set the rules. The mask was built by `skin_field`
and `build_skin_mask` on each picture's 2048-pixel JPEG preview, not by `neg_process` from the scan, and was looked
at, with no segmenter to compare against:

| picture | mask with one pass | with the closer looks | closer looks | what the mask holds |
|---|---|---|---|---|
| a dark-skinned person, the face in the sun | 2.05 % | 2.10 % | 9 + 14 | the face; a spot on the cheek the one pass left out is filled |
| a dark-skinned woman by a window, in sun and shade | 23.5 % | 21.3 % | 9 + 6 | face, neck, chest, arm and hand, and wrongly part of a brown leather bag on her lap |
| a light-skinned man on a wooden floor of a like colour | 22.9 % | 24.4 % | 9 + 5 | back, face, arm and hand without the floor; the brightest sunlit patches of the back are left out |
| a figure small on a bench under a tree | none | 0.18 % | 9 + 2 | face and forearm |
| the 6 x 6 portrait above, rendered dark with the Ektar profile | 8.74 % | 8.72 % | 9 + 3 | face, arms and hands |
| fourteen pictures without people (among them a harbour and a pillar under red leaves) | none | none | 9 + 0 | nothing |

The masked skin's median lightness in these pictures runs from L* 20 to L* 45. The colour part of the mask is fitted
to each picture's own skin and holds no fixed range of lightness, which is why dark skin is taken like light skin
here; two pictures are not a measurement of it. The head's training photographs were not counted by skin lightness.

On ten public white-light camera scans, none used to set the rules, converted by `neg_process` from the RAW as the
default print with the Portra 400 white-light bundle (their film stocks are not stated and their cameras are not the
bundle's) and `--skin lightness=0.8,portra=0.5`; looked at, with no segmenter to compare against. Five are from
Negative Lab Pro's sample scans (Fujifilm camera, medium format), one from a discuss.pixls.us thread on skin tones
(Nikon), one from the rawpy-notebooks repository (Sony SLT-A55V, 35 mm) and three, without people, from the c41checker
repository (Sony ILCE-7RM4, 35 mm):

| frame | mask, share of the picture | closer looks | what the mask holds |
|---|---|---|---|
| a woman eating by a window | 6.7 % | 9 + 5 | face, neck, arm and hand; the fruit and the wood stay out |
| a dark-skinned man in a hood | 4.3 % | 9 + 4 | the whole face |
| a bearded man in a chair | 6.7 % | 9 + 3 | face, forearms and hands, and wrongly the whole beard |
| a mother holding a newborn | 8.4 % | 9 + 5 | her face, hands and forearm, the whole child |
| a couple outdoors | 6.6 % | 9 + 13 | both faces, a neck, the hands; blonde hair and a wooden fence stay out |
| two hands close up | 40.7 % | 9 + 3 | both hands; small places at a wrist and a fingertip are left out (38.9 % and more of the wrist before the whole frame's large places counted, DESIGN.md 4.6) |
| a baby crawling on grass | 8.4 % | 9 + 6 | face, ear, neck, arms and hands; hair, clothes and toys stay out |
| three frames without people (grey cards and objects) | none | 9 + 0 | nothing; each file is written unchanged |

No frame has more of the picture at white or at black after the stage. A beard of the skin's own hue inside a face is
taken as skin, so a lift lightens it; `mask_in` with red paint takes it out.

**What a pass costs.** Nearly all of it is the backbone. On four processor threads one 512 by 512 window takes the
backbone about 250 ms, the stock's adapter 5 ms and the skin head under 1 ms, so a frame's 10 to 26 looks are 10 to
26 runs of the backbone. On one thread the backbone takes about 810 ms a window.

Not measured: skin lightness against outlines drawn by hand, groups, black-and-white film (a picture with no skin hue
gets no mask by design).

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
neg_process ... -P srgb --skin lightness=0.8,mask_out=mask.jpg # also the mask, as a green overlay on the picture
neg_process ... -P srgb --skin lightness=0.8,mask_in=painted.jpg   # with that overlay corrected by hand
neg_process ... -P srgb --skin hue=3 --dino skin:path/to/skin_head.bin   # another head of the same format
```

The head runs only with `--skin`, on the finished picture: once on the whole frame and then on ten to twenty-five
tiles (2.6 to 5.4 s for the whole stage on a 31 to 41 megapixel picture with 4 threads, the backbone's passes
included; 1 to 2 s with the one pass). The sidecar's `skin` block records the head's file with its size and CRC-32,
the cells at least half skin, the closer looks taken, the mask's share of the picture, the skin's colour, the moves
applied and the picture's clipping before and after.

## Provenance

Trained with the scripts here from COCO val2017 (annotations CC BY 4.0; the photographs under their own Flickr
licences, read for training and not kept) and the labels of MediaPipe's selfie multiclass segmenter (Apache 2.0). The
head holds no photograph and no part of the segmenter.
