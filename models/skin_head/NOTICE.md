# Skin head: the data it was trained from

`skin_head.bin`, which `neg_process` embeds, was trained with the scripts in this directory (`README.md`,
Provenance; `metadata.json`, `training`) from:

- COCO val2017: 1,600 of its photographs and their person outlines. The COCO annotations are under the Creative
  Commons Attribution 4.0 International licence (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The
  photographs are under their own Flickr licences; they were read for training and not kept.
- The labels of MediaPipe's selfie multiclass segmenter (body skin and face skin), which is under the Apache License
  2.0 (https://www.apache.org/licenses/LICENSE-2.0).

The head holds no photograph and no part of the segmenter.
