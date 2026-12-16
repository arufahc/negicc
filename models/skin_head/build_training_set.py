# Builds the training set of the skin head (README.md here): for public photographs, the share of every DINOv3 cell
# that is skin according to a person segmenter (the teacher), with the frozen backbone's tokens of the photograph and
# of a recoloured, re-exposed copy of it.
#
#   python build_training_set.py --annotations instances_val2017.json --teacher selfie_multiclass_256x256.tflite \
#       --out <dir> [--part 0 --parts 2]
#
# Needs numpy, Pillow, onnxruntime, pycocotools and ai-edge-litert. It reads the photographs of COCO val2017 from the
# dataset's public bucket, one at a time, and keeps none of them. --part k --parts n builds every n-th photograph
# starting at the k-th, so that several processes share the work; each writes <out>/set_<k>.npz with, per cell:
#   tok  float16 [768]  the backbone's layer 9 + 12 token (models/dinov3-small/backbone.onnx)
#   y    float32        the share of the cell that is skin
#   ign  float32        the share of the cell on a person the teacher was not run on (a crowd, a person under 1.5 %
#                       of the photograph or under 24 pixels): the trainer leaves these cells out
#   img  int            the photograph's COCO id
#   aug  int            1 for the recoloured copy
#
# The photographs: the 1,300 first of a seeded shuffle of those with a person of at least 3 % of the picture, and the
# 300 first of those with no person. The teacher: MediaPipe's selfie multiclass segmenter (classes 2, body skin, and
# 3, face skin), run on each person's box widened by 20 % a side and kept inside that person's COCO outline, so that
# skin-coloured things that are not a person are labelled as not skin.
import argparse, io, os, random, urllib.request
import numpy as np
import onnxruntime as ort
from PIL import Image
from pycocotools.coco import COCO
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--annotations', required=True, help="COCO's instances_val2017.json")
ap.add_argument('--teacher', required=True, help="MediaPipe's selfie_multiclass_256x256.tflite")
ap.add_argument('--backbone', default=os.path.join(HERE, '..', 'dinov3-small', 'backbone.onnx'))
ap.add_argument('--out', required=True)
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--parts', type=int, default=1)
ap.add_argument('--limit', type=int, default=0, help='only the first photographs of the part (a trial run)')
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--images', default='https://s3.amazonaws.com/images.cocodataset.org/val2017/')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---- the backbone, as neg_process runs it: the picture reduced to at most 512 pixels on cells of 16 ----------------
so = ort.SessionOptions()
so.intra_op_num_threads = a.threads
backbone = ort.InferenceSession(a.backbone, so, providers=['CPUExecutionProvider'])


def grid(w, h, max_size=512, patch=16):
    s = max_size / max(w, h)
    gw, gh = max(1, round(w * s / patch)), max(1, round(h * s / patch))
    return gw * patch, gh * patch, gw, gh


def tokens(rgb8):
    im = Image.fromarray(rgb8)
    tw, th, gw, gh = grid(*im.size)
    small = np.asarray(im.resize((tw, th), Image.BILINEAR), dtype=np.uint8)
    x = (small / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    pool = np.full((1, gw * gh, 3), 1 / 3, dtype=np.float32)
    return backbone.run(['tokens'], {'pixel_values': x, 'pool_weights': pool})[0][0]


# ---- the teacher ------------------------------------------------------------------------------------------------------
seg = Interpreter(a.teacher, num_threads=2)
seg.allocate_tensors()


def teacher_skin(rgb8):
    """The segmenter's probability of skin (body or face) on its own 256 x 256 grid."""
    x = np.asarray(Image.fromarray(rgb8).resize((256, 256), Image.BILINEAR), dtype=np.float32)[None] / 255.0
    seg.set_tensor(seg.get_input_details()[0]['index'], x)
    seg.invoke()
    o = seg.get_tensor(seg.get_output_details()[0]['index'])[0]
    if abs(o.sum(-1).mean() - 1) > 1e-3:   # logits: to probabilities
        e = np.exp(o - o.max(-1, keepdims=True))
        o = e / e.sum(-1, keepdims=True)
    return o[..., 2] + o[..., 3]


# ---- the recoloured copy: exposure, a cast, saturation, contrast about mid grey and a lifted black ------------------
def srgb2lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin2srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def recolour(rgb8, r):
    lin = srgb2lin(rgb8 / 255.0)
    lin = lin * 2.0 ** r.uniform(-2.5, 1.0) * np.array([2.0 ** r.uniform(-0.3, 0.3) for _ in range(3)])
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    lin = y[..., None] + (lin - y[..., None]) * r.uniform(0.5, 1.15)
    lin = np.clip(lin, 0, None)
    lin = 0.18 * (lin / 0.18) ** r.uniform(0.75, 1.35)
    lin = lin + r.uniform(0, 0.03)
    return (lin2srgb(lin) * 255 + 0.5).astype(np.uint8)


# ---- the photographs --------------------------------------------------------------------------------------------------
coco = COCO(a.annotations)
person = coco.getCatIds(['person'])[0]
rng = random.Random(0)
with_person, without = [], []
for i in sorted(coco.getImgIds()):
    info = coco.imgs[i]
    anns = coco.loadAnns(coco.getAnnIds(imgIds=i, catIds=[person]))
    if not anns:
        without.append(i)
        continue
    single = [an['area'] for an in anns if not an['iscrowd']]
    if single and max(single) / (info['width'] * info['height']) >= 0.03:
        with_person.append(i)
rng.shuffle(with_person)
rng.shuffle(without)
chosen = with_person[:1300] + without[:300]
rng.shuffle(chosen)
chosen = chosen[a.part::a.parts]
if a.limit:
    chosen = chosen[:a.limit]

out = dict(tok=[], y=[], ign=[], img=[], aug=[])
for n, i in enumerate(chosen):
    info = coco.imgs[i]
    try:
        data = urllib.request.urlopen(a.images + info['file_name'], timeout=60).read()
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))
    except Exception as e:
        print('skipped', i, e, flush=True)
        continue
    H, W = rgb.shape[:2]
    skin = np.zeros((H, W), np.float32)
    ignore = np.zeros((H, W), bool)
    for an in coco.loadAnns(coco.getAnnIds(imgIds=i, catIds=[person])):
        outline = coco.annToMask(an).astype(bool)
        if an['iscrowd'] or an['area'] < 0.015 * W * H:
            ignore |= outline
            continue
        x, y, w, h = an['bbox']
        x0, y0 = int(max(0, x - 0.2 * w)), int(max(0, y - 0.2 * h))
        x1, y1 = int(min(W, x + 1.2 * w)), int(min(H, y + 1.2 * h))
        if x1 - x0 < 24 or y1 - y0 < 24:
            ignore |= outline
            continue
        p = teacher_skin(rgb[y0:y1, x0:x1])
        p = np.asarray(Image.fromarray(p).resize((x1 - x0, y1 - y0), Image.BILINEAR))
        skin[y0:y1, x0:x1] = np.maximum(skin[y0:y1, x0:x1], p * outline[y0:y1, x0:x1])
    _, _, gw, gh = grid(W, H)

    def cells(v):
        return np.asarray(Image.fromarray(v.astype(np.float32)).resize((gw, gh), Image.BOX)).reshape(-1)

    yc, ic = cells(skin), cells(ignore)
    for copy in (0, 1):
        picture = rgb if not copy else recolour(rgb, random.Random(i))
        out['tok'].append(tokens(picture).astype(np.float16))
        out['y'].append(yc)
        out['ign'].append(ic)
        out['img'].append(np.full(len(yc), i))
        out['aug'].append(np.full(len(yc), copy))
    if n % 25 == 0:
        print(a.part, n, len(chosen), flush=True)
np.savez(os.path.join(a.out, f'set_{a.part}.npz'), **{k: np.concatenate(v) for k, v in out.items()})
print('done', a.part, flush=True)
