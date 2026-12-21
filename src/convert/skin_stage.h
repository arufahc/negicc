// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

// The skin stage (neg_process --skin): a mask of the picture's skin and the move of lightness, saturation and hue
// through it, on the finished picture.

#ifndef NEGICC_SKIN_STAGE_H
#define NEGICC_SKIN_STAGE_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "convert/color_chain.h"

namespace negicc {

// ====================================================================================================================
// Skin stage: the mask of the picture's skin and the move through it
// ====================================================================================================================
//
// The stage runs on the finished picture (its output encoding, after the conversion and the tone stage), so it is
// the same step on a scene picture and a print, on white light and TriLED, searched or given. It reads the picture
// once more through the DINOv3 backbone and the skin head (SkinHead, dinov3_engine.h), which gives, per 16-pixel cell
// of the network's preview, the share of the cell that is skin. The network sees the whole frame at 512 pixels, where
// a face a fortieth of the frame is smaller than one cell and the head does not find it, so the stage also looks
// closer (skin_field): at nine half-frame tiles, and at quarter-frame tiles where a trace of skin is left undecided.
// A cell is still far coarser than an edge of skin against hair or cloth, so the mask is made of three parts:
//
//   - where: the cells' shares of all the looks, enlarged smoothly to the mask's size;
//   - what:  the picture's own skin colours, a line through CIELAB fitted to the pixels of the cells that are surely
//            skin (a* and b* as straight lines over L*, with the spread about them), which says of each pixel
//            whether it has the colour this picture's skin has.
//            A part of the "where" that does not touch the rest (a forearm, a hand) and stands in other light
//            also gets lines of its own, from its own pixels.
//
//   - edges: in the band the cells leave undecided, a pixel of skin's colour stays only as far as the picture's
//            edges do not cut it off from the skin: the road beside a leg, of the leg's colour, goes.
//
// Deep inside skin the cells decide alone, so the shadowed parts of a face (the side of the nose, the lips, the eye
// sockets) move with the skin around them; toward the region's edge the colour part trims the mask against hair,
// clothes and background, and the edges against what has skin's colour. Small holes are closed and the edge is
// softened. A colour alone never puts a pixel in the mask: sand, wood or a wall of skin's colour stays out unless the
// cells there say skin.
//
// The move through the mask w (0 to 1) of one pixel: its lightness by lightness * w stops, its chroma by a factor
// 1 + saturation * w and its hue by hue * w degrees in CIELAB (plus: toward yellow). Where w is 0 the pixel is not
// written, so the picture outside the mask is the conversion's own, value for value.

// The stage's moves, each at the mask's full weight.
struct SkinMove {
    float lightness = 0.0f;    // stops
    float saturation = 0.0f;   // the change of chroma as a fraction (0.3: 30 % more)
    float hue = 0.0f;          // degrees of CIELAB hue, plus toward yellow
    bool moves() const { return lightness != 0.0f || saturation != 0.0f || hue != 0.0f; }
};

// The mask is made on a copy of the picture this many pixels on its long side (the picture's own size when it is
// smaller) and read between its pixels at full size. The edge of skin is softened over a few of these pixels, so a
// finer mask changes the result by about a 255th at the 99th percentile of a one-stop move (measured on a 50
// megapixel frame against a mask made at full size).
constexpr int kSkinMaskSide = 2048;

// The picture's own skin colours (the "what" above).
struct SkinColours {
    bool valid = false;
    double l_mean = 0.0;                 // the L* the lines are centred on
    double offset[2] = {0.0, 0.0};       // a*, b* at l_mean
    double slope[2] = {0.0, 0.0};        // a*, b* per L*
    double cov[3] = {1.0, 0.0, 1.0};     // the spread about the lines: aa, ab, bb
    double l_lo = 0.0, l_hi = 0.0;       // the 2nd and 98th percentile of the fitted pixels' L*
    double l_median = 0.0;
    double seed_share = 0.0;             // the share of the picture the fit started from
};

struct SkinMask {
    int width = 0, height = 0;
    std::vector<float> weight;           // [height * width], 0 to 1
    SkinColours colours;
    double share = 0.0;                  // the mean weight: the part of the picture the stage moves
    int parts_with_own_colours = 0;      // parts of the mask that do not touch the others and got lines of their own
    // The skin's colour under the mask, its weighted mean in CIELAB (D65, of the blurred copy): what the stage's
    // record and the Portra setting read. Zero when the mask is empty.
    double skin_lab[3] = {0.0, 0.0, 0.0};
    bool empty() const { return !(share > 0.0); }
    // The weight at the picture's pixel (x, y) of a pic_w x pic_h picture, read between the mask's pixels.
    float at(int x, int y, int pic_w, int pic_h) const;
};

// ---- The mask as a picture, and a person's corrections of it --------------------------------------------------------
//
// The mask is shown as an overlay (mask_out): the 8-bit copy of the picture the mask was made on, as it is before the
// move, each pixel taken kSkinOverlayTint of the way to green by its weight. A person corrects the mask by painting on
// that picture, green where skin was missed and red where the mask is wrong, and the stage reads the painted picture
// back (mask_in) against the same copy and its own mask:
//
//   - a pixel as the stage's own overlay has it says nothing;
//   - green paint says skin is here. The place then counts as cells surely skin and is trimmed at its edge by the
//     colours of the skin there, so a rough fill is enough: a fill that runs over hair or cloth does not put them in
//     the mask, and what skin encloses on every side (eyes, lips, a shadow) stays in;
//   - red paint says there is no skin here: the place gets no weight;
//   - a pixel on the way from the picture to green carries a weight. Where that differs from the stage's own weight
//     it is a correction made earlier, and is kept as it is: the overlay written after a correction, read again,
//     gives the same mask, so corrections add up over several rounds;
//   - anything else (another colour of paint, a retouch) is not read, and the stage's own mask stays there.
//
// The overlay must be of this picture as it is converted now: the corrections are read from the difference to it.
// A file that keeps the overlay's values (a TIFF) gives the corrections back exactly. One that does not (a JPEG) is
// read through a small blur, so the edges of corrections kept from it soften a little each time round.

constexpr float kSkinOverlayTint = 0.5f;

enum SkinPaint : uint8_t { kSkinPaintNone = 0, kSkinPaintSkin = 1, kSkinPaintNotSkin = 2 };

// What a painted overlay says of each of the mask's pixels.
struct SkinEdits {
    int width = 0, height = 0;
    std::vector<uint8_t> paint;          // [height * width], a SkinPaint
    std::vector<float> value;            // [height * width], a weight to keep as it is, or negative for none
    // The shares of the picture painted green, painted red, with a weight to keep, and not read.
    double skin_share = 0.0, not_skin_share = 0.0, value_share = 0.0, unread_share = 0.0;
    // The median over the picture of the difference to the stage's own overlay (the largest of a pixel's three, in
    // 8-bit codes; of the blurred copies when the file is read through a blur, as a JPEG is): how far the overlay's
    // picture is from this one. A file saved as a JPEG stays within 2.
    double difference = 0.0;
    bool any() const { return skin_share > 0.0 || not_skin_share > 0.0 || value_share > 0.0; }
};

// An overlay whose picture differs from this one by more than this (SkinEdits::difference) was not made from this
// picture as it is converted now, and its corrections cannot be read.
constexpr double kSkinOverlayDifferenceMax = 6.0;

// The mask from an 8-bit sRGB copy of the picture (rgb: width * height * 3) and the skin head's shares of its cells
// (cells: grid_h rows of grid_w), with a person's corrections when edits is given (of the mask's size). With no cell
// surely skin, or none of them of a skin hue, and no correction, the mask is empty.
SkinMask build_skin_mask(const uint8_t* rgb, int width, int height, const float* cells, int grid_w, int grid_h,
                         const SkinEdits* edits = nullptr);

// The cells' shares enlarged smoothly to a width x height field (the "where" above), and the mask from such a field:
// what build_skin_mask does with the cells of one pass, apart, for a field put together from several looks.
std::vector<float> skin_cells_field(const float* cells, int grid_w, int grid_h, int width, int height);
SkinMask build_skin_mask(const uint8_t* rgb, int width, int height, std::vector<float> where,
                         const SkinEdits* edits = nullptr);

// One look of the skin head at a window of the mask's copy of the picture: the skin shares of its cells, row by row.
struct SkinCells {
    std::vector<float> share;
    int grid_w = 0, grid_h = 0;
};
using SkinLook = std::function<SkinCells(int x, int y, int width, int height)>;

// The "where" of a picture from the whole frame's cells and closer looks, each a pass of the backbone on a window
// (look; none are taken when it is empty):
//   - nine half-frame tiles, three by three and half over each other, when the copy is large enough that the network
//     sees more in them than in the frame. Their field leads; the whole frame's counts beside it only where it is
//     sure, which keeps the middle of a large face and drops what its coarse cells spill over an edge;
//   - quarter-frame tiles, of a seven by seven grid, only those in whose middle the field so far has a trace of skin
//     and no more (a figure too small for the looks before), at most 16. They add to the field and never take away.
// A window is looked at at the frame's own shape, so its cells are a half or a quarter of the whole frame's.
struct SkinField {
    std::vector<float> where;              // width * height
    int half_tiles = 0, quarter_tiles = 0; // the closer looks taken
};
SkinField skin_field(int width, int height, const float* cells, int grid_w, int grid_h, const SkinLook& look);

// The overlay of a mask on the copy of the picture it was made on (rgb: mask.width * mask.height * 3), 8-bit sRGB.
std::vector<uint8_t> skin_overlay(const uint8_t* rgb, const SkinMask& mask);

// A picture read from a file (pixels: height rows of width, `channels` 16-bit samples each, one for grey or the first
// three R, G, B) as 8-bit RGB of out_w x out_h: each pixel the mean of those it covers, or read between them when the
// file is the smaller.
std::vector<uint8_t> skin_overlay_resized(const uint16_t* pixels, int width, int height, int channels, int out_w,
                                          int out_h);

// The corrections a painted overlay holds (overlay: own.width * own.height * 3), read against the copy of the picture
// and the stage's own mask of it.
SkinEdits read_skin_overlay(const uint8_t* rgb, const SkinMask& own, const uint8_t* overlay);

// The share of each of the network's cells the mask covers (grid_h rows of grid_w): what the Portra setting reads
// the field's skin on when the mask has a person's corrections, which the skin head's own shares do not know of.
std::vector<float> skin_mask_cells(const SkinMask& mask, int grid_w, int grid_h);

// The picture's encodings the stage reads and writes.
enum SkinEncoding {
    kSkinSrgb = 0,         // the sRGB curve
    kSkinSrgbLinear = 1,   // linear sRGB
    kSkinWide = 2          // wide-gamut primaries with the profile's gamma (WideOutput: ClayRGB, LargeRGB)
};

// An 8-bit sRGB copy of a 16-bit picture (pixels: height rows of width pixels, `channels` samples each, the first three
// R, G, B), its long side at most max_side: each of its pixels the mean, in linear light, of the picture's pixels it
// covers. out_w and out_h take its size.
std::vector<uint8_t> skin_preview(const uint16_t* pixels, int width, int height, int channels, SkinEncoding encoding,
                                  const WideOutput* wide, int max_side, int& out_w, int& out_h);

// One linear sRGB value through the move at mask weight w. The lightness is a gain of 2^(lightness * w) on the three
// channels with a shoulder toward white, y = 1 - (1 - x)^gain on the largest channel x (the gain itself near black,
// white staying white, so a lift clips nothing and a cut leaves the highlights their white); hue and chroma then turn
// and scale (a*, b*) at the new lightness, taken back toward the value before them just far enough that no channel
// passes the range's ends (a colour the output cannot hold keeps as much of the move as it can, and nothing is put at
// black or white that was not there).
Rgb skin_move_pixel(Rgb linear_srgb, float w, const SkinMove& move);

// What the stage changed, counted on every pixel of the picture.
struct SkinApplied {
    long long pixels = 0;        // the picture's
    long long moved = 0;         // with a mask weight above 0
    long long changed = 0;       // whose code changed
    long long white_before = 0, white_after = 0;   // with a channel at 65535
    long long black_before = 0, black_after = 0;   // with a channel at 0
};

// The move through the mask on the picture, in place. Pixels with no mask weight are not written.
SkinApplied apply_skin(uint16_t* pixels, int width, int height, int channels, SkinEncoding encoding,
                       const WideOutput* wide, const SkinMask& mask, const SkinMove& move);

// The Portra setting: the move of hue and chroma that takes this picture's skin (mask.skin_lab) to the skin of the
// Portra 400 intent adapter's field (mu, sigma: [cells * 3] CIELAB, the lab scans' rendering the adapter learned),
// read on the cells at least half skin and weighted by the cell's share over the field's variance in a* and b*.
// strength scales it (1: all the way). Lightness is not moved. False, with move untouched, when no cell is at least
// half skin or the picture's skin has no chroma to compare. target_lab takes the field's skin when not null.
bool portra_skin_move(const SkinMask& mask, const float* cells, const float* mu, const float* sigma, int num_cells,
                      float strength, SkinMove& move, double target_lab[3]);

}  // namespace negicc

#endif  // NEGICC_SKIN_STAGE_H
