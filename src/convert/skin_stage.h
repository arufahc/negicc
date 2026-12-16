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
// of the network's preview, the share of the cell that is skin. A cell is far coarser than an edge of skin against
// hair or cloth, so the mask is made of two parts:
//
//   - where: the cells' shares, enlarged smoothly to the mask's size;
//   - what:  the picture's own skin colours, a line through CIELAB fitted to the pixels of the cells that are surely
//            skin (a* and b* as straight lines over L*, with the spread about them), which says of each pixel
//            whether it has the colour this picture's skin has.
//
// Deep inside skin the cells decide alone, so the shadowed parts of a face (the side of the nose, the lips, the eye
// sockets) move with the skin around them; toward the region's edge the colour part trims the mask against hair,
// clothes and background. Small holes are closed and the edge is softened. A colour alone never puts a pixel in the
// mask: sand, wood or a wall of skin's colour stays out unless the cells there say skin.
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
    // The skin's colour under the mask, its weighted mean in CIELAB (D65, of the blurred copy): what the stage's
    // record and the Portra setting read. Zero when the mask is empty.
    double skin_lab[3] = {0.0, 0.0, 0.0};
    bool empty() const { return !(share > 0.0); }
    // The weight at the picture's pixel (x, y) of a pic_w x pic_h picture, read between the mask's pixels.
    float at(int x, int y, int pic_w, int pic_h) const;
};

// The mask from an 8-bit sRGB copy of the picture (rgb: width * height * 3) and the skin head's shares of its cells
// (cells: grid_h rows of grid_w). With no cell surely skin, or none of them of a skin hue, the mask is empty.
SkinMask build_skin_mask(const uint8_t* rgb, int width, int height, const float* cells, int grid_w, int grid_h);

// The picture's encodings the stage reads and writes.
enum SkinEncoding {
    kSkinSrgb = 0,         // the sRGB curve
    kSkinSrgbLinear = 1,   // linear sRGB
    kSkinProphoto = 2      // ProPhoto primaries with the profile's gamma (WideOutput)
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
