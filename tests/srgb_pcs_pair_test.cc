// color_chain.h's linear sRGB <-> PCS pair (negicc #507, which keeps linear_srgb_to_pcs beside its inverse
// pcs_to_linear_srgb_unclamped): the forward takes (1, 1, 1) to kPcsWhite exactly, and the two are inverses to the
// precision the embedded sRGB profile's s15Fixed16 colorants and the inverse's single-precision numbers allow.
//   1. linear_srgb_to_pcs(1, 1, 1) == kPcsWhite, bit for bit;
//   2. max |inverse x forward - I| <= 1e-7, the product evaluated in double from the inverse's float numbers (each the
//      exact inverse rounded to 9 significant digits and then to float, relative 2^-24 = 6e-8; measured 5.7e-8);
//   3. the round trip as the program calls the pair (the inverse in float) on a 21^3 grid of linear sRGB in
//      [0, 1.33], the profile's headroom: max error <= 1e-6, the float rounding of the PCS values and of the
//      inverse's sums on values up to 1.33.
#include "convert/color_chain.h"

#include <cmath>
#include <cstdio>

using namespace negicc;

int main() {
    int fail = 0;
    const double one[3] = {1, 1, 1};
    double w[3];
    linear_srgb_to_pcs(one, w);
    for (int c = 0; c < 3; ++c)
        if (w[c] != kPcsWhite[c]) {
            std::printf("FAIL white[%d] %.17g != kPcsWhite %.17g\n", c, w[c], kPcsWhite[c]);
            fail = 1;
        }

    double fwd[9], inv[9];
    for (int c = 0; c < 3; ++c) {
        double e[3] = {0, 0, 0}, x[3];
        e[c] = 1;
        linear_srgb_to_pcs(e, x);
        for (int r = 0; r < 3; ++r) fwd[r * 3 + c] = x[r];
        const Rgb p = {c == 0 ? 1.0f : 0.0f, c == 1 ? 1.0f : 0.0f, c == 2 ? 1.0f : 0.0f};
        const Rgb l = pcs_to_linear_srgb_unclamped(p);
        inv[0 * 3 + c] = l.r, inv[1 * 3 + c] = l.g, inv[2 * 3 + c] = l.b;
    }
    double worst = 0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            double s = 0;
            for (int k = 0; k < 3; ++k) s += inv[r * 3 + k] * fwd[k * 3 + c];
            worst = std::fmax(worst, std::fabs(s - (r == c ? 1.0 : 0.0)));
        }
    std::printf("srgb_pcs_pair_test: max |inverse x forward - I| %.3g\n", worst);
    if (!(worst <= 1e-7)) std::printf("FAIL: the product's residual is over 1e-7\n"), fail = 1;

    double worst_rt = 0;
    for (int i = 0; i <= 20; ++i)
        for (int j = 0; j <= 20; ++j)
            for (int k = 0; k <= 20; ++k) {
                const double lin[3] = {1.33 * i / 20, 1.33 * j / 20, 1.33 * k / 20};
                double x[3];
                linear_srgb_to_pcs(lin, x);
                const Rgb back = pcs_to_linear_srgb_unclamped({(float)x[0], (float)x[1], (float)x[2]});
                worst_rt = std::fmax(worst_rt, std::fabs(back.r - lin[0]));
                worst_rt = std::fmax(worst_rt, std::fabs(back.g - lin[1]));
                worst_rt = std::fmax(worst_rt, std::fabs(back.b - lin[2]));
            }
    std::printf("srgb_pcs_pair_test: max round-trip error on linear sRGB 0..1.33 (float inverse) %.3g\n", worst_rt);
    if (!(worst_rt <= 1e-6)) std::printf("FAIL: the round trip is over 1e-6\n"), fail = 1;
    std::printf(fail ? "srgb_pcs_pair_test: FAIL\n" : "srgb_pcs_pair_test: all assertions passed.\n");
    return fail;
}
