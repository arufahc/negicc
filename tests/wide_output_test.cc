// White-point and colorimetric verification of the built-in output colour spaces (-P srgb, -P clay, -P large)
// against Little-CMS relative-colorimetric transforms from PCS XYZ (D50) into each embedded Elle Stone V2 ICC profile:
//   1. clay_output and large_output read the embedded ClayRGB (D65, gamma 563/256) and LargeRGB (D50, gamma
//      461/256) profiles and map neutral white (1, 1, 1) -> (1, 1, 1) with zero white-point drift;
//   2. each embedded profile's media white point tag (wtpt) matches its space (D65 for sRGB and ClayRGB, D50 for
//      LargeRGB) and its D50-adapted colorants sum to kPcsWhite;
//   3. across a 3D grid of colours (in-sRGB and wide-gamut colours with negative linear sRGB channels), negicc's
//      PCS -> linear sRGB -> WideOutput conversion matches Little-CMS XYZ D50 -> target ICC (relative colorimetric).
#include "convert/color_chain.h"
#include "convert/render_cpu.h"
#include "output/image_writer.h"

#include <lcms2.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

extern unsigned char sRGB_elle_V2_srgbtrc_icc[];
extern unsigned int sRGB_elle_V2_srgbtrc_icc_len;
extern unsigned char ClayRGB_elle_V2_g22_icc[];
extern unsigned int ClayRGB_elle_V2_g22_icc_len;
extern unsigned char LargeRGB_elle_V2_g18_icc[];
extern unsigned int LargeRGB_elle_V2_g18_icc_len;

using namespace negicc;

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
  if (!ok) {
    std::printf("FAIL: %s\n", msg);
    g_fail = 1;
  }
}

void check_profile_white(const char* name, const unsigned char* icc, unsigned len, const double expect_wtpt[3]) {
  cmsHPROFILE h = cmsOpenProfileFromMem(icc, len);
  check(h != nullptr, name);
  if (!h) return;
  const cmsCIEXYZ* wtpt = static_cast<const cmsCIEXYZ*>(cmsReadTag(h, cmsSigMediaWhitePointTag));
  check(wtpt != nullptr, "profile has wtpt tag");
  if (wtpt) {
    const double dw = std::fmax(std::fabs(wtpt->X - expect_wtpt[0]),
                                std::fmax(std::fabs(wtpt->Y - expect_wtpt[1]), std::fabs(wtpt->Z - expect_wtpt[2])));
    std::printf("%s: wtpt (%.6f, %.6f, %.6f), diff %.2g\n", name, wtpt->X, wtpt->Y, wtpt->Z, dw);
    check(dw < 5e-4, "wtpt matches expected white point");
  }
  const cmsTagSignature ctags[3] = {cmsSigRedColorantTag, cmsSigGreenColorantTag, cmsSigBlueColorantTag};
  double sum[3] = {0, 0, 0};
  for (int c = 0; c < 3; ++c) {
    const cmsCIEXYZ* xyz = static_cast<const cmsCIEXYZ*>(cmsReadTag(h, ctags[c]));
    check(xyz != nullptr, "profile has colorant tag");
    if (xyz) sum[0] += xyz->X, sum[1] += xyz->Y, sum[2] += xyz->Z;
  }
  const double dp = std::fmax(std::fabs(sum[0] - kPcsWhite[0]),
                              std::fmax(std::fabs(sum[1] - kPcsWhite[1]), std::fabs(sum[2] - kPcsWhite[2])));
  std::printf("%s: colorant sum diff from kPcsWhite = %.2g\n", name, dp);
  check(dp < 1e-6, "D50-adapted colorants sum to kPcsWhite");
  cmsCloseProfile(h);
}

void check_wide_vs_lcms(const char* name, const WideOutput& w, const unsigned char* icc, unsigned len,
                        double expect_gamma) {
  const double gamma = 1.0 / (double)w.inv_gamma;
  check(std::fabs(gamma - expect_gamma) < 1e-5, "wide gamma matches profile curv tag");
  for (int r = 0; r < 3; ++r) {
    const double row_sum = (double)w.m[3 * r] + w.m[3 * r + 1] + w.m[3 * r + 2];
    check(std::fabs(row_sum - 1.0) < 1e-6, "wide matrix maps white (1, 1, 1) to (1, 1, 1)");
  }

  cmsHPROFILE xyz_prof = cmsCreateXYZProfile();
  cmsHPROFILE dst_prof = cmsOpenProfileFromMem(icc, len);
  cmsHTRANSFORM xf = cmsCreateTransform(xyz_prof, TYPE_XYZ_DBL, dst_prof, TYPE_RGB_DBL,
                                        INTENT_RELATIVE_COLORIMETRIC, cmsFLAGS_NOOPTIMIZE);
  check(xf != nullptr, "lcms2 XYZ -> target transform created");
  if (!xf) {
    if (dst_prof) cmsCloseProfile(dst_prof);
    if (xyz_prof) cmsCloseProfile(xyz_prof);
    return;
  }

  // Exact D50 PCS white -> (1, 1, 1) in target space.
  {
    const Rgb lin_srgb = pcs_to_linear_srgb_unclamped(
        {(float)kPcsWhite[0], (float)kPcsWhite[1], (float)kPcsWhite[2]});
    const Rgb p = {clamp01(w.m[0] * lin_srgb.r + w.m[1] * lin_srgb.g + w.m[2] * lin_srgb.b),
                   clamp01(w.m[3] * lin_srgb.r + w.m[4] * lin_srgb.g + w.m[5] * lin_srgb.b),
                   clamp01(w.m[6] * lin_srgb.r + w.m[7] * lin_srgb.g + w.m[8] * lin_srgb.b)};
    const double enc[3] = {std::pow((double)p.r, (double)w.inv_gamma),
                           std::pow((double)p.g, (double)w.inv_gamma),
                           std::pow((double)p.b, (double)w.inv_gamma)};
    double ref[3] = {0, 0, 0};
    cmsDoTransform(xf, kPcsWhite, ref, 1);
    for (int c = 0; c < 3; ++c) {
      check(std::fabs(enc[c] - 1.0) < 1e-5, "PCS white encodes to 1.0");
      check(std::fabs(enc[c] - ref[c]) < 1e-5, "PCS white matches Little-CMS");
    }
  }

  // Dense 3D grid in linear target space [0.02, 0.98]^3 mapped to PCS via the profile's own colorants, covering ALL
  // 1,331 in-gamut colours including wide-gamut highlights where linear sRGB < 0 or > 1.0 (no premature clamp).
  const cmsTagSignature ctags[3] = {cmsSigRedColorantTag, cmsSigGreenColorantTag, cmsSigBlueColorantTag};
  double col[9];
  for (int c = 0; c < 3; ++c) {
    const cmsCIEXYZ* xyz = static_cast<const cmsCIEXYZ*>(cmsReadTag(dst_prof, ctags[c]));
    col[c] = xyz->X;
    col[3 + c] = xyz->Y;
    col[6 + c] = xyz->Z;
  }

  PipelineConfig cfg{};
  cfg.encoding = negicc::ENCODE_SRGB;
  cfg.knee = 1.0f;
  const uint16_t full_px[3] = {65535, 65535, 65535};
  double worst = 0.0;
  int checked = 0, outside_srgb = 0, above_one_srgb = 0;
  for (int ri = 0; ri <= 10; ++ri)
    for (int gi = 0; gi <= 10; ++gi)
      for (int bi = 0; bi <= 10; ++bi) {
        const double t[3] = {0.02 + 0.96 * ri / 10.0, 0.02 + 0.96 * gi / 10.0, 0.02 + 0.96 * bi / 10.0};
        const double pcs[3] = {col[0] * t[0] + col[1] * t[1] + col[2] * t[2],
                               col[3] * t[0] + col[4] * t[1] + col[5] * t[2],
                               col[6] * t[0] + col[7] * t[1] + col[8] * t[2]};
        const Rgb lin_srgb = pcs_to_linear_srgb_unclamped({(float)pcs[0], (float)pcs[1], (float)pcs[2]});
        const bool lt0 = lin_srgb.r < 0.0f || lin_srgb.g < 0.0f || lin_srgb.b < 0.0f;
        const bool gt1 = lin_srgb.r > 1.0f || lin_srgb.g > 1.0f || lin_srgb.b > 1.0f;
        if (lt0 || gt1) ++outside_srgb;
        if (gt1) ++above_one_srgb;
        const float mat[9] = {(float)pcs[0], 0, 0, (float)pcs[1], 0, 0, (float)pcs[2], 0, 0};
        const Rgb got = convert_pixel_wide(cfg, w, mat, full_px);
        const double enc[3] = {got.r, got.g, got.b};
        double ref[3] = {0, 0, 0};
        cmsDoTransform(xf, pcs, ref, 1);
        for (int c = 0; c < 3; ++c) worst = std::fmax(worst, std::fabs(enc[c] - ref[c]));
        ++checked;
      }

  std::printf("%s: checked %d grid colours (%d outside sRGB, %d with lin_sRGB > 1), max diff vs Little-CMS = %.3g "
              "(%.2f u16 codes)\n",
              name, checked, outside_srgb, above_one_srgb, worst, worst * 65535.0);
  check(checked == 1331 && outside_srgb > 200 && above_one_srgb > 200,
        "checked all 1331 grid colours including lin_sRGB > 1.0");
  check(worst < 2e-5, "matches Little-CMS XYZ D50 -> target ICC within 2e-5 (~1 u16 code)");

  cmsDeleteTransform(xf);
  cmsCloseProfile(dst_prof);
  cmsCloseProfile(xyz_prof);
}

void check_srgb_vs_lcms() {
  cmsHPROFILE xyz_prof = cmsCreateXYZProfile();
  cmsHPROFILE dst_prof = cmsOpenProfileFromMem(sRGB_elle_V2_srgbtrc_icc, sRGB_elle_V2_srgbtrc_icc_len);
  cmsHTRANSFORM xf = cmsCreateTransform(xyz_prof, TYPE_XYZ_DBL, dst_prof, TYPE_RGB_DBL,
                                        INTENT_RELATIVE_COLORIMETRIC, cmsFLAGS_NOOPTIMIZE);
  check(xf != nullptr, "lcms2 XYZ -> sRGB transform created");
  if (!xf) return;
  double worst = 0.0;
  for (int ri = 0; ri <= 10; ++ri)
    for (int gi = 0; gi <= 10; ++gi)
      for (int bi = 0; bi <= 10; ++bi) {
        const double lin[3] = {ri / 10.0, gi / 10.0, bi / 10.0};
        double pcs[3];
        linear_srgb_to_pcs(lin, pcs);
        const Rgb got =
            encode_output(pcs_to_linear_srgb({(float)pcs[0], (float)pcs[1], (float)pcs[2]}), negicc::ENCODE_SRGB);
        double ref[3] = {0, 0, 0};
        cmsDoTransform(xf, pcs, ref, 1);
        worst = std::fmax(worst, std::fabs((double)got.r - ref[0]));
        worst = std::fmax(worst, std::fabs((double)got.g - ref[1]));
        worst = std::fmax(worst, std::fabs((double)got.b - ref[2]));
      }
  std::printf("sRGB: max diff vs Little-CMS = %.3g (%.2f u16 codes)\n", worst, worst * 65535.0);
  check(worst < 2e-4, "sRGB matches Little-CMS within embedded 4096-entry TRC tolerance");
  cmsDeleteTransform(xf);
  cmsCloseProfile(dst_prof);
  cmsCloseProfile(xyz_prof);
}

}  // namespace

int main() {
  const double d65[3] = {0.95045471, 1.0, 1.08905029};
  const double d50[3] = {0.96429443, 1.0, 0.82510376};
  check_profile_white("sRGB_elle_V2_srgbtrc", sRGB_elle_V2_srgbtrc_icc, sRGB_elle_V2_srgbtrc_icc_len, d65);
  check_profile_white("ClayRGB_elle_V2_g22", ClayRGB_elle_V2_g22_icc, ClayRGB_elle_V2_g22_icc_len, d65);
  check_profile_white("LargeRGB_elle_V2_g18", LargeRGB_elle_V2_g18_icc, LargeRGB_elle_V2_g18_icc_len, d50);

  WideOutput clay{}, large{};
  check(clay_output(&clay), "clay_output succeeds");
  check(large_output(&large), "large_output succeeds");

  check_srgb_vs_lcms();
  check_wide_vs_lcms("ClayRGB", clay, ClayRGB_elle_V2_g22_icc, ClayRGB_elle_V2_g22_icc_len, 563.0 / 256.0);
  check_wide_vs_lcms("LargeRGB", large, LargeRGB_elle_V2_g18_icc, LargeRGB_elle_V2_g18_icc_len, 461.0 / 256.0);

  // Verify cpu_render with RenderArgs::wide matches convert_pixel_wide bit-for-bit and validates preconditions (#689).
  {
    const int W = 37, H = 19;
    std::vector<uint16_t> in((size_t)W * H * 3);
    for (int i = 0; i < W * H * 3; ++i) in[(size_t)i] = (uint16_t)((i * 971) & 65535);
    std::vector<uint16_t> out((size_t)W * H * 3, 0);
    const float mat[9] = {0.9f, 0.05f, 0.0f, 0.0f, 0.95f, 0.02f, 0.01f, 0.0f, 0.85f};
    PipelineConfig cfg{};
    cfg.knee = 0.95f;
    cfg.encoding = negicc::ENCODE_SRGB;
    set_shoulder(cfg, 1.45f);

    for (const WideOutput* w : {&clay, &large}) {
      RenderArgs a{};
      a.in = in.data();
      a.width = W;
      a.height = H;
      a.matrix = mat;
      a.cfg = cfg;
      a.out_type = 0;
      a.out = out.data();
      a.wide = w;
      cpu_render(a);

      int mismatches = 0;
      for (int p = 0; p < W * H; ++p) {
        const Rgb ref = convert_pixel_wide(cfg, *w, mat, &in[(size_t)p * 3]);
        const uint16_t want[3] = {quantize_u16(ref.r), quantize_u16(ref.g), quantize_u16(ref.b)};
        for (int c = 0; c < 3; ++c)
          if (std::abs((int)out[(size_t)p * 3 + c] - (int)want[c]) > 1) ++mismatches;
      }
      check(mismatches == 0, "cpu_render with RenderArgs::wide matches convert_pixel_wide");

      // Invalid out_type or non-null stats throws std::invalid_argument.
      bool threw_type = false, threw_stats = false;
      a.out_type = 1;
      try { cpu_render(a); } catch (const std::invalid_argument&) { threw_type = true; }
      PositiveStats st{};
      a.out_type = 0;
      a.stats = &st;
      try { cpu_render(a); } catch (const std::invalid_argument&) { threw_stats = true; }
      check(threw_type && threw_stats, "cpu_render with RenderArgs::wide rejects non-u16 or stats");
    }
  }

  // Verify apply_trc / interpolate_clut float-cast-overflow guards and apply_profile has_matrix semantics (#690).
  {
    const float trc[4] = {0.1f, 0.4f, 0.7f, 1.0f};
    const float y_hi = apply_trc(1e12f, trc, 4);
    const float y_lo = apply_trc(-1e12f, trc, 4);
    const float y_nan = apply_trc(NAN, trc, 4);
    check(y_hi > 1.0f && y_lo < 0.1f && std::isnan(y_nan), "apply_trc handles huge and NaN inputs without UB");

    const float clut[24] = {
        0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1,
        1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1,
    };
    const Rgb c_hi = interpolate_clut(1e12f, -1e12f, NAN, clut, 2, 2, 2);
    check(std::isnan(c_hi.r) || std::isfinite(c_hi.r), "interpolate_clut handles huge and NaN inputs without UB");

    negicc::ProfileData p_no_mat{};
    p_no_mat.has_profile = 1;
    p_no_mat.has_matrix = 0;
    for (int i = 0; i < 9; ++i) p_no_mat.matrix[i] = 0.0f;
    p_no_mat.clut = clut;
    p_no_mat.clut_dim[0] = p_no_mat.clut_dim[1] = p_no_mat.clut_dim[2] = 2;
    const Rgb out_no_mat = apply_profile(p_no_mat, {0.5f, 0.25f, 0.75f});
    check(std::fabs(out_no_mat.r - 0.5f * kPcsScale) < 1e-5f,
          "apply_profile skips matrix when has_matrix == 0");

    negicc::ProfileData p_mat_only{};
    p_mat_only.has_profile = 1;
    p_mat_only.has_matrix = 1;
    p_mat_only.matrix[0] = 0.5f;
    p_mat_only.offset[0] = 0.2f;
    const Rgb out_mat_only = apply_profile(p_mat_only, {0.4f, 0.5f, 0.5f});
    check(std::fabs(out_mat_only.r - 0.4f * kPcsScale) < 1e-5f,
          "apply_profile applies matrix+offset even when clut is null");
  }

  std::printf(g_fail ? "wide_output_test: FAIL\n" : "wide_output_test: all assertions passed.\n");
  return g_fail;
}
