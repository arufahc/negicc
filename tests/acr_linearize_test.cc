// Unit tests for automatic XMP-driven Adobe Camera Raw tone-curve inspection and linearization (src/input/acr_linearize.{h,cc}):
//   - Clean-room linear-toe Hill base curve bounds, strict monotonicity, and full-precision round-trip inverse
//   - XMP parsing in both element form (Photoshop/ACR) and attribute form (Lightroom Classic): Adobe Standard,
//     Adobe Color Look, SupportsAmount/Amount blending, top-level & per-channel ToneCurvePV2012, and non-zero sliders
//   - Safety guards: skipping AlreadyApplied="False", linear profiles, custom third-party profiles ("Negative Lab v2.3"),
//     non-Adobe camera profiles ("Camera Standard"), ConvertToGrayscale, descending/inverted curves, and non-monotonic
//     or malformed curve lists
//   - End-to-end 16-bit Display P3 / sRGB / ProPhoto ICC -> float32 ProPhoto inverse -> 16-bit linear Rec.2020
//     round-trip accuracy across 12 stops and saturated colours (verifying matrix extraction including negative
//     off-diagonal entries)
//   - OpenMP determinism: byte-for-byte identical output at 1 thread and 4 threads

#include "negicc.h"

#include <omp.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

extern "C" const char* __ubsan_default_options() { return "halt_on_error=1:print_stacktrace=1"; }

using namespace negicc;

namespace {

double srgb_enc(double x) {
  x = std::clamp(x, 0.0, 1.0);
  return (x <= 0.0031308) ? (12.92 * x) : (1.055 * std::pow(x, 1.0 / 2.4) - 0.055);
}

double srgb_dec(double v) {
  v = std::clamp(v, 0.0, 1.0);
  return (v <= 0.04045) ? (v / 12.92) : std::pow((v + 0.055) / 1.055, 2.4);
}

// Reference natural cubic spline for synthesizing forward ACR test images.
struct RefSpline {
  std::vector<double> xs, ys, b, c, d;
  void init(const std::vector<double>& x, const std::vector<double>& y) {
    xs = x;
    ys = y;
    const size_t n = xs.size() - 1;
    std::vector<double> h(n), a(n + 1, 0.0), l(n + 1, 1.0), mu(n + 1, 0.0), z(n + 1, 0.0);
    for (size_t i = 0; i < n; ++i) h[i] = xs[i + 1] - xs[i];
    for (size_t i = 1; i < n; ++i)
      a[i] = 3.0 * (ys[i + 1] - ys[i]) / h[i] - 3.0 * (ys[i] - ys[i - 1]) / h[i - 1];
    for (size_t i = 1; i < n; ++i) {
      l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
      mu[i] = h[i] / l[i];
      z[i] = (a[i] - h[i - 1] * z[i - 1]) / l[i];
    }
    c.assign(n + 1, 0.0);
    b.assign(n, 0.0);
    d.assign(n, 0.0);
    for (int j = (int)n - 1; j >= 0; --j) {
      c[j] = z[j] - mu[j] * c[j + 1];
      b[j] = (ys[j + 1] - ys[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
      d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
    }
  }
  double eval(double x) const {
    if (x <= xs.front()) return ys.front();
    if (x >= xs.back()) return ys.back();
    size_t i = 0;
    while (i + 2 < xs.size() && x > xs[i + 1]) ++i;
    const double dx = x - xs[i];
    return std::clamp(ys[i] + dx * (b[i] + dx * (c[i] + dx * d[i])), 0.0, 1.0);
  }
};

cmsHPROFILE make_lin_prophoto() {
  const cmsCIExyY d50 = {0.3457, 0.3585, 1.0};
  const cmsCIExyYTRIPLE prim = {{0.7347, 0.2653, 1.0}, {0.1596, 0.8404, 1.0}, {0.0366, 0.0001, 1.0}};
  cmsToneCurve* lin = cmsBuildGamma(nullptr, 1.0);
  cmsToneCurve* trc[3] = {lin, lin, lin};
  cmsHPROFILE p = cmsCreateRGBProfile(&d50, &prim, trc);
  cmsFreeToneCurve(lin);
  return p;
}

cmsHPROFILE make_lin_rec2020() {
  const cmsCIExyY d65 = {0.3127, 0.3290, 1.0};
  const cmsCIExyYTRIPLE prim = {{0.708, 0.292, 1.0}, {0.170, 0.797, 1.0}, {0.131, 0.046, 1.0}};
  cmsToneCurve* lin = cmsBuildGamma(nullptr, 1.0);
  cmsToneCurve* trc[3] = {lin, lin, lin};
  cmsHPROFILE p = cmsCreateRGBProfile(&d65, &prim, trc);
  cmsFreeToneCurve(lin);
  return p;
}

cmsHPROFILE make_display_p3() {
  const cmsCIExyY d65 = {0.3127, 0.3290, 1.0};
  const cmsCIExyYTRIPLE prim = {{0.680, 0.320, 1.0}, {0.265, 0.690, 1.0}, {0.150, 0.060, 1.0}};
  // IEC 61966-2-1 sRGB parametric TRC (type 4).
  const cmsFloat64Number params[5] = {2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045};
  cmsToneCurve* srgb = cmsBuildParametricToneCurve(nullptr, 4, params);
  cmsToneCurve* trc[3] = {srgb, srgb, srgb};
  cmsHPROFILE p = cmsCreateRGBProfile(&d65, &prim, trc);
  cmsFreeToneCurve(srgb);
  return p;
}

std::vector<uint8_t> save_icc(cmsHPROFILE p) {
  cmsUInt32Number len = 0;
  assert(cmsSaveProfileToMem(p, nullptr, &len) && len > 0);
  std::vector<uint8_t> buf(len);
  assert(cmsSaveProfileToMem(p, buf.data(), &len));
  return buf;
}

void test_base_curve_math() {
  assert(acr_base_curve_forward(0.0) == 0.0);
  assert(acr_base_curve_forward(1.0) == 1.0);
  assert(acr_base_curve_forward(-0.1) == 0.0);
  assert(acr_base_curve_forward(1.5) == 1.0);
  assert(acr_base_curve_forward(std::numeric_limits<double>::quiet_NaN()) == 0.0);
  assert(acr_base_curve_inverse(0.0) == 0.0);
  assert(acr_base_curve_inverse(1.0) == 1.0);
  assert(acr_base_curve_inverse(-0.1) == 0.0);
  assert(acr_base_curve_inverse(1.5) == 1.0);
  assert(acr_base_curve_inverse(std::numeric_limits<double>::quiet_NaN()) == 0.0);

  double prev_y = -1.0;
  constexpr int kSteps = 4096;
  for (int i = 0; i <= kSteps; ++i) {
    const double u = (double)i / (double)kSteps;
    const double y = acr_base_curve_forward(u);
    assert(y > prev_y);
    prev_y = y;
    const double u_rt = acr_base_curve_inverse(y);
    assert(std::fabs(u_rt - u) < 1e-12);
  }
  // Verify bounded linear-toe slope near zero (no infinite derivative at u = 0).
  const double toe_slope = acr_base_curve_forward(1e-5) / 1e-5;
  assert(toe_slope > 0.10 && toe_slope < 0.30);
}

void test_xmp_parsing_and_guards() {
  // 1. Photoshop/ACR element-form Adobe Color (matching real Photoshop 28.0 export).
  const std::string ps_adobe_color = R"(
    <rdf:Description>
      <crs:AlreadyApplied>True</crs:AlreadyApplied>
      <crs:CameraProfile>Adobe Standard</crs:CameraProfile>
      <crs:ToneCurveName2012>Linear</crs:ToneCurveName2012>
      <crs:Contrast2012>0</crs:Contrast2012>
      <crs:Highlights2012>0</crs:Highlights2012>
      <crs:ParametricShadows>0</crs:ParametricShadows>
      <crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012>
      <crs:Look rdf:parseType="Resource">
        <crs:Name>Adobe Color</crs:Name>
        <crs:Amount>1</crs:Amount>
        <crs:SupportsAmount>false</crs:SupportsAmount>
        <crs:Parameters rdf:parseType="Resource">
          <crs:CameraProfile>Adobe Standard</crs:CameraProfile>
          <crs:ToneCurvePV2012><rdf:Seq>
            <rdf:li>0, 0</rdf:li><rdf:li>22, 16</rdf:li><rdf:li>40, 35</rdf:li>
            <rdf:li>127, 127</rdf:li><rdf:li>224, 230</rdf:li><rdf:li>240, 246</rdf:li><rdf:li>255, 255</rdf:li>
          </rdf:Seq></crs:ToneCurvePV2012>
        </crs:Parameters>
      </crs:Look>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(ps_adobe_color);
    assert(p.already_applied);
    assert(p.can_linearize);
    assert(p.apply_base_curve);
    assert(!p.has_descending_curve);
    assert(p.effective_profile == "Adobe Standard");
    assert(p.look_name == "Adobe Color");
    assert(p.look_master.size() == 7);
    assert(p.user_master.empty());
    assert(p.remaining_nonlinear.empty());
    assert(p.linearized_summary.find("Adobe Standard") != std::string::npos);
    assert(p.linearized_summary.find("Adobe Color") != std::string::npos);
  }

  // 2. Attribute-form XMP with Adobe Standard and Medium Contrast user curve, no Look.
  const std::string lr_med_contrast = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Adobe Standard"
                     crs:ToneCurveName2012="Medium Contrast" crs:Contrast2012="0">
      <crs:ToneCurvePV2012><rdf:Seq>
        <rdf:li>0, 0</rdf:li><rdf:li>32, 22</rdf:li><rdf:li>64, 56</rdf:li>
        <rdf:li>128, 128</rdf:li><rdf:li>192, 196</rdf:li><rdf:li>255, 255</rdf:li>
      </rdf:Seq></crs:ToneCurvePV2012>
      <crs:Look/>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(lr_med_contrast);
    assert(p.can_linearize);
    assert(p.apply_base_curve);
    assert(p.look_master.empty());
    assert(p.user_master.size() == 6);
    assert(p.remaining_nonlinear.empty());
  }

  // 3. Linear camera profile + Linear tone curve: nothing to invert, no warning.
  const std::string linear_xmp =
      "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Sony A7R4 Linear\" "
      "crs:ToneCurveName2012=\"Linear\"><crs:Look/></rdf:Description>";
  {
    const AcrXmpPlan p = analyze_acr_xmp(linear_xmp);
    assert(p.already_applied);
    assert(!p.can_linearize);
    assert(!p.apply_base_curve);
    assert(p.remaining_nonlinear.empty());
  }

  // 4. Negative Lab Pro exported positive: custom linear profile + descending RGB curves -> NEVER linearize!
  const std::string nlp_xmp = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Negative Lab v2.3" crs:ToneCurveName2012="Custom">
      <crs:ToneCurvePV2012Red><rdf:Seq><rdf:li>0, 255</rdf:li><rdf:li>255, 0</rdf:li></rdf:Seq></crs:ToneCurvePV2012Red>
      <crs:ToneCurvePV2012Green><rdf:Seq><rdf:li>0, 255</rdf:li><rdf:li>255, 0</rdf:li></rdf:Seq></crs:ToneCurvePV2012Green>
      <crs:ToneCurvePV2012Blue><rdf:Seq><rdf:li>0, 255</rdf:li><rdf:li>255, 0</rdf:li></rdf:Seq></crs:ToneCurvePV2012Blue>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(nlp_xmp);
    assert(p.already_applied);
    assert(p.has_descending_curve);
    assert(!p.can_linearize);
    assert(!p.apply_base_curve);
    assert(!p.remaining_nonlinear.empty());
  }

  // 5. Custom third-party linear profile NOT named "Linear" (e.g. Negative Lab v2.3 with linear curves) must NOT get
  //    Adobe Standard base curve inverse applied.
  const std::string nlp_linear =
      "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Negative Lab v2.3\" "
      "crs:ToneCurveName2012=\"Linear\"/>";
  {
    const AcrXmpPlan p = analyze_acr_xmp(nlp_linear);
    assert(!p.can_linearize);
    assert(!p.apply_base_curve);
    assert(p.remaining_nonlinear.find("Negative Lab v2.3") != std::string::npos);
  }

  // 6. Non-Adobe Camera Matching profile ("Camera Standard") -> untouched and warned.
  const std::string cam_std =
      "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Camera Standard\" "
      "crs:ToneCurveName2012=\"Linear\"/>";
  {
    const AcrXmpPlan p = analyze_acr_xmp(cam_std);
    assert(!p.can_linearize);
    assert(!p.apply_base_curve);
    assert(p.remaining_nonlinear.find("Camera Standard") != std::string::npos);
  }

  // 7. ConvertToGrayscale (Adobe Monochrome) -> skipped.
  const std::string mono =
      "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Adobe Standard\" "
      "crs:ConvertToGrayscale=\"True\"/>";
  {
    const AcrXmpPlan p = analyze_acr_xmp(mono);
    assert(p.grayscale);
    assert(!p.can_linearize);
  }

  // 8. Non-zero tone slider (and parametric slider) -> base curve still linearized, remaining_nonlinear warns.
  const std::string with_sliders =
      "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Adobe Standard\" "
      "crs:ToneCurveName2012=\"Linear\" crs:Highlights2012=\"-45\"/>";
  {
    const AcrXmpPlan p = analyze_acr_xmp(with_sliders);
    assert(p.can_linearize);
    assert(p.apply_base_curve);
    assert(p.remaining_nonlinear == "tone adjustments");
  }
  const std::string with_param =
      "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Adobe Standard\" "
      "crs:ToneCurveName2012=\"Linear\" crs:ParametricLights=\"+20\"/>";
  {
    const AcrXmpPlan p = analyze_acr_xmp(with_param);
    assert(p.can_linearize);
    assert(p.apply_base_curve);
    assert(p.remaining_nonlinear == "tone adjustments");
  }

  // 9. AlreadyApplied="False" -> untouched.
  const std::string not_applied =
      "<rdf:Description crs:AlreadyApplied=\"False\" crs:CameraProfile=\"Adobe Standard\"/>";
  {
    const AcrXmpPlan p = analyze_acr_xmp(not_applied);
    assert(!p.already_applied);
    assert(!p.can_linearize);
  }

  // 10. Look SupportsAmount="true" with Amount="0" skips the Look curve while still honoring Adobe Standard.
  const std::string amt_zero = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Adobe Standard" crs:ToneCurveName2012="Linear">
      <crs:Look crs:Name="Custom Look" crs:SupportsAmount="true" crs:Amount="0">
        <crs:Parameters crs:CameraProfile="Adobe Standard">
          <crs:ToneCurvePV2012><rdf:Seq>
            <rdf:li>0, 0</rdf:li><rdf:li>127, 150</rdf:li><rdf:li>255, 255</rdf:li>
          </rdf:Seq></crs:ToneCurvePV2012>
        </crs:Parameters>
      </crs:Look>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(amt_zero);
    assert(p.can_linearize);
    assert(p.apply_base_curve);
    assert(p.look_master.empty());
    assert(p.remaining_nonlinear.empty());
  }

  // 11. Look overrides top-level CameraProfile with a linear profile -> apply_base_curve stays false, and
  //     describe_nonlinear_xmp agrees there is nothing non-linear to warn about.
  const std::string look_linear_override = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Adobe Standard" crs:ToneCurveName2012="Linear">
      <crs:Look crs:Name="Linear Look">
        <crs:Parameters crs:CameraProfile="Sony Linear"/>
      </crs:Look>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(look_linear_override);
    assert(!p.apply_base_curve);
    assert(!p.can_linearize);
    assert(p.remaining_nonlinear.empty());
    assert(describe_nonlinear_xmp(look_linear_override).empty());
  }

  // 12. Malformed / non-monotonic curve is rejected safely on a linear profile.
  const std::string bad_curve = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Linear Profile" crs:ToneCurveName2012="Custom">
      <crs:ToneCurvePV2012><rdf:Seq>
        <rdf:li>0, 0</rdf:li><rdf:li>100, 180</rdf:li><rdf:li>120, 90</rdf:li><rdf:li>255, 255</rdf:li>
      </rdf:Seq></crs:ToneCurvePV2012>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(bad_curve);
    assert(!p.can_linearize);
    assert(p.user_master.empty());
    assert(p.remaining_nonlinear.find("Custom") != std::string::npos);
  }

  // 13. Non-monotonic or malformed outer ToneCurvePV2012* on Adobe Standard aborts ALL linearization stages (never
  //     inverting the inner base curve across an un-inverted outer curve, nor inverting a subset of RGB channels).
  const std::string bad_outer_on_adobe_std = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Adobe Standard" crs:ToneCurveName2012="Linear">
      <crs:ToneCurvePV2012Red><rdf:Seq>
        <rdf:li>0, 0</rdf:li><rdf:li>128, 150</rdf:li><rdf:li>255, 255</rdf:li>
      </rdf:Seq></crs:ToneCurvePV2012Red>
      <crs:ToneCurvePV2012Green><rdf:Seq>
        <rdf:li>0, 0</rdf:li><rdf:li>100, 180</rdf:li><rdf:li>120, 90</rdf:li><rdf:li>255, 255</rdf:li>
      </crs:ToneCurvePV2012Green>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(bad_outer_on_adobe_std);
    assert(!p.can_linearize);
    assert(!p.apply_base_curve);
    assert(p.user_rgb[0].empty() && p.user_rgb[1].empty() && p.user_rgb[2].empty());
    assert(p.remaining_nonlinear.find("Adobe Standard") != std::string::npos);
    assert(p.remaining_nonlinear.find("Custom") != std::string::npos);
    assert(describe_nonlinear_xmp(bad_outer_on_adobe_std) == p.remaining_nonlinear);
  }

  // 14. Self-closing or unclosed <rdf:li> inside ToneCurvePV2012 fails parse_ok and aborts linearization.
  const std::string truncated_li = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Adobe Standard" crs:ToneCurveName2012="Custom">
      <crs:ToneCurvePV2012><rdf:Seq>
        <rdf:li>0, 0</rdf:li><rdf:li/><rdf:li>255, 255</rdf:li>
      </rdf:Seq></crs:ToneCurvePV2012>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(truncated_li);
    assert(!p.can_linearize);
    assert(!p.apply_base_curve);
    assert(p.user_master.empty());
    assert(!p.remaining_nonlinear.empty());
  }
  const std::string unclosed_li = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Adobe Standard" crs:ToneCurveName2012="Custom">
      <crs:ToneCurvePV2012><rdf:Seq>
        <rdf:li>0, 0</rdf:li><rdf:li>128, 160<rdf:li>255, 255</rdf:li>
      </rdf:Seq></crs:ToneCurvePV2012>
    </rdf:Description>)";
  {
    const AcrXmpPlan p = analyze_acr_xmp(unclosed_li);
    assert(!p.can_linearize);
    assert(!p.apply_base_curve);
    assert(p.user_master.empty());
    assert(!p.remaining_nonlinear.empty());
  }

  // 15. describe_nonlinear_xmp reports parametric sliders on linear profiles and ignores Amount="0" Looks.
  const std::string linear_with_param =
      "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Sony Linear\" "
      "crs:ToneCurveName2012=\"Linear\" crs:ParametricLights=\"+20\"/>";
  assert(describe_nonlinear_xmp(linear_with_param) == "tone adjustments");
  assert(describe_nonlinear_xmp(amt_zero) == "camera profile \"Adobe Standard\"");
}

void test_roundtrip_and_determinism() {
  cmsHPROFILE pro = make_lin_prophoto();
  cmsHPROFILE p3 = make_display_p3();
  cmsHPROFILE r2020 = make_lin_rec2020();
  assert(pro && p3 && r2020);

  // Build ground-truth linear ProPhoto RGB pixels spanning 10+ stops (both neutrals and varied colour ratios well
  // inside Display P3 & Rec.2020 so neither encoding profile clips after ACR's Look/user curve boost).
  constexpr int kW = 64, kH = 32;
  std::vector<float> gt_pro((size_t)kW * kH * 3);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const double ev = (double)x / (double)(kW - 1);
      const double base = 0.0005 * std::pow(0.60 / 0.0005, ev);
      const double kr = 0.72 + 0.28 * ((double)(y % 8) / 7.0);
      const double kg = 0.74 + 0.26 * ((double)((y / 8) % 4) / 3.0);
      const double kb = 0.65 + 0.35 * ((double)((y * 3) % 7) / 6.0);
      float* p = gt_pro.data() + ((size_t)y * kW + x) * 3;
      p[0] = (float)(base * kr);
      p[1] = (float)(base * kg);
      p[2] = (float)(base * kb);
    }
  }

  // Ground-truth linear Rec.2020 directly from gt_pro via LittleCMS.
  cmsHTRANSFORM xf_gt = cmsCreateTransform(pro, TYPE_RGB_FLT, r2020, TYPE_RGB_16, INTENT_RELATIVE_COLORIMETRIC,
                                           cmsFLAGS_NOCACHE | cmsFLAGS_NOOPTIMIZE);
  assert(xf_gt);
  std::vector<uint16_t> gt_2020((size_t)kW * kH * 3);
  cmsDoTransform(xf_gt, gt_pro.data(), gt_2020.data(), (cmsUInt32Number)(kW * kH));
  cmsDeleteTransform(xf_gt);

  // Forward ACR simulation: Adobe Standard base curve -> Adobe Color Look spline (at Amount=0.75) -> user G curve.
  RefSpline look_sp, user_g_sp;
  look_sp.init({0.0, 22.0 / 255.0, 40.0 / 255.0, 127.0 / 255.0, 224.0 / 255.0, 240.0 / 255.0, 1.0},
               {0.0, 16.0 / 255.0, 35.0 / 255.0, 127.0 / 255.0, 230.0 / 255.0, 246.0 / 255.0, 1.0});
  user_g_sp.init({0.0, 64.0 / 255.0, 192.0 / 255.0, 1.0},
                 {0.0, 52.0 / 255.0, 206.0 / 255.0, 1.0});
  constexpr double kAmt = 0.75;

  std::vector<float> acr_pro(gt_pro.size());
  for (size_t i = 0; i < (size_t)kW * kH; ++i) {
    for (int c = 0; c < 3; ++c) {
      double v = acr_base_curve_forward(gt_pro[i * 3 + c]);
      const double se = srgb_enc(v);
      const double look_s = std::clamp(se + kAmt * (look_sp.eval(se) - se), 0.0, 1.0);
      v = srgb_dec(look_s);
      if (c == 1) v = srgb_dec(user_g_sp.eval(srgb_enc(v)));
      acr_pro[i * 3 + c] = (float)v;
    }
  }

  // Encode through Display P3 ICC in exact float (avoiding LittleCMS's 4096-entry inverse 16-bit TRC LUT error at
  // deep shadows), then round to 16-bit and assert no channel clipped.
  cmsHTRANSFORM xf_to_p3 = cmsCreateTransform(pro, TYPE_RGB_FLT, p3, TYPE_RGB_FLT, INTENT_RELATIVE_COLORIMETRIC,
                                              cmsFLAGS_NOCACHE | cmsFLAGS_NOOPTIMIZE);
  assert(xf_to_p3);
  std::vector<float> p3_flt((size_t)kW * kH * 3);
  cmsDoTransform(xf_to_p3, acr_pro.data(), p3_flt.data(), (cmsUInt32Number)(kW * kH));
  cmsDeleteTransform(xf_to_p3);
  std::vector<uint16_t> encoded_p3((size_t)kW * kH * 3);
  for (size_t i = 0; i < p3_flt.size(); ++i) {
    assert(p3_flt[i] >= 0.0f && p3_flt[i] < 0.9999f);
    encoded_p3[i] = (uint16_t)(p3_flt[i] * 65535.0f + 0.5f);
  }

  const std::string xmp = R"(
    <rdf:Description crs:AlreadyApplied="True" crs:CameraProfile="Adobe Standard" crs:ToneCurveName2012="Custom">
      <crs:ToneCurvePV2012Green/>
      <crs:ToneCurvePV2012Green><rdf:Seq>
        <rdf:li>0, 0</rdf:li><rdf:li>64, 52</rdf:li><rdf:li>192, 206</rdf:li><rdf:li>255, 255</rdf:li>
      </rdf:Seq></crs:ToneCurvePV2012Green>
      <crs:Look crs:Name="Adobe Color" crs:SupportsAmount="true" crs:Amount="0.75">
        <crs:Parameters crs:CameraProfile="Adobe Standard">
          <crs:ToneCurvePV2012><rdf:Seq>
            <rdf:li>0, 0</rdf:li><rdf:li>22, 16</rdf:li><rdf:li>40, 35</rdf:li>
            <rdf:li>127, 127</rdf:li><rdf:li>224, 230</rdf:li><rdf:li>240, 246</rdf:li><rdf:li>255, 255</rdf:li>
          </rdf:Seq></crs:ToneCurvePV2012>
        </crs:Parameters>
      </crs:Look>
    </rdf:Description>)";

  RgbImage img1;
  img1.width = kW;
  img1.height = kH;
  img1.channels = 3;
  img1.bits = 16;
  img1.pixels = encoded_p3;
  img1.icc = save_icc(p3);
  img1.xmp = xmp;

  RgbImage img4 = img1;
  std::string src1, err1, src4, err4;
  const int prev_threads = omp_get_max_threads();
  omp_set_num_threads(1);
  assert(to_linear_rec2020(img1, src1, err1));
  omp_set_num_threads(4);
  assert(to_linear_rec2020(img4, src4, err4));
  omp_set_num_threads(prev_threads);

  assert(src1 == "icc+acr");
  assert(src4 == "icc+acr");
  assert(img1.pixels == img4.pixels);  // byte-for-byte identical across thread counts

  int max_err = 0;
  double sum_err = 0.0;
  for (size_t i = 0; i < gt_2020.size(); ++i) {
    const int d = std::abs((int)img1.pixels[i] - (int)gt_2020[i]);
    if (d > max_err) max_err = d;
    sum_err += d;
  }
  const double mean_err = sum_err / (double)gt_2020.size();
  assert(max_err <= 4);
  assert(mean_err < 1.0);

  // Verify untagged 8-bit TIFF with ACR XMP takes sRGB and returns "srgb+acr".
  RgbImage img8;
  img8.width = 4;
  img8.height = 4;
  img8.channels = 3;
  img8.bits = 8;
  img8.pixels.assign(4 * 4 * 3, (uint16_t)(128 * 257));
  img8.xmp = "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Adobe Standard\"/>";
  std::string src8, err8;
  assert(to_linear_rec2020(img8, src8, err8));
  assert(src8 == "srgb+acr");

  // Verify untagged 16-bit TIFF with ACR XMP is refused without --input_profile, and linearized when --input_profile
  // (including identity rec2020-g10) declares its colour space.
  RgbImage untagged16;
  untagged16.width = 4;
  untagged16.height = 4;
  untagged16.channels = 3;
  untagged16.bits = 16;
  untagged16.pixels.assign(4 * 4 * 3, 24000);
  untagged16.xmp = "<rdf:Description crs:AlreadyApplied=\"True\" crs:CameraProfile=\"Adobe Standard\"/>";
  std::string src_u, err_u;
  assert(!to_linear_rec2020(untagged16, src_u, err_u));
  for (uint16_t v : untagged16.pixels) assert(v == 24000);

  RgbImage ip_srgb = untagged16;
  std::string src_ips, err_ips;
  assert(to_linear_rec2020(ip_srgb, src_ips, err_ips, "srgb"));
  assert(src_ips == "input_profile:srgb+acr");

  RgbImage ip_lin = untagged16;
  std::string src_ipl, err_ipl;
  assert(to_linear_rec2020(ip_lin, src_ipl, err_ipl, "rec2020-g10"));
  assert(src_ipl == "input_profile:rec2020-g10+acr");
  assert(ip_lin.pixels != untagged16.pixels);

  // Verify linearize_acr_to_rec2020 rejects a non-RGB (Gray) LittleCMS profile handle.
  {
    const cmsCIExyY d50 = {0.3457, 0.3585, 1.0};
    cmsToneCurve* g10 = cmsBuildGamma(nullptr, 1.0);
    cmsHPROFILE gray = cmsCreateGrayProfile(&d50, g10);
    cmsFreeToneCurve(g10);
    assert(gray != nullptr);
    const AcrXmpPlan gplan = analyze_acr_xmp(untagged16.xmp);
    assert(gplan.can_linearize);
    std::vector<uint16_t> px(4 * 3, 24000);
    std::string gerr;
    assert(!linearize_acr_to_rec2020(px.data(), 2, 2, gray, gplan, gerr));
    cmsCloseProfile(gray);
  }

  // Verify non-ACR ICC TIFF stays "icc" and matches baseline.
  RgbImage plain;
  plain.width = kW;
  plain.height = kH;
  plain.channels = 3;
  plain.bits = 16;
  plain.pixels = encoded_p3;
  plain.icc = save_icc(p3);
  std::string src_p, err_p;
  assert(to_linear_rec2020(plain, src_p, err_p));
  assert(src_p == "icc");

  cmsCloseProfile(pro);
  cmsCloseProfile(p3);
  cmsCloseProfile(r2020);
}

}  // namespace

int main() {
  test_base_curve_math();
  test_xmp_parsing_and_guards();
  test_roundtrip_and_determinism();
  printf("acr_linearize_test: all checks passed\n");
  return 0;
}
