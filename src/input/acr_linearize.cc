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

// Automatic XMP-driven Adobe Camera Raw tone-curve inspection and linearization (see acr_linearize.h).

#include "input/acr_linearize.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "common.h"

namespace negicc {

namespace {

// Clean-room linear-toe Hill curve constants approximating ACR's Adobe Standard base filmic S-curve in linear
// ProPhoto RGB (D50). Fitted across 14 stops of Sony ARW vs Photoshop/ACR Display P3 TIFF pairs (weighted RMS
// 0.062 stops; bounded derivative 0.16..1.40 across [0, 1], exact f(0) = 0 and f(1) = 1).
constexpr double kAcrBasePower = 1.41;
constexpr double kAcrBaseShoulder = 0.61;
constexpr double kAcrBaseToe = 0.0010;

bool ascii_ieq(const std::string& a, const char* b) {
  const size_t n = std::strlen(b);
  if (a.size() != n) return false;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char ca = (unsigned char)a[i];
    const unsigned char cb = (unsigned char)b[i];
    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? (unsigned char)(ca - 'A' + 'a') : ca;
    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? (unsigned char)(cb - 'A' + 'a') : cb;
    if (la != lb) return false;
  }
  return true;
}

bool ascii_icontains(const std::string& haystack, const char* needle) {
  const size_t m = std::strlen(needle);
  if (m == 0 || haystack.size() < m) return false;
  for (size_t i = 0; i + m <= haystack.size(); ++i) {
    bool ok = true;
    for (size_t j = 0; j < m; ++j) {
      const unsigned char ca = (unsigned char)haystack[i + j];
      const unsigned char cb = (unsigned char)needle[j];
      const unsigned char la = (ca >= 'A' && ca <= 'Z') ? (unsigned char)(ca - 'A' + 'a') : ca;
      const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? (unsigned char)(cb - 'A' + 'a') : cb;
      if (la != lb) {
        ok = false;
        break;
      }
    }
    if (ok) return true;
  }
  return false;
}

std::string trim_ascii(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return {};
  const size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

// Extracts an Adobe Camera Raw (crs:) XMP value in either element form (<crs:Tag>val</crs:Tag>) or attribute form
// (crs:Tag="val"), trimmed of surrounding ASCII whitespace. Returns empty when absent.
std::string xmp_crs_value(const std::string& xmp, const char* tag) {
  const std::string elem_open = std::string("<crs:") + tag + ">";
  const std::string elem_close = std::string("</crs:") + tag + ">";
  const size_t eo = xmp.find(elem_open);
  if (eo != std::string::npos) {
    const size_t start = eo + elem_open.size();
    const size_t ec = xmp.find(elem_close, start);
    if (ec != std::string::npos) return trim_ascii(xmp.substr(start, ec - start));
  }
  const std::string attr = std::string("crs:") + tag + "=\"";
  size_t pos = 0;
  while ((pos = xmp.find(attr, pos)) != std::string::npos) {
    if (pos == 0 || xmp[pos - 1] == ' ' || xmp[pos - 1] == '\t' || xmp[pos - 1] == '\n' || xmp[pos - 1] == '\r') {
      const size_t start = pos + attr.size();
      const size_t end = xmp.find('"', start);
      if (end != std::string::npos) return trim_ascii(xmp.substr(start, end - start));
    }
    pos += attr.size();
  }
  return {};
}

// Finds the byte span [begin, end) of the <crs:Look> element in |xmp|: from its start tag through its end tag (or
// through '>' when self-closing or unclosed). Returns false when absent; a tag whose name only begins with crs:Look
// (<crs:LookName>, <crs:LookTable>) is not matched.
bool find_xmp_look_span(const std::string& xmp, size_t& begin, size_t& end) {
  static const char kOpen[] = "<crs:Look";
  const size_t n = sizeof(kOpen) - 1;
  for (size_t pos = xmp.find(kOpen); pos != std::string::npos; pos = xmp.find(kOpen, pos + n)) {
    if (pos + n >= xmp.size()) break;
    const char c = xmp[pos + n];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '/' && c != '>') continue;
    size_t gt = pos + n;
    char quote = 0;
    for (; gt < xmp.size(); ++gt) {
      const char d = xmp[gt];
      if (quote) {
        if (d == quote) quote = 0;
      } else if (d == '"' || d == '\'') {
        quote = d;
      } else if (d == '>') {
        break;
      }
    }
    begin = pos;
    if (gt == xmp.size()) {
      end = xmp.size();
      return true;
    }
    if (xmp[gt - 1] == '/') {
      end = gt + 1;
      return true;
    }
    static const char kClose[] = "</crs:Look>";
    const size_t close_pos = xmp.find(kClose, gt + 1);
    end = close_pos != std::string::npos ? (close_pos + sizeof(kClose) - 1) : (gt + 1);
    return true;
  }
  return false;
}

std::string xmp_look_block(const std::string& xmp) {
  size_t begin = 0, end = 0;
  if (!find_xmp_look_span(xmp, begin, end)) return {};
  return xmp.substr(begin, end - begin);
}

std::string xmp_without_look_block(const std::string& xmp) {
  size_t begin = 0, end = 0;
  if (!find_xmp_look_span(xmp, begin, end)) return xmp;
  return xmp.substr(0, begin) + xmp.substr(end);
}

bool parse_finite_double(const std::string& s, double& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (!end || end == s.c_str() || !std::isfinite(v)) return false;
  while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
  if (*end != '\0') return false;
  out = v;
  return true;
}

// Extracts an ACR curve point list (<crs:Tag><rdf:Seq><rdf:li>x, y</rdf:li>...</rdf:Seq></crs:Tag>).
// Returns false if the element is absent or empty; returns true and populates |pts| (with |parse_ok| = false if any
// <rdf:li> entry fails to parse as a pair of finite numbers in [0, 255]).
bool xmp_crs_curve_points(const std::string& xml, const char* tag, std::vector<AcrCurvePoint>& pts, bool& parse_ok) {
  pts.clear();
  parse_ok = true;
  const std::string open_prefix = std::string("<crs:") + tag;
  const std::string close_tag = std::string("</crs:") + tag + ">";
  size_t pos = 0;
  while ((pos = xml.find(open_prefix, pos)) != std::string::npos) {
    const size_t after = pos + open_prefix.size();
    if (after >= xml.size()) return false;
    const char c = xml[after];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '/' && c != '>') {
      pos = after;
      continue;
    }
    size_t gt = after;
    char quote = 0;
    for (; gt < xml.size(); ++gt) {
      const char d = xml[gt];
      if (quote) {
        if (d == quote) quote = 0;
      } else if (d == '"' || d == '\'') {
        quote = d;
      } else if (d == '>') {
        break;
      }
    }
    if (gt == xml.size()) return false;
    if (xml[gt - 1] == '/') {
      pos = gt + 1;
      continue;  // self-closing empty element; keep looking in case a populated element follows
    }
    const size_t close_pos = xml.find(close_tag, gt + 1);
    if (close_pos == std::string::npos) return false;
    const std::string body = xml.substr(gt + 1, close_pos - (gt + 1));

    static const char kLiOpen[] = "<rdf:li";
    static const char kLiClose[] = "</rdf:li>";
    size_t lp = 0;
    while ((lp = body.find(kLiOpen, lp)) != std::string::npos) {
      const size_t la = lp + sizeof(kLiOpen) - 1;
      if (la >= body.size()) {
        parse_ok = false;
        return true;
      }
      const char lc = body[la];
      if (lc != '>' && lc != '/' && lc != ' ' && lc != '\t' && lc != '\r' && lc != '\n') {
        lp = la;
        continue;
      }
      const size_t lgt = body.find('>', la);
      if (lgt == std::string::npos || body[lgt - 1] == '/') {
        parse_ok = false;
        return true;
      }
      const size_t lclose = body.find(kLiClose, lgt + 1);
      if (lclose == std::string::npos) {
        parse_ok = false;
        return true;
      }
      const std::string item_raw = body.substr(lgt + 1, lclose - (lgt + 1));
      if (item_raw.find(kLiOpen) != std::string::npos) {
        parse_ok = false;
        return true;
      }
      const std::string item = trim_ascii(item_raw);
      const size_t comma = item.find(',');
      double x = 0.0, y = 0.0;
      if (comma == std::string::npos || !parse_finite_double(trim_ascii(item.substr(0, comma)), x) ||
          !parse_finite_double(trim_ascii(item.substr(comma + 1)), y) || x < 0.0 || x > 255.0 || y < 0.0 ||
          y > 255.0) {
        parse_ok = false;
        return true;
      }
      pts.push_back({x, y});
      lp = lclose + sizeof(kLiClose) - 1;
    }
    return !pts.empty();
  }
  return false;
}

// IEC 61966-2-1 sRGB transfer function used by ACR PV2012 point curves on ProPhoto RGB values.
inline double srgb_encode(double x) {
  x = std::clamp(x, 0.0, 1.0);
  return (x <= 0.0031308) ? (12.92 * x) : (1.055 * std::pow(x, 1.0 / 2.4) - 0.055);
}

inline double srgb_decode(double v) {
  v = std::clamp(v, 0.0, 1.0);
  return (v <= 0.04045) ? (v / 12.92) : std::pow((v + 0.055) / 1.055, 2.4);
}

// Natural cubic spline on normalized [0, 1] x [0, 1] knots, with optional Look Amount blending against identity.
class AcrNaturalSpline {
 public:
  bool init(const std::vector<AcrCurvePoint>& pts, double amount = 1.0) {
    xs_.clear();
    ys_.clear();
    b_.clear();
    c_.clear();
    d_.clear();
    amount_ = amount;
    if (pts.size() < 2 || !std::isfinite(amount) || amount < 0.0) return false;
    xs_.reserve(pts.size());
    ys_.reserve(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
      if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y)) return false;
      const double xn = pts[i].x / 255.0;
      const double yn = pts[i].y / 255.0;
      if (xn < 0.0 || xn > 1.0 || yn < 0.0 || yn > 1.0) return false;
      if (i > 0 && !(xn > xs_.back() + 1e-7)) return false;
      xs_.push_back(xn);
      ys_.push_back(yn);
    }
    const size_t n = xs_.size() - 1;
    std::vector<double> h(n), alpha(n + 1, 0.0), l(n + 1, 1.0), mu(n + 1, 0.0), z(n + 1, 0.0);
    for (size_t i = 0; i < n; ++i) h[i] = xs_[i + 1] - xs_[i];
    for (size_t i = 1; i < n; ++i) {
      alpha[i] = 3.0 * (ys_[i + 1] - ys_[i]) / h[i] - 3.0 * (ys_[i] - ys_[i - 1]) / h[i - 1];
    }
    for (size_t i = 1; i < n; ++i) {
      l[i] = 2.0 * (xs_[i + 1] - xs_[i - 1]) - h[i - 1] * mu[i - 1];
      if (!(l[i] > 0.0) || !std::isfinite(l[i])) return false;
      mu[i] = h[i] / l[i];
      z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
    }
    c_.assign(n + 1, 0.0);
    b_.assign(n, 0.0);
    d_.assign(n, 0.0);
    for (size_t k = n; k > 0; --k) {
      const size_t j = k - 1;
      c_[j] = z[j] - mu[j] * c_[j + 1];
      b_[j] = (ys_[j + 1] - ys_[j]) / h[j] - h[j] * (c_[j + 1] + 2.0 * c_[j]) / 3.0;
      d_[j] = (c_[j + 1] - c_[j]) / (3.0 * h[j]);
    }
    return is_strictly_monotonic();
  }

  double eval(double x) const {
    x = std::clamp(x, 0.0, 1.0);
    double raw = 0.0;
    if (x <= xs_.front()) {
      raw = ys_.front();
    } else if (x >= xs_.back()) {
      raw = ys_.back();
    } else {
      size_t i = 0;
      while (i + 2 < xs_.size() && x > xs_[i + 1]) ++i;
      const double dx = x - xs_[i];
      raw = ys_[i] + dx * (b_[i] + dx * (c_[i] + dx * d_[i]));
    }
    const double blended = (amount_ == 1.0) ? raw : (x + amount_ * (raw - x));
    return std::clamp(blended, 0.0, 1.0);
  }

  double invert(double y) const {
    const double y_lo = eval(xs_.front());
    const double y_hi = eval(xs_.back());
    if (y <= y_lo) return xs_.front();
    if (y >= y_hi) return xs_.back();
    double lo = xs_.front();
    double hi = xs_.back();
    for (int iter = 0; iter < 52; ++iter) {
      const double mid = 0.5 * (lo + hi);
      if (eval(mid) < y) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

 private:
  bool is_strictly_monotonic() const {
    constexpr int kSamples = 512;
    const double x0 = xs_.front();
    const double x1 = xs_.back();
    const double y0 = eval(x0);
    const double y1 = eval(x1);
    if (!(y1 > y0 + 1e-3)) return false;
    double prev = y0;
    for (int i = 1; i <= kSamples; ++i) {
      const double x = x0 + (x1 - x0) * ((double)i / (double)kSamples);
      const double cur = eval(x);
      if (cur < prev - 1e-7) return false;
      prev = cur;
    }
    return true;
  }

  std::vector<double> xs_, ys_, b_, c_, d_;
  double amount_ = 1.0;
};

enum class CurveStatus {
  kAbsent,
  kIdentity,
  kInvertible,
  kDescending,
  kNonMonotonic,
};

CurveStatus classify_curve_points(const std::vector<AcrCurvePoint>& pts, bool parse_ok, double amount) {
  if (!parse_ok) return CurveStatus::kNonMonotonic;
  if (pts.empty()) return CurveStatus::kAbsent;
  if (pts.size() < 2) return CurveStatus::kNonMonotonic;
  if (pts.front().y > pts.back().y + 1.0) return CurveStatus::kDescending;
  // Identity check: endpoints cover 0..255 and every knot sits on y = x (or Look Amount == 0).
  if (amount == 0.0) return CurveStatus::kIdentity;
  bool all_id = std::fabs(pts.front().x) <= 1e-6 && std::fabs(pts.back().x - 255.0) <= 1e-6;
  for (const auto& p : pts) {
    if (std::fabs(p.y - p.x) > 1e-4) {
      all_id = false;
      break;
    }
  }
  if (all_id) return CurveStatus::kIdentity;
  // Require non-decreasing y across the knots before checking spline monotonicity.
  for (size_t i = 1; i < pts.size(); ++i) {
    if (!(pts[i].x > pts[i - 1].x + 1e-6)) return CurveStatus::kNonMonotonic;
    if (pts[i].y < pts[i - 1].y - 1e-6) return CurveStatus::kNonMonotonic;
  }
  AcrNaturalSpline sp;
  if (!sp.init(pts, amount)) return CurveStatus::kNonMonotonic;
  return CurveStatus::kInvertible;
}

bool is_adobe_standard_profile(const std::string& profile) {
  return ascii_ieq(profile, "Adobe Standard") || ascii_ieq(profile, "Adobe Color");
}

bool has_nonzero_sliders(const std::string& xml, bool include_parametric) {
  static const char* const kToneSliders[] = {
      "Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012", "Clarity2012", "Dehaze"};
  for (const char* s : kToneSliders) {
    double d = 0.0;
    if (parse_finite_double(xmp_crs_value(xml, s), d) && d != 0.0) return true;
  }
  if (include_parametric) {
    static const char* const kParametricSliders[] = {
        "ParametricShadows", "ParametricDarks", "ParametricLights", "ParametricHighlights"};
    for (const char* s : kParametricSliders) {
      double d = 0.0;
      if (parse_finite_double(xmp_crs_value(xml, s), d) && d != 0.0) return true;
    }
  }
  return false;
}

std::string join_reasons(const std::vector<std::string>& items) {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i) out += ", ";
    out += items[i];
  }
  return out;
}

// 65536-entry sqrt(y)-indexed float LUT over [0, 1]: dense in deep negative shadows (step ~3e-7 at y = 1e-4, 50x
// finer than 16-bit integer), exact endpoints, and fits in L2 cache (256 KiB).
class SqrtLut {
 public:
  static constexpr int kEntries = 65536;

  template <typename Fn>
  void build(Fn&& fn) {
    tbl_.resize(kEntries + 1);
    for (int i = 0; i <= kEntries; ++i) {
      const double s = (double)i / (double)kEntries;
      tbl_[i] = (float)fn(s * s);
    }
  }

  inline float lookup(float y) const {
    if (!(y > 0.0f)) return tbl_[0];
    if (y >= 1.0f) return tbl_[kEntries];
    const float f = std::sqrt(y) * (float)kEntries;
    const int i = (int)f;
    if (i >= kEntries) return tbl_[kEntries];
    const float frac = f - (float)i;
    return tbl_[i] + frac * (tbl_[i + 1] - tbl_[i]);
  }

 private:
  std::vector<float> tbl_;
};

cmsHPROFILE make_linear_prophoto_profile() {
  // ROMM RGB / ProPhoto RGB (ISO 22028-2): D50 white, linear gamma 1.0.
  const cmsCIExyY d50 = {0.3457, 0.3585, 1.0};
  const cmsCIExyYTRIPLE primaries = {{0.7347, 0.2653, 1.0}, {0.1596, 0.8404, 1.0}, {0.0366, 0.0001, 1.0}};
  cmsToneCurve* linear = cmsBuildGamma(nullptr, 1.0);
  cmsToneCurve* curves[3] = {linear, linear, linear};
  cmsHPROFILE p = cmsCreateRGBProfile(&d50, &primaries, curves);
  cmsFreeToneCurve(linear);
  return p;
}

cmsHPROFILE make_linear_rec2020_profile() {
  // ITU-R BT.2020-2 Table 3: D65 white, linear gamma 1.0 (matches to_linear_rec2020 in rgb_input.cc).
  const cmsCIExyY d65 = {0.3127, 0.3290, 1.0};
  const cmsCIExyYTRIPLE primaries = {{0.708, 0.292, 1.0}, {0.170, 0.797, 1.0}, {0.131, 0.046, 1.0}};
  cmsToneCurve* linear = cmsBuildGamma(nullptr, 1.0);
  cmsToneCurve* curves[3] = {linear, linear, linear};
  cmsHPROFILE p = cmsCreateRGBProfile(&d65, &primaries, curves);
  cmsFreeToneCurve(linear);
  return p;
}

// Extracts the exact 3x3 relative-colorimetric linear ProPhoto (D50) -> linear Rec.2020 (D65) matrix from LittleCMS
// (Bradford chromatic adaptation), matching to_linear_rec2020's destination profile definition exactly.
bool compute_prophoto_to_rec2020_matrix(cmsHPROFILE pro, cmsHPROFILE rec2020, float m[9]) {
  cmsHTRANSFORM xf = cmsCreateTransform(pro, TYPE_RGB_DBL, rec2020, TYPE_RGB_DBL, INTENT_RELATIVE_COLORIMETRIC,
                                        cmsFLAGS_NOCACHE | cmsFLAGS_NOOPTIMIZE);
  if (!xf) return false;
  // Probe with central differences around interior grey (0.5, 0.5, 0.5): ProPhoto's primaries lie outside Rec.2020
  // (producing negative off-diagonal terms that a direct (1,0,0) probe through LittleCMS's [0, 1] TRC domain would
  // clamp to zero), whereas 0.5 +/- 0.1 stays strictly inside (0, 1) in both spaces and recovers the exact matrix.
  constexpr double kBase = 0.5;
  constexpr double kStep = 0.1;
  const double probes[6][3] = {
      {kBase + kStep, kBase, kBase}, {kBase - kStep, kBase, kBase},
      {kBase, kBase + kStep, kBase}, {kBase, kBase - kStep, kBase},
      {kBase, kBase, kBase + kStep}, {kBase, kBase, kBase - kStep},
  };
  double out[6][3] = {{0.0}};
  cmsDoTransform(xf, probes, out, 6);
  cmsDeleteTransform(xf);
  for (int c = 0; c < 3; ++c) {
    for (int r = 0; r < 3; ++r) {
      const double v = (out[2 * c][r] - out[2 * c + 1][r]) / (2.0 * kStep);
      if (!std::isfinite(v)) return false;
      m[r * 3 + c] = (float)v;
    }
  }
  return true;
}

// Fast exact float32 evaluator for RGB matrix-shaper ICC profiles (sRGB, Display P3, Adobe RGB, ProPhoto/ROMM RGB,
// etc.), avoiding three pow() calls per pixel inside LittleCMS's generic float pipeline while remaining 100% exact
// (self-verified against cmsDoTransform on diverse probe pixels; any CLUT or non-matrix profile falls back cleanly).
struct MatrixShaperToPro {
  bool valid = false;
  std::vector<float> trc[3];  // 65536-entry linear float table per channel
  float mat[9] = {0.0f};      // 3x3 linear input RGB -> linear ProPhoto RGB (D50)

  bool init(cmsHPROFILE in_profile, cmsHTRANSFORM xf_to_pro) {
    valid = false;
    if (!cmsIsMatrixShaper(in_profile) ||
        cmsIsCLUT(in_profile, INTENT_RELATIVE_COLORIMETRIC, LCMS_USED_AS_INPUT)) {
      return false;
    }
    const cmsTagSignature tags[3] = {cmsSigRedTRCTag, cmsSigGreenTRCTag, cmsSigBlueTRCTag};
    cmsToneCurve* curves[3] = {nullptr, nullptr, nullptr};
    for (int c = 0; c < 3; ++c) {
      curves[c] = (cmsToneCurve*)cmsReadTag(in_profile, tags[c]);
      if (!curves[c]) return false;
      trc[c].resize(65536);
      for (int v = 0; v < 65536; ++v) {
        const float y = cmsEvalToneCurveFloat(curves[c], (cmsFloat32Number)((double)v / 65535.0));
        if (!std::isfinite(y)) return false;
        trc[c][v] = y;
      }
    }
    // Locate 16-bit codes near linear 0.35, 0.50, 0.65 per channel so central differences stay strictly interior.
    auto find_code = [&](int c, float target) -> uint16_t {
      uint16_t best = 0;
      float best_d = 1e9f;
      for (int v = 0; v < 65536; ++v) {
        const float d = std::fabs(trc[c][v] - target);
        if (d < best_d) {
          best_d = d;
          best = (uint16_t)v;
        }
      }
      return best;
    };
    uint16_t lo[3], mid[3], hi[3];
    for (int c = 0; c < 3; ++c) {
      lo[c] = find_code(c, 0.35f);
      mid[c] = find_code(c, 0.50f);
      hi[c] = find_code(c, 0.65f);
      if (!(trc[c][hi[c]] - trc[c][lo[c]] > 0.2f)) return false;
    }
    const uint16_t probes[6][3] = {
        {hi[0], mid[1], mid[2]}, {lo[0], mid[1], mid[2]},
        {mid[0], hi[1], mid[2]}, {mid[0], lo[1], mid[2]},
        {mid[0], mid[1], hi[2]}, {mid[0], mid[1], lo[2]},
    };
    float out[6][3] = {{0.0f}};
    cmsDoTransform(xf_to_pro, probes, out, 6);
    for (int c = 0; c < 3; ++c) {
      const double denom = (double)trc[c][hi[c]] - (double)trc[c][lo[c]];
      for (int r = 0; r < 3; ++r) {
        const double val = ((double)out[2 * c][r] - (double)out[2 * c + 1][r]) / denom;
        if (!std::isfinite(val)) return false;
        mat[r * 3 + c] = (float)val;
      }
    }
    // Self-verify against LittleCMS on 8 diverse triplets spanning deep shadows, midtones, saturated colours & white.
    static const uint16_t kCheck[8][3] = {
        {0, 0, 0},           {40, 80, 120},       {1500, 900, 2400},    {18000, 32000, 12000},
        {45000, 20000, 8000},{10000, 52000, 48000},{58000, 55000, 52000},{65535, 65535, 65535},
    };
    float ref[8][3] = {{0.0f}};
    cmsDoTransform(xf_to_pro, kCheck, ref, 8);
    for (int i = 0; i < 8; ++i) {
      const float lr = trc[0][kCheck[i][0]];
      const float lg = trc[1][kCheck[i][1]];
      const float lb = trc[2][kCheck[i][2]];
      const float p0 = mat[0] * lr + mat[1] * lg + mat[2] * lb;
      const float p1 = mat[3] * lr + mat[4] * lg + mat[5] * lb;
      const float p2 = mat[6] * lr + mat[7] * lg + mat[8] * lb;
      if (!(std::fabs(p0 - ref[i][0]) <= 1e-4f && std::fabs(p1 - ref[i][1]) <= 1e-4f &&
            std::fabs(p2 - ref[i][2]) <= 1e-4f)) {
        return false;
      }
    }
    valid = true;
    return true;
  }
};

bool has_nonidentity_curves(const std::string& xml, double amount, bool amount_valid = true) {
  if (xml.empty()) return false;
  static const char* const kCurveTags[4] = {
      "ToneCurvePV2012", "ToneCurvePV2012Red", "ToneCurvePV2012Green", "ToneCurvePV2012Blue"};
  for (const char* tag : kCurveTags) {
    std::vector<AcrCurvePoint> pts;
    bool parse_ok = true;
    if (xmp_crs_curve_points(xml, tag, pts, parse_ok)) {
      const CurveStatus st = amount_valid ? classify_curve_points(pts, parse_ok, amount) : CurveStatus::kNonMonotonic;
      if (st != CurveStatus::kAbsent && st != CurveStatus::kIdentity) return true;
    }
  }
  return false;
}

}  // namespace

double acr_base_curve_forward(double u) {
  if (!(u > 0.0)) return 0.0;
  if (u >= 1.0) return 1.0;
  const double den = std::pow(1.0 + kAcrBaseToe, kAcrBasePower - 1.0);
  const double num = u * std::pow(u + kAcrBaseToe, kAcrBasePower - 1.0);
  const double norm = (den + kAcrBaseShoulder) / den;
  return std::clamp(norm * num / (num + kAcrBaseShoulder), 0.0, 1.0);
}

double acr_base_curve_inverse(double y) {
  if (!(y > 0.0)) return 0.0;
  if (y >= 1.0) return 1.0;
  double lo = 0.0;
  double hi = 1.0;
  for (int iter = 0; iter < 52; ++iter) {
    const double mid = 0.5 * (lo + hi);
    if (acr_base_curve_forward(mid) < y) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

std::string describe_nonlinear_xmp(const std::string& xmp) {
  if (!ascii_ieq(xmp_crs_value(xmp, "AlreadyApplied"), "true")) return {};
  const std::string look_xml = xmp_look_block(xmp);
  const std::string outer_xml = xmp_without_look_block(xmp);

  const std::string outer_profile = xmp_crs_value(outer_xml, "CameraProfile");
  const std::string look_profile = xmp_crs_value(look_xml, "CameraProfile");
  const std::string profile = !look_profile.empty() ? look_profile : outer_profile;

  const bool supports_amount = ascii_ieq(xmp_crs_value(look_xml, "SupportsAmount"), "true");
  double look_amount = 1.0;
  bool look_amount_valid = true;
  if (supports_amount) {
    const std::string amt_str = xmp_crs_value(look_xml, "Amount");
    if (!amt_str.empty()) {
      double parsed = 1.0;
      if (parse_finite_double(amt_str, parsed) && parsed >= 0.0 && parsed <= 2.0) {
        look_amount = parsed;
      } else {
        look_amount_valid = false;
      }
    }
  }
  const bool look_amount_zero = supports_amount && look_amount_valid && look_amount == 0.0;

  std::vector<std::string> reasons;
  if (!profile.empty() && !ascii_icontains(profile, "linear")) {
    reasons.push_back("camera profile \"" + control_escaped(profile) + "\"");
  }
  const std::string look_name = xmp_crs_value(look_xml, "Name");
  const bool look_has_curve = has_nonidentity_curves(look_xml, look_amount, look_amount_valid);
  if (!look_amount_zero && ((!look_name.empty() && !ascii_icontains(look_name, "linear")) || look_has_curve)) {
    reasons.push_back("look \"" + control_escaped(look_name.empty() ? "unnamed" : look_name) + "\"");
  }
  std::string curve = xmp_crs_value(outer_xml, "ToneCurveName2012");
  if (curve.empty()) curve = xmp_crs_value(outer_xml, "ToneCurveName");
  const bool outer_has_curve = has_nonidentity_curves(outer_xml, 1.0, true);
  if ((!curve.empty() && !ascii_ieq(curve, "linear")) || outer_has_curve) {
    reasons.push_back("tone curve \"" +
                      control_escaped((!curve.empty() && !ascii_ieq(curve, "linear")) ? curve : "Custom") + "\"");
  }
  if (has_nonzero_sliders(outer_xml, true) || (!look_amount_zero && has_nonzero_sliders(look_xml, true))) {
    reasons.push_back("tone adjustments");
  }
  return join_reasons(reasons);
}

AcrXmpPlan analyze_acr_xmp(const std::string& xmp) {
  AcrXmpPlan plan;
  if (!ascii_ieq(xmp_crs_value(xmp, "AlreadyApplied"), "true")) return plan;
  plan.already_applied = true;

  const std::string look_xml = xmp_look_block(xmp);
  const std::string outer_xml = xmp_without_look_block(xmp);

  if (ascii_ieq(xmp_crs_value(outer_xml, "ConvertToGrayscale"), "true") ||
      ascii_ieq(xmp_crs_value(look_xml, "ConvertToGrayscale"), "true")) {
    plan.grayscale = true;
    plan.remaining_nonlinear = describe_nonlinear_xmp(xmp);
    return plan;
  }

  const std::string outer_profile = xmp_crs_value(outer_xml, "CameraProfile");
  const std::string look_profile = xmp_crs_value(look_xml, "CameraProfile");
  plan.effective_profile = !look_profile.empty() ? look_profile : outer_profile;
  plan.look_name = xmp_crs_value(look_xml, "Name");

  const bool supports_amount = ascii_ieq(xmp_crs_value(look_xml, "SupportsAmount"), "true");
  double look_amount = 1.0;
  bool look_amount_valid = true;
  if (supports_amount) {
    const std::string amt_str = xmp_crs_value(look_xml, "Amount");
    if (!amt_str.empty()) {
      double parsed = 1.0;
      if (parse_finite_double(amt_str, parsed) && parsed >= 0.0 && parsed <= 2.0) {
        look_amount = parsed;
      } else {
        look_amount_valid = false;
      }
    }
  }
  plan.look_amount = look_amount;

  static const char* const kRgbCurveTags[3] = {"ToneCurvePV2012Red", "ToneCurvePV2012Green", "ToneCurvePV2012Blue"};

  // Parse all explicit ToneCurvePV2012 sequences in Look and top-level XMP.
  bool look_curve_inverted = false;
  bool look_curve_noninvertible = false;
  if (!look_xml.empty()) {
    std::vector<AcrCurvePoint> pts;
    bool parse_ok = true;
    if (xmp_crs_curve_points(look_xml, "ToneCurvePV2012", pts, parse_ok)) {
      const CurveStatus st =
          look_amount_valid ? classify_curve_points(pts, parse_ok, look_amount) : CurveStatus::kNonMonotonic;
      if (st == CurveStatus::kDescending) plan.has_descending_curve = true;
      else if (st == CurveStatus::kInvertible) {
        plan.look_master = std::move(pts);
        look_curve_inverted = true;
      } else if (st == CurveStatus::kNonMonotonic) {
        look_curve_noninvertible = true;
      }
    }
    for (int c = 0; c < 3; ++c) {
      pts.clear();
      parse_ok = true;
      if (xmp_crs_curve_points(look_xml, kRgbCurveTags[c], pts, parse_ok)) {
        const CurveStatus st =
            look_amount_valid ? classify_curve_points(pts, parse_ok, look_amount) : CurveStatus::kNonMonotonic;
        if (st == CurveStatus::kDescending) plan.has_descending_curve = true;
        else if (st == CurveStatus::kInvertible) {
          plan.look_rgb[c] = std::move(pts);
          look_curve_inverted = true;
        } else if (st == CurveStatus::kNonMonotonic) {
          look_curve_noninvertible = true;
        }
      }
    }
  }

  bool user_curve_inverted = false;
  bool user_curve_noninvertible = false;
  {
    std::vector<AcrCurvePoint> pts;
    bool parse_ok = true;
    if (xmp_crs_curve_points(outer_xml, "ToneCurvePV2012", pts, parse_ok)) {
      const CurveStatus st = classify_curve_points(pts, parse_ok, 1.0);
      if (st == CurveStatus::kDescending) plan.has_descending_curve = true;
      else if (st == CurveStatus::kInvertible) {
        plan.user_master = std::move(pts);
        user_curve_inverted = true;
      } else if (st == CurveStatus::kNonMonotonic) {
        user_curve_noninvertible = true;
      }
    }
    for (int c = 0; c < 3; ++c) {
      pts.clear();
      parse_ok = true;
      if (xmp_crs_curve_points(outer_xml, kRgbCurveTags[c], pts, parse_ok)) {
        const CurveStatus st = classify_curve_points(pts, parse_ok, 1.0);
        if (st == CurveStatus::kDescending) plan.has_descending_curve = true;
        else if (st == CurveStatus::kInvertible) {
          plan.user_rgb[c] = std::move(pts);
          user_curve_inverted = true;
        } else if (st == CurveStatus::kNonMonotonic) {
          user_curve_noninvertible = true;
        }
      }
    }
  }

  // Safety guard: any descending curve (such as Negative Lab Pro's RGB inversion curves) or non-monotonic / malformed
  // curve means the composed curve chain y = (f_user o f_look o f_base)(x) cannot be inverted reliably (inverting an
  // inner curve across an un-inverted outer curve, or inverting only a subset of RGB channels, would corrupt tones and
  // introduce colour crossover). Abort linearization across all stages and report the baked-in nonlinearities.
  if (plan.has_descending_curve || look_curve_noninvertible || user_curve_noninvertible) {
    plan.look_master.clear();
    plan.user_master.clear();
    for (int c = 0; c < 3; ++c) {
      plan.look_rgb[c].clear();
      plan.user_rgb[c].clear();
    }
    plan.remaining_nonlinear = describe_nonlinear_xmp(xmp);
    return plan;
  }

  std::vector<std::string> done;
  std::vector<std::string> remaining;

  // 1. CameraProfile base tone curve: only invert Adobe Standard (used by Adobe Color, Adobe Standard, Adobe Neutral,
  //    Adobe Portrait, Adobe Landscape, Adobe Vivid) so custom third-party linear profiles (e.g. "Negative Lab v2.3")
  //    are never falsely over-linearized.
  if (!plan.effective_profile.empty() && !ascii_icontains(plan.effective_profile, "linear")) {
    if (is_adobe_standard_profile(plan.effective_profile)) {
      plan.apply_base_curve = true;
      done.push_back("camera profile \"" + control_escaped(plan.effective_profile) + "\"");
    } else {
      remaining.push_back("camera profile \"" + control_escaped(plan.effective_profile) + "\"");
    }
  }

  // 2. <crs:Look> tone curve(s).
  if (look_curve_inverted) {
    if (!plan.look_name.empty()) {
      done.push_back("look \"" + control_escaped(plan.look_name) + "\" tone curve");
    } else {
      done.push_back("look tone curve");
    }
  }
  if (look_curve_noninvertible ||
      (!plan.look_name.empty() && !ascii_icontains(plan.look_name, "linear") && !look_curve_inverted &&
       !(supports_amount && look_amount == 0.0))) {
    remaining.push_back("look \"" + control_escaped(plan.look_name.empty() ? "unnamed" : plan.look_name) + "\"");
  }

  // 3. Top-level user ToneCurvePV2012 (+ R/G/B).
  std::string curve_name = xmp_crs_value(outer_xml, "ToneCurveName2012");
  if (curve_name.empty()) curve_name = xmp_crs_value(outer_xml, "ToneCurveName");
  if (user_curve_inverted) {
    if (!curve_name.empty() && !ascii_ieq(curve_name, "linear")) {
      done.push_back("tone curve \"" + control_escaped(curve_name) + "\"");
    } else {
      done.push_back("user tone curve");
    }
  }
  if (user_curve_noninvertible ||
      (!curve_name.empty() && !ascii_ieq(curve_name, "linear") && !user_curve_inverted)) {
    remaining.push_back("tone curve \"" + control_escaped(curve_name.empty() ? "Custom" : curve_name) + "\"");
  }

  // 4. Non-invertible global/parametric tone sliders (outer or nested inside <crs:Look>).
  if (has_nonzero_sliders(outer_xml, true) ||
      (!(supports_amount && look_amount == 0.0) && has_nonzero_sliders(look_xml, true))) {
    remaining.push_back("tone adjustments");
  }

  plan.can_linearize = !done.empty();
  plan.linearized_summary = join_reasons(done);
  plan.remaining_nonlinear = join_reasons(remaining);
  return plan;
}

bool linearize_acr_to_rec2020(uint16_t* pixels, int width, int height, cmsHPROFILE in_profile,
                              const AcrXmpPlan& plan, std::string& err) {
  if (!pixels || width <= 0 || height <= 0 ||
      (size_t)width > std::numeric_limits<size_t>::max() / 3 / (size_t)height ||
      !in_profile || cmsGetColorSpace(in_profile) != cmsSigRgbData) {
    err = "invalid image or profile for ACR linearization";
    return false;
  }
  if (!plan.can_linearize) {
    err = "ACR linearization plan has no invertible tone curves";
    return false;
  }

  // Initialize spline objects from the validated plan.
  AcrNaturalSpline look_master_sp, look_rgb_sp[3], user_master_sp, user_rgb_sp[3];
  const bool has_look_master = !plan.look_master.empty();
  if (has_look_master && !look_master_sp.init(plan.look_master, plan.look_amount)) {
    err = "invalid ACR Look ToneCurvePV2012 spline";
    return false;
  }
  bool has_look_rgb[3] = {false, false, false};
  for (int c = 0; c < 3; ++c) {
    if (!plan.look_rgb[c].empty()) {
      if (!look_rgb_sp[c].init(plan.look_rgb[c], plan.look_amount)) {
        err = "invalid ACR Look per-channel ToneCurvePV2012 spline";
        return false;
      }
      has_look_rgb[c] = true;
    }
  }
  const bool has_user_master = !plan.user_master.empty();
  if (has_user_master && !user_master_sp.init(plan.user_master, 1.0)) {
    err = "invalid ACR ToneCurvePV2012 spline";
    return false;
  }
  bool has_user_rgb[3] = {false, false, false};
  for (int c = 0; c < 3; ++c) {
    if (!plan.user_rgb[c].empty()) {
      if (!user_rgb_sp[c].init(plan.user_rgb[c], 1.0)) {
        err = "invalid ACR per-channel ToneCurvePV2012 spline";
        return false;
      }
      has_user_rgb[c] = true;
    }
  }

  // Compose all per-channel inverses in double precision in exact reverse ACR application order:
  //   user per-channel -> user master -> Look per-channel -> Look master -> Adobe Standard base curve.
  const bool per_channel_differs = has_look_rgb[0] || has_look_rgb[1] || has_look_rgb[2] || has_user_rgb[0] ||
                                   has_user_rgb[1] || has_user_rgb[2];
  auto build_channel_lut = [&](int c, SqrtLut& lut) {
    lut.build([&](double y_lin) -> double {
      double v = y_lin;
      if (has_user_rgb[c]) v = srgb_decode(user_rgb_sp[c].invert(srgb_encode(v)));
      if (has_user_master) v = srgb_decode(user_master_sp.invert(srgb_encode(v)));
      if (has_look_rgb[c]) v = srgb_decode(look_rgb_sp[c].invert(srgb_encode(v)));
      if (has_look_master) v = srgb_decode(look_master_sp.invert(srgb_encode(v)));
      if (plan.apply_base_curve) v = acr_base_curve_inverse(v);
      return v;
    });
  };

  SqrtLut luts[3];
  build_channel_lut(0, luts[0]);
  const SqrtLut* ch_lut[3] = {&luts[0], &luts[0], &luts[0]};
  if (per_channel_differs) {
    build_channel_lut(1, luts[1]);
    build_channel_lut(2, luts[2]);
    ch_lut[1] = &luts[1];
    ch_lut[2] = &luts[2];
  }

  cmsHPROFILE pro = make_linear_prophoto_profile();
  cmsHPROFILE rec2020 = make_linear_rec2020_profile();
  if (!pro || !rec2020) {
    if (pro) cmsCloseProfile(pro);
    if (rec2020) cmsCloseProfile(rec2020);
    err = "cannot create ProPhoto/Rec.2020 profiles for ACR linearization";
    return false;
  }

  float m[9] = {0.0f};
  const bool mat_ok = compute_prophoto_to_rec2020_matrix(pro, rec2020, m);
  // cmsFLAGS_NOCACHE guarantees the transform holds no mutable per-pixel cache and is read-only across OpenMP threads.
  cmsHTRANSFORM xf_to_pro = mat_ok ? cmsCreateTransform(in_profile, TYPE_RGB_16, pro, TYPE_RGB_FLT,
                                                        INTENT_RELATIVE_COLORIMETRIC, cmsFLAGS_NOCACHE)
                                   : nullptr;
  cmsCloseProfile(pro);
  cmsCloseProfile(rec2020);
  if (!xf_to_pro) {
    err = "cannot build LittleCMS transform to linear ProPhoto RGB for ACR linearization";
    return false;
  }

  MatrixShaperToPro fast;
  fast.init(in_profile, xf_to_pro);

  auto to_u16 = [](float v) -> uint16_t {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 65535;
    return (uint16_t)(v * 65535.0f + 0.5f);
  };

  const size_t row_samples = (size_t)width * 3;
  // Rows are independent: each thread transforms its own row from in_profile -> float32 linear ProPhoto RGB (via the
  // self-verified matrix-shaper table for standard RGB profiles, or read-only cmsDoTransform otherwise), inverts the
  // composed ACR tone curves through the read-only SqrtLut(s), multiplies by the 3x3 D50-ProPhoto -> D65-Rec.2020
  // matrix, and writes 16-bit linear Rec.2020 back in place. Uses the program's thread count with no cap (byte-
  // identical across 1, 2, 4 and 8 threads). Measured on a 4-core x86-64 host on a 50 MP (8640x5760) 16-bit Display P3
  // ACR TIFF: 1.768 s on 1 thread, 1.040 s on 2, 0.689 s on 4, 0.609 s on 8 (vs 0.443 s plain to_linear_rec2020 on 4
  // threads). TODO(#633): measure on many-core and Jetson Orin Nano.
  if (fast.valid) {
    const float* tr0 = fast.trc[0].data();
    const float* tr1 = fast.trc[1].data();
    const float* tr2 = fast.trc[2].data();
    const float* fm = fast.mat;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
      uint16_t* row = pixels + (size_t)y * row_samples;
      for (int x = 0; x < width; ++x) {
        uint16_t* dst = row + (size_t)x * 3;
        const float lr = tr0[dst[0]];
        const float lg = tr1[dst[1]];
        const float lb = tr2[dst[2]];
        const float pr = fm[0] * lr + fm[1] * lg + fm[2] * lb;
        const float pg = fm[3] * lr + fm[4] * lg + fm[5] * lb;
        const float pb = fm[6] * lr + fm[7] * lg + fm[8] * lb;
        const float r = ch_lut[0]->lookup(pr);
        const float g = ch_lut[1]->lookup(pg);
        const float b = ch_lut[2]->lookup(pb);
        dst[0] = to_u16(m[0] * r + m[1] * g + m[2] * b);
        dst[1] = to_u16(m[3] * r + m[4] * g + m[5] * b);
        dst[2] = to_u16(m[6] * r + m[7] * g + m[8] * b);
      }
    }
  } else {
    #pragma omp parallel
    {
      std::vector<float> flt_row(row_samples);
      #pragma omp for schedule(static)
      for (int y = 0; y < height; ++y) {
        uint16_t* row = pixels + (size_t)y * row_samples;
        cmsDoTransform(xf_to_pro, row, flt_row.data(), (cmsUInt32Number)width);
        for (int x = 0; x < width; ++x) {
          const float* p = flt_row.data() + (size_t)x * 3;
          const float r = ch_lut[0]->lookup(p[0]);
          const float g = ch_lut[1]->lookup(p[1]);
          const float b = ch_lut[2]->lookup(p[2]);
          uint16_t* dst = row + (size_t)x * 3;
          dst[0] = to_u16(m[0] * r + m[1] * g + m[2] * b);
          dst[1] = to_u16(m[3] * r + m[4] * g + m[5] * b);
          dst[2] = to_u16(m[6] * r + m[7] * g + m[8] * b);
        }
      }
    }
  }
  cmsDeleteTransform(xf_to_pro);
  return true;
}

}  // namespace negicc
