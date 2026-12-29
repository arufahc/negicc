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

// neg_process's print CLF: a density file's print on its print material (frame_print), the CLF's text that prints the
// file, and the print block of the file's metadata (print_clf.h).

#include "print/print_clf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "convert/clut_fit.h"
#include "nlohmann/json.hpp"
#include "print/grey_balance.h"
#include "print/print_icc.h"

namespace negicc {

// ---- The density file's print CLF (DESIGN.md 5.9) -------------------------------------------------------------------

std::string print_clf_nodes(const PrintMaterial& m, int curve_points, int cube, const ClutFit* clut_fit) {
  char buf[256];
  std::string s;
  s.reserve((size_t)cube * cube * cube * 40 + (size_t)curve_points * 40 + 4096);
  // log E = aim - (D - grey)
  s += "  <Matrix inBitDepth=\"32f\" outBitDepth=\"32f\">\n    <Array dim=\"3 4\">\n";
  for (int i = 0; i < 3; ++i) {
    snprintf(buf, sizeof buf, "      %d %d %d %.10g\n", i == 0 ? -1 : 0, i == 1 ? -1 : 0, i == 2 ? -1 : 0,
             m.aim[i] + m.grey_density);
    s += buf;
  }
  s += "    </Array>\n  </Matrix>\n";
  // Every value written is a finite number, or there is no CLF (an empty text): the exposure range, the curves' scale
  // and the cube.
  const double lo = m.log_exposure.front(), hi = m.log_exposure.back();
  if (!std::isfinite(hi - lo)) return {};
  snprintf(buf, sizeof buf,
           "  <Range inBitDepth=\"32f\" outBitDepth=\"32f\">\n    <minInValue>%.10g</minInValue>\n"
           "    <maxInValue>%.10g</maxInValue>\n    <minOutValue>0</minOutValue>\n    <maxOutValue>1</maxOutValue>\n"
           "  </Range>\n",
           lo, hi);
  s += buf;
  snprintf(buf, sizeof buf, "  <LUT1D inBitDepth=\"32f\" outBitDepth=\"32f\" interpolation=\"linear\">\n"
                            "    <Array dim=\"%d 3\">\n", curve_points);
  s += buf;
  double top = 0.0;
  for (int c = 0; c < 3; ++c) top = std::max(top, *std::max_element(m.curves[c].begin(), m.curves[c].end()));
  top = std::ceil(top * 10.0) / 10.0;
  if (!std::isfinite(top) || !std::isfinite(1.0 / top)) return {};
  for (int i = 0; i < curve_points; ++i) {
    const double x = lo + (hi - lo) * i / (curve_points - 1);
    snprintf(buf, sizeof buf, "      %.6g %.6g %.6g\n", interp(m.log_exposure, m.curves[0], x),
             interp(m.log_exposure, m.curves[1], x), interp(m.log_exposure, m.curves[2], x));
    s += buf;
  }
  s += "    </Array>\n  </LUT1D>\n";
  snprintf(buf, sizeof buf, "  <Matrix inBitDepth=\"32f\" outBitDepth=\"32f\">\n    <Array dim=\"3 3\">\n"
                            "      %.10g 0 0\n      0 %.10g 0\n      0 0 %.10g\n    </Array>\n  </Matrix>\n",
           1.0 / top, 1.0 / top, 1.0 / top);
  s += buf;
  snprintf(buf, sizeof buf, "  <LUT3D inBitDepth=\"32f\" outBitDepth=\"32f\" interpolation=\"tetrahedral\">\n"
                            "    <Array dim=\"%d %d %d 3\">\n", cube, cube, cube);
  s += buf;
  // The cube: dye amounts 0..top on each axis, blue changing fastest, to linear sRGB, relative to the paper's white:
  // each of X, Y and Z scaled by the viewing light's over the paper's (the ICC's media-relative colorimetry), so the
  // paper renders at the display's white, as the print ICC's picture does (pipeline.cc: the print's white).
  double paper[3], rel[3];
  print_paper_xyz(m, paper);
  for (int c = 0; c < 3; ++c) rel[c] = m.white[c] / paper[c];
  const size_t points = (size_t)cube * cube * cube;
  std::vector<double> rgb(points * 3);
  #pragma omp parallel for schedule(static)
  for (long long idx = 0; idx < (long long)points; ++idx) {
    const int b = (int)(idx % cube), g = (int)((idx / cube) % cube), r = (int)(idx / ((long long)cube * cube));
    const double amount[3] = {top * r / (cube - 1), top * g / (cube - 1), top * b / (cube - 1)};
    double xyz[3];
    amounts_to_xyz(m, amount, xyz);
    for (int c = 0; c < 3; ++c) xyz[c] *= rel[c];
    for (int c = 0; c < 3; ++c) {
      rgb[idx * 3 + c] = m.to_srgb[c * 3] * xyz[0] + m.to_srgb[c * 3 + 1] * xyz[1] + m.to_srgb[c * 3 + 2] * xyz[2];
    }
    // The print's CLUT fit, on linear sRGB as the picture's table carries it (clut_fit_profile_table). The CLF keeps
    // what lies outside [0, 1], so a channel there is not pulled back inside (keeps_outside).
    if (clut_fit) {
      const double in[3] = {rgb[idx * 3], rgb[idx * 3 + 1], rgb[idx * 3 + 2]};
      clut_fit->apply_linear_srgb(in, &rgb[idx * 3], nullptr, true);
    }
  }
  if (!std::all_of(rgb.begin(), rgb.end(), [](double v) { return std::isfinite(v); })) return {};
  for (size_t idx = 0; idx < points; ++idx) {
    snprintf(buf, sizeof buf, "      %.6g %.6g %.6g\n", rgb[idx * 3], rgb[idx * 3 + 1], rgb[idx * 3 + 2]);
    s += buf;
  }
  s += "    </Array>\n  </LUT3D>\n";
  // monCurveRev with exponent 2.4 and offset 0.055: the sRGB encoding (IEC 61966-2-1) as the Academy's Common LUT
  // Format v3.0 Exponent element writes it.
  s += "  <Exponent inBitDepth=\"32f\" outBitDepth=\"32f\" style=\"monCurveRev\">\n"
       "    <ExponentParams exponent=\"2.4\" offset=\"0.055\" />\n  </Exponent>\n";
  return s;
}

bool frame_print(const DensityRecord& rec, const PrintMaterial& material, FramePrint& out, std::string& err) {
  if (!rec.bundle || !rec.matrix) return err = "no bundle", false;
  const ProfileBundle& bundle = *rec.bundle;
  // The film model the bundle's density matrices were fitted on names the material's matrix for this film.
  const nlohmann::json fit_record = nlohmann::json::parse(bundle.density_fit_json, nullptr, false);
  const std::string film = fit_record.is_object() ? fit_record.value("film_dye_spectra", std::string()) : std::string();
  const PrintMaterial::ToPrint* to_print = material.to_print_for((int)rec.measure, film);
  if (!to_print) {
    const std::string& why = material.no_print_matrix[(int)rec.measure];
    return err = why.empty() ? "no print matrix for this measure and this film" : why, false;
  }
  const bool bracketless = bundle.targets.empty() || !bundle.has_scene_profiles;
  if (!bracketless && bundle.targets.empty()) return err = "the bundle has no brackets", false;
  if (bracketless && (!bundle.grey_balance.present || !bundle.density_matrix[kDensityApd].present)) {
    return err = "a bracketless bundle needs grey_balance_curves and an APD density matrix to print a CLF", false;
  }
  FramePrint p;
  p.id = material.id;
  p.name = material.name;
  p.grey_density = material.grey_density;
  p.own_greys = material.table_n > 0;
  p.tables = material.kind ? material.kind->clf_tables(material) : std::string();
  for (int k = 0; k < 9; ++k) p.to_print[k] = to_print->m[k];
  p.to_print_for = to_print->film;
  // The frame's bracket and exposure: the search's, else the middle bracket at its own exposure. A material with its
  // own print search (a density run with --print, on either light) takes that search's A, E and gains (below).
  p.searched = rec.has_balance && rec.balance_e > 0.0;
  p.bracket = p.searched ? rec.balance_target
                         : (bundle.targets.empty() ? std::string() : bundle.targets[bundle.targets.size() / 2].name);
  p.exposure = p.searched ? rec.balance_e : 1.0;
  const std::optional<DensityRecord::PrintSearch>& own = rec.print_search;
  const bool by_print = own.has_value() && bundle.grey_balance.present && bundle.density_matrix[kDensityApd].present;
  if (by_print) {
    p.searched = true;
    p.print_searched = true;
    p.bracket = own->bracket;
    p.exposure = own->e;
    p.a = own->a;
    p.gain_g = own->g;
    p.gain_b = own->b;
    p.scene = own->scene;
    p.clut_fit = own->clut_fit;
    p.converged = own->converged;
    p.steps = own->steps;
    for (int c = 0; c < 3; ++c) p.last_move[c] = own->last_move[c];
    p.above_knee = own->above_knee;
    for (int c = 0; c < 3; ++c) p.past_knee[c] = own->past_knee[c], p.past_cut[c] = own->past_cut[c];
    p.stopped_by = own->stopped_by;
    p.gains_held = own->gains_held;
    p.a0 = own->a0;
    p.target_l = own->target_l;
    for (int c = 0; c < 3; ++c) {
      p.above_white[c] = own->above_white[c];
      p.at_white[c] = own->at_white[c];
    }
    p.knobs = own->knobs;
    p.knobs_limited = own->knobs_limited;
    p.knob_base_a = own->knob_base_a;
    p.knob_base_g = own->knob_base_g;
    p.knob_base_b = own->knob_base_b;
    for (int c = 0; c < 3; ++c) p.knob_grey_lab[c] = own->knob_grey_lab[c];
    for (int c = 0; c < 3; ++c) p.knob_given[c] = own->knob_given[c];
  }
  const DensityBracket* bracket = nullptr;
  for (const DensityBracket& b : bundle.density_brackets) {
    if (!p.bracket.empty() && b.name == p.bracket) bracket = &b;
  }
  if (!bracket && !bracketless) {
    return err = "the bundle has no density_matrices.brackets entry for " + control_escaped(p.bracket) +
                 ": rebuild it with the profile-building tools", false;
  }
  // The exposure E multiplies the light's channels before the bracket's profile reads them: the film that the
  // profile reads as its mid grey is denser by log10(E) in every light channel, through the measure's matrix.
  // A bundle with the film's grey balance curve: the mid grey and the slopes are the curve's, as in its
  // print ICC.
  const double* m = rec.matrix->m;
  const double shift = std::log10(p.exposure);
  double light[3] = {bracket ? bracket->grey_light[0] : 0.0, bracket ? bracket->grey_light[1] : 0.0,
                     bracket ? bracket->grey_light[2] : 0.0};
  for (int c = 0; c < 3; ++c) p.slopes[c] = bracket ? bracket->slopes[c] : 1.0;
  if (by_print) {
    // The print at its own search's mid grey A, as the picture conversion renders it: the curve's grey and tangent at
    // A, and the brackets' tilt at A (print_tilt_at: linear in A between the two brackets around it, zero when
    // bracketless).
    curve_grey_at(bundle, p.a, light);
    curve_slopes_at(bundle, p.a, p.slopes);
    double t[3] = {0.0, 0.0, 0.0};
    if (!bracketless) print_tilt_at(bundle, p.a, t);
    for (int c = 0; c < 3; ++c) p.slopes[c] *= 1.0 + t[c];
    p.from_curve = true;
    // The CLF's grey balance curve node prints through the material's APD matrix, as the picture does.
    const PrintMaterial::ToPrint* apd = material.to_print_for(kDensityApd, film);
    if (!apd) return err = "no print matrix for APD and this film", false;
    for (int k = 0; k < 9; ++k) p.to_print_apd[k] = apd->m[k];
  } else if (bundle.grey_balance.present && bundle.density_matrix[kDensityApd].present) {
    if (bracket && !bracketless) {
      curve_grey(bundle, *bracket, light);
      curve_slopes(bundle, *bracket, p.slopes);
      // The bracket's tilt relative to the curve, as its print ICC's curves take it: (G_c - A_mid)(1 + t_c) has the
      // slope (1 + t_c) times the curve's at the mid grey.
      for (int c = 0; c < 3; ++c) p.slopes[c] *= 1.0 + bracket->tilt[c];
    } else {
      const double a_mid = synthetic_mid_apd(bundle);
      curve_grey_at(bundle, a_mid, light);
      curve_slopes_at(bundle, a_mid, p.slopes);
    }
    p.from_curve = true;
  } else if (!bracket || !bracket->has_slopes) {
    return err = "the bundle has neither grey_balance_curves nor slopes for " + control_escaped(p.bracket) +
                 ": rebuild it with the profile-building tools", false;
  }
  for (int c = 0; c < 3; ++c) {
    p.grey[c] = 0.0;
    for (int k = 0; k < 3; ++k) p.grey[c] += m[c * 3 + k] * (light[k] + shift);
  }
  out = p;
  return true;
}

// The density offsets bal the print CLF applies for the frame's colour balance, level included (the zero-sum offsets
// plus the mean taken out of them): from the material's own print search's gains when it has one, else from the
// picture conversion's search. False when there is no balance (bal is then zero).
static bool print_balance(const DensityRecord& rec, const FramePrint& print, double bal[3]) {
  DensityRecord own = rec;   // the material's own print search: its gains in place of the picture conversion's
  if (print.print_searched) {
    own.has_balance = true;
    own.balance_e = print.exposure;
    own.balance_g = print.gain_g;
    own.balance_b = print.gain_b;
  }
  double mean = 0.0;
  const bool balanced = density_balance_offset(own, bal, &mean);
  for (int c = 0; c < 3; ++c) bal[c] += mean;
  return balanced;
}

// A material with its own print search: the two nodes before the CLF's first matrix, and that matrix's numbers (a, b)
// on their output, so the CLF prints a grey of the film as the picture does all along the film's grey balance curve
// (bracket_print_curves, without the knee, the Paper_c step and n0's table):
//   1. Matrix "light density": the file's code x to each light channel's density as the print's curves read it,
//      d_c = (M_m^-1 D)_c - log10 E - log10 gain_c (D the measure's density, M_m the measure's matrix; E and the gains
//      the print search's), scaled from the curve's range [start, start + step (n - 1)] onto the LUT1D's [0, 1].
//   2. LUT1D "grey balance curve", 4096 points on that range: alpha_c = (G_c(d_c) - A)(1 + t_c(A)). Outside the range
//      the LUT1D holds its end values, as on_grid does for the picture's curves. With the print's fitted curves
//      (print.scene active, white light) green and blue take G_c(d'_c), d'_c = -log10(f_c(n0 10^-d_c / gain_c)
//      gain_c / n0), f_c the curve on the print's light signal (PrintSceneCurve::apply), as the picture's input curves
//      take them.
//   3. The frame's matrix on alpha: printing density = grey_density + P M_a (psi alpha), M_a the bundle's APD matrix,
//      P the material's APD print matrix, psi = M_a^-1 (1, 1, 1): its slope form with slopes 1 and grey 0.
// Empty when M_m or M_a cannot be inverted.
static std::string print_curve_nodes(const DensityRecord& rec, const FramePrint& print, double a[9], double b[3]) {
  const ProfileBundle& bundle = *rec.bundle;
  const GreyBalanceCurves& g = bundle.grey_balance;
  const DensityEncoding& e = rec.encoding;
  const double max_code = (double)e.max_code();
  size_t n = g.apd[0].size();
  for (int c = 1; c < 3; ++c) n = std::min(n, g.apd[c].size());
  const double lo = g.start, hi = g.start + g.step * (double)(n - 1), span = hi - lo;
  const double gains[3] = {1.0, print.gain_g, print.gain_b};
  const double n0 = bundle.normalization_target / 65535.0;
  // 1. code -> light density, scaled.
  double minv[9], m1[9], b1[3];
  if (!invert3(rec.matrix->m, minv)) return {};
  for (int c = 0; c < 3; ++c) {
    double off = -std::log10(print.exposure) - std::log10(gains[c]);
    for (int j = 0; j < 3; ++j) {
      m1[c * 3 + j] = minv[c * 3 + j] * max_code / (e.scale * e.k[j]) / span;
      off -= minv[c * 3 + j] * e.offset / (e.scale * e.k[j]);
    }
    b1[c] = (off - lo) / span;
  }
  // 2. the curve.
  double t[3];
  print_tilt_at(bundle, print.a, t);
  const int points = kPrintIccPoints;
  std::vector<double> lut((size_t)points * 3);
  for (int i = 0; i < points; ++i) {
    const double d = lo + span * (double)i / (points - 1);
    for (int c = 0; c < 3; ++c) {
      double dc = d;
      if (c > 0 && print.scene.active())
        dc = -std::log10(std::max(print.scene.apply(c, n0 * std::pow(10.0, -d) / gains[c]) * gains[c], 1e-7) / n0);
      lut[(size_t)i * 3 + c] = (on_grid(g.apd[c], g.start, g.step, dc) - print.a) * (1.0 + t[c]);
    }
  }
  // 3. the first matrix on alpha.
  const double* mapd = bundle.density_matrix[kDensityApd].m;
  double mi[9], w[3];
  if (!invert3(mapd, mi)) return {};
  for (int r = 0; r < 3; ++r) w[r] = mi[r * 3] + mi[r * 3 + 1] + mi[r * 3 + 2];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double ql = 0.0;
      for (int k = 0; k < 3; ++k) ql += print.to_print_apd[i * 3 + k] * mapd[k * 3 + j];
      a[i * 3 + j] = ql * w[j];
    }
    b[i] = print.grey_density;
  }
  char buf[320];
  std::string s = "  <Matrix id=\"negicc.print.light_density\" name=\"light density\" inBitDepth=\"32f\" "
                  "outBitDepth=\"32f\">\n    <Array dim=\"3 4\">\n";
  for (int i = 0; i < 3; ++i) {
    snprintf(buf, sizeof buf, "      %.10g %.10g %.10g %.10g\n", m1[i * 3], m1[i * 3 + 1], m1[i * 3 + 2], b1[i]);
    s += buf;
  }
  s += "    </Array>\n  </Matrix>\n";
  snprintf(buf, sizeof buf,
           "  <LUT1D id=\"negicc.print.grey_balance_curve\" name=\"grey balance curve\" inBitDepth=\"32f\" "
           "outBitDepth=\"32f\" interpolation=\"linear\">\n    <Array dim=\"%d 3\">\n", points);
  s += buf;
  for (int i = 0; i < points; ++i) {
    snprintf(buf, sizeof buf, "      %.8g %.8g %.8g\n", lut[(size_t)i * 3], lut[(size_t)i * 3 + 1], lut[(size_t)i * 3 + 2]);
    s += buf;
  }
  s += "    </Array>\n  </LUT1D>\n";
  // 2a. the correction of the print's greys (neutral_alpha), a 3D table on alpha: Range takes Paper_c's alpha grid
  // onto [0, 1] (holding alpha at its ends, as the picture's Paper_c does), and the LUT3D gives the corrected alpha on
  // kPrintIccCube points per axis, blue changing fastest.
  if (print.neutral) {
    const double alo = kPaperAlphaStart, ahi = kPaperAlphaStart + kPaperAlphaStep * (kPaperAlphaPoints - 1);
    snprintf(buf, sizeof buf,
             "  <Range id=\"negicc.print.alpha_range\" name=\"alpha range\" inBitDepth=\"32f\" "
             "outBitDepth=\"32f\">\n    <minInValue>%.10g</minInValue>\n    <maxInValue>%.10g</maxInValue>\n"
             "    <minOutValue>0</minOutValue>\n    <maxOutValue>1</maxOutValue>\n  </Range>\n", alo, ahi);
    s += buf;
    const int cube = kPrintIccCube;
    snprintf(buf, sizeof buf,
             "  <LUT3D id=\"negicc.print.neutral_greys\" name=\"neutral greys\" inBitDepth=\"32f\" "
             "outBitDepth=\"32f\" interpolation=\"tetrahedral\">\n    <Array dim=\"%d %d %d 3\">\n", cube, cube, cube);
    s += buf;
    // The nodes, their rows (r, g) shared among the program's threads (OMP_NUM_THREADS; no count of its own), each node
    // computed alone and stored in its place, then written in order: the text is identical at any thread count
    // (checked at 1 to 192, and with ThreadSanitizer at 4 and 16). Measured on a 192-thread machine (96 cores), the
    // nodes and their text: 0.47 s on 1 thread, 0.16 s on 4, 0.11 s on 8, 0.082 s on 16, 0.077 s on 32, 0.066 s on 96
    // and 0.070 s on 192, of which writing the text, on one thread, is about 0.06 s; on a Jetson Orin Nano (6 cores),
    // the nodes alone: 1.11 s on 1 thread, 0.30 s on 4, 0.20 s on 6.
    std::vector<double> nodes((size_t)cube * cube * cube * 3);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < cube; ++r)
      for (int gi = 0; gi < cube; ++gi)
        for (int bi = 0; bi < cube; ++bi) {
          const double al[3] = {alo + (ahi - alo) * r / (cube - 1), alo + (ahi - alo) * gi / (cube - 1),
                                alo + (ahi - alo) * bi / (cube - 1)};
          neutral_alpha(*print.neutral, al, &nodes[(((size_t)r * cube + gi) * cube + bi) * 3]);
        }
    for (size_t q = 0; q < nodes.size(); q += 3) {
      if (!std::isfinite(nodes[q]) || !std::isfinite(nodes[q + 1]) || !std::isfinite(nodes[q + 2])) return {};
      snprintf(buf, sizeof buf, "      %.8g %.8g %.8g\n", nodes[q], nodes[q + 1], nodes[q + 2]);
      s += buf;
    }
    s += "    </Array>\n  </LUT3D>\n";
  }
  return s;
}

std::string frame_print_clf(const DensityRecord& rec, const FramePrint& print, const std::string& nodes) {
  // x: the file's code / max code.  D_j = (x_j * max - offset) / (scale * k_j);  with the balance bal and the frame's
  // mid grey,  pd_i = grey_density + s_i * sum_j P_ij (D_j + bal_j - grey_j).
  //
  // bal is the whole of what the search's gains g and b do to the density, level included (the zero-sum offsets and
  // the mean taken out of them). The conversion renders as the chart's mid grey the film that is denser than it by
  // log10 E, log10 E g and log10 E b in the light's channels; with grey carrying log10 E and bal the rest, that film
  // comes out at grey_density in all three channels.
  const DensityEncoding& e = rec.encoding;
  const double max_code = (double)e.max_code();
  double bal[3];
  const bool balanced = print_balance(rec, print, bal);
  double a[9], b[3];
  for (int i = 0; i < 3; ++i) {
    double shift = 0.0;
    for (int j = 0; j < 3; ++j) {
      const double p = print.slopes[i] * print.to_print[i * 3 + j];
      a[i * 3 + j] = p * max_code / (e.scale * e.k[j]);
      shift += p * (bal[j] - print.grey[j] - e.offset / (e.scale * e.k[j]));
    }
    b[i] = print.grey_density + shift;
  }
  // Names come from a bundle and a print profile: escaped, and the text built without a fixed buffer.
  auto xml = [](const std::string& text) {
    std::string out;
    for (char ch : text) {
      switch (ch) {
        case '&': out += "&amp;"; break;
        case '<': out += "&lt;"; break;
        case '>': out += "&gt;"; break;
        case '"': out += "&quot;"; break;
        default: out += ch;
      }
    }
    return out;
  };
  auto num = [](const char* format, double a, double b, double c) {
    char text[96];
    snprintf(text, sizeof text, format, a, b, c);
    return std::string(text);
  };
  char buf[256];
  const std::string print_name = xml(print.name);
  std::string s = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  s += "<ProcessList id=\"negicc.print." + xml(print.id) + "\" name=\"" + print_name + "\" compCLFversion=\"3.0\">\n";
  snprintf(buf, sizeof buf, "%s density in %d bits, code = %d + %d k D", density_measure_name(rec.measure), e.bits,
           e.offset, e.scale);
  if (print.print_searched) {
    // The material's own print search: the CLF follows the picture along the film's grey balance curve.
    s += "  <Description>This frame (" + xml(rec.bundle_key) + ", " + buf + ") printed on " + print_name +
         ", as sRGB, as this material's own print search found it on this frame: exposure " +
         num("%.4f", print.exposure, 0.0, 0.0) + ", gains " + num("%.4f %.4f", print.gain_g, print.gain_b, 0.0) +
         " (green, blue), mid grey A " + num("%.4f", print.a, 0.0, 0.0) + " (the nearest bracket: " +
         xml(print.bracket) + "). The Matrix \"light density\" takes the file's code values to each light channel's "
         "density as the print reads it, with that exposure and those gains, scaled onto the film's grey balance "
         "curve's range; the LUT1D \"grey balance curve\" is that curve at A, times one plus the brackets' tilt at A "
         "(grey_relative.b, linear in A between the brackets)" +
         (print.scene.active() ? std::string(", on the light density after the print's own fitted green and blue "
                                             "curves (its white-light curve fit's)")
                               : std::string()) +
         "; " +
         // A table material's greys are its own: its CLF has no correction (print_curve_nodes).
         (print.neutral ? std::string("the Range \"alpha range\" and the LUT3D \"neutral greys\" correct that alpha so "
                                      "that the print's greys are neutral along the whole tone ramp, by less as a "
                                      "colour's chroma grows (none from C*ab 20), as the picture's table does; ")
                        : std::string()) +
         "the next Matrix takes it to the print's printing density. A grey of the film prints as the picture prints "
         "it, all along the curve. The density file holds none of this. Add a constant to the three offsets of the "
         "Matrix after the curve to print lighter (+) or darker (-), 0.30 a stop.</Description>\n";
  } else {
    s += "  <Description>This frame (" + xml(rec.bundle_key) + ", " + buf + ") printed on " + print_name +
         ", as sRGB. The first Matrix takes the file's code values to the print's printing density with the frame's "
         "colour balance, density offsets " + num("%+.4f %+.4f %+.4f", bal[0], bal[1], bal[2]) +
         (balanced ? "" : " (no balance was found: none applied)") + ", and slopes " +
         num("%.4f %.4f %.4f", print.slopes[0], print.slopes[1], print.slopes[2]) +
         " about the frame's mid grey, density " + num("%.4f %.4f %.4f", print.grey[0], print.grey[1], print.grey[2]) +
         ". " +
         (print.from_curve
              ? "The mid grey is the film's grey balance curve's grey at the green density of the chart's mid grey "
                "on the bracket " + xml(print.bracket) +
                    (print.searched ? " and at the exposure the picture conversion's search gave this frame"
                                    : " (no search: the middle bracket)") +
                    "; balanced, it prints as the print's mid grey. The slopes are that curve's contrast there "
                    "times one plus the bracket's tilt (grey_relative.b): they give the film's grey scale equal "
                    "contrast in the three channels"
              : "The mid grey is the chart's on the bracket " + xml(print.bracket) +
                    (print.searched ? " and at the exposure the picture conversion's search gave this frame"
                                    : " (no search: the middle bracket)") +
                    "; balanced, it prints as the print's mid grey. The slopes are the bracket's in the film's "
                    "profile: they give the film's grey scale equal contrast in the three channels") +
         ". The density file holds none of this. Add a constant to the three offsets of the first Matrix to print "
         "lighter (+) or darker (-), 0.30 a stop.</Description>\n";
  }
  s += "  <Description>" + xml(print.tables) + "</Description>\n";
  s += "  <InputDescriptor>density code values</InputDescriptor>\n  <OutputDescriptor>sRGB</OutputDescriptor>\n";
  if (print.print_searched) {
    const std::string curve = print_curve_nodes(rec, print, a, b);
    if (curve.empty()) return {};
    s += curve;
  }
  s += "  <Matrix inBitDepth=\"32f\" outBitDepth=\"32f\">\n    <Array dim=\"3 4\">\n";
  for (int i = 0; i < 3; ++i) {
    snprintf(buf, sizeof buf, "      %.10g %.10g %.10g %.10g\n", a[i * 3], a[i * 3 + 1], a[i * 3 + 2], b[i]);
    s += buf;
  }
  s += "    </Array>\n  </Matrix>\n";
  s += nodes;
  s += "</ProcessList>\n";
  return s;
}

DensityPrints density_prints(const DensityRecord& rec, const std::string& output, const PrintChoice& print) {
  DensityPrints out;
  if (print.material.empty()) return out;
  // The material asked for, with its settings and its matrices for the bundle's film.
  if (!rec.bundle) {
    out.error = "no print CLF for " + control_escaped(print.material) + ": no profile bundle";
    return out;
  }
  PrintMaterial material;
  std::string err;
  if (!load_print_material(print, *rec.bundle, material, err)) {
    out.error = "no print CLF for " + control_escaped(print.material) + ": " + err;
    return out;
  }
  if (!rec.bundle->film_model.present) {
    out.error = "no print CLF: the profile bundle has no film_model, which a print's matrix is computed from: rebuild "
                "it with the profile-building tools";
    return out;
  }
  FramePrint p;
  if (!frame_print(rec, material, p, err)) {
    out.error = "no print CLF for " + control_escaped(material.id) + ": " + err;
    return out;
  }
  // With its own print search the CLF carries the correction of the print's greys, as the picture's table does; a
  // table material's greys are its own, and its CLF carries none.
  if (p.print_searched && material.table_n == 0) {
    const double* m = apd_print_matrix(*rec.bundle, material);
    if (m) p.neutral = print_neutral(material, m, rec.bundle->density_matrix[kDensityApd].m);
    if (!p.neutral) {
      out.error = "no print CLF for " + control_escaped(material.id) + ": it has no print matrix for APD";
      return out;
    }
  }
  out.path = output + ".clf";
  out.frame = p;
  using nlohmann::ordered_json;
  ordered_json j;
  {
    // How the frame prints on the print material: computed for this frame, applied by the CLF beside the file.
    const double* t = p.to_print;
    j = {
        {"what", "how this frame prints on its print material: the frame's mid grey lands on the print's mid grey, "
                 "and the slopes give the film's grey scale equal contrast in the three channels. With the print's own "
                 "search, under either light, the mid grey A, the exposure and the gains are that "
                 "search's, and the mid grey and the slopes are the film's grey balance curve's at A "
                 "(density_matrices.grey_balance_curves). Otherwise the bracket and the exposure are the picture "
                 "conversion's search's; the mid grey and the slopes are the film's grey balance curve's at the "
                 "bracket's mid grey, or the bracket's in the profile set (density_matrices.brackets) "
                 "(grey_and_slopes_from). The curve's slopes are multiplied by one plus the brackets' tilt "
                 "(grey_relative.b) at the mid grey"},
        {"formula", "print density = 0.70 + slopes * (to_print_density @ (D + balance - frame_grey_density)), "
                    "balance = the print's balance where it has its own print search (balance, from its gains), else "
                    "suggested_balance.density_offset + density_offset_mean_removed"},
        {"applied", "no: the densities are as read. The CLF beside the file (<output>.clf) applies the balance, the "
                    "exposure and the slopes; apply them once, there or by hand, not both"},
        {"id", p.id},
        {"print", p.name},
        {"settings", ordered_json::parse(print_settings_record(material))},
        {"to_print_density", {{t[0], t[1], t[2]}, {t[3], t[4], t[5]}, {t[6], t[7], t[8]}}},
        {"to_print_density_for", p.to_print_for},
        {"bracket", p.bracket},
        {"bracket_from", p.print_searched ? "the print's own search on this frame, on this material (the bracket "
                                            "nearest its mid grey A, named only: the tilt is interpolated at A)"
                         : p.searched ? "the picture conversion's search on this frame"
                                      : "the middle bracket (no search)"},
        {"exposure", p.exposure},
        {"frame_grey_density", {p.grey[0], p.grey[1], p.grey[2]}},
        {"slopes", {p.slopes[0], p.slopes[1], p.slopes[2]}},
        {"grey_and_slopes_from", p.print_searched ? "the film's grey balance curve at the print's own mid grey A, "
                                                    "the slopes times one plus the brackets' tilt at A"
                                 : p.from_curve ? "the film's grey balance curve at the bracket's mid grey, the "
                                                  "slopes times one plus the bracket's tilt"
                                                : "the bracket's entry in the profile set"}};
    // With its own print search the CLF carries the correction of the print's greys (print_neutral), or says why not;
    // a table material's greys are its own.
    if (p.neutral)
      j["neutral_greys"] = p.neutral->not_held.empty() ? "held" : "not held: " + p.neutral->not_held;
    else if (p.print_searched && p.own_greys)
      j["neutral_greys"] = "the material's own";
    if (p.print_searched) {
      j["mid_grey_a"] = p.a;
      j["gains"] = {p.gain_g, p.gain_b};
      double bal[3];
      print_balance(rec, p, bal);
      j["balance"] = {bal[0], bal[1], bal[2]};   // the formula's balance, as the CLF applies it
      j["search"] = {{"a0", p.a0}, {"target_L", p.target_l},
                     {"converged", p.converged}, {"stopped_by", p.stopped_by}, {"steps", p.steps},
                     {"last_move", {p.last_move[0], p.last_move[1], p.last_move[2]}},
                     {"above_knee_pct", 100.0 * p.above_knee},
                     {"past_knee_pct", {100.0 * p.past_knee[0], 100.0 * p.past_knee[1], 100.0 * p.past_knee[2]}},
                     {"past_cut_pct", {100.0 * p.past_cut[0], 100.0 * p.past_cut[1], 100.0 * p.past_cut[2]}},
                     {"above_white_pct",
                      {100.0 * p.above_white[0], 100.0 * p.above_white[1], 100.0 * p.above_white[2]}},
                     {"at_white_pct", {100.0 * p.at_white[0], 100.0 * p.at_white[1], 100.0 * p.at_white[2]}}};
      if (p.gains_held) j["search"]["gains"] = kPrintGainsHeld;
      if (p.knobs) {
        j["knobs"] = {{"what", "--brightness, --tint and --warmth on this print: mid_grey_a and gains are the "
                               "moved ones (A, g and b solved on the print's profile, E held), from the search's"},
                      {"brightness", p.knob_given[0]}, {"tint", p.knob_given[1]}, {"warmth", p.knob_given[2]},
                      {"search", {{"a", p.knob_base_a}, {"g", p.knob_base_g}, {"b", p.knob_base_b}}},
                      {"grey_lab", {p.knob_grey_lab[0], p.knob_grey_lab[1], p.knob_grey_lab[2]}},
                      {"limited", p.knobs_limited}};
      }
    }
  }
  out.material = std::move(material);
  // A print file's name (a material's id) need not be UTF-8: written as the sidecar's writer writes it.
  out.metadata_json = j.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
  return out;
}

}  // namespace negicc
