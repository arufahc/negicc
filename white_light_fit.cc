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


#include "negicc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <atomic>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

const char* to_string(FixedPointStatus status) {
  switch (status) {
    case FixedPointStatus::kConverged: return "CONVERGED";
    case FixedPointStatus::kDiverged: return "DIVERGED";
    case FixedPointStatus::kMaxIters: return "MAX_ITERS";
  }
  return "";
}

const char* to_string(ClipFallbackOutcome outcome) {
  switch (outcome) {
    case ClipFallbackOutcome::kNotNeeded: return "not needed";
    case ClipFallbackOutcome::kNotScreened: return "next bracket not screened";
    case ClipFallbackOutcome::kNotAdmissible: return "next bracket not admissible";
    case ClipFallbackOutcome::kClipsTooMuch: return "clip ratio";
    case ClipFallbackOutcome::kShiftsLightness: return "L* shift";
    case ClipFallbackOutcome::kWorseResidual: return "residual";
    case ClipFallbackOutcome::kTaken: return "taken";
  }
  return "";
}

// Writes the --probe_intent file (search_common.cc; search_common.h leaves nlohmann's JSON out).
bool write_probe_file(const std::string& path, const nlohmann::json& doc, size_t n_renders, bool verbose);

namespace {

// Ranking and metering depth: the cost, per stop, of a scene that overflows an infeasible bracket's calibrated range.
constexpr float SLACK_PENALTY_SCALE = 0.5f;
// The gains (g, b) the bootstrap meters and renders at: before any intent field exists the search needs fixed, roughly
// neutral gains (the station's).
constexpr float BOOTSTRAP_G = 1.10f, BOOTSTRAP_B = 1.15f;
// Clip fallback thresholds (see ClipFallbackOutcome).
constexpr float CLIP_FALLBACK_CLIP_TAU = 3e-4f;
constexpr float CLIP_FALLBACK_CLIP_RATIO = 0.5f;
constexpr float CLIP_FALLBACK_DL_MIN = -4.5f, CLIP_FALLBACK_DL_MAX = 0.5f;
constexpr float CLIP_FALLBACK_RESID_TOL = 0.10f;

// The centre the search's exposure penalty pulls E toward (compute_penalties: 5 log2(E / centre)^2), or 0 for none. For
// a bracket whose usable range is inverted (the scene overflows it by more than the two tolerances together) there is
// no pull. Its window, ordered, runs from E = e_max x 2^1.2, where the shadows sit exactly at their tolerance and the
// highlights carry all the overflow, to E = e_min / 2^1.5, where the reverse holds; outside it one end is sacrificed
// more than needed while the other is already inside. Where to stand among those compromises is the question the intent
// field answers, so inside the window the field decides E, with the white-clip penalty kept and the window's two ends
// as its bounds. A pull toward e_center would answer it with "split the overflow equally in log E": on a night scene of
// 8.1 EV that puts E in the middle of the scene's log range, a picture with a median of L* 2.
float pull_centre(const Enclosure& c) { return c.usable_inverted ? 0.0f : c.e_center; }

// Brackets whose grey wedge spans at least 0.75 of the largest tonal capacity (at least three kept), when the
// bundle has five or more: a bracket that calibrates a much shorter range than the best ones cannot hold a whole
// scene, so it is not worth screening.
std::vector<int> filter_admissible_targets(const ProfileBundle& bundle) {
  const int n = bundle.targets.size();
  std::vector<int> out;
  if (n < 5) {
    for (int i = 0; i < n; ++i) out.push_back(i);
    return out;
  }
  float max_c = 0.0f;
  for (const auto& t : bundle.targets) max_c = std::max(max_c, t.tonal_capacity_ev);
  for (int i = 0; i < n; ++i) {
    if (bundle.targets[i].tonal_capacity_ev >= 0.75f * max_c) out.push_back(i);
  }
  if (out.size() < 3) {
    std::vector<int> ranked(n);
    for (int i = 0; i < n; ++i) ranked[i] = i;
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
      return bundle.targets[a].tonal_capacity_ev > bundle.targets[b].tonal_capacity_ev;
    });
    out.assign(ranked.begin(), ranked.begin() + 3);
    std::sort(out.begin(), out.end());
  }
  return out;
}

// The E (see ConversionParams) at which the scene vector p, with gains g and b, renders at L* 50 through the
// bracket: the metered exposure. A bisection on log2 E over [-6, 6] that stops at |L* - 50| <= 0.1. Its 25
// halvings, the station's count, resolve E to 12 / 2^25 stop, far below that tolerance, so they only cap the loop.
bool exposure_for_lightness(const GreyPoint& gp, const float p[3], float g, float b, float& e_out) {
  constexpr float TARGET = 50.0f, TOL = 0.1f;
  constexpr int MAX_BISECTIONS = 25;
  const float base_t[3] = {p[0], p[1] * g, p[2] * b};
  float lo = -6.0f, hi = 6.0f;
  for (int i = 0; i < MAX_BISECTIONS; ++i) {
    const float mid = 0.5f * (lo + hi);
    const float E = std::pow(2.0f, mid);
    const float t[3] = {E * base_t[0], E * base_t[1], E * base_t[2]};
    const float L = gp.lstar(t);
    if (std::fabs(L - TARGET) <= TOL) {
      e_out = E;
      return true;
    }
    if (L > TARGET) lo = mid;
    else hi = mid;
  }
  const float E = std::pow(2.0f, 0.5f * (lo + hi));
  const float t[3] = {E * base_t[0], E * base_t[1], E * base_t[2]};
  e_out = E;
  return std::fabs(gp.lstar(t) - TARGET) <= TOL;
}

// The largest per-channel share (0..1) of a render above the bracket's ceiling.
float max_excess(const ClipStats& c) { return std::max({c.exc[0], c.exc[1], c.exc[2]}) / 100.0f; }

// A screened bracket with its enclosure.
struct Screened {
  ScreeningResult result;
  Enclosure enclosure;
};

// A metered bracket: its E for L* 50 (e_met), the window [lo, hi] E is searched in, and the depth of e_met inside
// that window in stops, less SLACK_PENALTY_SCALE per stop of overflow on an infeasible bracket. The deepest bracket
// (its metered E furthest from the ends of its search window) renders the bootstrap alone when E is pinned.
struct Depth {
  Enclosure cand;
  float e_met, depth, lo, hi;
};

// What the steps of the Auto search (search_conversion_params) share: the frame and its scale, set before Step 1, and
// what each step hands on to the next.
struct SceneSearchState {
  SceneSearchState(const ProfileBundle& bundle_in, const ParamSearchOptions& opts_in,
                   const negicc::RgbView& frame_in, SearchFrame& fr_in, ParamSearchResult& out_in,
                   float scan_shutter_s_in, float scan_iso_in)
      : bundle(bundle_in), opts(opts_in), frame(frame_in), fr(fr_in), out(out_in), stats(fr_in.stats()),
        verbose(opts_in.verbose), white_light(!bundle_in.has_crosstalk), scan_shutter_s(scan_shutter_s_in),
        scan_iso(scan_iso_in), e_norm(fr_in.e_norm()) {}

  const ProfileBundle& bundle;
  const ParamSearchOptions& opts;
  const negicc::RgbView& frame;
  SearchFrame& fr;
  ParamSearchResult& out;
  const FrameStats& stats;
  const bool verbose;
  const bool white_light;
  const float scan_shutter_s, scan_iso;
  const float e_norm;

  // Step 1 (enclose_brackets): the scene's green range in the enclosure's units, the pins, and each bracket's
  // enclosure.
  float g_lo_ref = 0.0f, g_hi_ref = 0.0f;
  bool pin_target = false, pin_e = false;
  float boot_g = 0.0f, boot_b = 0.0f, pin_e_search = 0.0f;
  std::vector<Enclosure> enclosure;
  std::vector<std::array<float, 4>> probe_params_search;  // --probe_params in the search's units
  // Step 2 (meter_brackets): the pool of brackets, the metered ones, the bootstrap and its field.
  std::vector<Enclosure> pool;
  std::vector<Depth> depths;
  Enclosure cand1;
  float e1_init = 0.0f;
  std::vector<uint8_t> preview;
  std::vector<float> mu1, sig1;
  std::map<int, std::vector<float>> boot_corrections;
  // Steps 3 and 4 (screen_brackets, run_tournament): the screening, the tournament's runs and the chosen run.
  std::vector<Screened> screening;
  std::vector<FixedPointResult> adaptive;
  FixedPointResult chosen;
  ConversionParams params;
  // Step 5 (try_clip_fallback): its clip pass at sRGB 242, which the highlight pullback reads.
  ClipStats hc0{};

  std::string name_of(int target_idx) const { return bundle.targets[target_idx].name; }
};

// Step 1: the enclosure of each bracket (on white-light bundles, g_lo and g_hi are scaled by e_norm into reference
// station ADU units; on TriLED, raw g_lo and g_hi are kept for bit-exact station parity), the pins, the check of
// --probe_params against the search's windows, and the log of the brackets.
bool enclose_brackets(SceneSearchState& ss) {
  const ProfileBundle& bundle = ss.bundle;
  const ParamSearchOptions& opts = ss.opts;
  const negicc::RgbView& frame = ss.frame;
  SearchFrame& fr = ss.fr;
  ParamSearchResult& out = ss.out;
  const FrameStats& stats = ss.stats;
  const bool verbose = ss.verbose;
  const bool white_light = ss.white_light;
  const float e_norm = ss.e_norm;
  auto name_of = [&](int target_idx) { return ss.name_of(target_idx); };

  const float g_lo = std::max(1.0f, stats.g_lo);
  const float g_hi = std::max(g_lo + 1.0f, stats.g_hi);
  const float g_scale = white_light ? e_norm : 1.0f;
  const float g_lo_ref = ss.g_lo_ref = g_lo * g_scale;
  const float g_hi_ref = ss.g_hi_ref = g_hi * g_scale;
  out.g_lo = g_lo;
  out.g_hi = g_hi;
  out.scene_ev = std::log2(g_hi / g_lo);
  // The pins (ParamSearchOptions): the bracket, and E (in the search's units), g and b.
  const bool pin_target = ss.pin_target = opts.pin_target >= 0;
  const bool pin_e = ss.pin_e = (opts.pin_mask & PIN_E) != 0;
  ss.boot_g = (opts.pin_mask & PIN_G) ? opts.pin_g : BOOTSTRAP_G;
  ss.boot_b = (opts.pin_mask & PIN_B) ? opts.pin_b : BOOTSTRAP_B;
  const float pin_e_search = ss.pin_e_search = white_light ? opts.pin_e : opts.pin_e * e_norm;
  fr.set_pins(opts.pin_mask, pin_e_search, opts.pin_g, opts.pin_b);
  if (pin_target && opts.pin_target >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! The pinned bracket " << opts.pin_target << " is not in the bundle" << std::endl;
    return false;
  }
  std::vector<Enclosure>& enclosure = ss.enclosure;
  if (pin_target) {
    // The pinned bracket alone, admissible or not: it is the only one metered, screened and searched.
    Enclosure r;
    if (bracket_enclosure(bundle.targets[opts.pin_target], opts.pin_target, g_lo_ref, g_hi_ref, r)) {
      enclosure.push_back(r);
    }
  } else {
    for (int i : filter_admissible_targets(bundle)) {
      Enclosure r;
      if (bracket_enclosure(bundle.targets[i], i, g_lo_ref, g_hi_ref, r)) {
        enclosure.push_back(r);
      }
    }
  }
  if (enclosure.empty()) {
    std::cerr << (pin_target ? "ERROR! The pinned bracket has no patch readings"
                             : "ERROR! No bracket of the bundle has patch readings") << std::endl;
    return false;
  }
  // --probe_intent: each --probe_params set's E is the conversion's (as -E and a record give it), converted here to
  // the search's units as -E is (pin_e_search): times e_norm on TriLED, as the float product the search forms, and
  // unchanged on white light. Before anything is rendered, each set's E at each stop must lie in the window the
  // search's steps keep its bracket's E in, bracket_enclosure's search_lo .. search_hi (every bracket's, metered or
  // not), widened to the pinned E when E is pinned, where the search stays. Only the highlight pullback's partial
  // correction, after the steps, can take a result's E below it. One float step beyond each end is let through: a
  // record keeps the conversion's E, E / e_norm rounded to a float, and that times e_norm comes back to the search's
  // E or to the float next to it.
  std::vector<std::array<float, 4>>& probe_params_search = ss.probe_params_search;
  probe_params_search = opts.probe_params;
  for (auto& p : probe_params_search)
    if (!white_light) p[1] = p[1] * e_norm;
  for (size_t si = 0; !opts.probe_path.empty() && si < probe_params_search.size(); ++si) {
    const auto& given = opts.probe_params[si];
    const auto& p = probe_params_search[si];
    const int t = (int)p[0];
    Enclosure enc;
    if (t < 0 || t >= (int)bundle.targets.size() ||
        !bracket_enclosure(bundle.targets[t], t, g_lo_ref, g_hi_ref, enc)) {
      continue;
    }
    const float lo = pin_e ? std::min(enc.search_lo, pin_e_search) : enc.search_lo;
    const float hi = pin_e ? std::max(enc.search_hi, pin_e_search) : enc.search_hi;
    for (const float stop : opts.probe_stops) {
      const float e = p[1] * std::pow(2.0f, stop);
      if (e >= std::nextafter(lo, 0.0f) && e <= std::nextafter(hi, HUGE_VALF)) continue;
      std::ostringstream os;
      os << "ERROR! --probe_params set " << si << " (" << t << "," << general(given[1], 6) << ","
         << general(given[2], 6) << "," << general(given[3], 6) << "): E "
         << general(given[1] * std::pow(2.0f, stop), 6) << " at stop " << general(stop, 4);
      if (white_light) {
        os << " is outside bracket " << control_escaped(name_of(t)) << "'s E range " << general(lo, 6) << " to "
           << general(hi, 6)
           << " (on white light the conversion's E is the search's; e_norm " << general(e_norm, 6)
           << " does not enter)";
      } else {
        os << " is E " << general(e, 6) << " in the search's units (times e_norm " << general(e_norm, 6)
           << "), outside bracket " << control_escaped(name_of(t)) << "'s E range " << general(lo, 6) << " to "
           << general(hi, 6)
           << " in the search's units, " << general(lo / e_norm, 6) << " to " << general(hi / e_norm, 6)
           << " in the conversion's";
      }
      std::cerr << os.str() << std::endl;
      return false;
    }
  }
  if (verbose && (pin_target || opts.pin_mask)) {
    std::ostringstream os;
    os << "Auto: pinned:";
    if (pin_target) os << " " << control_escaped(name_of(opts.pin_target));
    if (pin_e) os << " E " << general(opts.pin_e, 6);
    if (opts.pin_mask & PIN_G) os << " g " << general(opts.pin_g, 6);
    if (opts.pin_mask & PIN_B) os << " b " << general(opts.pin_b, 6);
    std::cout << os.str() << "\n";
  }

  if (verbose) {
    std::ostringstream os;
    os << "Auto: frame " << frame.width << "x" << frame.height << " (half size, upright), crop "
       << fr.inner_crop().w << "x" << fr.inner_crop().h << ", grid " << stats.grid_w << "x" << stats.grid_h
       << "\n";
    os << "Auto: scene green " << fixed(g_lo, 1) << ".." << fixed(g_hi, 1) << " (" << fixed(out.scene_ev, 2)
       << " EV), scan " << general(ss.scan_shutter_s, 6) << " s ISO " << fixed(ss.scan_iso, 0) << ", e_norm "
       << general(e_norm, 6) << "\n";
    os << "  bracket            E_min     E_max  slack_EV   fill  feasible admissible\n";
    for (const auto& r : enclosure) {
      os << "  " << std::left << std::setw(14) << control_escaped(name_of(r.target_idx)) << std::right << "  "
         << std::setw(8)
         << fixed(r.e_min, 4) << "  " << std::setw(8) << fixed(r.e_max, 4) << "  " << std::setw(8)
         << fixed(r.slack_ev, 3, true) << "  " << std::setw(5) << fixed(r.fill_ratio, 3) << "  " << std::setw(8)
         << (r.feasible ? "yes" : "no") << " " << std::setw(10) << (r.admissible ? "yes" : "no") << "\n";
    }
    std::cout << os.str();
  }
  return true;
}

// Step 2: meter each admissible bracket to L* 50; the bootstrap field is the mean over every metered bracket's
// render. It sets the frame's lightness target.
bool meter_brackets(SceneSearchState& ss) {
  const ProfileBundle& bundle = ss.bundle;
  SearchFrame& fr = ss.fr;
  const FrameStats& stats = ss.stats;
  const bool verbose = ss.verbose;
  const bool pin_e = ss.pin_e;
  const float boot_g = ss.boot_g, boot_b = ss.boot_b;
  const std::vector<Enclosure>& enclosure = ss.enclosure;
  auto name_of = [&](int target_idx) { return ss.name_of(target_idx); };

  // The bracket whose calibrated range the scene fits best, among the admissible ones when there are any: the lowest
  // |fill_ratio - 0.85| (the scene's green contrast ratio over the bracket's) plus SLACK_PENALTY_SCALE per stop the
  // scene overflows an infeasible bracket by. Only the bootstrap falls back to it, when no bracket meters.
  auto rank = [](const Enclosure& r) {
    return std::fabs(r.fill_ratio - 0.85f) + SLACK_PENALTY_SCALE * std::max(0.0f, -r.slack_ev);
  };
  const Enclosure best_fit = *std::min_element(
      enclosure.begin(), enclosure.end(), [&](const Enclosure& a, const Enclosure& b) {
        if (a.admissible != b.admissible) return a.admissible;
        return rank(a) < rank(b);
      });

  std::vector<Enclosure>& pool = ss.pool;
  for (const auto& r : enclosure)
    if (r.admissible) pool.push_back(r);
  if (pool.empty()) pool = enclosure;
  float p_scene[3];
  for (int r = 0; r < 3; ++r) {
    p_scene[r] = 0.0f;
    for (int c = 0; c < 3; ++c) p_scene[r] += fr.input_matrix()[r * 3 + c] * stats.log_avg_rgb[c];
  }
  auto metered = [](const Enclosure& c, float e_met, float lo, float hi) {
    const float depth = std::min(std::log2(e_met / std::max(1e-6f, lo)), std::log2(std::max(1e-6f, hi) / e_met)) -
                        SLACK_PENALTY_SCALE * std::max(0.0f, -c.slack_ev);
    return Depth{c, e_met, depth, lo, hi};
  };
  auto deepest_first = [](std::vector<Depth>& v) {
    std::stable_sort(v.begin(), v.end(), [](const Depth& a, const Depth& b) { return a.depth > b.depth; });
  };
  std::vector<Depth>& depths = ss.depths;
  for (const auto& c : pool) {
    const GreyPoint gp(bundle.targets[c.target_idx].film_prof.data);
    float e_met = 0.0f;
    if (!gp.reference_grey()) {
      if (verbose) std::cout << "  " << control_escaped(name_of(c.target_idx))
                             << ": no neutral L* 50 in this bracket, not metered\n";
      continue;
    }
    if (!exposure_for_lightness(gp, p_scene, boot_g, boot_b, e_met)) {
      if (verbose) std::cout << "  " << control_escaped(name_of(c.target_idx)) << ": metering did not converge\n";
      continue;
    }
    depths.push_back(metered(c, e_met, c.search_lo, c.search_hi));
  }
  Enclosure& cand1 = ss.cand1;
  float& e1_init = ss.e1_init;
  if (!depths.empty()) {
    deepest_first(depths);
    cand1 = depths[0].cand;
    e1_init = std::clamp(depths[0].e_met, depths[0].lo, depths[0].hi);
  } else {
    cand1 = best_fit;
    e1_init = cand1.e_center;
  }
  if (pin_e) e1_init = ss.pin_e_search;
  if (verbose) {
    std::ostringstream os;
    for (const auto& d : depths) {
      os << "  metered " << control_escaped(name_of(d.cand.target_idx)) << ": E " << fixed(d.e_met, 4) << " depth "
         << fixed(d.depth, 3, true) << "\n";
    }
    os << "Auto: bootstrap from " << control_escaped(name_of(cand1.target_idx)) << " at E " << fixed(e1_init, 4)
       << (depths.empty() || pin_e
               ? " (the field is this render's)"
               : " (the deepest metered bracket; the field is the mean over every metered bracket's render)")
       << "\n";
    std::cout << os.str();
  }

  // The bootstrap field: the mean of the fields predicted from every metered bracket's render at its metered E,
  // clamped to its search window. When E is pinned, the deepest metered bracket renders it alone at the pinned E; when
  // no bracket meters, the best-fit bracket renders it alone at its e_center (at the pinned E when E is pinned). A
  // field from one bracket would depend on which bracket is deepest, and the two deepest are often within 0.02 stop of
  // each other: a 1 % tighter crop could swap them and move the result by several L*. The mean has no such switch. It
  // is the screening's field and the frame's lightness target.
  std::vector<uint8_t>& preview = ss.preview;
  std::vector<float>& mu1 = ss.mu1;
  std::vector<float>& sig1 = ss.sig1;
  // The bootstrap's renders, (bracket, E) each, at the bootstrap gains.
  std::vector<std::pair<int, float>> renders;
  if (depths.empty() || pin_e) {
    renders.push_back({cand1.target_idx, e1_init});
  } else {
    for (const auto& d : depths) renders.push_back({d.cand.target_idx, std::clamp(d.e_met, d.lo, d.hi)});
  }
  auto mean_field = [&](std::vector<float>& mu, std::vector<float>& sig) {
    std::vector<float> m, sg;
    for (size_t k = 0; k < renders.size(); ++k) {
      fr.render_preview(renders[k].first, {renders[k].second, boot_g, boot_b}, preview);
      fr.update_correction(renders[k].first, {renders[k].second, boot_g, boot_b}, preview);
      if (!fr.predict(preview, m, sg)) return false;
      if (k == 0) {
        mu.assign(m.size(), 0.0f);
        sig.assign(sg.size(), 0.0f);
      }
      for (size_t i = 0; i < m.size(); ++i) {
        mu[i] += m[i] / renders.size();
        sig[i] += sg[i] / renders.size();
      }
    }
    if (verbose) std::cout << "Auto: bootstrap field averaged over " << renders.size() << " render(s)\n";
    return true;
  };
  if (!mean_field(mu1, sig1)) return false;
  fr.set_lightness_target(mu1, sig1);
  // The bootstrap renders' corrections, which the highlight pullback's re-search starts from (Step 6).
  ss.boot_corrections = fr.corrections();
  return true;
}

// --probe_intent: what the network predicts from chosen renders (ParamSearchOptions::probe_path); the search stops
// after it.
bool write_scene_probe(SceneSearchState& ss) {
  const ProfileBundle& bundle = ss.bundle;
  const ParamSearchOptions& opts = ss.opts;
  SearchFrame& fr = ss.fr;
  ParamSearchResult& out = ss.out;
  const FrameStats& stats = ss.stats;
  const float boot_g = ss.boot_g, boot_b = ss.boot_b;

  nlohmann::json recs = nlohmann::json::array();
  std::vector<uint8_t> pv;
  std::vector<float> mu, sg;
  auto record = [&](const char* kind, int set_idx, float stop, int target_idx, const ConversionParams& cp) -> bool {
    fr.render_preview(target_idx, cp, pv);
    if (!fr.predict(pv, mu, sg)) return false;
    const std::vector<float> lab = fr.patch_lab(pv), opt = fr.optimiser_lab(target_idx, cp);
    recs.push_back({{"kind", kind}, {"set", set_idx}, {"stop", stop}, {"target_idx", target_idx},
                    {"target", bundle.targets[target_idx].name}, {"e", cp.e}, {"g", cp.g}, {"b", cp.b},
                    {"shoulder", cp.shoulder}, {"predicted", probe_mean3(mu)}, {"sigma", probe_mean3(sg)},
                    {"render", probe_mean3(lab)}, {"optimiser_render", probe_mean3(opt)}, {"mu", mu},
                    {"sigma_cells", sg}, {"render_cells", lab}, {"optimiser_cells", opt}});
    return true;
  };
  int k = 0;
  for (const auto& d : ss.depths) {
    if (!record("metered", k, 0.0f, d.cand.target_idx, {d.e_met, boot_g, boot_b})) return false;
    const float ec = std::clamp(d.e_met, d.lo, d.hi);
    if (ec != d.e_met && !record("metered_clamped", k, 0.0f, d.cand.target_idx, {ec, boot_g, boot_b})) return false;
    ++k;
  }
  for (size_t si = 0; si < ss.probe_params_search.size(); ++si) {
    const auto& p = ss.probe_params_search[si];
    const int t = (int)p[0];
    if (t < 0 || t >= (int)bundle.targets.size()) continue;
    for (const float stop : opts.probe_stops) {
      ConversionParams cp{p[1] * std::pow(2.0f, stop), p[2], p[3]};
      float q995 = 0.0f;
      cp.shoulder = fr.measure_shoulder(t, cp, &q995);
      if (!record("params", (int)si, stop, t, cp)) return false;
    }
  }
  const nlohmann::json doc = {{"search", "scene"}, {"grid_w", stats.grid_w}, {"grid_h", stats.grid_h},
                              {"e_norm", out.e_norm}, {"has_crosstalk", bundle.has_crosstalk},
                              {"bootstrap_target", ss.cand1.target_idx}, {"bootstrap_e", ss.e1_init},
                              {"target_L", probe_mean3(ss.mu1)[0]}, {"records", recs}};
  if (!write_probe_file(opts.probe_path, doc, recs.size(), ss.verbose)) return false;
  out.probed = true;
  return true;
}

// Screen the metered brackets (every bracket of the pool, from its e_center, when none metered) against the bootstrap
// field, each aimed at the field minus its own correction (SearchFrame::search), best first. The pullback's re-search
// (Step 6) screens with the enclosure penalties in place of the pull toward the centre (pullback_search).
std::vector<Screened> screen_all(SceneSearchState& ss, bool pullback_search) {
  SearchFrame& fr = ss.fr;
  const std::vector<Depth>& ds = ss.depths;
  const std::vector<float>& mu = ss.mu1;
  const std::vector<float>& sigma = ss.sig1;
  std::vector<Screened> rows;
  auto screen = [&](const Enclosure& c, float lo, float hi, float e_met) {
    Screened s;
    s.enclosure = c;
    s.result.target_idx = c.target_idx;
    s.result.e_lo = lo;
    s.result.e_hi = hi;
    s.result.e_metered = e_met;
    const float eb[3] = {lo, hi, pull_centre(c)};
    s.result.intent_loss = fr.search(c.target_idx, mu, sigma, nullptr, eb, s.result.params, pullback_search);
    rows.push_back(s);
  };
  if (!ds.empty()) {
    for (const auto& d : ds) screen(d.cand, d.lo, d.hi, d.e_met);
  } else {
    for (const auto& c : ss.pool) screen(c, c.search_lo, c.search_hi, c.e_center);
  }
  std::stable_sort(rows.begin(), rows.end(), [](const Screened& a, const Screened& b) {
    return a.result.intent_loss < b.result.intent_loss;
  });
  return rows;
}

// Step 3: screen the brackets (screen_all) against the bootstrap field.
void screen_brackets(SceneSearchState& ss) {
  SearchFrame& fr = ss.fr;
  ParamSearchResult& out = ss.out;
  const bool verbose = ss.verbose;
  const bool pin_e = ss.pin_e;
  const float boot_g = ss.boot_g, boot_b = ss.boot_b;
  const float pin_e_search = ss.pin_e_search;
  const std::vector<Depth>& depths = ss.depths;
  std::vector<uint8_t>& preview = ss.preview;
  auto name_of = [&](int target_idx) { return ss.name_of(target_idx); };

  // Each screened bracket is aimed at the field minus its own correction, and the screening ranks their losses. The
  // bootstrap measured a correction for each bracket it rendered; when it rendered one bracket alone (E pinned, or no
  // bracket metered), every other screened bracket is rendered once at the E its screening starts from (the pinned E,
  // else its e_center) and the bootstrap gains, as the bootstrap's bracket was, to measure its own (no inference).
  if (depths.empty() || pin_e) {
    auto measure = [&](int target_idx, float e) {
      if (target_idx == ss.cand1.target_idx) return;
      fr.render_preview(target_idx, {e, boot_g, boot_b}, preview);
      fr.update_correction(target_idx, {e, boot_g, boot_b}, preview);
    };
    if (!depths.empty()) {
      for (const auto& d : depths) measure(d.cand.target_idx, pin_e_search);
    } else {
      for (const auto& c : ss.pool) measure(c.target_idx, pin_e ? pin_e_search : c.e_center);
    }
  }
  ss.screening = screen_all(ss, false);
  const std::vector<Screened>& screening = ss.screening;
  for (const auto& s : screening) out.screening.push_back(s.result);
  if (verbose) {
    std::ostringstream os;
    os << "Auto: screening\n";
    for (const auto& s : screening) {
      const ConversionParams& p = s.result.params;
      os << "  " << std::left << std::setw(14) << control_escaped(name_of(s.result.target_idx)) << std::right
         << " E " << fixed(p.e, 4)
         << " g " << fixed(p.g, 4) << " b " << fixed(p.b, 4) << " loss " << fixed(s.result.intent_loss, 4) << "\n";
    }
    std::cout << os.str();
  }
}

// The trust region of a screened bracket's fixed-point loop: +/- 0.5 stop around its screened E, within its window.
void trust_bounds(const Screened& c, float eb[3]) {
  eb[0] = std::max(c.result.e_lo, c.result.params.e * std::pow(2.0f, -0.5f));
  eb[1] = std::min(c.result.e_hi, c.result.params.e * std::pow(2.0f, 0.5f));
  eb[2] = pull_centre(c.enclosure);
}

// The fixed-point loop on the best two screened brackets of rows, each within its trust region (trust_bounds).
bool tournament(SceneSearchState& ss, const std::vector<Screened>& rows, bool pullback_search,
                std::vector<FixedPointResult>& runs) {
  for (size_t i = 0; i < std::min<size_t>(2, rows.size()); ++i) {
    const Screened& c = rows[i];
    float eb[3];
    trust_bounds(c, eb);
    FixedPointResult fp;
    if (ss.verbose && !pullback_search) std::cout << "Auto: fixed point on "
                                                  << control_escaped(ss.name_of(c.result.target_idx)) << "\n";
    if (!ss.fr.fixed_point(c.result.target_idx, c.result.params, eb, fp, pullback_search)) return false;
    runs.push_back(fp);
  }
  return true;
}

// The winner of a tournament: the lowest score, whichever way each loop ended.
template <typename Score>
const FixedPointResult* winner(const std::vector<FixedPointResult>& runs, Score score) {
  const FixedPointResult* win = nullptr;
  for (const auto& a : runs) {
    if (!win || score(a) < score(*win)) win = &a;
  }
  return win;
}

// The enclosure-regularised residual that ranks the pullback's tournament (Step 6): the residual plus quadratic
// penalties on E outside the bracket's calibrated range, heaviest on the highlight side (E below e_min), and on the
// scene overflowing an infeasible bracket. The weights are those of the pullback search's own penalties
// (dinov3.cc compute_penalties).
float tourney_score(const SceneSearchState& ss, const FixedPointResult& a) {
  for (const auto& c : ss.enclosure) {
    if (c.target_idx == a.target_idx && a.params.e > 0.0f) {
      const float d_hi = std::max(0.0f, std::log2(c.e_min / a.params.e));
      const float d_sh = std::max(0.0f, std::log2(a.params.e / c.e_max));
      const float neg_slack = std::max(0.0f, -c.slack_ev);
      return a.residual + 4.5f * d_hi * d_hi + 1.2f * d_sh * d_sh + 0.8f * neg_slack * neg_slack;
    }
  }
  return a.residual;
}

// Each bracket's enclosure. Every bracket the search can choose was screened, so it is in enclosure.
bool bounds_of(const SceneSearchState& ss, int target_idx, Enclosure& r) {
  for (const auto& c : ss.enclosure)
    if (c.target_idx == target_idx) {
      r = c;
      return true;
    }
  return bracket_enclosure(ss.bundle.targets[target_idx], target_idx, ss.g_lo_ref, ss.g_hi_ref, r);
}

// Step 4: the fixed-point loop on the best two screened brackets, each within a trust region of +/- 0.5 stop
// around its screened E (the screening's single field is a rough guide; the loop refines, not relocates, E).
// (The station also drops a second bracket screened more than 2.0 worse, then takes the best two anyway when fewer
// than two remain, so the margin never binds.)
bool run_tournament(SceneSearchState& ss) {
  std::vector<FixedPointResult>& adaptive = ss.adaptive;
  if (!tournament(ss, ss.screening, false, adaptive)) return false;
  ss.out.tournament = adaptive;
  // The winner is the lowest plain residual, on both lights. How a loop ended does not count: each loop's best step is a
  // render with a measured residual, and whether a loop ended as converged, diverged or out of steps flipped with a
  // 0.1% change of the input on white light, and with small changes of the search on TriLED.
  FixedPointResult& chosen = ss.chosen;
  chosen = *winner(adaptive, [](const FixedPointResult& a) { return a.residual; });
  ss.params = chosen.params;
  if (ss.verbose) {
    std::cout << "Auto: winner " << control_escaped(ss.name_of(chosen.target_idx)) << " (resid "
              << fixed(chosen.residual, 4) << ", "
              << to_string(chosen.status) << ")\n";
  }
  return true;
}

// Step 5: the clip fallback (ClipFallbackOutcome): move to the next bracket when the chosen one white-clips.
// It reads the white-clip share and the median L*, which no ceiling enters (the ceiling counts only exc). The pass
// counts exc at sRGB 242, which the highlight pullback (Step 6) reads at these same parameters.
bool try_clip_fallback(SceneSearchState& ss) {
  SearchFrame& fr = ss.fr;
  ParamSearchResult& out = ss.out;
  const bool verbose = ss.verbose;
  const std::vector<Screened>& screening = ss.screening;
  const std::vector<FixedPointResult>& adaptive = ss.adaptive;
  FixedPointResult& chosen = ss.chosen;
  ConversionParams& params = ss.params;
  auto name_of = [&](int target_idx) { return ss.name_of(target_idx); };

  static const float kCeil[3] = {255.0f, 255.0f, 255.0f};
  const float ceil_242[3] = {242.0f, 242.0f, 242.0f};
  ss.hc0 = fr.highlight_clip(chosen.target_idx, {params}, ceil_242)[0];
  const ClipStats& hc0 = ss.hc0;
  const float clip_0 = hc0.white_clip / 100.0f;
  out.clip_fallback_white_clip = clip_0;
  out.clip_fallback = ClipFallbackOutcome::kNotNeeded;
  if (clip_0 > CLIP_FALLBACK_CLIP_TAU && !ss.pin_target) {  // a pinned bracket stays
    const int t_adj = chosen.target_idx + 1;
    const Screened* s_adj = nullptr;
    for (const auto& s : screening)
      if (s.result.target_idx == t_adj) s_adj = &s;
    if (!s_adj) {
      out.clip_fallback = ClipFallbackOutcome::kNotScreened;
    } else if (!s_adj->enclosure.admissible) {
      out.clip_fallback = ClipFallbackOutcome::kNotAdmissible;
    } else {
      const FixedPointResult* run = nullptr;
      for (const auto& a : adaptive)
        if (a.target_idx == t_adj) run = &a;
      FixedPointResult fp_adj;
      if (run) {
        fp_adj = *run;
      } else {
        float eb[3];
        trust_bounds(*s_adj, eb);
        if (verbose) std::cout << "Auto: fixed point on " << control_escaped(name_of(t_adj)) << " (clip fallback)\n";
        if (!fr.fixed_point(t_adj, s_adj->result.params, eb, fp_adj)) return false;
      }
      ConversionParams p_adj = fp_adj.params;
      const ClipStats hc_adj = fr.highlight_clip(t_adj, {p_adj}, kCeil)[0];
      const float clip_adj = hc_adj.white_clip / 100.0f;
      const float dl = hc_adj.median_L - hc0.median_L;
      if (clip_adj > CLIP_FALLBACK_CLIP_RATIO * clip_0) out.clip_fallback = ClipFallbackOutcome::kClipsTooMuch;
      else if (!(CLIP_FALLBACK_DL_MIN <= dl && dl <= CLIP_FALLBACK_DL_MAX))
        out.clip_fallback = ClipFallbackOutcome::kShiftsLightness;
      else if (fp_adj.residual > (1.0f + CLIP_FALLBACK_RESID_TOL) * chosen.residual)
        out.clip_fallback = ClipFallbackOutcome::kWorseResidual;
      else out.clip_fallback = ClipFallbackOutcome::kTaken;
      if (verbose) {
        std::cout << "Auto: clip fallback: " << control_escaped(name_of(t_adj)) << " clips "
                  << fixed(clip_adj * 100.0f, 4)
                  << "% vs " << fixed(clip_0 * 100.0f, 4) << "%, dL* " << fixed(dl, 2, true) << ", resid "
                  << fixed(fp_adj.residual, 4) << ": " << to_string(out.clip_fallback) << "\n";
      }
      if (out.clip_fallback == ClipFallbackOutcome::kTaken) {
        chosen = fp_adj;
        params = p_adj;
      }
    }
    if (verbose && (out.clip_fallback == ClipFallbackOutcome::kNotScreened ||
                    out.clip_fallback == ClipFallbackOutcome::kNotAdmissible)) {
      std::cout << "Auto: clip fallback: " << to_string(out.clip_fallback) << "\n";
    }
  }
  return true;
}

// Step 6: the highlight pullback. A frame whose render puts many highlights above sRGB 242 (or 235) while its
// midtones are bright (median L* >= 58, or >= 48 with more highlights) was rendered too bright by an E below the
// bracket's calibrated range, or by a bracket whose range cannot hold the scene. A dark or backlit frame (low
// median L*) is left alone: its highlights are the subject's surroundings, and darkening would sink the subject.
//   tier 1: median L* >= 58 and >= 2.2% of the inner crop above sRGB 242 in the worst channel;
//   tier 2: median L* >= 48 and >= 7.5% above 242 in the worst channel, or, on bracket index 3 and above, >= 11%
//           above 235 in the worst channel.
// When the chosen bracket is feasible, E is raised toward the bracket's e_min by at most 0.15 stop (a nudge, not a
// re-solve: the loop's intent stays close). When it is not, the screening and the tournament run again on the
// bootstrap field (the first one, which is also the field when no bracket metered) and the same windows with the
// enclosure penalties in place of the pull toward the centre (pullback_search), and the runs are ranked by the
// enclosure-regularised residual (tourney_score), whichever way each loop ended. The result is taken only if it clips at most 0.5 percentage point more, does not
// darken the midtones past what the scene allows, and moves to a later bracket or raises E by more than 2%.
// The thresholds are stated values, not derived (DESIGN.md 4.2, "Limits").
// The pullback is skipped after the clip fallback took the next bracket, on a one-bracket bundle, and with a pinned
// E: it only moves E or the bracket.
bool try_highlight_pullback(SceneSearchState& ss) {
  SearchFrame& fr = ss.fr;
  ParamSearchResult& out = ss.out;
  FixedPointResult& chosen = ss.chosen;
  ConversionParams& params = ss.params;

  if (out.clip_fallback != ClipFallbackOutcome::kTaken && ss.bundle.targets.size() > 1 && !ss.pin_e) {
    const float ceil_242[3] = {242.0f, 242.0f, 242.0f};
    const float ceil_235[3] = {235.0f, 235.0f, 235.0f};
    // Step 5's pass: the clip fallback did not take the next bracket, so the bracket and the parameters are its.
    const ClipStats& hc_242 = ss.hc0;
    const float exc_242 = max_excess(hc_242);
    // The share above 235 enters tier 2 alone, on bracket index 3 and above, when the share above 242 has not decided
    // it; it is measured only then.
    const bool tier2_reads_235 = hc_242.median_L >= 48.0f && !(exc_242 >= 0.075f) && chosen.target_idx >= 3;
    const float exc_235 =
        tier2_reads_235 ? max_excess(fr.highlight_clip(chosen.target_idx, {params}, ceil_235)[0]) : 0.0f;
    Enclosure enc_chosen{};
    const bool has_enc_chosen = bounds_of(ss, chosen.target_idx, enc_chosen);
    const bool tier1_hi = (hc_242.median_L >= 58.0f) && (exc_242 >= 0.022f);
    const bool tier2_hi =
        (hc_242.median_L >= 48.0f) && (exc_242 >= 0.075f || (chosen.target_idx >= 3 && exc_235 >= 0.110f));
    if (has_enc_chosen && enc_chosen.feasible && params.e < enc_chosen.e_min && (tier1_hi || tier2_hi)) {
      const float e_pull = std::min(enc_chosen.e_max, std::min(enc_chosen.e_min, params.e * std::pow(2.0f, 0.15f)));
      if (e_pull > params.e) {
        params.e = e_pull;
        out.highlight_pullback = true;
      }
    } else if ((!has_enc_chosen || !enc_chosen.feasible) && (tier1_hi || tier2_hi)) {
      // The re-search screens the same metered brackets on the same windows (their usable range, bracket_enclosure)
      // against the same bootstrap field as the main search: it differs from it by its penalties on E outside the
      // calibrated range, not by its window or its field, so the field is not predicted again. The screening starts,
      // as the first one did, from the bootstrap renders' corrections, which the tournament has since replaced: each
      // metered bracket gets back the correction its bootstrap render measured (boot_corrections), the value a render
      // at its bootstrap parameters would measure again. When no bracket metered there are no bootstrap renders, and
      // each bracket starts from its latest measured correction: the tournament's last for the two finalists, which it
      // rendered again (and the clip fallback's for the bracket it tried, when it ran), and for every other bracket the
      // one measured before the first screening (the bootstrap's render for its own bracket, a render at its e_center
      // for the others), which nothing has rendered since. That is the best information each bracket has. No test
      // frame reaches this case.
      if (!ss.depths.empty()) fr.restore_corrections(ss.boot_corrections);
      std::vector<FixedPointResult> res_adaptive;
      if (!tournament(ss, screen_all(ss, true), true, res_adaptive)) return false;
      if (const FixedPointResult* win_res =
              winner(res_adaptive, [&](const FixedPointResult& a) { return tourney_score(ss, a); })) {
        FixedPointResult fp_res = *win_res;
        ConversionParams p_res = fp_res.params;
        ClipStats hc_res_242 = fr.highlight_clip(fp_res.target_idx, {p_res}, ceil_242)[0];
        // The midtones may darken by up to 7.5 L* on a bright frame (median L* >= 58), 4.5 otherwise; past that, E
        // is lowered (brightening) by 0.038 stop per L* of overshoot, one partial correction, and measured again.
        const float dl_min = (hc_242.median_L >= 58.0f) ? -7.5f : -4.5f;
        float dl = hc_res_242.median_L - hc_242.median_L;
        if (dl < dl_min) {
          p_res.e *= std::pow(2.0f, (dl - dl_min) * 0.038f);
          hc_res_242 = fr.highlight_clip(fp_res.target_idx, {p_res}, ceil_242)[0];
          dl = hc_res_242.median_L - hc_242.median_L;
        }
        // Taken when it clips at most 0.5 percentage point more of the crop above 242 in the worst channel, keeps the
        // midtones at L* 48 or within 6 of the first choice's, and actually moves: a later bracket, or E up by more
        // than 2%.
        const float min_allowed_L = std::min(48.0f, hc_242.median_L - 6.0f);
        const float exc_res_242 = max_excess(hc_res_242);
        if (exc_res_242 <= exc_242 + 0.005f && hc_res_242.median_L >= min_allowed_L &&
            (fp_res.target_idx > chosen.target_idx || p_res.e > params.e * 1.02f)) {
          chosen = fp_res;
          params = p_res;
          out.highlight_pullback = true;
        }
      }
    }
  }
  return true;
}

// Step 7: the clip fallback and the pullback move E after the loop froze x_hi; measure it once more at the final
// parameters (the same pre-shoulder pass on the inner crop) so the written image's shoulder matches its highlights.
// The guard stays that of the converged iteration. The chosen step measured x_hi and q995 at its own (E, g, b) in that
// same pass, so when the final parameters are still those, its values are kept.
void measure_final_shoulder(SceneSearchState& ss) {
  FixedPointResult& chosen = ss.chosen;
  ConversionParams& params = ss.params;
  float q995 = chosen.shoulder_q995;
  const bool moved = params.e != chosen.params.e || params.g != chosen.params.g || params.b != chosen.params.b;
  if (moved) params.shoulder = ss.fr.measure_shoulder(chosen.target_idx, params, &q995);
  chosen.shoulder_q995 = q995;
  negicc::PipelineConfig pc{};
  negicc::set_shoulder(pc, params.shoulder);
  chosen.shoulder_knee = pc.shoulder_x_k;
  if (ss.verbose) {
    std::cout << "Auto: Shoulder: q995=" << fixed(q995, 3) << ", x_hi=" << fixed(params.shoulder, 3)
              << ", knee=" << fixed(chosen.shoulder_knee, 3) << ", enclosure log2(E/e_max)="
              << fixed(ss.fr.enclosure_log2(chosen.target_idx, params.e), 2, true) << " (final parameters)\n";
  }
}

// The result from a chosen run and its final parameters (also the shadow alternative's).
void fill_result(const SceneSearchState& ss, ParamSearchResult& r, const FixedPointResult& ch,
                 const ConversionParams& p) {
  const bool white_light = ss.white_light;
  const float e_norm = ss.e_norm;
  r.target_idx = ch.target_idx;
  r.target_name = ss.name_of(ch.target_idx);
  r.params = {frame_scaled(white_light ? p.e : p.e / e_norm, "the result's E"), p.g, p.b, p.shoulder};
  r.residual = ch.residual;
  r.shoulder_q995 = ch.shoulder_q995;
  r.shoulder_knee = ch.shoulder_knee;
  r.shoulder_guard = ch.shoulder_guard;
  r.status = ch.status;
  r.intent_mu = ch.mu;
  r.intent_sigma = ch.sigma;
  r.intent_neutral_p = ch.neutral_p;
  r.intent_tone_features = ch.tone_features;
  r.intent_grid_w = ch.grid_w;
  r.intent_grid_h = ch.grid_h;
  r.intent_params = ch.params;
  r.e_range_lo = r.e_range_hi = 0.0f;
  Enclosure enc{};
  if (bounds_of(ss, ch.target_idx, enc) && enc.feasible) {
    r.e_range_lo = frame_scaled(white_light ? enc.e_min : enc.e_min / e_norm, "the result's E range");
    r.e_range_hi = frame_scaled(white_light ? enc.e_max : enc.e_max / e_norm, "the result's E range");
  }
}

// Step 8: the shadow alternative (ShadowAlternative, DESIGN.md 4.2). After the highlight pullback, one clip pass per
// screened bracket at its screened parameters reads its share of the inner crop with a channel white-clipped and
// with a channel black-clipped (the chosen bracket's pass also reads the result itself). Among the brackets whose
// white share is within kToneClipAllowance of the result's, the one with the lowest black share (the first in
// screening order on a tie) runs its fixed point on the clip fallback's path (the tournament's run when it had one)
// and has its roll-off measured as the result's was: the alternative, which the conversion takes in place of the
// result only when the tone stage's clip check finds it no higher at either end, before and after the stage, and
// lower at one (pipeline.cc). None when the chosen bracket is the lowest or tied lowest at black, and none with
// a pinned bracket or E (the step only moves the bracket and E), with one bracket, or where the caller says no
// alternative could be kept (ParamSearchOptions::shadow_alternative). The chosen bracket's own row is compared
// whether or not it is within the white allowance: the allowance selects a bracket to move to, and the chosen one is
// where the picture already is. The result's own shares (its final parameters) are measured in the same pass: its
// white share sets the allowance; its black share is recorded and takes no part in the choice.
void find_shadow_alternative(SceneSearchState& ss) {
  SearchFrame& fr = ss.fr;
  ParamSearchResult& out = ss.out;
  const bool verbose = ss.verbose;
  const std::vector<Screened>& screening = ss.screening;
  const std::vector<FixedPointResult>& adaptive = ss.adaptive;
  const FixedPointResult& chosen = ss.chosen;
  const ConversionParams& params = ss.params;
  auto name_of = [&](int target_idx) { return ss.name_of(target_idx); };

  static const float kCeil[3] = {255.0f, 255.0f, 255.0f};
  if (ss.opts.shadow_alternative && !ss.pin_target && !ss.pin_e && screening.size() > 1) {
    ShadowAlternative& sh = out.shadow;
    const Clock::time_point t_sh0 = Clock::now();
    const int inf0 = out.inferences;
    sh.ran = true;
    bool r_found = false;
    for (size_t k = 0; k < screening.size(); ++k) {
      const int t = screening[k].result.target_idx;
      std::vector<ConversionParams> cands = {screening[k].result.params};
      const bool is_chosen = t == chosen.target_idx;
      if (is_chosen) cands.push_back(params);
      const std::vector<ClipStats> cs = fr.highlight_clip(t, cands, kCeil);
      sh.rows.push_back({t, cs[0].white_clip, cs[0].black_any});
      if (is_chosen) {
        sh.result_white = cs[1].white_clip;
        sh.result_black = cs[1].black_any;
        r_found = true;
      }
    }
    if (!r_found) {  // not expected: every bracket the search can choose was screened
      const ClipStats cm = fr.highlight_clip(chosen.target_idx, {params}, kCeil)[0];
      sh.result_white = cm.white_clip;
      sh.result_black = cm.black_any;
    }
    const float allow_pct = (float)(kToneClipAllowance * 100.0);  // the clip pass counts in percent
    int best = -1, row_of_chosen = -1;
    for (size_t k = 0; k < sh.rows.size(); ++k) {
      const ShadowBracketRow& r = sh.rows[k];
      if (r.target_idx == chosen.target_idx) row_of_chosen = (int)k;
      if (r.white <= sh.result_white + allow_pct && (best < 0 || r.black < sh.rows[best].black)) best = (int)k;
    }
    if (best >= 0) sh.picked = sh.rows[best].target_idx;
    if (best < 0) sh.none = "no bracket within the white allowance";
    else if (sh.picked == chosen.target_idx) sh.none = "the chosen bracket is the lowest";
    else if (row_of_chosen >= 0 && sh.rows[row_of_chosen].black < sh.rows[best].black)
      sh.none = "the chosen bracket is lower at black";
    else if (row_of_chosen >= 0 && sh.rows[row_of_chosen].black == sh.rows[best].black)
      sh.none = "the chosen bracket is tied lowest at black";
    sh.chosen_within_allowance =
        row_of_chosen >= 0 && sh.rows[row_of_chosen].white <= sh.result_white + allow_pct;
    if (!sh.none) {
      const Screened& sc = screening[best];
      const int t = sh.picked;
      const FixedPointResult* run = nullptr;
      for (const auto& a : adaptive)
        if (a.target_idx == t) run = &a;
      FixedPointResult fp_alt;
      bool ok = true;
      if (run) {
        fp_alt = *run;
        sh.reused_run = true;
      } else {
        float eb[3];
        trust_bounds(sc, eb);
        if (verbose) std::cout << "Auto: fixed point on " << control_escaped(name_of(t))
                               << " (the shadow alternative)\n";
        ok = fr.fixed_point(t, sc.result.params, eb, fp_alt);
      }
      if (ok) {
        ConversionParams p_alt = fp_alt.params;
        float q995 = 0.0f;
        p_alt.shoulder = fr.measure_shoulder(t, p_alt, &q995);
        fp_alt.shoulder_q995 = q995;
        negicc::PipelineConfig pc{};
        negicc::set_shoulder(pc, p_alt.shoulder);
        fp_alt.shoulder_knee = pc.shoulder_x_k;
        auto alt = std::make_shared<ParamSearchResult>(out);
        alt->shadow = ShadowAlternative{};
        fill_result(ss, *alt, fp_alt, p_alt);
        // The alternative did not go through the clip fallback or the pullback.
        alt->clip_fallback = ClipFallbackOutcome::kNotNeeded;
        alt->clip_fallback_white_clip = 0.0f;
        alt->highlight_pullback = false;
        sh.result = alt;
      } else {
        sh.none = "the alternative's fixed point failed";
      }
    }
    sh.inferences = out.inferences - inf0;
    sh.ms = std::chrono::duration<double, std::milli>(Clock::now() - t_sh0).count();
    if (verbose) {
      std::cout << "Auto: shadow alternative: ";
      if (sh.result) {
        std::cout << control_escaped(name_of(sh.picked)) << " (black " << fixed(sh.rows[best].black, 3)
                  << "% at its screened parameters), " << sh.inferences << " inferences\n";
      } else {
        std::cout << "none (" << sh.none << ")\n";
      }
    }
  }
}

}  // namespace

// Stage 1, the Auto search: picks the bracket and the exposure and gains (E, g, b) on the half-size scan. It takes the
// profile bundle, the intent engine, the scan and its exposure; screens the brackets against the bootstrap field (the
// mean over every metered bracket's render), runs the best through a fixed-point tournament (predicting a* and b*
// again as the render changes, L* held to the frame's lightness target), moves to a denser bracket or pulls E back
// where the chosen one clips, and freezes the highlight shoulder. It hands on the bracket, (E, g, b, x_hi) and the
// winning inference's intent field, neutral-patch probabilities and tone features to the white-light stages
// (run_white_light_fit). Its steps are those of DESIGN.md 4.2, one function each above.
bool search_conversion_params(const ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                              double scan_shutter_s_in, double scan_iso_in, const ParamSearchOptions& opts,
                              ParamSearchResult& out) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const float scan_shutter_s = (float)scan_shutter_s_in;
  const float scan_iso = (float)scan_iso_in;
  const Clock::time_point t_start = Clock::now();
  const bool verbose = opts.verbose;
  if (bundle.targets.empty()) {
    std::cerr << "ERROR! The profile bundle has no targets" << std::endl;
    return false;
  }
  SearchFrame fr(bundle, engine, verbose, opts.max_steps, out);
  fr.set_renderer(opts.renderer);

  fr.set_shoulder(1.0f, true);  // the roll-off, measured by the fixed-point loop
  fr.set_frame(frame, opts.crop_ratio);
  const FrameStats& stats = fr.stats();
  // Kept for the tone plan of this same frame (plan_auto_tone_stage), which needs the same statistics.
  out.frame_stats = std::make_shared<FrameStats>(stats);
  out.frame_stats_view = frame;
  out.frame_stats_crop_ratio = opts.crop_ratio;
  out.frame_stats_max_size = engine.max_size();
  out.frame_stats_patch = engine.patch_size();

  // The input matrix in reference units (ParamSearchResult).
  const FrameScale scale = frame_scale(bundle, scan_shutter_s, scan_iso, opts);
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const float e_norm = fr.e_norm();
  out.e_norm = e_norm;
  for (int i = 0; i < 9; ++i) out.input_matrix[i] = scale.frame_matrix[i] / e_norm;
  frame_matrix_finite(out.input_matrix);
  for (int r = 0; r < 3; ++r) {
    out.row_scale[r] = frame_scaled(
        (scale.fb[r] > 0 ? (bundle.normalization_target / scale.fb[r]) * scale.ratio_frame : 1.0f) / e_norm,
        "a row's scale");
  }

  SceneSearchState ss(bundle, opts, frame, fr, out, scan_shutter_s, scan_iso);
  if (!enclose_brackets(ss)) return false;
  if (!meter_brackets(ss)) return false;
  if (!opts.probe_path.empty()) return write_scene_probe(ss);
  screen_brackets(ss);
  if (!run_tournament(ss)) return false;
  if (!try_clip_fallback(ss)) return false;
  if (!try_highlight_pullback(ss)) return false;
  measure_final_shoulder(ss);
  fill_result(ss, out, ss.chosen, ss.params);
  find_shadow_alternative(ss);
  fr.write_timings();
  out.total_time = Clock::now() - t_start;
  if (out.shadow.result) {
    // The Auto's inferences and times, with the alternative's work, as the result's record has them.
    ParamSearchResult& b = *out.shadow.result;
    b.inferences = out.inferences;
    b.render_time = out.render_time;
    b.infer_time = out.infer_time;
    b.search_time = out.search_time;
    b.residual_time = out.residual_time;
    b.total_time = out.total_time;
  }
  return true;
}

namespace {

using negicc::compute_inner_crop;

}  // namespace

// ---- Stage 3, the profile tables: the fitted G/B input curves --------------------------------------------------
//
// The curves live in the bracket's input tables, composed at an E, g and b (apply_input_curves): the fit's, a
// replay's, or the knobs', which compose them again from the bracket's own tables (pipeline.cc). Every render after
// that, on the CPU or the GPU, reads one ordinary profile.

void apply_input_curves(ParsedFilmProfile& prof, const negicc::InputCurves& curves) {
  // In place: the profile is its own base (each table is composed into a temporary before it replaces the old one).
  if (!curves.active() || !prof.data.has_profile) return;
  apply_input_curves(prof, prof, curves);
}

void apply_input_curves(ParsedFilmProfile& prof, const ParsedFilmProfile& base, const negicc::InputCurves& curves) {
  for (int ch = 1; ch <= 2; ++ch) {
    const std::vector<float>& table = base.in_trc[ch];
    if (!curves.active() || !base.data.has_profile || table.size() < 2) {
      prof.in_trc[ch] = table;
      continue;
    }
    std::vector<float> composed(table.size());
    const int i = ch - 1;
    negicc::compose_input_table(table.data(), (int)table.size(), curves.ref[i], curves.u_med[i], curves.a[i],
                                curves.k[i], composed.data(), curves.u_hold(i));
    prof.in_trc[ch].swap(composed);
  }
  prof.rebind_pointers();
}

// On a fallback crop (the whole image, not a detected frame) the grid's cells at the film base's level (rebate, gaps,
// bare light: G and B within kBaseCellStops of a rebate base; a statistical base is the 99.5th percentile of the film
// itself, so its level is the thinnest picture highlights) or holder-dark (G more than kHolderCellStops below the
// base) are not picture. The indices of the cells kept, when that leaves enough picture (at least 16 cells and a
// quarter of the grid, enough to constrain the curve fit's four numbers) and drops some; else none (the whole grid).
// Both limits are assumptions: that the base varies by less than a quarter stop, and that no picture is 9 stops below
// it. The curve fit (WhiteLightFitCore::prepare) and the knobs' re-anchoring (reanchor_input_curves) both take them.
static std::vector<size_t> fallback_picture_cells(const uint16_t* grid, size_t n, const float film_base[3],
                                                  bool base_is_rebate) {
  constexpr float kBaseCellStops = 0.25f, kHolderCellStops = 9.0f;
  std::vector<size_t> kept;
  if (!(film_base[1] > 0.0f && film_base[2] > 0.0f)) return kept;
  const float base_lim[2] = {film_base[1] * std::exp2(-kBaseCellStops), film_base[2] * std::exp2(-kBaseCellStops)};
  const float holder_lim = film_base[1] * std::exp2(-kHolderCellStops);
  for (size_t i = 0; i < n; ++i) {
    const float g = grid[i * 3 + 1], b = grid[i * 3 + 2];
    if ((base_is_rebate && g >= base_lim[0] && b >= base_lim[1]) || g <= holder_lim) continue;
    kept.push_back(i);
  }
  if (kept.size() < std::max<size_t>(16, n / 4) || kept.size() == n) kept.clear();
  return kept;
}

// What anchors the curves on a frame (negicc::CurveFrame) from its statistics: the search's matrix, the knee, and the
// film base read from the scan (opts), else the brightest grid cell per channel, as the station takes it. stats must
// outlive the result (its grid is not copied).
static negicc::CurveFrame curve_frame_of(const FrameStats& stats, const float* merged, const ParamSearchOptions& opts) {
  negicc::CurveFrame cf;
  cf.merged = merged;
  cf.knee = AUTO_KNEE;
  const size_t n = stats.grid.size() / 3;
  if (opts.film_base_rgb_d) {
    for (int c = 0; c < 3; ++c) cf.film_base[c] = (float)opts.film_base_rgb_d[c];
  } else if (opts.film_base_rgb) {
    for (int c = 0; c < 3; ++c) cf.film_base[c] = opts.film_base_rgb[c];
  } else {
    for (int c = 0; c < 3; ++c) cf.film_base[c] = 0.0f;
    for (size_t i = 0; i < n; ++i)
      for (int c = 0; c < 3; ++c) cf.film_base[c] = std::max(cf.film_base[c], (float)stats.grid[i * 3 + c]);
  }
  cf.grid = stats.grid.data();
  cf.n = (int)n;
  return cf;
}

// The largest factor t in [0, 1] (bisection; t = 0, the identity, always passes) by which channel ch's a and k are
// scaled to keep the shape where ok says.
template <typename Ok>
static float shape_scale_of(Ok ok) {
  if (ok(1.0f)) return 1.0f;
  float lo = 0.0f, hi = 1.0f;
  for (int it = 0; it < 24; ++it) {
    const float mid = 0.5f * (lo + hi);
    if (ok(mid)) lo = mid;
    else hi = mid;
  }
  return lo;
}

bool reanchor_input_curves(const ProfileBundle& bundle, const DinoV3Engine& engine, int target_idx,
                           const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                           const ParamSearchOptions& opts, const negicc::InputCurves& curves, const float from[3],
                           const float to[3], float max_dev_stops, negicc::InputCurves& out, float scale[2]) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  out = curves;
  scale[0] = scale[1] = 1.0f;
  if (bundle.has_crosstalk || target_idx < 0 || target_idx >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! Re-anchoring the input curves needs a white-light bundle's bracket" << std::endl;
    return false;
  }
  if (!curves.active()) return true;
  // The frame as the fit saw it: the same statistics' grid and the search's matrix (white light: M_frame).
  FrameStats stats;
  compute_frame_stats(frame, opts.crop_ratio, engine.max_size(), engine.patch_size(), stats);
  const FrameScale fs = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, opts);
  negicc::CurveFrame cf = curve_frame_of(stats, fs.frame_matrix, opts);
  if (cf.n <= 0) return true;
  // On a fallback crop, the cells the curve fit anchored on (fallback_picture_cells): rebate and holder cells stay put
  // while picture cells move with the knobs, so counting them would move the anchors by less than the picture does.
  std::vector<uint16_t> kept_grid;
  if (opts.fallback_crop) {
    const std::vector<size_t> kept = fallback_picture_cells(cf.grid, (size_t)cf.n, cf.film_base,
                                                            opts.film_base_is_rebate);
    for (size_t i : kept) kept_grid.insert(kept_grid.end(), cf.grid + i * 3, cf.grid + i * 3 + 3);
    if (!kept.empty()) {
      cf.grid = kept_grid.data();
      cf.n = (int)kept.size();
    }
  }
  // Moved by the difference of two fresh anchors rather than replaced by the one at to, so a replay's recorded ref and
  // u_med carry over exactly where nothing moves.
  const negicc::InputCurves a0 = negicc::anchor_curves(curves, cf, from[0], from[1], from[2]);
  const negicc::InputCurves a1 = negicc::anchor_curves(curves, cf, to[0], to[1], to[2]);
  const ProfileData& pd = bundle.targets[target_idx].film_prof.data;
  for (int ch = 0; ch < 2; ++ch) {
    if (a0.ref[ch] > 0.0f && a1.ref[ch] > 0.0f) out.ref[ch] = curves.ref[ch] * (a1.ref[ch] / a0.ref[ch]);
    out.u_med[ch] = curves.u_med[ch] + (a1.u_med[ch] - a0.u_med[ch]);
    // At most 0, as input_curve_reference holds the cells it is read from: a hold point above ref would step the
    // curve there (curve_shape_ok). At 0 the held curve is the identity below ref.
    out.u_lo[ch] = std::min(curves.u_lo[ch] + (a1.u_lo[ch] - a0.u_lo[ch]), 0.0f);
    const int table_n = pd.in_trc_size[ch + 1];
    scale[ch] = shape_scale_of([&](float t) {
      return negicc::curve_shape_ok(t * out.a[ch], t * out.k[ch], out.u_med[ch], out.ref[ch], table_n, max_dev_stops,
                                    out.u_hold(ch));
    });
    out.a[ch] *= scale[ch];
    out.k[ch] *= scale[ch];
  }
  return true;
}

// The tone stage's plan on the render the conversion exports: the preview of profile pd at params (the search's units)
// at DINOv3's size, one inference on it for the tone heads' input, and the heads' predictions. features holds the
// search's own tone features on entry (read only if that inference fails) and the ones the heads read on return.
static void plan_tone_on_render(SearchFrame& fr, const ProfileData& pd, const ConversionParams& params,
                                const ToneHead* tone_head, int encoding, std::vector<float>& features,
                                ToneStagePlan& tp) {
  std::vector<uint8_t> pv;
  int pw = 0, ph = 0;
  if (tone_head && encoding == ENCODE_SRGB) {
    fr.render_net_preview(pd, params, pv, pw, ph);
    std::vector<float> mu_f, sg_f, tf;
    if (fr.predict_net(pv, pw, ph, mu_f, sg_f, tf) && tf.size() == (size_t)ToneHead::kInDim) {
      features.swap(tf);
      tp.features = "final";
    }
  }
  if (!tone_head) {
    tp.skipped = "off";
  } else if (encoding != ENCODE_SRGB) {
    tp.skipped = "encoding";
  } else if (features.size() != (size_t)ToneHead::kInDim ||
             !tone_head->run(features.data(), tp.pred_mean, tp.pred_sd)) {
    tp.skipped = "features";
  } else {
    tp.preview.swap(pv);
  }
}

namespace negicc {

// ---- The joint fit -------------------------------------------------------------------------------------------
//
// g, b and the G and B curves' bend a_G, a_B (k is 0) in one Levenberg-Marquardt solve, with E tied to the lightness
// constraint: each candidate is scored at the E that renders the grid's median L* at target_L (Auto's), so the fit
// chooses its colour at the lightness the export will have. It sets both the scene-neutral balance (the neutral head's
// anchors) and the overall magenta-green balance (the search's intent field), on nine residuals:
//   r0, r1: the anchors' mean a* and b* toward (1 - w) of Auto's, w = m / (m + kEvidenceHalfMass) the evidence
//           shrinkage (m the sum of p^2 over the cells in range); r0 is divided by the anchors' mean a*'s standard
//           deviation, sqrt((h^2 + m) / (m + h)) kHeadSystematicSd (h = kEvidenceHalfMass), so that at high evidence
//           the anchors are trusted only as far as the head's systematic error allows;
//   r2, r3: the anchors' slopes of a* and b* over L* toward (1 - w s) of Auto's, s the slope shrink's share
//           (kSlopeSpanL), weighted 1/2 sqrt(vL / (vL + 100));
//   r4:     the intent field's mean a* residual, weighted by each cell's 1 / sigma_a^2 over every fit cell, less the
//           share a slope change moves it by (the field's mean L* sits away from the anchors'), less kGreenLeanSe of
//           its standard error (block sums over 4 x 4 cells, detrended in L*); divided by sqrt(se^2 +
//           kHeadSystematicSd^2);
//   r5, r6: the never-greener guard's hinges, on the guarded pass only (JointFitGuard);
//   r7, r8: sqrt(CurveFitOptions::joint_lambda) times a_G and a_B.
// r0, r1 and r4 carry the factor 1/1.5 the residuals have always had (so the damping and the guard weight keep their
// scale). The fit is evaluated on a per-cell model:
//   - each cell's three matrix rows are taken once (merged · rgb), and a candidate's (e, g, b) only scales them;
//   - the curve is applied to each cell's G and B value analytically, in(curve(v)), in place of composing the two
//     4096-entry tables per candidate (the export's tables sample the same function at their entries);
//   - E is solved within [e_lo, e_hi] by secant steps on log E warm-started from the previous candidate's E (one to
//     three grid renders), with a bracketed bisection as the fallback; a candidate whose E would leave the bounds is
//     not one (the export could not render it at target_L there);
//   - the solver has a forward-difference Jacobian, box bounds by projection and the shape (curve_shape_ok over the
//     whole table, at each candidate's anchor) by cutting a step back to the furthest point that keeps it.
// The result's curves are anchored at its E, g and b; the caller re-meters E on the real combined tables, which moves
// it by the small difference between the model and the tables.
class JointCurveModel {
 public:
  JointCurveModel(const PipelineConfig& cfg, const CurveFrame& f, const float* = nullptr, const float* = nullptr)
      : cfg_(cfg), f_(f), rows_(3 * f.n), L_(f.n), ug_(f.n), ub_(f.n) {
    for (int i = 0; i < f.n; ++i) {
      const Rgb x = load_u16(f.grid + 3 * i);
      for (int r = 0; r < 3; ++r)
        rows_[3 * i + r] = f.merged[3 * r] * x.r + f.merged[3 * r + 1] * x.g + f.merged[3 * r + 2] * x.b;
    }
    for (int r = 0; r < 3; ++r)
      fb_[r] = (f.merged[3 * r] * f.film_base[0] + f.merged[3 * r + 1] * f.film_base[1] +
                f.merged[3 * r + 2] * f.film_base[2]) / 65535.0f;
  }

  // The curves of shape (its a and k) anchored at (e, g, b), as anchor_curves anchors them.
  InputCurves anchored(const InputCurves& shape, float e, float g, float b) {
    InputCurves c = shape;
    const float refs[2] = {knee_compress(e * g * fb_[1], f_.knee), knee_compress(e * b * fb_[2], f_.knee)};
    for (int i = 0; i < f_.n; ++i) {
      const float vg = std::max(knee_compress(e * g * rows_[3 * i + 1], f_.knee), 1e-12f);
      const float vb = std::max(knee_compress(e * b * rows_[3 * i + 2], f_.knee), 1e-12f);
      ug_[i] = std::min(std::log2(vg / std::max(refs[0], 1e-12f)), 0.0f);
      ub_[i] = std::min(std::log2(vb / std::max(refs[1], 1e-12f)), 0.0f);
    }
    c.ref[0] = refs[0];
    c.ref[1] = refs[1];
    c.u_lo[0] = f_.n ? *std::min_element(ug_.begin(), ug_.end()) : 0.0f;
    c.u_lo[1] = f_.n ? *std::min_element(ub_.begin(), ub_.end()) : 0.0f;
    c.u_med[0] = median(ug_);
    c.u_med[1] = median(ub_);
    return c;
  }

  // One cell through the pipeline with the curves applied to its G and B value (c anchored).
  Lab cell_lab(int i, float e, float g, float b, const InputCurves& c) const {
    Rgb v = {knee_compress(e * rows_[3 * i], f_.knee), knee_compress(e * g * rows_[3 * i + 1], f_.knee),
             knee_compress(e * b * rows_[3 * i + 2], f_.knee)};
    v.g = clamp01(input_curve(v.g, c.ref[0], c.u_med[0], c.a[0], c.k[0], c.u_hold(0)));
    v.b = clamp01(input_curve(v.b, c.ref[1], c.u_med[1], c.a[1], c.k[1], c.u_hold(1)));
    return linear_srgb_to_lab(to_display(cfg_, pcs_to_linear_srgb_pre_shoulder(apply_profile(cfg_.profile, v))));
  }

  float median_L(float e, float g, float b, const InputCurves& shape) {
    const InputCurves c = anchored(shape, e, g, b);
    for (int i = 0; i < f_.n; ++i) L_[i] = cell_lab(i, e, g, b, c).L;
    std::nth_element(L_.begin(), L_.begin() + f_.n / 2, L_.end());
    return L_[f_.n / 2];
  }

  // Slope shrink: s0 of sd^2 / (sd^2 + s0^2), in L*; most of a slope measured over an L* spread well under s0 is kept.
  static constexpr float kSlopeSpanL = 6.0f;
  // Evidence shrinkage: the evidence mass (sum of p^2) at which the anchors' pull is half its full strength
  // (w = m / (m + this), inside the fit's residuals), so that a correction resting on very little neutral evidence is
  // not trusted. A policy value, not derived.
  // TODO: the value was checked on few low-evidence frames; re-check it on the scans that arrive through the web
  // portal as they accumulate (their evidence distribution, and the corrections of low-evidence scans at 6, 12, 24
  // and 48).
  static constexpr double kEvidenceHalfMass = 12.0;
  static double shrink_weight(double evidence) { return evidence / (evidence + kEvidenceHalfMass); }

  // The scene-neutral anchors for the sidecar's neutral statistics (neutral_stats_on): every cell Auto renders with
  // 2 < L* < 92 and p(neutral) > 0, weighted by p^2 normalised to sum to 1. Without the head's p, with fewer than 8
  // finite cells in range, or when every p^2 is 0, there are none (has_anchors() false).
  void set_scene_neutral(float e0, float g0, float b0) {
    neu_idx_.clear();
    neu_w_.clear();
    has_anchors_ = false;
    if (f_.n <= 0 || !f_.neutral_p) return;

    const InputCurves zero_c{};
    std::vector<Lab> lab0(f_.n);
    std::vector<float> c0(f_.n);
    for (int i = 0; i < f_.n; ++i) {
      lab0[i] = cell_lab(i, e0, g0, b0, zero_c);
      const float c = std::hypot(lab0[i].a, lab0[i].b);
      c0[i] = std::isfinite(c) && std::isfinite(lab0[i].L) ? c : INFINITY;
    }

    // The cells in range, collected by lightness band ((2, 22], (22, 45], (45, 70], (70, 92)) and used together: the
    // bands balance nothing; they only fix the order of the anchors and so of every sum over them (collecting them in
    // grid order instead moves 28 of 29 test frames by rounding).
    std::vector<int> bands[4];
    int total = 0;
    for (int i = 0; i < f_.n; ++i) {
      if (!std::isfinite(c0[i])) continue;
      const float L = lab0[i].L;
      if (L > 2.0f && L < 92.0f) {
        if (L <= 22.0f) bands[0].push_back(i);
        else if (L <= 45.0f) bands[1].push_back(i);
        else if (L <= 70.0f) bands[2].push_back(i);
        else bands[3].push_back(i);
        ++total;
      }
    }
    if (total < 8) return;

    std::vector<int> b_sel[4];
    std::vector<float> pw(f_.n, 0.0f);  // p^2 per cell
    for (int b = 0; b < 4; ++b) {
      for (int i : bands[b]) {
        const float p = std::clamp(f_.neutral_p[i], 0.0f, 1.0f);
        pw[i] = p * p;
        if (pw[i] > 0.0f) b_sel[b].push_back(i);
      }
    }

    float w_sum = 0.0f;
    for (int b = 0; b < 4; ++b) {
      for (int i : b_sel[b]) {
        neu_idx_.push_back(i);
        neu_w_.push_back(pw[i]);
        w_sum += pw[i];
      }
    }
    if (!(w_sum > 0.0f)) {
      neu_idx_.clear();
      neu_w_.clear();
      return;
    }
    for (float& w : neu_w_) w /= w_sum;
    has_anchors_ = true;
  }

  // set_scene_neutral found anchors (the head's p, with some evidence).
  bool has_anchors() const { return has_anchors_; }

  NeutralStats neutral_stats_on(const PipelineConfig& cfg, float e, float g, float b) const {
    NeutralStats st;
    st.m = (int)neu_idx_.size();
    if (st.m <= 0) return st;
    float m[9];
    candidate_matrix(f_.merged, e, g, b, m);
    std::vector<Lab> labs(st.m);
    double sL = 0.0, sa = 0.0, sb = 0.0;
    for (int k = 0; k < st.m; ++k) {
      const int i = neu_idx_[k];
      const double w = neu_w_[k];
      labs[k] = linear_srgb_to_lab(to_display(cfg, convert_pixel_linear(cfg, m, f_.grid + 3 * i)));
      sL += w * labs[k].L;
      sa += w * labs[k].a;
      sb += w * labs[k].b;
    }
    return compute_neutral_moments(labs, sL, sa, sb, st);
  }

  // E with the grid's median L* at target_L within [e_lo, e_hi] (a larger E renders darker: the median falls with log
  // E, each cell's L* does). Secant steps on log E from e_warm (clamped into the bounds), each new point kept in a
  // bracket of the two nearest points either side of the target; where the secant leaves the bracket or stalls, the
  // bounds the bracket lacks are tested and the bracket bisected. False when the target lies outside the bounds (the
  // median at one bound is already past it): e is that bound, and the point is not one the export can render at
  // target_L.
  bool solve_e(float g, float b, const InputCurves& shape, float target_L, float e_warm, float e_lo, float e_hi,
               float tol, int& renders, float& e) {
    const float lo_t = std::log(e_lo), hi_t = std::log(e_hi);
    auto f = [&](float t) {
      ++renders;
      return median_L(std::exp(t), g, b, shape) - target_L;
    };
    // The bracket: ta the largest log E seen with the median above the target (f > 0), tc the smallest below it.
    bool has_a = false, has_c = false;
    float ta = lo_t, tc = hi_t;
    auto note = [&](float t, float ft) {
      if (ft > 0.0f) {
        if (!has_a || t > ta) ta = t;
        has_a = true;
      } else {
        if (!has_c || t < tc) tc = t;
        has_c = true;
      }
    };
    auto at = [&](float t, bool reached) {
      e = std::exp(t);
      return reached;
    };
    float t0 = std::min(hi_t, std::max(lo_t, std::log(e_warm))), f0 = f(t0);
    if (std::fabs(f0) <= tol) return at(t0, true);
    note(t0, f0);
    // The second point: 0.05 in log E towards the target. Where t0 sits on the bound that step would cross, the
    // target is beyond the bound (the median is monotonic in log E): not reachable.
    const float d = f0 > 0.0f ? 0.05f : -0.05f;
    const float t_bound = d > 0.0f ? hi_t : lo_t;
    if (t0 == t_bound) return at(t0, false);
    float t1 = (d > 0.0f) ? std::min(hi_t, t0 + d) : std::max(lo_t, t0 + d), f1 = f(t1);
    if (std::fabs(f1) <= tol) return at(t1, true);
    note(t1, f1);
    if (t1 == t_bound && (f1 > 0.0f) == (f0 > 0.0f)) return at(t1, false);  // still short at the bound
    for (int it = 0; it < 8; ++it) {
      if (f1 == f0) break;
      const float t2 = t1 - f1 * (t1 - t0) / (f1 - f0);
      const float b_lo = has_a ? ta : lo_t, b_hi = has_c ? tc : hi_t;
      if (!(t2 > b_lo && t2 < b_hi)) break;  // outside the bracket (or the bounds): bisect instead
      t0 = t1;
      f0 = f1;
      t1 = t2;
      f1 = f(t1);
      if (std::fabs(f1) <= tol) return at(t1, true);
      note(t1, f1);
    }
    // The bisection needs both sides: test the bound the bracket lacks (the target beyond it: not reachable).
    if (!has_a) {
      const float fl = f(lo_t);
      if (std::fabs(fl) <= tol) return at(lo_t, true);
      if (fl < 0.0f) return at(lo_t, false);
      note(lo_t, fl);
    }
    if (!has_c) {
      const float fh = f(hi_t);
      if (std::fabs(fh) <= tol) return at(hi_t, true);
      if (fh > 0.0f) return at(hi_t, false);
      note(hi_t, fh);
    }
    for (int it = 0; it < 40 && tc - ta > 1e-6f; ++it) {
      const float mid = 0.5f * (ta + tc), fm = f(mid);
      if (std::fabs(fm) <= tol) return at(mid, true);
      note(mid, fm);
    }
    e = std::exp(0.5f * (ta + tc));
    return true;
  }

 private:
  NeutralStats compute_neutral_moments(const std::vector<Lab>& labs, double sL, double sa, double sb,
                                       NeutralStats& st) const {
    double vL = 0.0, sLa = 0.0, sLb = 0.0;
    for (int k = 0; k < st.m; ++k) {
      const double w = neu_w_[k];
      const double dL = labs[k].L - sL;
      vL += w * dL * dL;
      sLa += w * dL * (labs[k].a - sa);
      sLb += w * dL * (labs[k].b - sb);
    }
    const double ka = 50.0 * sLa / (vL + 25.0);
    const double kb = 50.0 * sLb / (vL + 25.0);
    st.a_bar = (float)sa;
    st.b_bar = (float)sb;
    st.k_a = (float)ka;
    st.k_b = (float)kb;
    return st;
  }

  static float median(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    const size_t h = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    const float hi = v[h];
    if (v.size() % 2) return hi;
    return 0.5f * (*std::max_element(v.begin(), v.begin() + h) + hi);
  }

  PipelineConfig cfg_;
  CurveFrame f_;
  float fb_[3] = {0.0f, 0.0f, 0.0f};
  std::vector<float> rows_, L_, ug_, ub_;
  std::vector<int> neu_idx_;
  std::vector<float> neu_w_;
  bool has_anchors_ = false;
};

// The shadow exemption's weight w_s = 1 - smoothstep((L*_Auto - kGreenGuardShadowL0) / kGreenGuardShadowWidth + 0.5):
// 1 in the deep shadows, 0.5 at L* 15, 0 above L* 20. smoothstep(x) = 3x^2 - 2x^3 on [0, 1], the cubic Hermite step.
constexpr double kGreenGuardShadowL0 = 15.0;
constexpr double kGreenGuardShadowWidth = 10.0;
// A cell's a* as the guard's means count it: a_Auto + d, d = a - a_Auto, with a negative d (the cell greener than at
// Auto) scaled by 1 - w_s, w_s the shadow weight of the cell's L* at Auto.
inline double green_guard_cell_a(double a, double a_auto, double L_auto) {
  if (!std::isfinite(a) || !std::isfinite(a_auto)) return a;
  const double d = a - a_auto;
  if (d >= 0.0) return a;
  const double x = std::clamp((L_auto - kGreenGuardShadowL0) / kGreenGuardShadowWidth + 0.5, 0.0, 1.0);
  const double ws = 1.0 - x * x * (3.0 - 2.0 * x);
  return a_auto + (1.0 - ws) * d;
}
constexpr float kGreenGuardWeight = 4.0f;
constexpr double kGreenGuardMinCells = 8.0;
constexpr double kGreenGuardMinMass = 2.0;

// The never-greener guard on one pass of the joint fit: its cells (Auto's render at L* 2..92), their p^2, Auto's a*
// and L* per cell, Auto's two means (ref) and which of them count. set_cells() takes the cells from Auto's render once
// Auto's E is solved; means() gives a candidate's two means; hinge() a mean's excess as the residual the guarded pass
// adds; binds() whether a result breaks the bound.
struct JointFitGuard {
  std::vector<char> in;
  std::vector<double> pw, auto_a, auto_L;  // p^2; Auto's a* (a cell a candidate renders non-finite counts at it) and L*
  double ref[2] = {0.0, 0.0};
  bool counted[2] = {false, false};

  // lab_auto(i): cell i's Lab on Auto's render; neutral_p: the head's p per cell, or null.
  template <typename AutoLab>
  void set_cells(int n, AutoLab lab_auto, const float* neutral_p) {
    in.assign(n, 0);
    pw.assign(n, 0.0);
    auto_a.assign(n, 0.0);
    auto_L.assign(n, 0.0);
    double na = 0.0, wp = 0.0;
    for (int i = 0; i < n; ++i) {
      const Lab l = lab_auto(i);
      if (!std::isfinite(l.L) || !std::isfinite(l.a) || !(l.L > 2.0f && l.L < 92.0f)) continue;
      in[i] = 1;
      auto_a[i] = l.a;
      auto_L[i] = l.L;
      const double p = neutral_p ? std::clamp((double)neutral_p[i], 0.0, 1.0) : 0.0;
      pw[i] = p * p;
      na += 1.0;
      wp += pw[i];
    }
    counted[0] = na >= kGreenGuardMinCells;
    counted[1] = wp >= kGreenGuardMinMass;
  }
  // a_of(i): the candidate's a* of cell i. v: the mean over the guard's cells and the p^2-weighted mean, each cell's
  // a* as green_guard_cell_a counts it.
  template <typename CellA>
  void means(CellA a_of, double v[2]) const {
    double sa = 0.0, na = 0.0, sp = 0.0, wp = 0.0;
    for (int i = 0; i < (int)in.size(); ++i) {
      if (!in[i]) continue;
      // The same cells for every candidate (the ones set_cells counted): a cell a candidate renders non-finite counts
      // at Auto's a*, so the two means never compare different populations.
      double a = a_of(i);
      if (!std::isfinite(a)) a = auto_a[i];
      a = green_guard_cell_a(a, auto_a[i], auto_L[i]);
      sa += a;
      na += 1.0;
      sp += pw[i] * a;
      wp += pw[i];
    }
    v[0] = na > 0 ? sa / na : 0.0;
    v[1] = wp > 0 ? sp / wp : 0.0;
  }
  double hinge(int k, const double v[2]) const {
    return counted[k] ? (double)kGreenGuardWeight * std::max(0.0, ref[k] - kGreenGuardTolAb - v[k]) : 0.0;
  }
  bool binds(int k, const double v[2]) const { return counted[k] && ref[k] - kGreenGuardTolAb - v[k] > 0.0; }
};

// The fifth residual's two stated constants (not derived, not tuned). kHeadSystematicSd: each head's frame-level
// systematic error on the overall a*, taken equal (1 a*) for the neutral head's anchors and the intent field; it caps
// how far either is trusted at high evidence, so their disagreement is split. kGreenLeanSe: the intent residual's
// target leans toward magenta by this many of its standard errors (a slightly magenta frame is preferred to a
// slightly green one).
constexpr double kHeadSystematicSd = 1.0;
constexpr double kGreenLeanSe = 1.0;

// The joint fit's Levenberg-Marquardt loop on a residual function of (p, e): forward differences, box bounds by
// projection, the shape (curve_shape_ok at each candidate's anchor) by cutting a step back, E solved at each point.
using JointResid = std::function<void(const float* p, float e, std::vector<double>& r)>;
struct JointLM {
  JointCurveModel* model;
  float g0, b0, e0, target_L, e_lo, e_hi;
  const int* table_n;
  CurveFitOptions o;
  float lo[4] = {}, hi[4] = {};
  int iters = 0, evaluations = 0, renders = 0;
  bool settled_all = true;

  InputCurves shape_of(const float* p) const {
    InputCurves c;
    c.hold = o.hold_slope;
    c.a[0] = p[2];
    c.a[1] = p[3];
    return c;
  }
  // g in [g0 * 2^-s, g0 * 2^s] and b alike (floored at kGainFloor), |a| <= curve_bound.
  void bounds() {
    const float g_lo = g0 * std::exp2(-o.g_bound_stops), g_hi = g0 * std::exp2(o.g_bound_stops);
    const float b_lo = b0 * std::exp2(-o.b_bound_stops), b_hi = b0 * std::exp2(o.b_bound_stops);
    const float l[4] = {std::max(kGainFloor, g_lo), std::max(kGainFloor, b_lo), -o.curve_bound, -o.curve_bound};
    const float h[4] = {g_hi, b_hi, o.curve_bound, o.curve_bound};
    std::copy(l, l + 4, lo);
    std::copy(h, h + 4, hi);
  }
  bool solve_point(const float* p, float e_warm, float& e, bool check_shape) {
    const InputCurves shape = shape_of(p);
    if (o.solve_e) {
      if (!model->solve_e(p[0], p[1], shape, target_L, e_warm, e_lo, e_hi, o.e_tol_L, renders, e)) return false;
    } else {
      e = e0;
    }
    if (!check_shape) return true;
    const InputCurves c = model->anchored(shape, e, p[0], p[1]);
    return curve_shape_ok(c.a[0], c.k[0], c.u_med[0], c.ref[0], table_n[0], o.max_dev_stops, c.u_hold(0)) &&
           curve_shape_ok(c.a[1], c.k[1], c.u_med[1], c.ref[1], table_n[1], o.max_dev_stops, c.u_hold(1));
  }
  bool evaluate(const JointResid& R, const float* p, float e_warm, float& e, std::vector<double>& r, double& cost,
                bool check_shape) {
    ++evaluations;
    if (!solve_point(p, e_warm, e, check_shape)) return false;
    R(p, e, r);
    double s = 0.0;
    for (double v : r) s += v * v;
    cost = s;
    return std::isfinite(cost);
  }
  float cut_back(const float* p, const float* q, float e, float& e_t) {
    float t_ok = 0.0f, t_bad = 1.0f;
    e_t = e;
    for (int it = 0; it < 10; ++it) {
      const float t = 0.5f * (t_ok + t_bad);
      float qt[4];
      for (int j = 0; j < 4; ++j) qt[j] = p[j] + t * (q[j] - p[j]);
      float et = e;
      if (solve_point(qt, e, et, true)) {
        t_ok = t;
        e_t = et;
      } else {
        t_bad = t;
      }
    }
    return t_ok;
  }
  // p in/out (start / result), e in/out. False when the start is infeasible.
  bool run(const JointResid& R, float* p, float& e) {
    std::vector<double> r, rt, rj;
    double cost = 0.0;
    float e_s = e;
    if (!evaluate(R, p, e_s, e, r, cost, true)) return false;
    const int m = 4;
    double lambda = 1e-3;
    bool settled = cost <= 1e-12;
    for (int iter = 0; iter < 25 && !settled; ++iter) {
      const size_t nr = r.size();
      std::vector<double> J(nr * m, 0.0);
      for (int j = 0; j < m; ++j) {
        float q[4];
        std::copy(p, p + 4, q);
        const float h = (q[j] + 1e-3f <= hi[j]) ? 1e-3f : -1e-3f;
        q[j] += h;
        float ej = e;
        double cj = 0.0;
        if (!evaluate(R, q, e, ej, rj, cj, false) || rj.size() != nr) continue;
        for (size_t k = 0; k < nr; ++k) J[k * m + j] = (rj[k] - r[k]) / h;
      }
      double A[4][4] = {}, gvec[4] = {};
      for (size_t k = 0; k < nr; ++k)
        for (int a = 0; a < m; ++a) {
          gvec[a] += J[k * m + a] * r[k];
          for (int bb = a; bb < m; ++bb) A[a][bb] += J[k * m + a] * J[k * m + bb];
        }
      for (int a = 0; a < m; ++a)
        for (int bb = 0; bb < a; ++bb) A[a][bb] = A[bb][a];
      for (int a = 0; a < m; ++a)
        if ((p[a] <= lo[a] + 1e-5f && gvec[a] > 0.0) || (p[a] >= hi[a] - 1e-5f && gvec[a] < 0.0)) {
          for (int bb = 0; bb < m; ++bb) A[a][bb] = A[bb][a] = 0.0;
          A[a][a] = 1.0;
          gvec[a] = 0.0;
        }
      bool accepted = false;
      for (int tries = 0; tries < 10 && !accepted; ++tries) {
        double M[4][5];
        for (int a = 0; a < m; ++a) {
          for (int bb = 0; bb < m; ++bb) M[a][bb] = A[a][bb] + (a == bb ? lambda * std::max(A[a][a], 1e-6) : 0.0);
          M[a][4] = -gvec[a];
        }
        for (int c = 0; c < m; ++c) {
          int piv = c;
          for (int rr = c + 1; rr < m; ++rr)
            if (std::fabs(M[rr][c]) > std::fabs(M[piv][c])) piv = rr;
          for (int cc = 0; cc < 5; ++cc) std::swap(M[c][cc], M[piv][cc]);
          if (std::fabs(M[c][c]) < 1e-300) M[c][c] = 1e-300;
          for (int rr = c + 1; rr < m; ++rr) {
            const double fct = M[rr][c] / M[c][c];
            for (int cc = c; cc < 5; ++cc) M[rr][cc] -= fct * M[c][cc];
          }
        }
        double delta[4];
        for (int c = m - 1; c >= 0; --c) {
          double sum = M[c][4];
          for (int cc = c + 1; cc < m; ++cc) sum -= M[c][cc] * delta[cc];
          delta[c] = sum / M[c][c];
        }
        float step = 0.0f;
        for (int j = 0; j < m; ++j)
          step = std::max(step, std::fabs(std::min(hi[j], std::max(lo[j], p[j] + (float)delta[j])) - p[j]));
        if (step < 1e-5f) {
          settled = true;
          break;
        }
        float q[4], eq = e;
        double cq = 0.0;
        bool feasible = false;
        for (float step_s : {1.0f, 0.5f, 0.25f, 0.1f, 0.05f}) {
          float qt[4];
          for (int j = 0; j < m; ++j) qt[j] = std::min(hi[j], std::max(lo[j], p[j] + step_s * (float)delta[j]));
          float eq_t = e;
          double cq_t = 0.0;
          bool ok = evaluate(R, qt, e, eq_t, rt, cq_t, true);
          if (!ok && step_s == 1.0f) {
            float e_t = e;
            const float t_ok = cut_back(p, qt, e, e_t);
            if (t_ok > 0.0f) {
              for (int j = 0; j < m; ++j) qt[j] = p[j] + t_ok * (qt[j] - p[j]);
              ok = evaluate(R, qt, e_t, eq_t, rt, cq_t, true);
            }
          }
          if (ok && cq_t < cost) {
            std::copy(qt, qt + 4, q);
            eq = eq_t;
            cq = cq_t;
            feasible = true;
            break;
          }
        }
        if (feasible) {
          const double gain = cost - cq;
          std::copy(q, q + 4, p);
          e = eq;
          r.swap(rt);
          cost = cq;
          lambda = std::max(lambda / 3.0, 1e-9);
          accepted = true;
          ++iters;
          if (gain < 1e-6 * std::max(1.0, cost) || cost < 1e-8) settled = true;
        } else {
          lambda *= 4.0;
        }
      }
      if (!accepted && !settled) break;
    }
    settled_all = settled_all && settled;
    return true;
  }
};

// Weighted moments over a cell set: mean L*, a*, b*, the L* variance and the slopes 50 cov / (var + 25).
struct JointMoments {
  double L = 0, a = 0, b = 0, vL = 0, ka = 0, kb = 0;
};
inline JointMoments joint_moments(const std::vector<Lab>& labs, const std::vector<int>& idx,
                                  const std::vector<double>& w) {
  JointMoments m;
  double ws = 0;
  for (size_t k = 0; k < idx.size(); ++k) {
    const Lab& l = labs[idx[k]];
    ws += w[k];
    m.L += w[k] * l.L;
    m.a += w[k] * l.a;
    m.b += w[k] * l.b;
  }
  if (!(ws > 0)) return m;
  m.L /= ws;
  m.a /= ws;
  m.b /= ws;
  double sLa = 0, sLb = 0;
  for (size_t k = 0; k < idx.size(); ++k) {
    const Lab& l = labs[idx[k]];
    const double dL = l.L - m.L, wk = w[k] / ws;
    m.vL += wk * dL * dL;
    sLa += wk * dL * (l.a - m.a);
    sLb += wk * dL * (l.b - m.b);
  }
  m.ka = 50.0 * sLa / (m.vL + 25.0);
  m.kb = 50.0 * sLb / (m.vL + 25.0);
  return m;
}

// The joint fit: g, b, a_G and a_B in one Levenberg-Marquardt solve, E tied to Auto's median L*, on five residuals
// and the curve damping (see the section comment above). ok false: fewer than 8 cells in range, or no feasible start;
// the caller then keeps Auto's colour. The fit runs without the never-greener guard first; when its result is greener
// than Auto's (deep shadows exempt) it runs again from the start with the guard's hinges.
JointCurveFit fit_input_curves_joint(const PipelineConfig& cfg, const CurveFrame& f, const JointFitField& fi, float e0,
                                     float g0, float b0, float target_L, const int table_n[2], const CurveFitOptions& o,
                                     float e_lo, float e_hi) {
  JointCurveFit out;
  out.ok = false;
  const int n = f.n;
  JointCurveModel model(cfg, f);
  if (!(e_lo > 0.0f)) e_lo = e0 * 0.25f;
  if (!(e_hi > e_lo)) e_hi = std::max(e_lo, e0 * 4.0f);
  JointLM lm{&model, g0, b0, e0, target_L, e_lo, e_hi, table_n, o};
  lm.bounds();
  const double sqrt_lambda = std::sqrt(std::max(0.0, (double)o.joint_lambda));
  auto labs_at = [&](const float* p, float e, std::vector<Lab>& labs) {
    const InputCurves c = model.anchored(lm.shape_of(p), e, p[0], p[1]);
    labs.resize(n);
    for (int i = 0; i < n; ++i) labs[i] = model.cell_lab(i, e, p[0], p[1], c);
  };

  // Auto: E solved, its cells; the cells in range (2 < L* < 92 at Auto) and their p^2, whose sum is the evidence m.
  const float p0[4] = {g0, b0, 0.0f, 0.0f};
  float eA = e0;
  if (!lm.solve_point(p0, e0, eA, true)) {
    out.skipped = "start";
    return out;
  }
  std::vector<Lab> lab0;
  labs_at(p0, eA, lab0);
  std::vector<int> B;
  std::vector<double> p2;
  double m = 0.0;
  for (int i = 0; i < n; ++i) {
    const Lab& l = lab0[i];
    if (!std::isfinite(l.L) || !std::isfinite(l.a) || !std::isfinite(l.b) || !(l.L > 2.0f && l.L < 92.0f)) continue;
    B.push_back(i);
    const double p = f.neutral_p ? std::clamp((double)f.neutral_p[i], 0.0, 1.0) : 0.0;
    p2.push_back(p * p);
    m += p * p;
  }
  out.evidence = (float)m;
  if ((int)B.size() < 8) {
    out.skipped = "cells";
    return out;
  }

  JointFitGuard guard;
  auto guard_means = [&](const float* p, float e, double v[2]) {
    const InputCurves c = model.anchored(lm.shape_of(p), e, p[0], p[1]);
    guard.means([&](int i) { return (double)model.cell_lab(i, e, p[0], p[1], c).a; }, v);
  };
  {
    const InputCurves c = model.anchored(InputCurves{}, eA, g0, b0);
    guard.set_cells(n, [&](int i) { return model.cell_lab(i, eA, g0, b0, c); }, f.neutral_p);
    guard_means(p0, eA, guard.ref);
  }
  for (int k = 0; k < 2; ++k) {
    out.guard.counted[k] = guard.counted[k];
    out.guard.auto_a[k] = (float)guard.ref[k];
  }

  // The anchors' weights: p^2, plus kAnchorEps spread evenly so that a frame without evidence still has defined
  // moments (they then carry no weight in the residuals: w = 0).
  constexpr double kAnchorEps = 1e-3;
  const double w = JointCurveModel::shrink_weight(m);
  std::vector<double> om(B.size());
  for (size_t k = 0; k < B.size(); ++k) om[k] = (p2[k] + kAnchorEps / B.size()) / (m + kAnchorEps);
  const JointMoments M0 = joint_moments(lab0, B, om);
  const double slope_share = M0.vL / (M0.vL + (double)JointCurveModel::kSlopeSpanL * JointCurveModel::kSlopeSpanL);
  const double w_slope = 0.5 * std::sqrt(M0.vL / (M0.vL + 100.0));
  // The anchors' mean a*: a noise term over m anchors plus the head's systematic error (kHeadSystematicSd, in units
  // of the noise), sigma = sqrt((h^2 + m) / (m + h)), h = kEvidenceHalfMass.
  constexpr double h = JointCurveModel::kEvidenceHalfMass;
  const double sig_anc = std::sqrt((h * h + m) / (m + h)) * kHeadSystematicSd;
  const double kt_a = (1.0 - w * slope_share) * M0.ka, kt_b = (1.0 - w * slope_share) * M0.kb;

  // The intent field's precision weights (1 / sigma_a^2) over every fit cell, normalised. Without a field (no mu or
  // sigma, or block indices that do not cover the cells) or with no precision at all, the fifth residual is absent
  // and the fit is the four-residual fit.
  bool intent = fi.mu && fi.sigma && fi.nbx > 0 && (int)fi.bx.size() == n && (int)fi.by.size() == n;
  // Each cell's block within the field: 0 <= bx < nbx, and 0 <= by < n (a block row holds at least one cell).
  for (int i = 0; intent && i < n; ++i) intent = fi.bx[i] >= 0 && fi.bx[i] < fi.nbx && fi.by[i] >= 0 && fi.by[i] < n;
  std::vector<double> al(n, 0.0);
  double asum = 0;
  if (intent) {
    for (int i = 0; i < n; ++i) {
      const double s = std::max((double)fi.sigma[3 * i + 1], 1e-3);
      al[i] = 1.0 / (s * s);
      if (!std::isfinite(lab0[i].a)) al[i] = 0.0;
      asum += al[i];
    }
    intent = asum > 0.0;
  }
  double se = 0.0, dL50 = 0.0;
  if (intent) {
    for (double& v : al) v /= asum;
    double La = 0;
    for (int i = 0; i < n; ++i) La += al[i] * lab0[i].L;
    // The standard error of the field's mean a* residual at Auto: block sums over 4 x 4 cell blocks of the residual,
    // linearly detrended in L*.
    std::vector<double> d0(n);
    double dbar = 0;
    for (int i = 0; i < n; ++i) {
      d0[i] = al[i] > 0 ? fi.mu[3 * i + 1] - lab0[i].a : 0.0;
      dbar += al[i] * d0[i];
    }
    double szz = 0, szd = 0;
    for (int i = 0; i < n; ++i) {
      const double z = (lab0[i].L - La) / 50.0;
      szz += al[i] * z * z;
      szd += al[i] * z * (d0[i] - dbar);
    }
    const double kd = szz > 0 ? szd / szz : 0.0;
    std::vector<double> bs((size_t)fi.nbx * (1 + *std::max_element(fi.by.begin(), fi.by.end())), 0.0);
    for (int i = 0; i < n; ++i) {
      const double dt = (d0[i] - dbar) - kd * (lab0[i].L - La) / 50.0;
      bs[(size_t)fi.by[i] * fi.nbx + fi.bx[i]] += al[i] * dt;
    }
    double se2 = 0;
    for (double v : bs) se2 += v * v;
    se = std::sqrt(se2);
    // The lever arm: the field's weighted mean L* sits away from the anchors', so a slope change moves the field's
    // mean a*; (k_a - kt_a) dL50 removes that share, dL50 = (L_field - L_anchors) / 50 x (vL + 25) / max(vL, 25)
    // (k_a is the slope damped by vL / (vL + 25); below vL = 25, anchors on one object of nearly one lightness, the
    // undamping stops at 2 so a slope measured over a narrow span is not amplified).
    dL50 = (La - M0.L) / 50.0 * (M0.vL + 25.0) / std::max(M0.vL, 25.0);
  }
  constexpr double c_res = 1.0 / 1.5;   // the factor 1/1.5 of r0, r1 and r4 (the joint fit's notes above)
  const double r4_scale = c_res / std::sqrt(se * se + kHeadSystematicSd * kHeadSystematicSd);
  bool guard_path = false;
  std::vector<Lab> labs;
  auto r4_of = [&](const std::vector<Lab>& L, const JointMoments& Mp) {
    if (!intent) return 0.0;
    // A cell the candidate renders non-finite is skipped without renormalising the weights (the sum shrinks a little).
    double s = 0;
    for (int i = 0; i < n; ++i)
      if (al[i] > 0 && std::isfinite(L[i].a)) s += al[i] * (L[i].a - fi.mu[3 * i + 1]);
    return r4_scale * (s - (Mp.ka - kt_a) * dL50 - kGreenLeanSe * se);
  };
  const JointResid R = [&](const float* q, float eq, std::vector<double>& r) {
    labs_at(q, eq, labs);
    const JointMoments Mp = joint_moments(labs, B, om);
    r.assign(9, 0.0);
    r[0] = c_res / sig_anc * (Mp.a - (1.0 - w) * M0.a);
    r[1] = c_res * (Mp.b - (1.0 - w) * M0.b);
    r[2] = w_slope * (Mp.ka - kt_a);
    r[3] = w_slope * (Mp.kb - kt_b);
    r[4] = r4_of(labs, Mp);
    if (guard_path) {
      double v[2];
      guard.means([&](int i) { return (double)labs[i].a; }, v);
      r[5] = guard.hinge(0, v);
      r[6] = guard.hinge(1, v);
    }
    r[7] = sqrt_lambda * q[2];
    r[8] = sqrt_lambda * q[3];
  };
  auto loss_at = [&](const float* q, float eq) {
    std::vector<double> r;
    R(q, eq, r);
    double s = 0.0;
    for (int k = 0; k < 5; ++k) s += r[k] * r[k];
    return s;
  };
  out.shrink = (float)w;
  out.slope_share = (float)slope_share;
  out.span_L = (float)std::sqrt(M0.vL);
  out.anchor_sd = (float)sig_anc;
  out.intent_se = (float)se;
  out.intent_auto = intent ? (float)(r4_of(lab0, M0) / r4_scale) : 0.0f;
  out.loss_before = loss_at(p0, eA);

  float p[4];
  float e = eA;
  std::copy(p0, p0 + 4, p);
  lm.run(R, p, e);  // cannot fail here: its start, Auto's point, was solved above
  {
    double v[2];
    guard_means(p, e, v);
    out.guard.free_fit_a[0] = (float)v[0];
    out.guard.free_fit_a[1] = (float)v[1];
    if (guard.binds(0, v) || guard.binds(1, v)) {
      guard_path = true;
      std::copy(p0, p0 + 4, p);
      e = eA;
      lm.settled_all = true;  // the free fit's result is discarded, and with it whether its run settled
      lm.run(R, p, e);
      out.guard.refit = true;
    }
  }
  {
    double v[2];
    guard_means(p, e, v);
    for (int k = 0; k < 2; ++k) {
      out.guard.fit_a[k] = (float)v[k];
      if (guard.binds(k, v)) out.guard.binding = true;
    }
  }
  guard_path = false;
  labs_at(p, e, labs);
  out.intent_after = intent ? (float)(r4_of(labs, joint_moments(labs, B, om)) / r4_scale) : 0.0f;
  out.loss_after = loss_at(p, e);
  out.ok = true;
  out.feasible = true;
  out.converged = lm.settled_all;
  out.iterations = lm.iters;
  out.evaluations = lm.evaluations;
  out.renders = lm.renders;
  out.g = p[0];
  out.b = p[1];
  out.e = e;
  out.curves = model.anchored(lm.shape_of(p), e, p[0], p[1]);
  return out;
}

// The grid's median L* through cfg at (e, g, b) (nearest rank over the cells).
inline float grid_median_L(const PipelineConfig& cfg, const float* merged, float e, float g, float b,
                           const uint16_t* grid, int n) {
  if (n <= 0) return 0.0f;
  float m[9];
  candidate_matrix(merged, e, g, b, m);
  std::vector<float> L(n);
  for (int i = 0; i < n; ++i) L[i] = linear_srgb_to_lab(to_display(cfg, convert_pixel_linear(cfg, m, grid + 3 * i))).L;
  std::nth_element(L.begin(), L.begin() + n / 2, L.end());
  return L[n / 2];
}

// E re-metered so the grid's median L* through the combined profile at the fitted g, b equals target_L (Auto's): a
// bisection in log E (a larger E renders darker), the curves (shape's a and k) anchored at each E it tries, so the
// profile it measures is the one the export renders at that E. cfg carries the bracket's own profile. The bisection
// runs over [e_centre / 2, 2 e_centre] within [e_lo, e_hi] when the target lies there (both ends tested first), else
// over [e_lo, e_hi]; where the target lies outside those too, *clipped is set and E is the bound it reached. It is used
// instead of a fixed point on E, g and b after the fit, which would follow its own darker render.
inline float solve_e_for_median_L(PipelineConfig cfg, const CurveFrame& f, const InputCurves& shape, float e_centre,
                                  float e_lo, float e_hi, float g, float b, float target_L, bool* clipped = nullptr,
                                  int iters = 40) {
  const ProfileData base = cfg.profile;
  CombinedProfile comb;
  auto median_at = [&](float e) {
    comb.build(base, anchor_curves(shape, f, e, g, b));
    cfg.profile = comb.data;
    return grid_median_L(cfg, f.merged, e, g, b, f.grid, f.n);
  };
  if (clipped) *clipped = false;
  float lo = std::max(e_lo, e_centre * 0.5f), hi = std::min(e_hi, e_centre * 2.0f);
  const bool enclosed = lo < hi && median_at(lo) >= target_L && median_at(hi) <= target_L;
  if (!enclosed) {
    lo = e_lo;
    hi = e_hi;
    const float L_lo = median_at(lo), L_hi = median_at(hi);
    const bool dark_at_lo = L_lo + 0.05f < target_L;  // darker than the target even at the lowest E
                                                      // (0.05 L* LUT tolerance)
    if (dark_at_lo || L_hi - 0.05f > target_L) {      // or lighter even at the highest
      if (clipped) *clipped = true;
      return L_lo < target_L ? lo : hi;
    }
    if (L_lo <= target_L) return lo;
    if (L_hi >= target_L) return hi;
  }
  for (int i = 0; i < iters; ++i) {
    const float mid = std::sqrt(lo * hi);
    if (median_at(mid) < target_L) hi = mid;
    else lo = mid;
  }
  return std::sqrt(lo * hi);
}

}  // namespace negicc

// The white-light fit on plain data (fit_white_light_curves): the steps after the frame and its intent field are
// known, in the order run() takes them, and the state they share. neg_process's WhiteLightFit and the companion
// application both run it.
class WhiteLightFitCore {
 public:
  WhiteLightFitCore(const WhiteLightFitData& d, const negicc::CurveFitOptions& fit_opts,
                    const WhiteLightRolloff& rolloff, WhiteLightFitResult& out)
      : d_(d), fit_opts_(fit_opts), rolloff_(rolloff), out_(out) {}

  bool run() {
    // Pinned parameters: g and b stay at the search's, which held them, and E is neither solved per candidate nor
    // re-metered.
    if (d_.pin_mask & PIN_G) fit_opts_.g_bound_stops = 0.0f;
    if (d_.pin_mask & PIN_B) fit_opts_.b_bound_stops = 0.0f;
    if (pin_e()) fit_opts_.solve_e = false;
    if (!prepare()) return false;
    fit_and_remeter();
    compose_curves();
    record();
    return true;
  }

 private:
  bool pin_e() const { return (d_.pin_mask & PIN_E) != 0; }

  // The export's roll-off on profile p (the bracket's tables composed with curves c) at (e, g, b), as the
  // conversion measures it (sRGB only).
  float rolloff_at(const negicc::ProfileData& p, const negicc::InputCurves& c, float e, float g, float b,
                   float* q995) const {
    if (d_.encoding != ENCODE_SRGB) return 1.0f;
    return rolloff_(p, c, e, g, b, q995);
  }

  // ---- 0. Prepare: the curves' anchor, the cells the fit uses, Auto's render and lightness, E's bounds, and the
  // scene-neutral anchors ----
  bool prepare() {
    const size_t n = (size_t)d_.n;
    if (d_.mu.size() != n * 3 || d_.sigma.size() != n * 3 || n == 0 || !d_.prof || !d_.grid || !d_.merged ||
        d_.grid_w < 1 || n % (size_t)d_.grid_w != 0) {
      std::cerr << "ERROR! The curve fit's intent field does not match the frame's grid" << std::endl;
      return false;
    }
    static_cast<negicc::ProfileData&>(base_) = *d_.prof;
    out_.options = fit_opts_;
    mu_ = d_.mu;
    sigma_ = d_.sigma;
    std::vector<float> neutral_p = d_.neutral_p;
    // The curves' anchor on this frame: the film base given, else the brightest grid cell per channel (of the whole
    // grid, before any cell is left out below).
    cf_ = negicc::CurveFrame{};
    cf_.merged = d_.merged;
    cf_.knee = AUTO_KNEE;
    if (d_.has_film_base) {
      for (int c = 0; c < 3; ++c) cf_.film_base[c] = d_.film_base[c];
    } else {
      for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) cf_.film_base[c] = std::max(cf_.film_base[c], (float)d_.grid[i * 3 + c]);
    }
    cf_.grid = d_.grid;
    cf_.n = (int)n;
    // On a fallback crop the cells that are not picture (fallback_picture_cells) are left out of the fit, the re-meter
    // and the losses, with their intent cells.
    fit_grid_ = d_.grid;
    nf_ = n;
    out_.cells_total = (int)n;
    std::vector<size_t> kept_idx;
    auto filter_intent = [&](std::vector<float>& m, std::vector<float>& s) {
      if (kept_idx.empty()) return;
      std::vector<float> km, ks;
      km.reserve(kept_idx.size() * 3);
      ks.reserve(kept_idx.size() * 3);
      for (size_t i : kept_idx) {
        km.insert(km.end(), m.begin() + i * 3, m.begin() + i * 3 + 3);
        ks.insert(ks.end(), s.begin() + i * 3, s.begin() + i * 3 + 3);
      }
      m.swap(km);
      s.swap(ks);
    };
    if (d_.fallback_crop) {
      std::vector<size_t> try_idx = fallback_picture_cells(d_.grid, n, cf_.film_base, d_.film_base_is_rebate);
      for (size_t i : try_idx) kept_grid_.insert(kept_grid_.end(), d_.grid + i * 3, d_.grid + i * 3 + 3);
      if (!try_idx.empty()) {
        out_.cells_excluded = (int)(n - kept_grid_.size() / 3);
        nf_ = kept_grid_.size() / 3;
        fit_grid_ = kept_grid_.data();
        kept_idx.swap(try_idx);
        filter_intent(mu_, sigma_);
        if (neutral_p.size() == n) {
          std::vector<float> kp;
          kp.reserve(kept_idx.size());
          for (size_t i : kept_idx) kp.push_back(neutral_p[i]);
          neutral_p.swap(kp);
        }
        cf_.grid = fit_grid_;
        cf_.n = (int)nf_;
        if (d_.verbose) {
          std::cout << "Curves: fallback crop, " << out_.cells_excluded << " of " << n
                    << " grid cells at the film base's level or holder-dark left out\n";
        }
      }
    }
    neutral_p_ = neutral_p;
    if (neutral_p_.size() == nf_) cf_.neutral_p = neutral_p_.data();
    // The intent field over the fit's cells for the fit's fifth residual, and each cell's 4 x 4 block of the grid.
    field_.mu = mu_.data();
    field_.sigma = sigma_.data();
    field_.bx.clear();
    field_.by.clear();
    for (size_t k = 0; k < nf_; ++k) {
      const size_t i = kept_idx.empty() ? k : kept_idx[k];
      field_.bx.push_back((int)(i % d_.grid_w) / 4);
      field_.by.push_back((int)(i / d_.grid_w) / 4);
    }
    field_.nbx = (d_.grid_w + 3) / 4;
    // The export's render of the grid: its encoding and the roll-off it measures, which only the sRGB encoding
    // applies, so the median L* the re-meter matches is the one the export renders.
    out_.encoding = d_.encoding;
    q995_auto_ = 0.0f;
    out_.x_hi_auto = rolloff_at(base_, negicc::InputCurves{}, d_.e, d_.g, d_.b, &q995_auto_);
    cfg_auto_ = make_pipeline_config(base_, AUTO_KNEE, out_.x_hi_auto, d_.encoding);
    // Auto's grid median L* on the bracket's own profile, as the export renders Auto's result: the lightness the fit
    // keeps (within kIntentMinL..kIntentMaxL).
    target_L_ = negicc::grid_median_L(cfg_auto_, d_.merged, d_.e, d_.g, d_.b, fit_grid_, (int)nf_);
    // A pinned E keeps its own lightness, whatever it is.
    fit_target_L_ = pin_e() ? target_L_ : std::clamp(target_L_, kIntentMinL, kIntentMaxL);
    // Auto's loss parts on the same render; both before step 3 replaces the profile's tables (cfg points at them).
    out_.parts_auto = negicc::grid_intent_loss_parts(cfg_auto_, d_.merged, d_.e, d_.g, d_.b,
                                                     fit_grid_, (int)nf_, mu_.data(), sigma_.data());
    table_n_[0] = base_.in_trc_size[1];
    table_n_[1] = base_.in_trc_size[2];

    // The bounds of E for the fit and the re-meter: the bracket's calibrated range (its enclosure, which the search
    // measured) widened to hold Auto's E with a margin that scales with the gain bounds (0.1 + 0.5 * max(s_g, s_b)
    // stops), so a gain change has E room to hold Auto's median L*; without a range, 2 stops either side of Auto's E.
    const float s_gain = std::max(fit_opts_.g_bound_stops, fit_opts_.b_bound_stops);
    const float margin = std::exp2(0.1f + 0.5f * s_gain);
    if (d_.e_range_lo > 0.0f && d_.e_range_hi >= d_.e_range_lo) {
      out_.e_lo = std::min(d_.e_range_lo, d_.e / margin);
      out_.e_hi = std::max(d_.e_range_hi, d_.e * margin);
    } else {
      out_.e_lo = d_.e * 0.25f;
      out_.e_hi = d_.e * 4.0f;
    }

    e_start_ = d_.e;
    out_.intent_lightness_failed = (fit_target_L_ != target_L_);
    if (out_.intent_lightness_failed) {
      out_.fallback_target_L = fit_target_L_;
      out_.e_lo = std::min(out_.e_lo, d_.e * 0.25f);
      out_.e_hi = std::max(out_.e_hi, d_.e * 4.0f);
      e_start_ = negicc::solve_e_for_median_L(cfg_auto_, cf_, negicc::InputCurves{}, d_.e, out_.e_lo, out_.e_hi,
                                              d_.g, d_.b, fit_target_L_, &out_.fallback_clipped);
      out_.fallback_e_moved = std::fabs(e_start_ - d_.e) > 1e-6f * std::max(1.0f, std::fabs(d_.e));
      out_.x_hi_auto = rolloff_at(base_, negicc::InputCurves{}, e_start_, d_.g, d_.b, &q995_auto_);
      cfg_auto_ = make_pipeline_config(base_, AUTO_KNEE, out_.x_hi_auto, d_.encoding);
      out_.e_lo = std::min(out_.e_lo, e_start_ / margin);
      out_.e_hi = std::max(out_.e_hi, e_start_ * margin);
    }
    m_neu_ = std::make_unique<negicc::JointCurveModel>(cfg_auto_, cf_, mu_.data(), sigma_.data());
    m_neu_->set_scene_neutral(e_start_, d_.g, d_.b);
    out_.neutral_auto = m_neu_->neutral_stats_on(cfg_auto_, e_start_, d_.g, d_.b);
    out_.neutral_anchors = m_neu_->has_anchors();  // as the fit's own selection: the same frame, E, g and b
    x_ = out_.x_hi_auto;
    q995_ = q995_auto_;
    e_new_ = e_start_;
    return true;
  }

  // Auto's own result, no curves (the fallback of the steps below).
  void fall_back(const char* why) {
    for (int ch = 0; ch < 2; ++ch) {
      out_.fit.curves.a[ch] = out_.fit.curves.k[ch] = 0.0f;
      out_.shape_scale_ch[ch] = 0.0f;
    }
    out_.fit.g = d_.g;
    out_.fit.b = d_.b;
    e_new_ = e_start_;
    x_ = out_.x_hi_auto;
    q995_ = q995_auto_;
    out_.fallback = why;
  }

  // ---- 1. The fit: the joint scene-neutral colour and crossover solver for (g, b, a_G, a_B) at fit_target_L, run
  // at the roll-off x_fit; then 2. the re-meter and the shape check, and the fit again (up to kMaxFitPasses) while
  // the re-metered roll-off differs from the one it ran with ----
  void fit_and_remeter() {
    constexpr int kMaxFitPasses = 3;
    float x_fit = out_.x_hi_auto;
    out_.remeter_passes = 0;
    out_.fit_passes = 0;
    for (int pass = 0; pass < kMaxFitPasses; ++pass) {
      ++out_.fit_passes;
      if (!fit_pass(x_fit)) break;
      if (!remeter_and_check_shape(x_fit)) break;
      if (x_ == x_fit) break;
      x_fit = x_;
    }
    out_.shape_scale = std::min(out_.shape_scale_ch[0], out_.shape_scale_ch[1]);
  }

  // One joint fit at roll-off x_fit; false (Auto's result taken) when it found no feasible point.
  bool fit_pass(float x_fit) {
    out_.x_hi_fit = x_fit;
    out_.fallback = nullptr;
    const float e_lo_fit = std::min(e_start_, out_.e_lo * 1.001f);
    const float e_hi_fit = std::max(e_start_, out_.e_hi / 1.001f);
    const negicc::PipelineConfig cfg = make_pipeline_config(base_, AUTO_KNEE, x_fit, d_.encoding);
    out_.fit = negicc::fit_input_curves_joint(cfg, cf_, field_, e_start_, d_.g, d_.b,
                                              fit_target_L_, table_n_, fit_opts_, e_lo_fit, e_hi_fit);
    if (!out_.fit.ok) {
      // Fewer than 8 cells in range, or no feasible start: Auto's colour (its g and b, no curves).
      negicc::JointCurveModel mdl(cfg, cf_);
      out_.fit.curves = mdl.anchored(negicc::InputCurves{}, e_start_, d_.g, d_.b);
      out_.fit.g = d_.g;
      out_.fit.b = d_.b;
      out_.fit.e = e_start_;
      out_.fit.feasible = true;
      out_.fallback = out_.fit.skipped;  // reported only: the re-meter still runs on Auto's values
      if (d_.verbose) std::cout << "Curves: no fit (" << out_.fit.skipped << "): Auto's g and b, no curves\n";
    }
    const negicc::JointCurveFit& jf = out_.fit;
    if (d_.verbose) {
      const negicc::InputCurves& c = out_.fit.curves;
      std::cout << "Curves: G a " << fixed(c.a[0], 4) << " k " << fixed(c.k[0], 4) << ", B a " << fixed(c.a[1], 4)
                << " k " << fixed(c.k[1], 4) << "; E " << fixed(jf.e, 4) << " g " << fixed(out_.fit.g, 4) << " b "
                << fixed(out_.fit.b, 4) << ", loss " << fixed((float)out_.fit.loss_before, 3) << " -> "
                << fixed((float)out_.fit.loss_after, 3) << " (" << jf.iterations << " steps, " << jf.evaluations
                << " evaluations, " << jf.renders << " renders for E, roll-off " << fixed(x_fit, 3) << ")\n";
    }
    if (!jf.feasible) {
      fall_back("clip");
      return false;
    }
    negicc::CombinedProfile c0;
    c0.build(base_, out_.fit.curves);
    negicc::PipelineConfig c0cfg = cfg;
    c0cfg.profile = c0.data;
    out_.parts_fit = negicc::grid_intent_loss_parts(c0cfg, d_.merged, jf.e, out_.fit.g, out_.fit.b, fit_grid_,
                                                    (int)nf_, mu_.data(), sigma_.data());
    return true;
  }

  // E solved on the real combined tables around e_centre, alternated with the roll-off measured there until the
  // roll-off holds still (at most kMaxPasses).
  void remeter(float e_centre) {
    constexpr int kMaxPasses = 6;
    out_.remeter_converged = false;
    for (int pass = 1; pass <= kMaxPasses; ++pass) {
      ++out_.remeter_passes;
      if (pin_e()) {
        e_new_ = e_centre;  // held: only the roll-off is measured on the combined tables
        clipped_ = false;
      } else {
        e_new_ = negicc::solve_e_for_median_L(make_pipeline_config(base_, AUTO_KNEE, x_, d_.encoding), cf_,
                                              out_.fit.curves, e_centre, out_.e_lo, out_.e_hi, out_.fit.g, out_.fit.b,
                                              fit_target_L_, &clipped_);
      }
      const negicc::InputCurves anchored = negicc::anchor_curves(out_.fit.curves, cf_, e_new_, out_.fit.g, out_.fit.b);
      comb_.build(base_, anchored);
      float q = 0.0f;
      const float x_new = rolloff_at(comb_.data, anchored, e_new_, out_.fit.g, out_.fit.b, &q);
      q995_ = q;
      if (x_new == x_) {
        out_.remeter_converged = true;
        break;
      }
      x_ = x_new;
    }
  }

  // The factors t[ch] that keep each curve's shape at E e; true when both are 1.
  bool shape_scales(const negicc::InputCurves& shape, float e, float t[2]) const {
    const negicc::InputCurves c = negicc::anchor_curves(shape, cf_, e, out_.fit.g, out_.fit.b);
    bool all = true;
    for (int ch = 0; ch < 2; ++ch) {
      t[ch] = shape_scale_of([&](float s) {
        return negicc::curve_shape_ok(s * c.a[ch], s * c.k[ch], c.u_med[ch], c.ref[ch], table_n_[ch],
                                      fit_opts_.max_dev_stops, c.u_hold(ch));
      });
      all = all && t[ch] == 1.0f;
    }
    return all;
  }

  // ---- 2. The re-meter after a fit pass: E on the real combined tables, each channel's curve scaled down where its
  // shape fails at the re-metered anchor (up to four rounds); false (Auto's result taken) when E leaves its bounds or
  // the shape still fails ----
  bool remeter_and_check_shape(float x_fit) {
    x_ = x_fit;
    remeter(out_.fit.e);
    out_.shape_scale_ch[0] = out_.shape_scale_ch[1] = 1.0f;
    bool shape_ok = false;
    for (int round = 0; round < 4 && !clipped_; ++round) {
      float t[2];
      if (shape_scales(out_.fit.curves, e_new_, t)) {
        shape_ok = true;
        break;
      }
      if (round == 3) break;
      for (int ch = 0; ch < 2; ++ch) {
        out_.fit.curves.a[ch] *= t[ch];
        out_.fit.curves.k[ch] *= t[ch];
        out_.shape_scale_ch[ch] *= t[ch];
      }
      remeter(e_new_);
    }
    if (clipped_ || !shape_ok) {
      fall_back(clipped_ ? "clip" : "shape");
      return false;
    }
    return true;
  }

  // ---- 3. The curves anchored at the parameters the export renders with (the re-metered E, the fitted g and b), and
  // the bracket's tables composed with them (the caller composes them into its own profile the same way) ----
  void compose_curves() {
    out_.fit.curves = negicc::anchor_curves(out_.fit.curves, cf_, e_new_, out_.fit.g, out_.fit.b);
    comb_final_.build(base_, out_.fit.curves);
    out_.x_hi = x_;  // measured on this profile at these parameters (step 2), or Auto's on the fallback
    out_.x_hi_q995 = q995_;
    out_.rolloff_measured = d_.encoding == ENCODE_SRGB;
  }

  // ---- 4. Record: the export's parameters, lightness, losses and neutral statistics ----
  void record() {
    negicc::PipelineConfig cfg_comb = make_pipeline_config(base_, AUTO_KNEE, out_.x_hi, d_.encoding);
    cfg_comb.profile = comb_final_.data;
    out_.params = {e_new_, out_.fit.g, out_.fit.b, out_.x_hi};
    out_.target_median_L = fit_target_L_;
    out_.median_L = negicc::grid_median_L(cfg_comb, d_.merged, e_new_, out_.fit.g, out_.fit.b, fit_grid_, (int)nf_);
    out_.parts_export = negicc::grid_intent_loss_parts(cfg_comb, d_.merged, e_new_, out_.fit.g, out_.fit.b, fit_grid_,
                                                       (int)nf_, mu_.data(), sigma_.data());
    out_.neutral_export = m_neu_->neutral_stats_on(cfg_comb, e_new_, out_.fit.g, out_.fit.b);
    out_.loss_export = out_.parts_export.total();
    if (d_.verbose) {
      std::cout << "Curves: E re-metered " << fixed(d_.e, 4) << " -> " << fixed(e_new_, 4) << " (grid median L* "
                << fixed(out_.median_L, 2) << ", Auto's " << fixed(target_L_, 2) << "); g "
                << fixed(out_.params.g, 4) << " b " << fixed(out_.params.b, 4)
                << (!out_.fallback ? "" : "; no curves, Auto's result (") << (out_.fallback ? out_.fallback : "")
                << (out_.fallback ? ")" : "") << "\n";
    }
  }

  const WhiteLightFitData& d_;
  negicc::CurveFitOptions fit_opts_;  // the caller's, with the pins applied (run)
  const WhiteLightRolloff& rolloff_;
  WhiteLightFitResult& out_;
  ProfileData base_;                  // the bracket's own profile (its tables are the caller's)
  std::vector<float> mu_, sigma_, neutral_p_;
  negicc::CurveFrame cf_;
  std::vector<uint16_t> kept_grid_;
  const uint16_t* fit_grid_ = nullptr;
  size_t nf_ = 0;
  float q995_auto_ = 0.0f;
  negicc::PipelineConfig cfg_auto_{};
  float target_L_ = 0.0f, fit_target_L_ = 0.0f;
  int table_n_[2] = {0, 0};
  float e_start_ = 0.0f;
  std::unique_ptr<negicc::JointCurveModel> m_neu_;
  float x_ = 1.0f, q995_ = 0.0f, e_new_ = 0.0f;  // the re-metered roll-off, its q995 and E
  bool clipped_ = false;
  negicc::CombinedProfile comb_;        // the re-meter's combined tables
  negicc::CombinedProfile comb_final_;  // the result's combined tables
  negicc::JointFitField field_;         // the intent field the fit's fifth residual reads
};

// neg_process's white-light fit (run_white_light_fit) on the frame the search ran on: the search's intent field
// (predicted again where the search moved its result afterwards), the fit on that data (WhiteLightFitCore), the
// bracket's tables composed with the curves in place, and the tone stage's plan.
class WhiteLightFit {
 public:
  WhiteLightFit(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame, double scan_shutter_s,
                double scan_iso, const ParamSearchOptions& opts, const ParamSearchResult& res,
                const negicc::CurveFitOptions& fit_opts, int encoding, const ToneHead* tone_head,
                WhiteLightFitResult& out)
      : bundle_(bundle), frame_(frame), scan_shutter_s_(scan_shutter_s), scan_iso_(scan_iso), opts_(opts), res_(res),
        fit_opts_(fit_opts), encoding_(encoding), tone_head_(tone_head), out_(out),
        fr_(bundle, engine, opts.verbose, opts.max_steps, scratch_) {}

  bool run() {
    // White light only (see the --fit_curves gate in pipeline.cc): a TriLED bundle's curves are the measured ones.
    if (bundle_.has_crosstalk) {
      std::cerr << "ERROR! Fitted input curves are for white-light bundles: a TriLED bundle converts through its "
                   "measured curves" << std::endl;
      return false;
    }
    const int idx = res_.target_idx;
    if (idx < 0 || idx >= (int)bundle_.targets.size()) {
      std::cerr << "ERROR! Fitted input curves need the bracket of a finished search" << std::endl;
      return false;
    }
    const Clock::time_point t_fit0 = Clock::now();
    fr_.set_renderer(opts_.renderer);
    fr_.set_shoulder(1.0f, true);
    fr_.set_frame(frame_, opts_.crop_ratio);
    const FrameStats& stats = fr_.stats();
    const FrameScale scale = frame_scale(bundle_, (float)scan_shutter_s_, (float)scan_iso_, opts_);
    fr_.set_frame_matrix(scale.frame_matrix, scale.e_norm);
    const size_t n = stats.grid.size() / 3;
    if (res_.intent_grid_w != stats.grid_w || res_.intent_grid_h != stats.grid_h ||
        res_.intent_mu.size() != n * 3 || res_.intent_sigma.size() != n * 3 || n == 0) {
      std::cerr << "ERROR! The search's intent field does not match the frame's grid" << std::endl;
      return false;
    }
    out_.params_before = res_.params;

    // The fit's data. The search's matrix and E: white-light bundles search on M_frame with E in this frame's units.
    WhiteLightFitData d;
    ParsedFilmProfile& prof = bundle_.targets[idx].film_prof;
    d.prof = &prof.data;
    d.merged = fr_.input_matrix();
    d.grid = stats.grid.data();
    d.n = (int)n;
    d.grid_w = stats.grid_w;
    d.has_film_base = opts_.film_base_rgb_d || opts_.film_base_rgb;
    for (int c = 0; c < 3 && d.has_film_base; ++c) {
      d.film_base[c] = opts_.film_base_rgb_d ? (float)opts_.film_base_rgb_d[c] : opts_.film_base_rgb[c];
    }
    d.fallback_crop = opts_.fallback_crop;
    d.film_base_is_rebate = opts_.film_base_is_rebate;
    d.e = res_.params.e;
    d.g = res_.params.g;
    d.b = res_.params.b;
    d.e_range_lo = res_.e_range_lo;
    d.e_range_hi = res_.e_range_hi;
    d.pin_mask = opts_.pin_mask;
    d.verbose = opts_.verbose;
    d.encoding = encoding_;
    // The intent field the fit scores against: the search's, predicted from the preview at intent_params. The
    // highlight pullback (and the clip fallback) move E, or the bracket's parameters, after that preview, so there the
    // field is predicted again from a preview at the search's final parameters on the bracket's own profile, so the
    // fit does not run at one E against a field predicted at another. One DINOv3 inference, only then. Its L* is held
    // to the frame's lightness target (the search's field's L*), as the fixed point holds it, so the fit's L* losses
    // are measured against one reference whether or not the field was predicted again; a* and b* keep the new
    // prediction.
    d.mu = res_.intent_mu;
    d.sigma = res_.intent_sigma;
    d.neutral_p = res_.intent_neutral_p;                  // the neutral head's p of the same preview, if it ran
    std::vector<float> tone_features = res_.intent_tone_features;  // the tone heads' input from it, if given
    {
      const ConversionParams& ip = res_.intent_params;  // the search's own units, which are this frame's on white light
      auto moved = [](float a, float b) { return std::fabs(a - b) > 1e-6f * std::max(1.0f, std::fabs(b)); };
      if (moved(ip.e, res_.params.e) || moved(ip.g, res_.params.g) || moved(ip.b, res_.params.b) ||
          moved(ip.shoulder, res_.params.shoulder)) {
        std::vector<uint8_t> preview;
        fr_.render_preview(idx, res_.params, preview);
        if (!fr_.predict(preview, d.mu, d.sigma)) return false;
        for (size_t i = 0; i < n; ++i) {
          d.mu[i * 3] = res_.intent_mu[i * 3];
          d.sigma[i * 3] = res_.intent_sigma[i * 3];
        }
        d.neutral_p = fr_.last_neutral_p();
        tone_features = fr_.last_tone_features();
        out_.intent_repredicted = true;
        out_.guard_p_source = "refit";
      }
    }
    // The export's roll-off, as neg_process measures every conversion's.
    const WhiteLightRolloff rolloff = [&](const negicc::ProfileData& p, const negicc::InputCurves&, float e, float g,
                                          float b, float* q995) {
      return measure_rolloff_x_hi(bundle_, p, frame_, scan_shutter_s_, scan_iso_, e, g, b, opts_.crop_ratio, q995,
                                  opts_.film_base_rgb_d, opts_.renderer);
    };
    if (!fit_white_light_curves(d, fit_opts_, rolloff, out_)) return false;
    // The bracket's tables composed with the curves in place (apply_input_curves): every later use of the bracket
    // renders through them.
    // A pass that throws after this (the tone plan's render) leaves the bracket's own tables restored.
    const std::vector<float> own_g = prof.in_trc[1], own_b = prof.in_trc[2];
    apply_input_curves(prof, out_.fit.curves);
    // The tone stage's plan: the heads read the image the stage will be applied to, the final state's preview, at one
    // inference (the search's intent preview has the pre-fit colour, and is the fallback when that inference fails).
    out_.tone.features = "search";
    try {
      plan_tone_on_render(fr_, prof.data, out_.params, tone_head_, encoding_, tone_features, out_.tone);
    } catch (...) {
      prof.in_trc[1] = own_g;
      prof.in_trc[2] = own_b;
      prof.rebind_pointers();
      throw;
    }
    out_.time_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_fit0).count();
    return true;
  }

 private:
  ProfileBundle& bundle_;
  const negicc::RgbView& frame_;
  const double scan_shutter_s_, scan_iso_;
  const ParamSearchOptions& opts_;
  const ParamSearchResult& res_;
  const negicc::CurveFitOptions fit_opts_;
  const int encoding_;
  const ToneHead* tone_head_;
  WhiteLightFitResult& out_;
  ParamSearchResult scratch_;  // the inferences and timings of the frame below; not reported
  SearchFrame fr_;
};

bool fit_white_light_curves(const WhiteLightFitData& data, const negicc::CurveFitOptions& fit_opts,
                            const WhiteLightRolloff& rolloff, WhiteLightFitResult& out) {
  return WhiteLightFitCore(data, fit_opts, rolloff, out).run();
}

bool run_white_light_fit(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                         double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                         const ParamSearchResult& res, const negicc::CurveFitOptions& fit_opts,
                         int encoding, const ToneHead* tone_head,
                         WhiteLightFitResult& out) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  return WhiteLightFit(bundle, engine, frame, scan_shutter_s, scan_iso, opts, res, fit_opts, encoding, tone_head, out)
      .run();
}
bool plan_auto_tone_stage(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                          double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                          const ParamSearchResult& res, int encoding, const ToneHead& tone_head, ToneStagePlan& out) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const int idx = res.target_idx;
  if (idx < 0 || idx >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! The tone stage needs the bracket of a finished search" << std::endl;
    return false;
  }
  out = ToneStagePlan{};
  ParamSearchResult scratch;  // the inference and timings of the frame below; not reported
  SearchFrame fr(bundle, engine, opts.verbose, opts.max_steps, scratch);
  fr.set_renderer(opts.renderer);
  fr.set_shoulder(1.0f, true);
  {
    // The frame statistics: the search's own (ParamSearchResult::frame_stats), when it computed them from this same
    // view, crop ratio and network size; computed here otherwise.
    const bool same = res.frame_stats && res.frame_stats_view.same_view(frame) &&
                      res.frame_stats_crop_ratio == opts.crop_ratio && res.frame_stats_max_size == engine.max_size() &&
                      res.frame_stats_patch == engine.patch_size();
    if (same) {
      fr.set_frame(frame, compute_inner_crop(frame.width, frame.height, opts.crop_ratio),
                   *std::static_pointer_cast<const FrameStats>(res.frame_stats));
    } else {
      fr.set_frame(frame, opts.crop_ratio);
    }
  }
  const FrameScale scale = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, opts);
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const ProfileData& pd = bundle.targets[idx].film_prof.data;
  // The export's roll-off at the search's result, as the conversion measures it (only the sRGB encoding applies one).
  ConversionParams p = res.params;
  float q995 = 0.0f;
  p.shoulder = encoding == ENCODE_SRGB
                   ? measure_rolloff_x_hi(bundle, pd, frame, scan_shutter_s, scan_iso, p.e, p.g, p.b, opts.crop_ratio,
                                          &q995, opts.film_base_rgb_d, opts.renderer)
                   : 1.0f;
  // The preview renders in the search's units: a TriLED search runs on M_frame / e_norm with E in the reference's
  // units, while res.params.e is in this frame's (white light searches in the frame's units).
  if (bundle.has_crosstalk) p.e = frame_scaled(p.e * fr.e_norm(), "E in the reference's units");
  std::vector<float> features = res.intent_tone_features;
  plan_tone_on_render(fr, pd, p, &tone_head, encoding, features, out);
  return true;
}

namespace {

using negicc::InnerCrop;
using negicc::compute_inner_crop;

}  // namespace

float print_floor_factor(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                         const double fb[3]) {
  const InnerCrop c = compute_inner_crop(frame.width, frame.height, crop_ratio);
  const double* x = bundle.crosstalk_matrix_d;
  std::vector<float> v[3];
  uint16_t px[3];
  for (int y = c.y0; y < c.y0 + c.h; y += 4)
    for (int xx = c.x0; xx < c.x0 + c.w; xx += 4) {
      frame.sample(xx, y, px);
      for (int r = 0; r < 3; ++r)
        if (fb[r] > 0.0)
          v[r].push_back((float)((x[r * 3] * px[0] + x[r * 3 + 1] * px[1] + x[r * 3 + 2] * px[2]) / fb[r]));
    }
  float k = 1.0f;
  for (int r = 0; r < 3; ++r) {
    if (v[r].empty()) continue;   // also a channel without a positive base
    const size_t q = std::min(v[r].size() - 1, (size_t)(negicc::kBasePercentile / 100.0 * v[r].size()));
    std::nth_element(v[r].begin(), v[r].begin() + q, v[r].end());
    k = std::max(k, v[r][q]);
  }
  return k;
}

float raise_base_to_print_floor(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                                const double* found, double scan_shutter_s, double scan_iso, double base_in[3],
                                double base_out[3]) {
  if (found) {
    for (int c = 0; c < 3; ++c) base_in[c] = found[c];
  } else {
    const double fb_t = bundle.film_base_shutter.empty() ? 0.125 : shutter_to_seconds_d(bundle.film_base_shutter);
    const double ratio = (scan_shutter_s * (scan_iso / 100.0)) / (fb_t * (bundle.film_base_iso / 100.0));
    for (int c = 0; c < 3; ++c) base_in[c] = bundle.film_base_avg_d[c] * ratio;
  }
  const float k = print_floor_factor(bundle, frame, crop_ratio, base_in);
  for (int c = 0; c < 3; ++c) base_out[c] = base_in[c] * k;
  return k;
}

// The frame as the print's search reads it (search_print_continuous), taken once.
struct PrintFrame {
  ProfileBundle pb;   // the bundle with one target, which carries the material's print at the current A
  InnerCrop crop;
  FrameStats stats;   // over the inner crop, at the engine's grid (SearchFrame::set_frame)
  FrameScale scale;
  // The frame's shares at E: E is held, and the gains are in the print's curves, after the knee, so the knee sees the
  // matrix at E alone whatever the material's g and b.
  float above_knee = 0.0f, past_knee[3] = {0.0f, 0.0f, 0.0f}, past_cut[3] = {0.0f, 0.0f, 0.0f};
};

int nearest_bracket(const std::vector<double>& a_mid, double a) {
  int nearest = 0;
  for (size_t i = 0; i < a_mid.size(); ++i)
    if (std::fabs(a_mid[i] - a) < std::fabs(a_mid[nearest] - a)) nearest = (int)i;
  return nearest;
}

// Writes the --probe_intent file (search_common.cc; search_common.h leaves nlohmann's JSON out).
bool write_probe_file(const std::string& path, const nlohmann::json& doc, size_t n_renders, bool verbose);

namespace {

// A step of the print's loop (run_print_loop): its A, parameters, residual, predicted field and its shares clipped at
// black and at white.
struct Visited { double a; ConversionParams p; float err, black, white; std::vector<float> mu, sg; };

// What the steps of the print's search (search_print_material) share: the print profile and its curves at the
// current A, the search frame, set before the first step, and what each step hands on to the next.
struct PrintSearchState {
  PrintSearchState(PrintFrame& pf_in, const ProfileBundle& bundle_in, const ContinuousPrint& in_in,
                   const negicc::RgbView& frame_in, const ParamSearchOptions& opts_in, ParamSearchResult& out_in,
                   ContinuousPrintResult& cr_in, ParsedFilmProfile& prof_in, double& cur_a_in, SearchFrame& fr_in)
      : pf(pf_in), bundle(bundle_in), in(in_in), frame(frame_in), opts(opts_in), out(out_in), cr(cr_in),
        prof(prof_in), cur_a(cur_a_in), fr(fr_in), e_norm(fr_in.e_norm()) {}

  PrintFrame& pf;
  const ProfileBundle& bundle;
  const ContinuousPrint& in;
  const negicc::RgbView& frame;
  const ParamSearchOptions& opts;
  ParamSearchResult& out;
  ContinuousPrintResult& cr;
  ParsedFilmProfile& prof;
  double& cur_a;  // the A of the curves in prof (set_curves_at), which the gain curves read
  SearchFrame& fr;
  const float e_norm;

  // meter_print_exposure: E, the matrix at E alone, the grid's cell count and A0.
  bool white_light = false;
  float E = 0.0f;
  float m[9] = {};
  size_t n = 0;
  double a0 = 0.0;
  // bootstrap_print_lightness: the bootstrap field, whose L* is the frame's lightness target.
  std::vector<uint8_t> preview;
  std::vector<float> mu1, sig1, mu, sg;
  // run_print_loop: every step visited.
  std::vector<Visited> visited;
  // select_best_print_step: the step kept.
  size_t kept = 0;

  // The print at A: its input tables at A (cur_a), without gains, in prof.
  void set_curves_at(double a) {
    cur_a = a;
    in.trc_at(a, nullptr, prof.in_trc);
    for (int c = 0; c < 3; ++c) prof.data.in_trc_size[c] = (int)prof.in_trc[c].size();
    prof.rebind_pointers();
  }
};

// The print's exposure: E, fixed where the film base reads its normal level; the frame's shares at E; and A0, the
// first A, metered.
bool meter_print_exposure(PrintSearchState& ps) {
  const ContinuousPrint& in = ps.in;
  const negicc::RgbView& frame = ps.frame;
  ContinuousPrintResult& cr = ps.cr;
  PrintFrame& pf = ps.pf;
  SearchFrame& fr = ps.fr;
  const float* m = ps.m;

  // E = 1 relative to the frame's own film base: the base reads n0, as the brackets were measured. The search runs on
  // M_frame / e_norm, which in green is the reference scan's matrix whatever the frame's base, so E = 1 there would put
  // the base at n0 / e_norm and make the print depend on how long the scan was exposed; E = e_norm puts it at n0. The
  // result's E (E / e_norm) is then 1. On white light the search runs on M_frame itself
  // (SearchFrame::set_frame_matrix), so E = 1 puts the base at n0.
  ps.white_light = !ps.bundle.has_crosstalk;
  ps.E = ps.white_light ? 1.0f : ps.e_norm;
  negicc::candidate_matrix(fr.input_matrix(), ps.E, 1.0f, 1.0f, ps.m);
  // The frame's shares at E (the matrix at E alone, every 4th pixel each way): of the inner crop above the knee in any
  // channel (at the bootstrap), and per channel past the knee and past the cut (at the result, whose g and b are in the
  // curves, after the knee).
  {
    const float cut = AUTO_KNEE + (1.0f - AUTO_KNEE) * std::atanh((0.9999f - AUTO_KNEE) / (1.0f - AUTO_KNEE));
    const InnerCrop& c = fr.inner_crop();
    long above = 0, knee_n[3] = {0, 0, 0}, cut_n[3] = {0, 0, 0}, total = 0;
    uint16_t px[3];
    for (int y = c.y0; y < c.y0 + c.h; y += 4)
      for (int x = c.x0; x < c.x0 + c.w; x += 4) {
        frame.sample(x, y, px);
        float u_max = 0.0f;
        for (int r = 0; r < 3; ++r) {
          const float u = (m[r * 3] * px[0] + m[r * 3 + 1] * px[1] + m[r * 3 + 2] * px[2]) / 65535.0f;
          u_max = std::max(u_max, u);
          knee_n[r] += u > AUTO_KNEE;
          cut_n[r] += u >= cut;
        }
        above += u_max > AUTO_KNEE;
        ++total;
      }
    pf.above_knee = total ? (float)above / total : 0.0f;
    for (int r = 0; r < 3; ++r) {
      pf.past_knee[r] = total ? (float)knee_n[r] / total : 0.0f;
      pf.past_cut[r] = total ? (float)cut_n[r] / total : 0.0f;
    }
  }
  cr.above_knee = pf.above_knee;
  for (int r = 0; r < 3; ++r) {
    cr.past_knee[r] = pf.past_knee[r];
    cr.past_cut[r] = pf.past_cut[r];
  }
  // A0, as the scene's search meters a bracket: the A at which the frame's log-average cell prints at L* 50 through
  // the print profile (bisection; L* falls as A rises).
  const FrameStats& st = fr.stats();
  ps.n = st.grid.size() / 3;
  if (ps.n == 0) {
    std::cerr << "ERROR! The print's search has no grid cells on this frame" << std::endl;
    return false;
  }
  double a0;
  {
    uint16_t px[3];
    for (int c = 0; c < 3; ++c) px[c] = (uint16_t)std::lround(std::clamp(st.log_avg_rgb[c], 0.0f, 1.0f) * 65535.0f);
    auto lstar = [&](double a) {
      ps.set_curves_at(a);
      const negicc::PipelineConfig pc = make_pipeline_config(ps.prof.data, AUTO_KNEE, 1.0f);
      return negicc::linear_srgb_to_lab(negicc::convert_pixel_display(pc, m, px)).L;
    };
    double lo = in.a_lo, hi = in.a_hi;
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (lstar(mid) > 50.0f) lo = mid; else hi = mid;
    }
    a0 = 0.5 * (lo + hi);
    cr.a0_at_range_end = a0 - in.a_lo < 1e-6 || in.a_hi - a0 < 1e-6;
  }
  cr.a0 = ps.a0 = a0;
  return true;
}

// The bootstrap: the mean field of the renders at A0 - h, A0, A0 + h; its L* is the frame's lightness target.
bool bootstrap_print_lightness(PrintSearchState& ps) {
  const ContinuousPrint& in = ps.in;
  ContinuousPrintResult& cr = ps.cr;
  SearchFrame& fr = ps.fr;
  const float E = ps.E;
  const double a0 = ps.a0;
  const size_t n = ps.n;
  std::vector<uint8_t>& preview = ps.preview;
  std::vector<float>& mu1 = ps.mu1;
  std::vector<float>& sig1 = ps.sig1;
  std::vector<float>& mu = ps.mu;
  std::vector<float>& sg = ps.sg;

  std::vector<double> boot = {a0};
  if (in.boot_h > 0.0) boot = {a0 - in.boot_h, a0, a0 + in.boot_h};
  for (size_t k = 0; k < boot.size(); ++k) {
    ps.set_curves_at(std::clamp(boot[k], in.a_lo, in.a_hi));
    fr.render_preview(0, {E, 1.0f, 1.0f}, preview);
    // The render at A0 gives the correction the screening at A0 below aims with, as each bracket's bootstrap render
    // gives the scene's screening its correction.
    if (boot[k] == a0) fr.update_correction(0, {E, 1.0f, 1.0f}, preview);
    if (!fr.predict(preview, mu, sg)) return false;
    if (k == 0) {
      mu1.assign(mu.size(), 0.0f);
      sig1.assign(sg.size(), 0.0f);
    }
    for (size_t i = 0; i < mu.size(); ++i) {
      mu1[i] += mu[i] / boot.size();
      sig1[i] += sg[i] / boot.size();
    }
  }
  {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += mu1[i * 3];
    cr.target_mean_l = (float)(s / n);
  }
  if (ps.opts.verbose) {
    std::cout << "Print (continuous): A0 " << a0 << " (range " << in.a_lo << " to " << in.a_hi
              << "), above the knee at E = 1: " << 100.0f * cr.above_knee << " %, lightness target L* "
              << cr.target_mean_l << " from " << boot.size() << " render(s)"
              << (cr.a0_at_range_end ? " (A0 at an end of the range: bootstrap renders there share an A)" : "") << "\n";
  }
  return true;
}

// The fixed point over (A, g, b), from g and b screened at A0 against the bootstrap field minus the correction of
// the render at A0 (the optimiser's wide grids, as the scene search screens its brackets). On a material whose gains
// change no colour (ContinuousPrint::gains_held) g and b are held at 1 and only A is searched.
bool run_print_loop(PrintSearchState& ps) {
  constexpr double kContinuousStep = 0.1, kContinuousTol = 0.001;
  const ContinuousPrint& in = ps.in;
  const ParamSearchOptions& opts = ps.opts;
  ContinuousPrintResult& cr = ps.cr;
  SearchFrame& fr = ps.fr;
  const float E = ps.E;
  const double a0 = ps.a0;
  const size_t n = ps.n;
  std::vector<uint8_t>& preview = ps.preview;
  const std::vector<float>& mu1 = ps.mu1;
  const std::vector<float>& sig1 = ps.sig1;
  std::vector<float>& mu = ps.mu;
  std::vector<float>& sg = ps.sg;
  auto set_curves_at = [&](double a) { ps.set_curves_at(a); };

  cr.gains_held = in.gains_held;
  fr.set_pins(in.gains_held ? PIN_E | PIN_G | PIN_B : PIN_E, E, 1.0f, 1.0f);
  float e_bounds[3] = {E, E, E};
  ConversionParams curr{E, 1.0f, 1.0f, 1.0f};
  {
    set_curves_at(a0);
    ConversionParams scr;
    fr.search(0, mu1, sig1, nullptr, e_bounds, scr);
    curr.g = scr.g;
    curr.b = scr.b;
  }
  // Every step visited: its A, parameters, residual, predicted field and its shares clipped at black and at white (the
  // step kept is chosen among them after the loop).
  std::vector<Visited>& visited = ps.visited;
  static const float kCeil[3] = {255.0f, 255.0f, 255.0f};
  double a = a0;
  float prev_err = INFINITY;
  bool stop_next = false;
  for (int it = 0; it < std::max(1, opts.print_max_steps); ++it) {
    set_curves_at(a);
    fr.render_preview(0, curr, preview);
    fr.update_correction(0, curr, preview);
    if (!fr.predict(preview, mu, sg)) return false;
    for (size_t i = 0; i < n; ++i) {
      mu[i * 3] = mu1[i * 3];
      sg[i * 3] = sig1[i * 3];
    }
    const float err = fr.residual(preview, mu, sg);
    cr.steps = it + 1;
    // The step's shares of the inner crop with a channel black-clipped and with a channel white-clipped, from one clip
    // pass (percent).
    const ClipStats cs = fr.highlight_clip(0, {curr}, kCeil)[0];
    visited.push_back({a, curr, err, cs.black_any, cs.white_clip, mu, sg});
    if (opts.verbose) {
      std::cout << "  continuous step " << it + 1 << ": A " << a << " g " << curr.g << " b " << curr.b << " residual "
                << err << " black " << cs.black_any << " % white " << cs.white_clip << " %\n";
    }
    if (stop_next || (std::isfinite(prev_err) && std::fabs(err - prev_err) <= TOL_REL_ERR * prev_err)) {
      cr.converged = true;
      cr.stopped_by = stop_next ? "parameters" : "residual";
      break;
    }
    prev_err = err;
    // The last step allowed: its result is scored above, and a further move would be neither rendered nor scored.
    if (it + 1 >= std::max(1, opts.print_max_steps)) break;
    // A by a scan of its range then golden section; at each A, g and b by the optimiser (E pinned). Every A tried is
    // aimed at the field minus the correction measured at this step's A above: update_correction keys it by the
    // print's one target, whose curves change with A, and it is not measured again at each A (that would take a
    // render each), so the line search takes the correction to change little across the A it tries.
    ConversionParams gb;
    auto loss = [&](double x, ConversionParams& p) {
      set_curves_at(x);
      return fr.search(0, mu, sg, &curr, e_bounds, p);
    };
    // Bracket the minimum: from the current A, steps of kContinuousStep downhill, within the range. When both
    // neighbours are lower, each side is marched and the lower of the two brackets kept.
    auto clampA = [&](double x) { return std::clamp(x, in.a_lo, in.a_hi); };
    struct Bracket { double lo, hi; float f; };
    auto march = [&](double x0, float f0, double dir) {
      double xm = x0, xo = clampA(x0 - dir * kContinuousStep);
      float fm = f0;
      double xn = clampA(xm + dir * kContinuousStep);
      float fn = xn == xm ? fm : loss(xn, gb);   // at an end of the range: no step to take
      while (fn < fm && xn != xm) {
        xo = xm;
        xm = xn;
        fm = fn;
        xn = clampA(xm + dir * kContinuousStep);
        if (xn == xm) break;
        fn = loss(xn, gb);
      }
      return Bracket{std::min(xo, xn), std::max(xo, xn), fm};
    };
    const double x0 = clampA(a);
    const float f0 = loss(x0, gb);
    const double xl0 = clampA(x0 - kContinuousStep), xr0 = clampA(x0 + kContinuousStep);
    // At an end of the range a neighbour is x0 itself: its loss is f0, not computed again.
    const float fl0 = xl0 == x0 ? f0 : loss(xl0, gb), fr0 = xr0 == x0 ? f0 : loss(xr0, gb);
    Bracket br{xl0, xr0, f0};
    if (fl0 < f0 && fr0 < f0) {
      const Bracket left = march(xl0, fl0, -1.0), right = march(xr0, fr0, 1.0);
      br = left.f <= right.f ? left : right;
    } else if (fl0 < f0) {
      br = march(xl0, fl0, -1.0);
    } else if (fr0 < f0) {
      br = march(xr0, fr0, 1.0);
    }
    double lo = br.lo, hi = br.hi;
    const double phi = 0.6180339887498949;   // (sqrt(5) - 1) / 2: golden-section search (Kiefer, 1953)
    double x1 = hi - phi * (hi - lo), x2 = lo + phi * (hi - lo);
    float f1 = loss(x1, gb), f2 = loss(x2, gb);
    while (hi - lo > kContinuousTol) {
      if (f1 <= f2) {
        hi = x2;
        x2 = x1;
        f2 = f1;
        x1 = hi - phi * (hi - lo);
        f1 = loss(x1, gb);
      } else {
        lo = x1;
        x1 = x2;
        f1 = f2;
        x2 = lo + phi * (hi - lo);
        f2 = loss(x2, gb);
      }
    }
    const double next_a = 0.5 * (lo + hi);
    ConversionParams next;
    loss(next_a, next);
    cr.last_move[0] = (float)(std::fabs(next_a - a) / kStopDensity);
    cr.last_move[1] = std::fabs(next.g - curr.g);
    cr.last_move[2] = std::fabs(next.b - curr.b);
    const float move = cr.last_move[0] + cr.last_move[1] + cr.last_move[2];
    a = next_a;
    curr.g = next.g;
    curr.b = next.b;
    stop_next = move <= TOL_PARAM;   // the moved parameters are rendered and scored once more
  }
  return true;
}

// The step kept: the lowest residual among the visited steps whose clipping at both ends (black share plus white
// share) is within kToneClipAllowance of the least visited (the first visited on a tie). The search's path does not
// depend on it.
void select_best_print_step(PrintSearchState& ps) {
  const std::vector<Visited>& visited = ps.visited;
  auto clipped = [](const Visited& v) { return v.black + v.white; };
  float least_clipped = INFINITY;
  for (const Visited& v : visited) least_clipped = std::min(least_clipped, clipped(v));
  const float allow = least_clipped + (float)(kToneClipAllowance * 100.0);   // the clip pass counts in percent
  size_t kept = 0;
  for (size_t i = 0; i < visited.size(); ++i)
    if (clipped(visited[i]) <= allow && (clipped(visited[kept]) > allow || visited[i].err < visited[kept].err))
      kept = i;
  ps.kept = kept;
}

// --probe_intent: what the network predicts from the print at the result's g, b and A moved by each probe stop
// (stops of printing exposure, A + stop log10 2); written beside the search, which goes on to convert. Each record's
// e is the search's E, in its units as the scene probe's: e_norm on TriLED (the base at n0), 1 on white light, where
// the search runs on M_frame itself (has_crosstalk false); the result's E is 1 on both. As in the scene probe, each
// record's predicted is the network's own prediction and the file's target_L the mean L* of the lightness target
// the search held.
bool write_print_probe(PrintSearchState& ps) {
  const ContinuousPrint& in = ps.in;
  const ParamSearchOptions& opts = ps.opts;
  SearchFrame& fr = ps.fr;
  const FrameStats& st = fr.stats();
  const ConversionParams best = ps.visited[ps.kept].p;
  const double best_a = ps.visited[ps.kept].a;
  std::vector<uint8_t>& preview = ps.preview;
  std::vector<float>& mu = ps.mu;
  std::vector<float>& sg = ps.sg;

  nlohmann::json recs = nlohmann::json::array();
  for (const float stop : opts.probe_stops) {
    const double ap = std::clamp(best_a + stop * kStopDensity, in.a_lo, in.a_hi);
    const double applied_stop = (ap - best_a) / kStopDensity;
    ps.set_curves_at(ap);
    fr.render_preview(0, best, preview);
    if (!fr.predict(preview, mu, sg)) return false;
    const std::vector<float> lab = fr.patch_lab(preview);
    recs.push_back({{"kind", "params"}, {"stop", applied_stop}, {"requested_stop", stop}, {"a", ap}, {"e", best.e},
                    {"g", best.g}, {"b", best.b}, {"predicted", probe_mean3(mu)}, {"sigma", probe_mean3(sg)},
                    {"render", probe_mean3(lab)}, {"mu", mu}, {"sigma_cells", sg}, {"render_cells", lab}});
  }
  const nlohmann::json doc = {{"search", "print"}, {"grid_w", st.grid_w}, {"grid_h", st.grid_h},
                              {"e_norm", ps.e_norm}, {"has_crosstalk", ps.bundle.has_crosstalk}, {"a", best_a},
                              {"target_L", ps.cr.target_mean_l}, {"records", recs}};
  if (!write_probe_file(opts.probe_path, doc, recs.size(), opts.verbose)) return false;
  return true;
}

// The crop's share with a channel above 1 that the print cuts (above 1.002 linear, a margin over the paper's white,
// whose sRGB values relative to the paper are 1.0001, 1.0000, 0.9994), and its share at the paper's white, in the
// picture the conversion writes (g and b in the curves, the matrix at E alone), at the step kept.
void measure_print_white(PrintSearchState& ps, const GainCurves& gain_curves) {
  const negicc::RgbView& frame = ps.frame;
  const ParamSearchOptions& opts = ps.opts;
  SearchFrame& fr = ps.fr;
  const ConversionParams best = ps.visited[ps.kept].p;
  SolverConfig sc;
  sc.prof = &ps.prof.data;
  sc.knee = AUTO_KNEE;
  sc.gain_curves = &gain_curves;
  float mb[9];
  std::vector<float> trc[3];
  const negicc::PipelineConfig white_cfg = candidate_config(sc, fr.input_matrix(), {best.e, best.g, best.b}, mb, trc);
  const InnerCrop& c0 = fr.inner_crop();
  auto share = [&](float ceil, float out3[3]) {
    std::vector<float> hc(5, 0.0f);
    negicc::HighlightClipArgs ha{};
    ha.in_view = &frame;
    ha.width = frame.width;
    ha.height = frame.height;
    ha.crop = {c0.x0, c0.y0, c0.w, c0.h};
    ha.matrices = mb;
    ha.n = 1;
    ha.cfg = white_cfg;
    for (int c = 0; c < 3; ++c) ha.ceil_lin[c] = ceil;
    ha.out = hc.data();
    if (opts.renderer) opts.renderer->highlight_clip(ha); else negicc::cpu_highlight_clip(ha);
    for (int c = 0; c < 3; ++c) out3[c] = hc[c] / 100.0f;   // highlight_clip's percent, as a share
  };
  if (opts.renderer) opts.renderer->bind_frame(frame);
  share(1.002f, ps.cr.above_white);
  share(0.999f, ps.cr.at_white);
}

}  // namespace

// The print's search on the frame pf, its time counted from t0 (DESIGN.md 5.6): the print's exposure
// (meter_print_exposure), the lightness target (bootstrap_print_lightness), the loop over (A, g, b) (run_print_loop)
// and the step kept (select_best_print_step).
static bool search_print_material(PrintFrame& pf, const ProfileBundle& bundle, const ParsedFilmProfile& print_base,
                                  const ContinuousPrint& in, DinoV3Engine& engine, const negicc::RgbView& frame,
                                  const ParamSearchOptions& opts, Clock::time_point t0, ParamSearchResult& out,
                                  ContinuousPrintResult& cr) {
  cr = ContinuousPrintResult{};
  ProfileBundle& pb = pf.pb;
  pb.targets[0].film_prof = print_base;
  ParsedFilmProfile& prof = pb.targets[0].film_prof;
  // The print at A: its input tables at A (cur_a), without gains, in prof (PrintSearchState::set_curves_at). Every
  // render and optimiser pass at (A, g, b) puts g and b into the tables at cur_a, after the knee, with the matrix at E
  // alone (gain_curves), as the conversion renders the print, so the search scores the picture the conversion writes.
  double cur_a = 0.0;
  const GainCurves gain_curves = [&](float g, float b, std::vector<float> trc[3]) {
    const double gains[3] = {1.0, g, b};
    in.trc_at(cur_a, gains, trc);
  };
  out = ParamSearchResult{};
  SearchFrame fr(pb, engine, opts.verbose, opts.max_steps, out);
  fr.set_renderer(opts.renderer);
  fr.set_gain_curves(&gain_curves);
  fr.set_shoulder(1.0f, false);   // a print keeps no highlight shoulder (the paper rolls off to its white)
  fr.set_frame(frame, pf.crop, pf.stats);
  const FrameScale& scale = pf.scale;
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const float e_norm = fr.e_norm();
  out.e_norm = e_norm;
  for (int i = 0; i < 9; ++i) out.input_matrix[i] = scale.frame_matrix[i] / e_norm;
  frame_matrix_finite(out.input_matrix);
  for (int r = 0; r < 3; ++r) {
    out.row_scale[r] = frame_scaled(
        (scale.fb[r] > 0 ? (pb.normalization_target / scale.fb[r]) * scale.ratio_frame : 1.0f) / e_norm,
        "a row's scale");
  }
  PrintSearchState ps(pf, bundle, in, frame, opts, out, cr, prof, cur_a, fr);
  if (!meter_print_exposure(ps)) return false;
  if (!bootstrap_print_lightness(ps)) return false;
  if (!run_print_loop(ps)) return false;
  select_best_print_step(ps);
  const ConversionParams best = ps.visited[ps.kept].p;
  const double best_a = ps.visited[ps.kept].a;
  const float best_err = ps.visited[ps.kept].err;
  const std::vector<float>& best_mu = ps.visited[ps.kept].mu;
  const std::vector<float>& best_sg = ps.visited[ps.kept].sg;
  if (!opts.probe_path.empty() && !write_print_probe(ps)) return false;
  ps.set_curves_at(best_a);
  measure_print_white(ps, gain_curves);
  const FrameStats& st = fr.stats();
  const bool white_light = ps.white_light;
  const float E = ps.E;
  const int nearest = nearest_bracket(in.a_mid, best_a);
  if (nearest < 0 || (size_t)nearest >= bundle.targets.size()) {
    std::cerr << "ERROR! The print's bracket midpoints are not the bundle's brackets" << std::endl;
    return false;
  }
  out.target_idx = nearest;
  out.target_name = bundle.targets[nearest].name;
  out.params = {frame_scaled(white_light ? E : E / e_norm, "the result's E"), best.g, best.b,
                best.shoulder};   // as search_conversion_params
  out.residual = best_err;
  out.status = cr.converged ? FixedPointStatus::kConverged : FixedPointStatus::kMaxIters;
  out.intent_mu = best_mu;
  out.intent_sigma = best_sg;
  out.intent_grid_w = st.grid_w;
  out.intent_grid_h = st.grid_h;
  out.intent_params = best;
  out.g_lo = st.g_lo;
  out.g_hi = st.g_hi;
  cr.a = best_a;
  fr.write_timings();
  out.total_time = Clock::now() - t0;
  return true;
}

bool search_print_continuous(const ProfileBundle& bundle, const PrintMaterialSearch& print,
                             DinoV3Engine& engine, const negicc::RgbView& frame, double scan_shutter_s,
                             double scan_iso, const ParamSearchOptions& opts) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const Clock::time_point t0 = Clock::now();
  const PrintMaterialSearch& p = print;
  if (bundle.targets.empty() || !p.print_base || !p.in || !p.out || !p.res || !p.print_base->data.has_profile ||
      !p.in->trc_at || !std::isfinite(p.in->a_lo) || !std::isfinite(p.in->a_hi) || !(p.in->a_hi > p.in->a_lo)) {
    std::cerr << "ERROR! The continuous print search needs a bundle's print (its grey balance curve)" << std::endl;
    return false;
  }
  PrintFrame pf;
  pf.pb = bundle;
  pf.pb.targets.resize(1);
  pf.crop = compute_inner_crop(frame.width, frame.height, opts.crop_ratio);
  compute_frame_stats(frame, opts.crop_ratio, engine.max_size(), engine.patch_size(), pf.stats);
  pf.scale = frame_scale(pf.pb, (float)scan_shutter_s, (float)scan_iso, opts);
  return search_print_material(pf, bundle, *p.print_base, *p.in, engine, frame, opts, t0, *p.out, *p.res);
}
