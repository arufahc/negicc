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


#include "search/scene_search.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "nlohmann/json.hpp"
#include "convert/preview_renderer.h"
#include "search/print_search.h"
#include "search/search_common.h"

namespace negicc {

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
// (dinov3_engine.cc compute_penalties).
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
// (run_curve_fit). Its steps are those of DESIGN.md 4.2, one function each above.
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

// ---- The scene at the print's exposure (DESIGN.md 4.2) --------------------------------------------------------------

// p has a table, of the size its dimensions give, and no matrix or offset beside it (or the identity and none).
static bool plain_table(const ParsedFilmProfile& p) {
  if (!p.data.has_profile || p.clut.empty()) return false;
  const int* D = p.data.clut_dim;
  if (D[0] < 1 || D[1] < 1 || D[2] < 1 || p.clut.size() != (size_t)D[0] * D[1] * D[2] * 3) return false;
  if (!p.data.has_matrix) return true;
  const float* m = p.data.matrix;
  for (int i = 0; i < 9; ++i)
    if (m[i] != (i % 4 == 0 ? 1.0f : 0.0f)) return false;
  return p.data.offset[0] == 0.0f && p.data.offset[1] == 0.0f && p.data.offset[2] == 0.0f;
}

// The input each node of p's table comes from: p's input table inverted. The tables are monotonic (a bundle's fall
// from 1 at the film base's level toward 0); past their ends the end nearer.
static void node_inputs(const ParsedFilmProfile& p, std::vector<float> x[3]) {
  const int* D = p.data.clut_dim;
  for (int c = 0; c < 3; ++c) {
    const std::vector<float>& f = p.in_trc[c];
    const int m = (int)f.size();
    const double sg = f[m - 1] >= f[0] ? 1.0 : -1.0;   // read as rising: sg f
    x[c].resize(D[c]);
    for (int k = 0; k < D[c]; ++k) {
      const double u = sg * (double)k / (double)(D[c] - 1);
      if (u <= sg * f[0]) {
        x[c][k] = 0.0f;
        continue;
      }
      if (u >= sg * f[m - 1]) {
        x[c][k] = 1.0f;
        continue;
      }
      int a = 0, b = m - 1;   // sg f[a] < u <= sg f[b]
      while (b - a > 1) {
        const int mid = (a + b) / 2;
        if (sg * f[mid] < u) a = mid;
        else b = mid;
      }
      const double d = sg * (f[b] - f[a]);
      const double s = d > 0.0 ? (u - sg * f[a]) / d : 0.0;
      x[c][k] = (float)(((double)a + s) / (double)(m - 1));
    }
  }
}

// The shade's grey (shade_grey_from_brackets): the gains' grid step in mean light density above the base, the half
// width of their smoothing in grid cells (a triangle, +-0.03), and the range a gain is held to, which is also the
// range of the scale that puts a node back at its luminance (outside it the node stays).
static const double kShadeGreyStep = 0.005;
static const int kShadeGreySmooth = 6;
static const double kShadeGreyGainLo = 0.5, kShadeGreyGainHi = 2.0;

bool shade_grey_from_brackets(const ProfileBundle& bundle, double t, ParsedFilmProfile& p, ShadeGrey* said) {
  if (said) *said = ShadeGrey{};
  const int n = (int)bundle.targets.size();
  const GreyBalanceCurves& g = bundle.grey_balance;
  if (n < 2 || !std::isfinite(t) || !plain_table(p) || !g.present || g.apd[0].size() < 2 ||
      g.apd[1].size() != g.apd[0].size() || g.apd[2].size() != g.apd[0].size() || !(g.step > 0.0) ||
      !(bundle.normalization_target > 0.0f))
    return false;
  for (int c = 0; c < 3; ++c) {   // p's nodes are read and written as PCS XYZ: no curve after the table
    const std::vector<float>& o = p.out_trc[c];
    const size_t m = o.size();
    if (m < 2 || p.in_trc[c].size() < 2 || p.data.clut_dim[c] < 2) return false;
    for (size_t i = 0; i < m; ++i)
      if (std::fabs(o[i] - (float)i / (float)(m - 1)) > 1e-6f) return false;
  }
  // Each bracket's chart mid grey, as mean light density above the base: where the bracket is at home.
  std::vector<double> mid(n, NAN);
  for (int k = 0; k < n; ++k)
    for (const DensityBracket& b : bundle.density_brackets)
      if (b.name == bundle.targets[k].name) mid[k] = (b.grey_light[0] + b.grey_light[1] + b.grey_light[2]) / 3.0;
  for (int k = 0; k < n; ++k)
    if (!std::isfinite(mid[k]) || (k > 0 && !(mid[k] > mid[k - 1]))) return false;
  for (int k = 0; k < n; ++k)
    if (!bundle.targets[k].film_prof.data.has_profile) return false;
  t = std::clamp(t, 1.0, (double)n);
  const double tp = t - 1.0;
  const int lo = std::min((int)std::floor(t) - 1, n - 2);
  const double w = tp - lo;
  // The gains' grid runs from the base up to the upper neighbour's mid grey: one at or below the base gives no grid.
  if (!(mid[lo + 1] > 0.0)) return false;
  const double base = bundle.normalization_target / 65535.0;
  // The place between the brackets (0 .. n - 1) whose mid grey has the mean density d.
  auto home = [&](double d) {
    if (d <= mid[0]) return 0.0;
    if (d >= mid[n - 1]) return n - 1.0;
    int q = 0;
    while (d > mid[q + 1]) ++q;
    return q + (d - mid[q]) / (mid[q + 1] - mid[q]);
  };
  // Linear sRGB of v through brackets k0 and k0 + 1 mixed in light (weights 1 - f and f), and its luminance Y.
  auto render = [&](int k0, double f, Rgb v, double lin[3]) {
    const Rgb a = apply_profile(bundle.targets[k0].film_prof.data, v);
    const Rgb b = apply_profile(bundle.targets[k0 + 1].film_prof.data, v);
    const Rgb l = pcs_to_linear_srgb_unclamped({(float)((1.0 - f) * a.r + f * b.r), (float)((1.0 - f) * a.g + f * b.g),
                                                (float)((1.0 - f) * a.b + f * b.b)});
    lin[0] = l.r;
    lin[1] = l.g;
    lin[2] = l.b;
    return (1.0 - f) * a.g + f * b.g;
  };
  // The film's grey at the equal density a: in channel c, the light density where the grey balance curve reaches a.
  const size_t m = g.apd[0].size();
  auto grey_light = [&](double a, double l[3]) {
    for (int c = 0; c < 3; ++c) {
      const std::vector<double>& y = g.apd[c];
      size_t i = 0;
      while (i + 2 < m && y[i + 1] < a) ++i;
      const double dy = y[i + 1] - y[i];
      l[c] = g.start + g.step * ((double)i + (dy > 0.0 ? (a - y[i]) / dy : 0.0));
    }
    return (l[0] + l[1] + l[2]) / 3.0;
  };
  const double a_lo = std::max({g.apd[0][0], g.apd[1][0], g.apd[2][0]});
  const double a_hi = std::min({g.apd[0][m - 1], g.apd[1][m - 1], g.apd[2][m - 1]});
  if (!(a_hi > a_lo)) return false;
  // The gains along the grey axis, on a grid of the mean density up to the upper neighbour's mid grey: per channel,
  // what the film's grey of that density is through the brackets at home there over what it is through the brackets
  // at t, each relative to its luminance. 1 where the grey is at home at t or above it.
  const int cells = (int)std::ceil(mid[lo + 1] / kShadeGreyStep) + 2;
  std::vector<std::array<double, 3>> raw(cells, std::array<double, 3>{1.0, 1.0, 1.0});
  for (int q = 0; q < cells; ++q) {
    const double d = q * kShadeGreyStep;
    double x0 = a_lo, x1 = a_hi, l[3];
    for (int it = 0; it < 50; ++it) {   // the equal density whose grey has the mean light density d
      const double xm = 0.5 * (x0 + x1);
      if (grey_light(xm, l) < d) x0 = xm;
      else x1 = xm;
    }
    const double h = home(grey_light(0.5 * (x0 + x1), l));
    if (h >= tp) continue;
    const Rgb v = {(float)std::min(1.0, base * std::pow(10.0, -l[0])),
                   (float)std::min(1.0, base * std::pow(10.0, -l[1])),
                   (float)std::min(1.0, base * std::pow(10.0, -l[2]))};
    const int k0 = std::min((int)std::floor(h), n - 2);
    double sh[3], st[3];
    const double yh = render(k0, h - k0, v, sh);
    const double yt = render(lo, w, v, st);
    if (!(yh > 1e-6) || !(yt > 1e-6)) continue;
    for (int c = 0; c < 3; ++c)
      if (sh[c] > 1e-6 && st[c] > 1e-6)
        raw[q][c] = std::clamp((sh[c] / yh) / (st[c] / yt), kShadeGreyGainLo, kShadeGreyGainHi);
  }
  // Smoothed over the density, and held below the density one bracket's spacing under the lowest bracket's mid grey:
  // that bracket's own dark end is not consulted.
  std::vector<std::array<double, 3>> gain(cells);
  for (int q = 0; q < cells; ++q) {
    double wsum = 0.0, acc[3] = {0.0, 0.0, 0.0};
    for (int e = -kShadeGreySmooth; e <= kShadeGreySmooth; ++e) {
      const int qq = std::clamp(q + e, 0, cells - 1);
      const double wt = kShadeGreySmooth + 1 - std::abs(e);
      wsum += wt;
      for (int c = 0; c < 3; ++c) acc[c] += wt * raw[qq][c];
    }
    for (int c = 0; c < 3; ++c) gain[q][c] = acc[c] / wsum;
  }
  const int q_floor = std::clamp((int)std::lround((2.0 * mid[0] - mid[1]) / kShadeGreyStep), 0, cells - 1);
  for (int q = 0; q < q_floor; ++q) gain[q] = gain[q_floor];

  // The table's nodes below the place: scaled channel by channel in linear sRGB, at the luminance they had.
  std::vector<float> x[3];
  node_inputs(p, x);
  const int* D = p.data.clut_dim;
  size_t moved = 0;
  for (int i = 0; i < D[0]; ++i)
    for (int j = 0; j < D[1]; ++j)
      for (int k = 0; k < D[2]; ++k) {
        const double d = -(std::log10(std::max(1e-5, (double)x[0][i] / base)) +
                           std::log10(std::max(1e-5, (double)x[1][j] / base)) +
                           std::log10(std::max(1e-5, (double)x[2][k] / base))) / 3.0;
        if (home(d) >= tp) continue;
        float* o = &p.clut[(((size_t)i * D[1] + j) * D[2] + k) * 3];
        const double qf = std::clamp(d / kShadeGreyStep, 0.0, (double)cells - 1.0);
        const int q0 = std::min((int)qf, cells - 2);
        const double f = qf - (double)q0;
        const Rgb l = pcs_to_linear_srgb_unclamped({o[0] * kPcsScale, o[1] * kPcsScale, o[2] * kPcsScale});
        double lin[3] = {l.r, l.g, l.b}, c[3];
        // A channel below 0 (a colour outside sRGB) is not pushed further out: a gain above 1 leaves it.
        for (int ch = 0; ch < 3; ++ch) {
          const double gn = (1.0 - f) * gain[q0][ch] + f * gain[q0 + 1][ch];
          lin[ch] *= lin[ch] < 0.0 ? std::min(gn, 1.0) : gn;
        }
        linear_srgb_to_pcs(lin, c);
        // Back at its luminance. A node that would need a scale outside the gains' range for that stays as it is
        // (its Y is at or near 0: a colour far outside the chart's).
        if (!(c[1] > 0.0)) continue;
        const double s = (double)o[1] * kPcsScale / c[1];
        if (!(s >= kShadeGreyGainLo && s <= kShadeGreyGainHi)) continue;
        for (int ch = 0; ch < 3; ++ch) o[ch] = (float)std::clamp(c[ch] * s / kPcsScale, 0.0, 1.0);
        ++moved;
      }
  if (said) {
    said->nodes = moved;
    said->below = t >= (double)n ? mid[n - 1] : (1.0 - w) * mid[lo] + w * mid[lo + 1];
    said->floor = q_floor * kShadeGreyStep;
    for (int c = 0; c < 3; ++c) said->floor_gain[c] = gain[q_floor][c];
  }
  return true;
}

bool bracket_profile_at(const ProfileBundle& bundle, double t, ParsedFilmProfile& out) {
  const int n = (int)bundle.targets.size();
  if (n < 1 || !std::isfinite(t)) {
    std::cerr << "ERROR! The profile between the brackets needs a bundle with brackets and a finite place" << std::endl;
    return false;
  }
  t = std::clamp(t, 1.0, (double)n);
  const int lo = n < 2 ? 0 : std::min((int)std::floor(t) - 1, n - 2);
  const double w = n < 2 ? 0.0 : t - 1.0 - lo;
  if (w == 0.0) {
    out = bundle.targets[lo].film_prof;
    return true;
  }
  if (w == 1.0) {
    out = bundle.targets[lo + 1].film_prof;
    return true;
  }
  const ParsedFilmProfile& A = bundle.targets[lo].film_prof;
  const ParsedFilmProfile& B = bundle.targets[lo + 1].film_prof;
  // The two outputs are mixed as given: a matrix (or offset) beside the table would be left out of the mixed table.
  bool alike = plain_table(A) && plain_table(B) && A.clut.size() == B.clut.size();
  for (int c = 0; c < 3 && alike; ++c)
    alike = A.in_trc[c].size() == B.in_trc[c].size() && A.in_trc[c].size() >= 2 &&
            A.data.clut_dim[c] == B.data.clut_dim[c] && A.data.clut_dim[c] >= 2;
  if (!alike) {
    std::cerr << "ERROR! The brackets " << control_escaped(bundle.targets[lo].name) << " and "
              << control_escaped(bundle.targets[lo + 1].name)
              << " cannot be mixed: their tables differ in size, or one has a matrix, no table or one not the size of"
                 " its dimensions" << std::endl;
    return false;
  }
  ParsedFilmProfile p = A;
  for (int c = 0; c < 3; ++c) {
    for (size_t i = 0; i < A.in_trc[c].size(); ++i)
      p.in_trc[c][i] = (float)((1.0 - w) * A.in_trc[c][i] + w * B.in_trc[c][i]);
    p.out_trc[c] = {0.0f, 1.0f};
    p.data.out_trc_size[c] = 2;
  }
  p.data.has_matrix = 0;
  const int* D = A.data.clut_dim;
  // The input each node's coordinate comes from: the mixed input table inverted.
  std::vector<float> x[3];
  node_inputs(p, x);
  p.clut.assign((size_t)D[0] * D[1] * D[2] * 3, 0.0f);
  // Serial, no parallel region: 9 ms for a 45^3 table on one core of a 192-thread machine, at most four tables per
  // conversion (search_scene_at_print), under 1 % of its search.
  for (int i = 0; i < D[0]; ++i)
    for (int j = 0; j < D[1]; ++j)
      for (int k = 0; k < D[2]; ++k) {
        const Rgb v = {x[0][i], x[1][j], x[2][k]};
        const Rgb a = apply_profile(A.data, v), b = apply_profile(B.data, v);
        float* o = &p.clut[(((size_t)i * D[1] + j) * D[2] + k) * 3];
        o[0] = (float)(((1.0 - w) * a.r + w * b.r) / kPcsScale);
        o[1] = (float)(((1.0 - w) * a.g + w * b.g) / kPcsScale);
        o[2] = (float)(((1.0 - w) * a.b + w * b.b) / kPcsScale);
      }
  p.rebind_pointers();
  out = std::move(p);
  return true;
}

bool scene_profile_at(const ProfileBundle& bundle, double t, ParsedFilmProfile& out, ShadeGrey* said) {
  if (said) *said = ShadeGrey{};
  ParsedFilmProfile p;   // out may be a slot of bundle, whose brackets the shade's grey reads as the bundle gave them
  if (!bracket_profile_at(bundle, t, p)) return false;
  shade_grey_from_brackets(bundle, t, p, said);
  out = std::move(p);
  return true;
}

bool print_exposure_position(const std::vector<double>& a_mid, double a, double& t, float& e) {
  const size_t n = a_mid.size();
  if (n == 0 || !std::isfinite(a)) return false;
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(a_mid[i]) || (i > 0 && !(a_mid[i] > a_mid[i - 1]))) return false;
  e = 1.0f;
  if (n == 1 || a <= a_mid[0]) {
    t = 1.0;
    e = (float)std::pow(10.0, a - a_mid[0]);
    return true;
  }
  if (a >= a_mid[n - 1]) {
    t = (double)n;
    e = (float)std::pow(10.0, a - a_mid[n - 1]);
    return true;
  }
  size_t k = 0;   // a_mid[k] < a <= a_mid[k + 1]
  while (a > a_mid[k + 1]) ++k;
  t = (double)(k + 1) + (a - a_mid[k]) / (a_mid[k + 1] - a_mid[k]);
  return true;
}

bool print_exposure_at_bracket(const std::vector<double>& a_mid, double a, int idx, double& t, float& e) {
  if (idx < 0 || idx >= (int)a_mid.size() || !std::isfinite(a) || !std::isfinite(a_mid[idx])) return false;
  t = (double)(idx + 1);
  e = (float)std::pow(10.0, a - a_mid[idx]);
  return std::isfinite(e) && e > 0.0f;
}

bool search_scene_at_print(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                           double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                           const PrintExposure& px, const FrameStats* stats_in, ParamSearchResult& out) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const Clock::time_point t_start = Clock::now();
  const int n = (int)bundle.targets.size();
  if (n < 2) {
    std::cerr << "ERROR! The scene at the print's exposure needs a bundle with two or more brackets" << std::endl;
    return false;
  }
  if (!std::isfinite(px.t) || !(px.e > 0.0f) || !std::isfinite(px.e)) {
    std::cerr << "ERROR! The scene at the print's exposure needs a finite place and a positive E" << std::endl;
    return false;
  }
  const double t = std::clamp(px.t, 1.0, (double)n);
  // The renders go through one slot holding the profile at the place they are made at; bundle's own brackets are
  // the ones mixed.
  ProfileBundle pb = bundle;
  pb.targets.resize(1);
  ParsedFilmProfile& prof = pb.targets[0].film_prof;
  double prof_t = NAN;
  auto profile_at = [&](double x) {
    x = std::clamp(x, 1.0, (double)n);
    if (x == prof_t) return true;
    if (!bracket_profile_at(bundle, x, prof)) return false;
    prof_t = x;
    return true;
  };
  out = ParamSearchResult{};
  SearchFrame fr(pb, engine, opts.verbose, opts.max_steps, out);
  fr.set_renderer(opts.renderer);
  fr.set_shoulder(1.0f, true);  // the roll-off, measured at the step
  if (stats_in) fr.set_frame(frame, compute_inner_crop(frame.width, frame.height, opts.crop_ratio), *stats_in);
  else fr.set_frame(frame, opts.crop_ratio);
  const FrameStats& stats = fr.stats();
  out.frame_stats = std::make_shared<FrameStats>(stats);
  out.frame_stats_view = frame;
  out.frame_stats_crop_ratio = opts.crop_ratio;
  out.frame_stats_max_size = engine.max_size();
  out.frame_stats_patch = engine.patch_size();
  const FrameScale scale = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, opts);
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
  // E in the search's units: px.e (the result's, as -E gives it) times e_norm on RGB LED, px.e itself on white light,
  // where the search runs on the frame matrix itself (as search_conversion_params' pin_e_search).
  const float e = bundle.has_crosstalk ? px.e * e_norm : px.e;
  const float g_lo = std::max(1.0f, stats.g_lo), g_hi = std::max(g_lo + 1.0f, stats.g_hi);
  out.g_lo = g_lo;
  out.g_hi = g_hi;
  out.scene_ev = std::log2(g_hi / g_lo);

  // The bootstrap: the render at t, at E and the bootstrap gains; its L* is the frame's lightness target. With the
  // print's own spread above 0 (px.boot_h, ContinuousPrint::boot_h), the mean field of the renders at t - h, t and
  // t + h: h is that spread in brackets a stop apart, each place held to the brackets' range.
  const double h = px.boot_h / kStopDensity;
  std::vector<double> boot = {t};
  if (h > 0.0) boot = {t - h, t, t + h};
  std::vector<uint8_t> preview;
  std::vector<float> mu1, sig1, mu, sg;
  for (size_t k = 0; k < boot.size(); ++k) {
    if (!profile_at(boot[k])) return false;
    const ConversionParams bp{e, BOOTSTRAP_G, BOOTSTRAP_B, 1.0f};
    fr.render_preview(0, bp, preview);
    if (boot[k] == t) fr.update_correction(0, bp, preview);
    if (!fr.predict(preview, mu, sg)) return false;
    if (k == 0) {
      mu1.assign(mu.size(), 0.0f);
      sig1.assign(sg.size(), 0.0f);
    }
    for (size_t i = 0; i < mu.size(); ++i) {
      mu1[i] += mu[i] / (float)boot.size();
      sig1[i] += sg[i] / (float)boot.size();
    }
  }
  fr.set_lightness_target(mu1, sig1);

  // g and b at (t, E), E held and pulled toward no centre: screened on the bootstrap's field, then the fixed-point
  // loop from there (the shoulder, the render, its field with L* the lightness target, the search), its steps ranked
  // on colour alone and stopped past the score's minimum (set_colour_score).
  if (!profile_at(t)) return false;
  fr.set_pins(PIN_E, e, 1.0f, 1.0f);
  fr.set_colour_score(true);
  float e_bounds[3] = {e, e, 0.0f};
  ConversionParams screened;
  fr.search(0, mu1, sig1, nullptr, e_bounds, screened);
  FixedPointResult fp;
  if (!fr.fixed_point(0, {e, screened.g, screened.b, 1.0f}, e_bounds, fp)) return false;
  ConversionParams p = fp.params;
  p.e = px.e;   // the result's units

  const int idx = std::clamp((int)std::lround(t) - 1, 0, n - 1);
  fp.target_idx = idx;
  out.target_idx = idx;
  out.target_name = bundle.targets[idx].name;
  out.params = {frame_scaled(p.e, "the result's E"), p.g, p.b, p.shoulder};
  out.residual = fp.residual;
  out.shoulder_q995 = fp.shoulder_q995;
  out.shoulder_knee = fp.shoulder_knee;
  out.shoulder_guard = fp.shoulder_guard;
  out.status = fp.status;
  out.intent_mu = fp.mu;
  out.intent_sigma = fp.sigma;
  out.intent_neutral_p = fp.neutral_p;
  out.intent_tone_features = fp.tone_features;
  out.intent_grid_w = stats.grid_w;
  out.intent_grid_h = stats.grid_h;
  out.intent_params = fp.params;   // the search's units, as fill_result's
  const float err = fp.residual;
  out.tournament.push_back(std::move(fp));
  auto held = std::make_shared<PrintExposure>(px);
  held->t = t;
  const int lo = std::min((int)std::floor(t) - 1, n - 2);
  const double w = t - 1.0 - lo;
  if (w > 0.0 && w < 1.0) {   // bracket_profile_at's split; the brackets as the bundle gave them, before the slot
    held->lo = std::make_shared<const ParsedFilmProfile>(bundle.targets[lo].film_prof);
    held->hi = std::make_shared<const ParsedFilmProfile>(bundle.targets[lo + 1].film_prof);
    held->w = w;
  }
  // The shade's grey, after the search: the search ran on the brackets' own mix, the picture is made with the shade's
  // grey of the brackets at home there (scene_profile_at), and so are the fits after the search. At a whole t the
  // slot's own bracket is kept, as lo and hi are between two, for a search on this bundle again.
  ShadeGrey shade;
  held->shade_grey = shade_grey_from_brackets(bundle, t, prof, &shade);
  if (held->shade_grey && !(w > 0.0 && w < 1.0))
    held->whole = std::make_shared<const ParsedFilmProfile>(bundle.targets[idx].film_prof);
  out.print_exposure = held;
  bundle.targets[idx].film_prof = prof;   // the profile at t, which the search rendered through
  fr.write_timings();
  out.total_time = Clock::now() - t_start;
  if (opts.verbose) {
    std::cout << "Scene at the print's exposure: A " << fixed((float)px.a, 4) << ", t " << fixed((float)t, 4)
              << " (slot " << control_escaped(out.target_name) << "), E " << fixed(p.e, 4) << ", g " << fixed(p.g, 4)
              << ", b " << fixed(p.b, 4) << ", residual " << fixed(err, 4) << ", x_hi " << fixed(p.shoulder, 3)
              << "\n";
    if (shade.nodes > 0)
      std::cout << "Shade's grey: " << shade.nodes << " nodes below density " << fixed((float)shade.below, 3)
                << " take their grey from the brackets at home there; gains R " << fixed((float)shade.floor_gain[0], 3)
                << " G " << fixed((float)shade.floor_gain[1], 3) << " B " << fixed((float)shade.floor_gain[2], 3)
                << " at density " << fixed((float)shade.floor, 3) << " and below\n";
  }
  return true;
}

bool search_scene_balance_at(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                             double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                             const ParamSearchResult& res, float e, ParamSearchResult& out) {
  if (!res.print_exposure) {
    std::cerr << "ERROR! The balance is searched again only on a scene held at the print's exposure" << std::endl;
    return false;
  }
  const PrintExposure& held = *res.print_exposure;
  const int n = (int)bundle.targets.size();
  if (held.lo && held.hi) {   // between two brackets: the slot of the one nearest t holds the profile at t
    const int lo = std::min((int)std::floor(held.t) - 1, n - 2);
    if (lo < 0) {
      std::cerr << "ERROR! The scene's place between the brackets is outside this bundle" << std::endl;
      return false;
    }
    bundle.targets[lo].film_prof = *held.lo;
    bundle.targets[lo + 1].film_prof = *held.hi;
  } else if (held.whole) {   // at a whole t whose slot holds the shade's grey: the bracket's own profile
    const int idx = (int)std::lround(held.t) - 1;
    if (idx < 0 || idx >= n) {
      std::cerr << "ERROR! The scene's bracket is outside this bundle" << std::endl;
      return false;
    }
    bundle.targets[idx].film_prof = *held.whole;
  }
  PrintExposure px;
  px.a = held.a;
  px.t = held.t;
  px.e = e;
  px.bracket_given = held.bracket_given;
  px.boot_h = held.boot_h;   // the bootstrap of the search it repeats
  return search_scene_at_print(bundle, engine, frame, scan_shutter_s, scan_iso, opts, px,
                               static_cast<const FrameStats*>(res.frame_stats.get()), out);
}

}  // namespace negicc
