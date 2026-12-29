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

// Scene CLUT fit orchestration (compose_clut_fit, scene_clut_fit_at, run_scene_clut_fit).
// The core ClutFit kernel regression and table evaluation live in convert/clut_fit.{h,cc}.

#include "search/fit_clut.h"

#include <chrono>
#include <iostream>
#include <memory>
#include <vector>

#include "common.h"
#include "convert/preview_renderer.h"
#include "profiles/profile_bundle.h"
#include "search/scene_search.h"
#include "search/search_common.h"

namespace negicc {

bool compose_clut_fit(const ClutFitCells& cells, const float* mu, const float* sigma, float x_hi, int encoding,
                      bool keeps_outside, ParsedFilmProfile& prof, ClutFit& m) {
  if (!m.build(cells, mu, sigma)) {
    std::cerr << "ERROR! The CLUT fit has no usable cell (--fit_clut off converts without it)" << std::endl;
    return false;
  }
  const PipelineConfig shown = make_pipeline_config(prof.data, AUTO_KNEE, x_hi, encoding);
  if (!clut_fit_profile_table(m, prof.data, prof.clut, &shown, keeps_outside)) {
    std::cerr << "ERROR! The CLUT fit: the profile has no table it can be composed into" << std::endl;
    return false;
  }
  prof.rebind_pointers();
  return true;
}

// The CLUT fit on a scene picture (--fit_clut; DESIGN.md 4.4), composed into the bracket's table prof: the intent
// grid's cells of the preview at p1 on prof as it is (the curves composed, the CLUT fit not yet), with the shoulder
// p1.shoulder, as the search reads its previews (SearchFrame::patch_lab); s from cells0, the same before the curve fit;
// q (n, or empty) the neutral head's; the field held. All at the precision the sidecar records them. The table is
// composed for the picture the export shows (encoding, with the shoulder p1.shoulder), so that picture is moved as the
// cells were. False (said) when the CLUT fit has no cell or the table cannot take it.
bool scene_clut_fit_at(SearchFrame& fr, ParsedFilmProfile& prof, const std::vector<double>& cells0,
                       const ConversionParams& p1, const std::vector<float>& mu_in, const std::vector<float>& sigma_in,
                       const std::vector<double>& q, int encoding, Clock::time_point t0, ClutFitResult& out,
                       double colour_prior, bool keeps_outside) {
  out = ClutFitResult{};
  const size_t n = mu_in.size() / 3;
  std::vector<uint8_t> preview;
  fr.render_preview(prof.data, p1, preview);
  const std::vector<float> lab1 = fr.patch_lab(preview);
  if (n == 0 || sigma_in.size() != n * 3 || cells0.size() != n * 3 || lab1.size() != n * 3 ||
      (!q.empty() && q.size() != n)) {
    std::cerr << "ERROR! The CLUT fit: the preview's cells do not match the intent field" << std::endl;
    return false;
  }
  auto cells = std::make_shared<ClutFitCells>();
  cells->n = (int)n;
  cells->colour_prior = colour_prior;
  cells->s = as_recorded(clut_fit_chroma_scale((int)n, cells0.data(), mu_in.data(), sigma_in.data()),
                         kClutFitScaleFormat);
  for (float v : lab1) cells->lab.push_back(as_recorded(v, kClutFitLabFormat));
  for (double v : q) cells->q.push_back(as_recorded(v, kClutFitQFormat));
  out.mu = mu_in;
  out.sigma = sigma_in;
  for (size_t k = 0; k < n * 3; ++k) {
    out.mu[k] = (float)as_recorded(out.mu[k], kFieldMuFormat);
    out.sigma[k] = (float)as_recorded(out.sigma[k], kFieldSigmaFormat);
  }
  out.x_hi = p1.shoulder;
  out.encoding = encoding;
  out.keeps_outside = keeps_outside;
  if (!ClutFit().build(*cells, out.mu.data(), out.sigma.data())) {
    out = ClutFitResult{};
    out.no_cell = true;   // nothing composed: the picture as it is
    return true;
  }
  auto clut_fit = std::make_shared<ClutFit>();
  if (!compose_clut_fit(*cells, out.mu.data(), out.sigma.data(), out.x_hi, out.encoding, out.keeps_outside, prof,
                        *clut_fit))
    return false;
  out.cells = cells;
  out.clut_fit = clut_fit;
  out.fitted_prof = std::make_shared<const ParsedFilmProfile>(prof);
  out.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return true;
}

bool run_scene_clut_fit(const ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                        double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                        const ParamSearchResult& res, int encoding, float x_hi, ClutFitResult& out,
                        bool keeps_outside) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const Clock::time_point t0 = Clock::now();
  const int idx = res.target_idx;
  if (idx < 0 || idx >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! The CLUT fit needs the bracket of a finished search" << std::endl;
    return false;
  }
  ParamSearchResult scratch;
  SearchFrame fr(bundle, engine, opts.verbose, opts.max_steps, scratch);
  fr.set_renderer(opts.renderer);
  fr.set_shoulder(1.0f, true);
  fr.set_frame(frame, opts.crop_ratio);
  const FrameScale scale = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, opts);
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const FrameStats& stats = fr.stats();
  const size_t n = stats.grid.size() / 3;
  if (res.intent_grid_w != stats.grid_w || res.intent_grid_h != stats.grid_h || res.intent_mu.size() != n * 3 ||
      res.intent_sigma.size() != n * 3 || n == 0) {
    std::cerr << "ERROR! The search's intent field does not match the frame's grid" << std::endl;
    return false;
  }
  ConversionParams p = res.params;
  p.shoulder = x_hi;
  // The preview renders in the search's units: a TriLED search runs on M_frame / e_norm with E in the reference's
  // units, while res.params.e is in this frame's (white light searches in the frame's units).
  if (bundle.has_crosstalk) p.e = frame_scaled(p.e * fr.e_norm(), "E in the reference's units");
  ParsedFilmProfile prof = active_search_profile(bundle, res);
  std::vector<uint8_t> preview;
  fr.render_preview(prof.data, p, preview);
  const std::vector<float> c0 = fr.patch_lab(preview);
  const std::vector<double> cells0(c0.begin(), c0.end());
  return scene_clut_fit_at(fr, prof, cells0, p, res.intent_mu, res.intent_sigma, {},
                           encoding, t0, out,
                           res.print_exposure && !bundle.has_crosstalk ? kClutFitColourPriorAtPrint : kClutFitPrior,
                           keeps_outside);
}

}  // namespace negicc
