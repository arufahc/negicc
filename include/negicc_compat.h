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

// Temporary compatibility aliases (include/negicc.h includes this header last): the 334 names of the library's
// interface that were in the global namespace before the library moved into namespace negicc, each brought back into
// the global namespace by a using-declaration, so that code written before the move (neg_process's src/output and
// src/cli, the companion application) compiles unchanged. Grouped by the stage header that declares the name, sorted
// within a group. Remove this header, and its include in negicc.h, once that code names negicc:: itself.
//
// Not here: OutputEncoding (with its ENCODE_* values) and ProfileData, which stay in the global namespace
// (profiles/profile_bundle.h).

#ifndef NEGICC_COMPAT_H
#define NEGICC_COMPAT_H

#include "preprocess/frame_detector.h"
#include "common.h"
#include "search/tone_stage.h"
#include "preprocess/film_base.h"
#include "profiles/embedded_data.h"
#include "input/raw_input.h"
#include "input/rgb_input.h"
#include "profiles/profile_bundle.h"
#include "search/dinov3_engine.h"
#include "convert/preview_renderer.h"
#include "search/search_common.h"
#include "search/scene_search.h"
#include "search/print_search.h"
#include "print/density.h"
#include "print/print_material.h"
#include "print/print_clf.h"
#include "print/print_icc.h"

// preprocess/frame_detector.h
using negicc::detect_film_frame;
using negicc::detect_film_frame_given_base;
using negicc::FILM_35MM;
using negicc::FILM_645;
using negicc::FILM_6X6;
using negicc::FILM_6X7;
using negicc::FILM_6X9;
using negicc::FILM_FORMAT_AUTO;
using negicc::film_format_from_name;
using negicc::film_format_name;
using negicc::film_image_from_cfa;
using negicc::film_image_from_interleaved;
using negicc::film_image_from_planes;
using negicc::FILM_NEGATIVE;
using negicc::FILM_POSITIVE;
using negicc::film_sample_patch;
using negicc::FilmChannel;
using negicc::FilmFormat;
using negicc::FilmFrame;
using negicc::FilmImage;
using negicc::FilmPolarity;
using negicc::FilmRect;
using negicc::FrameDetection;
using negicc::FrameDetectionParams;
using negicc::kMadToSigma;

// common.h
using negicc::akima_interpolate;
using negicc::control_escaped;
using negicc::log_error;
using negicc::log_info;
using negicc::log_warn;

// search/tone_stage.h
using negicc::kToneClipAllowance;
using negicc::kToneClipCrop;
using negicc::kToneClipSampleStep;
using negicc::kToneClipShares;
using negicc::kToneFallbackHighlightsFirst;
using negicc::kToneFallbackLeastTotal;
using negicc::kToneFallbackShadowsFirst;
using negicc::kToneHi;
using negicc::kToneHighlightMove;
using negicc::kToneLo;
using negicc::kTonePrior;
using negicc::kToneRangeMove;
using negicc::kToneShadowMove;
using negicc::kToneTableSize;
using negicc::kToneTopSlope;
using negicc::kToneWhiteStarts;
using negicc::plan_auto_tone_stage;
using negicc::tone_clip_sample;
using negicc::tone_clip_shares;
using negicc::tone_curve_ok;
using negicc::tone_descriptors;
using negicc::tone_moves_nothing;
using negicc::tone_pick_clip_share;
using negicc::tone_plan;
using negicc::tone_plan_for_image;
using negicc::tone_plan_shares;
using negicc::tone_table;
using negicc::ToneClip;
using negicc::ToneClipFallback;
using negicc::ToneCurve;
using negicc::ToneDescriptors;
using negicc::TonePlanCurve;
using negicc::ToneStagePlan;
using negicc::ToneTargets;

// preprocess/film_base.h
using negicc::FilmBaseCapture;
using negicc::kBaseColourTol;
using negicc::kBaseMinShare;
using negicc::kBaseMinTiles;
using negicc::kBaseSpreadFactor;
using negicc::kBaseTileGrid;
using negicc::kBaseTileMargin;
using negicc::kBaseTileMaxSpread;

// profiles/embedded_data.h
using negicc::embedded_bundle_key;
using negicc::EmbeddedFile;
using negicc::find_embedded_adapter;
using negicc::find_embedded_backbone;
using negicc::find_embedded_bundle;
using negicc::find_embedded_file;
using negicc::list_embedded_bundles;
using negicc::list_embedded_files;
using negicc::load_embedded_bundle;

// input/raw_input.h
using negicc::ChannelBalance;
using negicc::check_pixel_shift_group;
using negicc::clamp_rect;
using negicc::detect_frame_or_fallback;
using negicc::extract_roi_and_transform;
using negicc::film_image_from_raw;
using negicc::flat_after_half_size;
using negicc::HalfSizeAnalysis;
using negicc::inset_crop;
using negicc::is_sony_a7rm4;
using negicc::is_sony_cfa_geometry;
using negicc::kDefaultScanIso;
using negicc::kDefaultScanShutterS;
using negicc::kLowFrameConfidence;
using negicc::load_raw;
using negicc::normalize_rotation;
using negicc::open_and_unpack_raw_file;
using negicc::open_raw_file;
using negicc::PixelShiftGroupCheck;
using negicc::PixelShiftTags;
using negicc::raw_levels_valid;
using negicc::RawDecode;
using negicc::RawRegionFinder;
using negicc::read_film_base_capture;
using negicc::read_white_light_film_base_capture;
using negicc::subtract_cfa_black_in_place;

// input/rgb_input.h
using negicc::InputMode;
using negicc::is_linear_dng;
using negicc::libraw_opens;
using negicc::load_rgb_input;

// profiles/profile_bundle.h
using negicc::adjust_correction_matrix;
using negicc::bracket_mid_apd;
using negicc::BundleFileReader;
using negicc::BundleTarget;
using negicc::compute_station_merged_matrix;
using negicc::crosstalk_matrix_invertible;
using negicc::density_measure_key;
using negicc::density_measure_name;
using negicc::DensityBracket;
using negicc::DensityMatrix;
using negicc::DensityMeasure;
using negicc::FilmModel;
using negicc::GreyBalanceCurves;
using negicc::InputSpace;
using negicc::is_directory;
using negicc::is_json_bundle;
using negicc::is_regular_file;
using negicc::kDensityApd;
using negicc::kDensityMeasures;
using negicc::kDensityRp180;
using negicc::kDensityStatusM;
using negicc::kKnee;
using negicc::kSpectralFirstNm;
using negicc::kSpectralSamples;
using negicc::kSpectralStepNm;
using negicc::Lab;
using negicc::load_bundle_arg;
using negicc::load_film_profile;
using negicc::load_profile_bundle;
using negicc::load_profile_bundle_from_memory;
using negicc::make_pipeline_config;
using negicc::parse_film_profile_pipeline;
using negicc::parse_profile_stem;
using negicc::ParsedFilmProfile;
using negicc::paths_match;
using negicc::ProfileBundle;
using negicc::read_exif_exposure_d;
using negicc::read_profile;
using negicc::resolve_profile_path;
using negicc::Rgb;
using negicc::ShoulderInfo;
using negicc::shutter_to_seconds;
using negicc::shutter_to_seconds_d;
using negicc::TablePaperMatrices;
using negicc::TablePaperSlot;
using negicc::to_string;
using negicc::utf8_replaced;

// search/dinov3_engine.h
using negicc::antialiased_bilinear_resize_rgb;
using negicc::compute_aspect_preserved_shape;
using negicc::compute_tone_weights;
using negicc::cuda_device_available;
using negicc::cv_linear_resize_rgb;
using negicc::DinoV3AdapterRunner;
using negicc::DinoV3Engine;
using negicc::DinoV3InferenceResult;
using negicc::DinoV3Runner;
using negicc::DinoV3RunnerOutputs;
using negicc::exact_gelu;
using negicc::make_ort_adapter;
using negicc::make_ort_runner;
using negicc::make_trt_adapter;
using negicc::make_trt_runner;
using negicc::NeutralHead;
using negicc::SkinHead;
using negicc::ToneHead;

// convert/preview_renderer.h
using negicc::audit_cpu_pass;
using negicc::AuditScope;
using negicc::CompareRenderer;
using negicc::GpuRenderer;
using negicc::pass_audit;
using negicc::PassAudit;
using negicc::PassThroughRenderer;
using negicc::PreviewRenderer;

// search/search_common.h
using negicc::AUTO_KNEE;
using negicc::bracket_enclosure;
using negicc::candidate_config;
using negicc::ClipStats;
using negicc::Clock;
using negicc::compute_frame_stats;
using negicc::DinoIterationLog;
using negicc::DinoSolveResult;
using negicc::Enclosure;
using negicc::fixed;
using negicc::frame_matrix_finite;
using negicc::frame_scale;
using negicc::frame_scaled;
using negicc::FrameScale;
using negicc::FrameStats;
using negicc::GainCurves;
using negicc::general;
using negicc::GreyPoint;
using negicc::intent_cells;
using negicc::intent_loss;
using negicc::IntentGains;
using negicc::IntentLoss;
using negicc::knob_grey_lab;
using negicc::knob_grey_miss_stops;
using negicc::KnobSolveResult;
using negicc::measure_rolloff_x_hi;
using negicc::optimize_target_for_intent;
using negicc::ParamSearchOptions;
using negicc::PIN_B;
using negicc::PIN_E;
using negicc::PIN_G;
using negicc::PrintKnobResult;
using negicc::PrintTableEntries;
using negicc::probe_mean3;
using negicc::residual_from_cells;
using negicc::SearchFrame;
using negicc::self_consistency_residual;
using negicc::shoulder_x_hi_from_hist;
using negicc::solve_dinov3_intent;
using negicc::solve_grey_knobs;
using negicc::solve_print_knobs;
using negicc::SolverConfig;
using negicc::TOL_PARAM;
using negicc::TOL_REL_ERR;
using negicc::trained_cells_lab;

// search/scene_search.h
using negicc::apply_input_curves;
using negicc::bracket_profile_at;
using negicc::ClipFallbackOutcome;
using negicc::ConversionParams;
using negicc::CurveFitData;
using negicc::CurveFitResult;
using negicc::CurveFitRolloff;
using negicc::fit_scene_curves;
using negicc::FixedPointResult;
using negicc::FixedPointStatus;
using negicc::kIntentMaxL;
using negicc::kIntentMinL;
using negicc::ParamSearchResult;
using negicc::print_exposure_position;
using negicc::PrintExposure;
using negicc::reanchor_input_curves;
using negicc::run_curve_fit;
using negicc::ScreeningResult;
using negicc::search_conversion_params;
using negicc::search_scene_at_print;
using negicc::ShadowAlternative;
using negicc::ShadowBracketRow;

// search/print_search.h
using negicc::continuous_print;
using negicc::ContinuousPrint;
using negicc::ContinuousPrintResult;
using negicc::kPrintGainsHeld;
using negicc::kStopDensity;
using negicc::nearest_bracket;
using negicc::print_floor_factor;
using negicc::PrintMaterialSearch;
using negicc::raise_base_to_print_floor;
using negicc::search_print_continuous;
using negicc::search_scene_at_print_search;

// print/density.h
using negicc::density_balance_offset;
using negicc::density_encode_in_place;
using negicc::density_encoding;
using negicc::density_metadata_json;
using negicc::DensityClip;
using negicc::DensityEncoding;
using negicc::DensityRecord;
using negicc::kAdxChannelFactor;
using negicc::kDensityMinT;

// print/print_material.h
using negicc::amounts_to_xyz;
using negicc::apply_print_preflash;
using negicc::apply_print_settings;
using negicc::builtin_print_materials;
using negicc::interp;
using negicc::invert3;
using negicc::is_print_file;
using negicc::kBradford;
using negicc::kMaxPrintPreflash;
using negicc::load_print_material;
using negicc::load_spektrafilm_print;
using negicc::paper_print_kind;
using negicc::print_data_files;
using negicc::print_kinds;
using negicc::print_settings_help;
using negicc::print_settings_record;
using negicc::print_settings_value;
using negicc::PrintChoice;
using negicc::PrintKey;
using negicc::PrintKind;
using negicc::PrintMaterial;
using negicc::read_print_file;
using negicc::same_print_value;
using negicc::sp3000_print_kind;
using negicc::split_print_value;
using negicc::table_print_matrices;
using negicc::viewing_to_srgb;

// print/print_clf.h
using negicc::density_prints;
using negicc::DensityPrints;
using negicc::frame_print;
using negicc::frame_print_clf;
using negicc::FramePrint;
using negicc::print_clf_nodes;

// print/print_icc.h
using negicc::apd_print_matrix;
using negicc::bracket_print_curves;
using negicc::bundle_date;
using negicc::curve_grey;
using negicc::curve_grey_at;
using negicc::curve_slopes;
using negicc::curve_slopes_at;
using negicc::kNeutralChromaFull;
using negicc::kNeutralChromaNone;
using negicc::kNeutralDifference;
using negicc::kNeutralStepLimit;
using negicc::kNeutralSteps;
using negicc::kNeutralTolerance;
using negicc::kPaperAlphaPoints;
using negicc::kPaperAlphaStart;
using negicc::kPaperAlphaStep;
using negicc::kPrintIccCopyright;
using negicc::kPrintIccCube;
using negicc::kPrintIccPoints;
using negicc::neutral_alpha;
using negicc::on_grid;
using negicc::paper_curve;
using negicc::print_neutral;
using negicc::print_paper_xyz;
using negicc::print_profile;
using negicc::print_table;
using negicc::print_tilt_at;
using negicc::PrintContinuum;
using negicc::PrintCurves;
using negicc::PrintNeutral;
using negicc::PrintProfile;
using negicc::scale_print_icc_table;
using negicc::set_icc_wtpt;
using negicc::set_print_icc_curves;
using negicc::to_paper_white;
using negicc::write_print_icc;

#endif  // NEGICC_COMPAT_H
