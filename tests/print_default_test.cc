// neg_process's print default and --scene (options.cc, validate_scene; sidecar.cc, put_cli_equivalent).
//
// 1. A picture output (-P srgb, clay, large, srgb-g10, an ICC profile) without --print or --scene prints by default on
//    kodak_portra_endura, split as --print's value is; --print keeps its own material and --scene the scene picture,
//    which still reads the default print's material (a scene takes its exposure from that print's search)
//    and prints nothing.
// 2. --scene with --print is refused.
// 3. The scene picture's own options (--target, -E, --gain_g, --gain_b, recorded --fit_curves curves, a --tone_stage
//    other than auto) are refused with a picture output unless --scene is given; with --scene they are taken.
// 4. A density output (-P statusm, rp180, apd) and no -P have no default print; --scene is taken there and changes
//    nothing.
// 5. The knobs and --fit_curves auto, off and on are taken with the default print, as with --print.
// 6. --scene is part of the arguments a sidecar is matched by (result_args).
// 7. The sidecar's cli_equivalent: a scene picture's gives --scene, a print's its material (the default's too); a
//    scene held at the print's exposure (either light) gives --scene alone, its searches run again; a scene with a
//    CLUT fit on a pinned search gives the given -E, gains and --target for its search run again; a scene replayed
//    from its values with --skin gives --dino skin:<file> and --dino_backend as given; a conversion without a frame
//    gives its turn and flips (--rot_cw, --hflip, --vflip), which a frame's --roi holds otherwise. The auto block's
//    print_exposure records A, t and E, and read back (read_print_exposure) gives them; one that holds the print's g, b
//    or curves (a scene that took its balance from the print) is not read, so the conversion searches again, nor is one
//    without E or with t outside the brackets.
// 8. --fit_clut takes auto (the default), on and off, and nothing else. Its rule (fit_clut_runs): auto on every
//    white-light picture and not on an RGB-LED one, on on both, off on neither.
//    A CLUT fit that finds no usable cell (fit_clut_skips_no_cell): auto writes the picture without it, on refuses.
// 9. The sidecar's inputs.option_files: the values options read as files (--flag=value too), not the values of other
//    options that a file in the folder is named like.
// 10. --material takes c41 (the default), a scan of a colour negative, or virtual, a photograph of a scene, and nothing
//     else; it is a result argument. virtual refuses a scan's options by name and an input that is not a camera RAW;
//     --film_exposure is refused without it.
// 11. -o names no file the run reads (validate_output_file): the input however spelled, the mask given back, the
//     output profile, or a name whose sidecar or CLF would be a file read.
#include "cli/options.h"
#include "cli/pipeline.h"
#include "negicc.h"
#include "output/sidecar.h"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace negicc;
namespace fs = std::filesystem;

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

// parse_options on "neg_process <args> -o out.tif in.tif" (in.tif need not exist: the options are only parsed).
static int parse(std::initializer_list<const char*> args, Options& o, const char* output = "out.tif",
                 const char* input = "in.tif") {
  static std::vector<std::vector<std::string>> keep;   // argv outlives the call (Options keeps it)
  keep.emplace_back();
  std::vector<std::string>& a = keep.back();
  a.push_back("neg_process");
  for (const char* s : args) a.push_back(s);
  a.insert(a.end(), {"-o", output, input});
  static std::vector<std::vector<char*>> keep_argv;
  keep_argv.emplace_back();
  for (std::string& s : a) keep_argv.back().push_back(s.data());
  o = Options();
  return parse_options((int)a.size(), keep_argv.back().data(), o);
}

static std::string joined(std::initializer_list<const char*> args) {
  std::string s;
  for (const char* a : args) s += (s.empty() ? "" : " ") + std::string(a);
  return s;
}

int main() {
  Options o;
  // 1. The default print, and the choices that replace it.
  for (const char* p : {"srgb", "srgb-g10", "clay", "large", "my.icc"}) {
    const std::string w = std::string("-P ") + p;
    check(parse({"-P", p}, o) == 0, w + ": parses");
    check(o.print_default && o.default_print.material == "kodak_portra_endura" && o.default_print.given.empty(),
          w + ": prints on kodak_portra_endura by default");
    check(o.print.material.empty() && !o.scene, w + ": no --print, no --scene");
  }
  check(parse({"-P", "srgb", "--print", "kodak_2383"}, o) == 0 && !o.print_default && o.print.material == "kodak_2383",
        "--print kodak_2383: its own material, no default");
  check(parse({"-P", "srgb", "--print", "kodak_portra_endura"}, o) == 0 && !o.print_default &&
            o.print.material == "kodak_portra_endura",
        "--print kodak_portra_endura: given, not the default");
  check(parse({"-P", "srgb", "--scene"}, o) == 0 && o.scene && !o.print_default && o.print.material.empty(),
        "--scene: the scene picture, no print");
  // A white-light --scene takes its exposure from the default print's search: the material is split for
  // it as for the default print (prepare_print reads it), with no print made.
  check(parse({"-P", "srgb", "--scene"}, o) == 0 && o.default_print.material == "kodak_portra_endura" &&
            o.default_print.given.empty() && !o.print_default,
        "--scene: the default print's material read for its exposure, no print");

  // 2. --scene with --print.
  check(parse({"-P", "srgb", "--scene", "--print", "kodak_2383"}, o) == 1, "--scene with --print: refused");
  check(parse({"-P", "apd", "--scene", "--print", "kodak_2383"}, o) == 1, "--scene with --print, density: refused");

  // 3. The scene picture's own options.
  const std::initializer_list<const char*> scene_only[] = {
      {"--target", "3"},
      {"-E", "1.2"},
      {"--exposure_comp", "1.2"},
      {"--gain_g", "1.1"},
      {"--gain_b", "0.9"},
      {"--fit_curves", "ref:0.5,0.5,0.1,0.1,0,0,0,0"},
      {"--tone_stage", "off"},
      {"--tone_stage", "on"},
      {"--tone_stage", "least_total"},
      {"--tone_stage", "curve:0,100,1,1"},
  };
  for (const auto& opt : scene_only) {
    std::vector<const char*> v(opt);
    const std::string w = joined(opt);
    Options q;
    if (v.size() == 2) {
      check(parse({"-P", "srgb", v[0], v[1]}, q) == 1, w + " -P srgb without --scene: refused");
      check(parse({"-P", "srgb", "--scene", v[0], v[1]}, q) == 0 && q.scene, w + " with --scene: taken");
      check(parse({v[0], v[1]}, q) == 0 && !q.print_default, w + " without -P: taken, no print");
    }
  }
  check(parse({"-P", "srgb", "--tone_stage", "auto"}, o) == 0 && o.print_default, "--tone_stage auto: taken");

  // 4. A density output and no -P.
  for (const char* p : {"statusm", "rp180", "apd"}) {
    const std::string w = std::string("-P ") + p;
    check(parse({"-P", p}, o) == 0 && !o.print_default && o.print.material.empty(), w + ": no default print");
    check(parse({"-P", p, "--scene"}, o) == 0 && o.scene && !o.print_default, w + " --scene: taken");
    check(parse({"-P", p, "-E", "1.2"}, o) == 1, w + " -E: refused as before (density)");
  }
  check(parse({}, o) == 0 && !o.print_default, "no -P: no default print");
  check(parse({"--scene"}, o) == 0 && o.scene && !o.print_default, "no -P, --scene: taken");

  // 5. The knobs and --fit_curves auto with the default print.
  for (const char* k : {"--brightness", "--tint", "--warmth"}) {
    check(parse({"-P", "srgb", k, "0.5"}, o) == 0 && o.print_default,
          std::string(k) + ": taken with the default print");
  }
  for (const char* m : {"auto", "off", "on"}) {
    check(parse({"-P", "srgb", "--fit_curves", m}, o) == 0 && o.print_default && !o.scene,
          std::string("--fit_curves ") + m + ": taken with the default print, as with --print (its own curve fit)");
  }

  // 8. --fit_clut and the two rules.
  check(parse({"-P", "srgb"}, o) == 0 && o.fit_clut == Options::kFitClutAuto, "--fit_clut: auto by default");
  check(parse({"-P", "srgb", "--fit_clut", "on"}, o) == 0 && o.fit_clut == Options::kFitClutOn, "--fit_clut on");
  check(parse({"-P", "srgb", "--fit_clut", "off"}, o) == 0 && o.fit_clut == Options::kFitClutOff, "--fit_clut off");
  check(parse({"-P", "srgb", "--fit_clut", "yes"}, o) == 1, "--fit_clut yes: refused");
  check(fit_clut_runs(Options::kFitClutAuto, true) && !fit_clut_runs(Options::kFitClutAuto, false),
        "--fit_clut auto: white light only");
  check(fit_clut_runs(Options::kFitClutOn, true) && fit_clut_runs(Options::kFitClutOn, false),
        "--fit_clut on: either light");
  check(!fit_clut_runs(Options::kFitClutOff, true) && !fit_clut_runs(Options::kFitClutOff, false),
        "--fit_clut off: neither light");
  check(fit_clut_skips_no_cell(Options::kFitClutAuto) && !fit_clut_skips_no_cell(Options::kFitClutOn),
        "--fit_clut with no usable cell: auto writes without the CLUT fit, on refuses");

  // 10. --material: c41 by default and when named, anything else refused; a result argument.
  check(parse({"-P", "srgb"}, o) == 0 && o.material == Options::kMaterialC41, "--material: c41 by default");
  check(parse({"-P", "srgb", "--material", "c41"}, o) == 0 && o.material == Options::kMaterialC41, "--material c41");
  check(parse({"-P", "srgb", "--material", "e6"}, o) == 1, "--material e6: refused");
  check(parse({"-P", "srgb", "--material", ""}, o) == 1, "--material with an empty value: refused");
  for (const char* scans : {"--light_source", "--target", "--film_base", "--tone_stage", "--fit_curves", "--skin"})
    check(parse({"--material", "virtual", "--film_stock", "portra400", scans, "x"}, o) == 1,
          std::string("--material virtual with ") + scans + ": refused, a scan's option");
  check(parse({"--material", "virtual", "--film_stock", "portra400", "--roi", "auto"}, o) == 1,
        "--material virtual with --roi auto: refused");
  check(parse({"--material", "virtual", "--film_stock", "portra400"}, o) == 1 &&
            o.material == Options::kMaterialVirtual,
        "--material virtual with a TIFF named as its input: refused, it takes a camera RAW");
  check(parse({"-P", "srgb", "--film_exposure", "1"}, o) == 1, "--film_exposure without --material virtual: refused");
  check(result_args({"neg_process", "--material=c41", "-P", "srgb", "x"}) ==
            result_args({"neg_process", "-P", "srgb", "--material", "c41", "x"}),
        "result_args: --material is read with its value, however written");

  // 6. --scene is a result argument.
  check(result_args({"neg_process", "--scene", "-P", "srgb", "x"}) !=
            result_args({"neg_process", "-P", "srgb", "x"}),
        "result_args: --scene and the default print differ");

  // 7. The cli_equivalent. A scene picture (given values) gives --scene; a print gives its material.
  const std::string path =
      (fs::temp_directory_path() / ("print_default_test_" + std::to_string(::getpid()) + ".json")).string();
  static const float merged[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  auto json_of = [&](Sidecar& sc) {
    sc.merged_matrix = merged;   // the sidecar records the matrix (put_matrix)
    if (!write_json_sidecar(sc, path)) return nlohmann::ordered_json();
    std::ifstream f(path);
    const nlohmann::ordered_json j = nlohmann::ordered_json::parse(f, nullptr, false);
    std::remove(path.c_str());
    return j;
  };
  auto cli_of = [&](Sidecar& sc) {
    std::vector<std::string> cli;
    const nlohmann::ordered_json j = json_of(sc);
    if (j.is_object() && j.contains("cli_equivalent"))
      for (const auto& a : j["cli_equivalent"]) cli.push_back(a.get<std::string>());
    return cli;
  };
  auto has = [](const std::vector<std::string>& cli, const std::string& a, const std::string& b = "") {
    for (size_t i = 0; i < cli.size(); ++i)
      if (cli[i] == a && (b.empty() || (i + 1 < cli.size() && cli[i + 1] == b))) return true;
    return false;
  };
  {
    Sidecar sc;
    sc.is_bundle = true;
    sc.scene = true;
    const std::vector<std::string> cli = cli_of(sc);
    check(has(cli, "--scene") && has(cli, "-E"), "cli_equivalent of a scene picture: --scene and its values");
  }
  {
    // A scene held at the print's exposure: its place between the brackets is no --target value, so its
    // replay runs the searches again (as a scene picture's CLUT fit does), with --scene and no values.
    Sidecar sc;
    sc.is_bundle = true;
    sc.scene = true;
    sc.scene_at_print = true;
    sc.bundle_target_idx = 3;
    const std::vector<std::string> cli = cli_of(sc);
    check(has(cli, "--scene") && !has(cli, "-E") && !has(cli, "--target") && !has(cli, "--print"),
          "cli_equivalent of the scene at the print's exposure: --scene, the searches run again");
  }
  {
    // Its auto block's print_exposure: A, t and E, read back as written; the scene's g and b are the block's own.
    ParamSearchResult r;
    r.target_idx = 3;
    r.target_name = "Target 4";
    r.params = {1.0f, 1.25f, 1.1f, 1.0f};
    auto px = std::make_shared<PrintExposure>();
    px->a = 0.7;
    px->t = 3.8;
    px->e = 1.0f;
    r.print_exposure = px;
    static const int frame_half[4] = {0, 0, 100, 100};
    Sidecar sc;
    sc.is_bundle = true;
    sc.scene = true;
    sc.scene_at_print = true;
    sc.scene_print_id = "kodak_portra_endura";
    sc.bundle_target_idx = 3;
    sc.auto_res = &r;
    sc.auto_frame_half = frame_half;
    const nlohmann::ordered_json j = json_of(sc);
    const bool ok = j.is_object() && j.contains("auto") && j["auto"].is_object() &&
                    j["auto"].contains("print_exposure") && j["auto"]["print_exposure"].is_object();
    check(ok, "the auto block records print_exposure");
    if (ok) {
      const nlohmann::ordered_json& p = j["auto"]["print_exposure"];
      check(!p.contains("g") && !p.contains("b") && !p.contains("curves") && j["auto"]["g"].get<float>() == 1.25f &&
                j["auto"]["b"].get<float>() == 1.1f,
            "print_exposure: no gains or curves of the print, the block's g and b the scene's");
      PrintExposure back;
      std::string why;
      check(read_print_exposure(p, 7, back, why) && back.a == px->a && back.t == px->t && back.e == px->e,
            "print_exposure: read back as written (" + why + ")");
      // A record that holds a print's gains or curves is not reused.
      for (const char* key : {"g", "b", "curves"}) {
        nlohmann::ordered_json old = p;
        old[key] = std::string(key) == "curves" ? nlohmann::ordered_json::object() : nlohmann::ordered_json(1.2);
        why.clear();
        check(!read_print_exposure(old, 7, back, why) && !why.empty(),
              std::string("print_exposure with the print's ") + key + ": not reused, searched again");
      }
      nlohmann::ordered_json bad = p;
      bad.erase("e");
      check(!read_print_exposure(bad, 7, back, why), "print_exposure without E: not reused");
      bad = p;
      bad["t"] = 7.5;
      check(!read_print_exposure(bad, 7, back, why), "print_exposure with t past the brackets: not reused");
    }
  }
  {
    // A scene with a CLUT fit on a pinned search: its replay runs the search again, holding the given -E, gains and
    // --target (not the recorded values, which the search solved around them).
    static const ClutFitCells cells{};
    Sidecar sc;
    sc.is_bundle = true;
    sc.scene = true;
    sc.clut_fit_scene = true;
    sc.clut_fit_cells = &cells;
    sc.exposure_comp = 2.0f;
    sc.bundle_target_idx = 4;
    sc.pin_mask = PIN_E | PIN_G | PIN_B;
    sc.pin_values[0] = 1.5f;
    sc.pin_values[1] = 1.25f;
    sc.pin_values[2] = 0.75f;
    sc.pin_target = 2;
    std::vector<std::string> cli = cli_of(sc);
    check(has(cli, "--scene") && has(cli, "-E", "1.5") && has(cli, "--gain_g", "1.25") &&
              has(cli, "--gain_b", "0.75") && has(cli, "--target", "2") && !has(cli, "--target", "4") &&
              !has(cli, "--fit_curves"),
          "cli_equivalent of a pinned scene with a CLUT fit: the given -E, gains and --target, searched again");
    sc.pin_mask = PIN_E;
    sc.pin_target = -1;
    cli = cli_of(sc);
    check(has(cli, "-E", "1.5") && !has(cli, "--gain_g") && !has(cli, "--gain_b") && !has(cli, "--target"),
          "cli_equivalent of a scene with a CLUT fit and -E alone: -E alone");
  }
  {
    // The turn and the flips of a conversion without a frame (--rot_cw, --hflip, --vflip and no --roi): the replay
    // gives them by their own options, on a scene from its values, on a print and on a density file; with a frame
    // they are in --roi and nowhere else.
    Sidecar sc;
    sc.is_bundle = true;
    sc.scene = true;
    sc.rot_cw = 90;
    sc.hflip = true;
    std::vector<std::string> cli = cli_of(sc);
    check(has(cli, "--rot_cw", "90") && has(cli, "--hflip") && !has(cli, "--vflip") && !has(cli, "--roi"),
          "cli_equivalent of a scene without a frame: its turn and flip");
    Sidecar print;
    print.is_bundle = true;
    print.print_id = "kodak_portra_endura";
    print.print_value = "kodak_portra_endura";
    print.vflip = true;
    cli = cli_of(print);
    check(has(cli, "--vflip") && !has(cli, "--rot_cw") && !has(cli, "--hflip") && has(cli, "--print"),
          "cli_equivalent of a print without a frame: its flip");
    Sidecar density;
    density.is_bundle = true;
    density.density_json = "{}";
    density.rot_cw = 270;
    cli = cli_of(density);
    check(has(cli, "--rot_cw", "270") && !has(cli, "--hflip") && !has(cli, "--vflip"),
          "cli_equivalent of a density file without a frame: its turn");
    static const int roi[4] = {10, 20, 300, 200};
    sc.has_roi = true;
    sc.roi = roi;
    cli = cli_of(sc);
    check(has(cli, "--roi", "10") && !has(cli, "--rot_cw") && !has(cli, "--hflip"),
          "cli_equivalent with a frame: the turn and flips are --roi's");
    Sidecar plain;
    plain.is_bundle = true;
    plain.scene = true;
    cli = cli_of(plain);
    check(!has(cli, "--rot_cw") && !has(cli, "--hflip") && !has(cli, "--vflip"),
          "cli_equivalent without a frame, turn or flip: none given");
  }
  {
    // A scene replayed from its values with --skin and a skin head given by --dino: the skin entry alone, and the
    // backend its pass ran on.
    SkinRecord skin;
    skin.arg = "lightness=0.5";
    Sidecar sc;
    sc.is_bundle = true;
    sc.scene = true;
    sc.skin = &skin;
    sc.skin_head_file = "custom.bin";
    sc.dino_arg = "intent:adapter_dir,skin:custom.bin";
    sc.dino_backend_arg = "cpu";
    const std::vector<std::string> cli = cli_of(sc);
    check(has(cli, "-E") && has(cli, "--dino", "skin:custom.bin") && has(cli, "--dino_backend", "cpu") &&
              has(cli, "--skin", "lightness=0.5"),
          "cli_equivalent of a scene from its values with --skin: --dino skin:<file> and --dino_backend");
    sc.skin = nullptr;
    const std::vector<std::string> plain = cli_of(sc);
    check(!has(plain, "--dino") && !has(plain, "--dino_backend"),
          "cli_equivalent of a scene from its values without --skin: no --dino");
  }
  {
    Sidecar sc;
    sc.is_bundle = true;
    sc.print_id = "kodak_portra_endura";
    sc.print_value = "kodak_portra_endura";
    const std::vector<std::string> cli = cli_of(sc);
    check(has(cli, "--print", "kodak_portra_endura") && !has(cli, "--scene") && !has(cli, "-E"),
          "cli_equivalent of the default print: --print kodak_portra_endura, no --scene, no values");
  }

  // 9. The files the options name (inputs.option_files): the values options read as files, "--flag=value" too, and
  //    not the values of other options that a file in the folder happens to be named like.
  {
    const fs::path dir = fs::temp_directory_path() / ("print_default_test_files_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const fs::path was = fs::current_path();
    fs::current_path(dir);
    for (const char* f : {"0.2", "srgb", "portra400", "lightness=1", "flat.npz", "prof.icc", "out.icc", "head.bin"})
      std::ofstream(f) << f;
    std::vector<std::string> args = {"neg_process", "--tint", "0.2", "-P", "srgb", "--film_stock", "portra400",
                                     "--skin", "lightness=1", "--flat=flat.npz", "--film_profile=prof.icc",
                                     "--dino=skin:head.bin", "-o", "out.tif", "in.arw"};
    std::vector<char*> av;
    for (std::string& a : args) av.push_back(a.data());
    Sidecar sc;
    sc.argc = (int)av.size();
    sc.argv = av.data();
    sc.files = {"in.arw"};
    sc.output_path = "out.tif";
    std::vector<std::string> named;
    const nlohmann::ordered_json j = json_of(sc);
    if (j.is_object() && j.contains("inputs") && j["inputs"].contains("option_files"))
      for (const auto& f : j["inputs"]["option_files"]) named.push_back(f["arg"].get<std::string>());
    check(named == std::vector<std::string>({"head.bin", "prof.icc", "flat.npz"}),
          "option_files: --dino=, --film_profile= and --flat= files, in result_args' order, nothing else (got " +
              std::to_string(named.size()) + ")");
    args[4] = "out.icc";   // -P with a file: recorded; -P srgb above was not
    av.clear();
    for (std::string& a : args) av.push_back(a.data());
    sc.argv = av.data();
    named.clear();
    const nlohmann::ordered_json k = json_of(sc);
    if (k.is_object() && k.contains("inputs") && k["inputs"].contains("option_files"))
      for (const auto& f : k["inputs"]["option_files"]) named.push_back(f["arg"].get<std::string>());
    check(std::find(named.begin(), named.end(), "out.icc") != named.end(), "option_files: -P <file> is recorded");
    fs::current_path(was);
    fs::remove_all(dir);
  }

  // 11. -o names no file the run reads: not the input under any spelling, nor a file an option reads, nor a name whose
  //     sidecar (<output>.json) or CLF (<output>.clf) is one of them. Another name in the same folder is taken.
  {
    const fs::path dir = fs::temp_directory_path() / ("print_default_test_out_" + std::to_string(::getpid()));
    const fs::path was = fs::current_path();
    fs::create_directories(dir / "sub");
    fs::current_path(dir);
    for (const char* f : {"in.tif", "mask.tif", "scan.json", "scan.clf", "out.icc"}) std::ofstream(f) << "x";
    check(parse({"-P", "srgb"}, o, "in.tif") != 0, "-o in.tif, the input: refused");
    check(parse({"-P", "srgb"}, o, "./in.tif") != 0, "-o ./in.tif, the input by another spelling: refused");
    check(parse({"-P", "srgb"}, o, "sub/../in.tif") != 0, "-o sub/../in.tif, the input through a folder: refused");
    check(parse({"-P", "srgb"}, o, "in.tiff") == 0, "-o in.tiff, another name than the input's: taken");
    const std::initializer_list<const char*> mask = {"-P", "srgb", "--skin", "portra,mask_in=mask.tif"};
    check(parse(mask, o) == 0 && o.output == "out.tif" && parse(mask, o, "mask.tif") != 0,
          "-o mask.tif, the mask given back: refused");
    check(parse({"-P", "out.icc"}, o) == 0 && parse({"-P", "out.icc"}, o, "out.icc") != 0,
          "-o out.icc, the output profile: refused");
    check(parse({"-P", "srgb", "-p", "scan.json"}, o) == 0 && parse({"-P", "srgb", "-p", "scan.json"}, o, "scan") != 0,
          "-o scan with -p scan.json: its sidecar would replace the profile, refused");
    check(parse({"-P", "srgb", "-p", "scan.clf"}, o) == 0 && parse({"-P", "srgb", "-p", "scan.clf"}, o, "scan") != 0,
          "-o scan with a file read named scan.clf: its CLF would replace it, refused");
    check(parse({"-P", "srgb", "-p", "scan.json"}, o, "scan.tif") == 0, "-o scan.tif with -p scan.json: taken");
    fs::current_path(was);
    fs::remove_all(dir);
  }

  if (!g_fail) std::printf("print_default_test: all assertions passed.\n");
  return g_fail;
}
