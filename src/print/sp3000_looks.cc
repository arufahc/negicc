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

// The print materials that mimic the SP-3000 look: the Nega Standard and Nega Soft looks, built into negicc's library,
// and their kind of print material (sp3000_print_kind), with the settings saturation, vividness and pre_flash
// (DESIGN.md section 6). Their data, one file per look in profiles/sp3000_looks/ (its README.md says how to read one),
// is resampled onto negicc's grids, generated outside this repository and embedded by the build with the print
// materials' data (the Makefile's PRINT_EMBED_FILES, print_data_files); this file reads it (looks).

#include "print/print_material.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common.h"
#include "convert/color_chain.h"
#include "profiles/embedded_data.h"

namespace negicc {

namespace {

// ---- The settings' rules --------------------------------------------------------------------------------------------
//
// saturation k: a 3x3 S on the tone T, between the tone curves and the colour table: 1 + 0.04 k on the diagonal and
// -0.02 k off it, so each row sums to 1 and a grey stays grey; at k = -9, 1/3 everywhere (every channel the mean of
// the three: no colour is left). vividness v: the colour table is replaced by a blend of two stored tables, start V0
// and target V1, with weight 0.05 v (v >= 0) or 0.025 v (v < 0); at v = 0 the colour table itself is used.
constexpr double kSaturationDiagonal = 0.04;   // per step of saturation, on the diagonal
constexpr double kSaturationOff = -0.02;       // per step of saturation, off the diagonal
constexpr int kSaturationNoColour = -9;        // the step whose matrix is 1/3 everywhere
constexpr double kVividnessUp = 0.05;          // the blend's weight per step of vividness at or above 0
constexpr double kVividnessDown = 0.025;       // and below 0
// The clamps of the look's stages: the tone after S, the blended output code, the output code read by the output
// stage, and the sRGB code.
constexpr double kToneClamp = 1023.0, kCodeClamp = 1020.0, kOutputCodeClamp = 1023.0, kSrgbClamp = 255.0;

void saturation_matrix(int k, double s[9]) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      s[r * 3 + c] = k == kSaturationNoColour ? 1.0 / 3.0 : r == c ? 1.0 + kSaturationDiagonal * k : kSaturationOff * k;
}

double vividness_weight(int v) { return v >= 0 ? kVividnessUp * v : kVividnessDown * v; }

// A 3D piece (n^3 nodes of 3 numbers, red the slowest) on a grid uniform over [0, hi] in each axis, looked up at x
// (held to the grid) by tetrahedral interpolation, as table_to_xyz looks up a table material's table. node(i) gives
// the three numbers of node i.
template <typename Node>
void piece_lookup(int n, double hi, const double x[3], const Node& node, double out[3]) {
  int i0[3];
  double f[3];
  for (int c = 0; c < 3; ++c) {
    const double q = std::min(std::max(x[c], 0.0), hi) / hi * (n - 1);
    i0[c] = std::min((int)q, n - 2);
    f[c] = q - i0[c];
  }
  auto at = [&](int dr, int dg, int db) {
    return ((size_t)(i0[0] + dr) * n + (size_t)(i0[1] + dg)) * n + (size_t)(i0[2] + db);
  };
  const double fr = f[0], fg = f[1], fb = f[2];
  size_t p1, p2;
  double w0, w1, w2, w3;
  if (fr > fg) {
    if (fg > fb) p1 = at(1, 0, 0), p2 = at(1, 1, 0), w0 = 1 - fr, w1 = fr - fg, w2 = fg - fb, w3 = fb;
    else if (fr > fb) p1 = at(1, 0, 0), p2 = at(1, 0, 1), w0 = 1 - fr, w1 = fr - fb, w2 = fb - fg, w3 = fg;
    else p1 = at(0, 0, 1), p2 = at(1, 0, 1), w0 = 1 - fb, w1 = fb - fr, w2 = fr - fg, w3 = fg;
  } else {
    if (fb > fg) p1 = at(0, 0, 1), p2 = at(0, 1, 1), w0 = 1 - fb, w1 = fb - fg, w2 = fg - fr, w3 = fr;
    else if (fb > fr) p1 = at(0, 1, 0), p2 = at(0, 1, 1), w0 = 1 - fg, w1 = fg - fb, w2 = fb - fr, w3 = fr;
    else p1 = at(0, 1, 0), p2 = at(1, 1, 0), w0 = 1 - fg, w1 = fg - fr, w2 = fr - fb, w3 = fb;
  }
  double v0[3], v1[3], v2[3], v3[3];
  node(at(0, 0, 0), v0);
  node(p1, v1);
  node(p2, v2);
  node(at(1, 1, 1), v3);
  for (int c = 0; c < 3; ++c) out[c] = w0 * v0[c] + w1 * v1[c] + w2 * v2[c] + w3 * v3[c];
}

// ---- The looks' data: profiles/sp3000_looks/<id>.bin, one file per look --------------------------------------------
//
// Little-endian throughout. A 160-byte header: the magic "NGSP3KLK", u32 version 1, u32 header size 160, f64 tone_hi,
// code_hi, density_lo and density_hi, u32 table_n, piece_n and curve rows, u32 scale denominators (curves, plain table,
// codes, sRGB), the look's id (32 bytes) and name (48 bytes), NUL-padded, and 4 zero bytes. Then u16 arrays, a stored v
// meaning v / its denominator: the look's curves, plain table, node tones, colour table, vividness start and target,
// and the output stage (the same in every file). Every 3D array is n^3 nodes of 3 numbers, element
// 3 ((r n + g) n + b) + c; the curves are [row][channel], the node tones [node][channel].
const char* const kSp3000Dir = "profiles/sp3000_looks/";
const char* const kSp3000Ids[] = {"sp3000_nega_standard", "sp3000_nega_soft"};   // the files, in --print's order
constexpr char kSp3000Magic[8] = {'N', 'G', 'S', 'P', '3', 'K', 'L', 'K'};
constexpr uint32_t kSp3000Version = 1, kSp3000HeaderSize = 160;
constexpr int kSp3000TableN = 45;          // the plain table (on the curves' coordinates) and the node tones
constexpr int kSp3000PieceN = 45;          // the colour table, the vividness start and target, the output stage
constexpr int kSp3000CurveRows = 256;      // the curves: rows uniform in printing density, density_lo to density_hi
constexpr double kSp3000ToneHi = 991.0;    // the colour grids are uniform in T over [0, kSp3000ToneHi]
constexpr double kSp3000CodeHi = 1020.0;   // the output stage is uniform in output code over [0, kSp3000CodeHi]
constexpr uint32_t kSp3000Denominators[4] = {65535, 32768, 64, 256};   // curves, plain table, codes, sRGB
constexpr double kSp3000CurveScale = 1.0 / 65535, kSp3000TableScale = 1.0 / 32768;
constexpr double kSp3000CodeScale = 1.0 / 64, kSp3000SrgbScale = 1.0 / 256;

// One look as read: every piece as its stored 2-byte numbers, each times its scale; the output stage is shared.
struct Look {
  std::string id, name;
  double density_lo = 0.0, density_hi = 0.0;   // the curves' printing density axis: kSp3000CurveRows uniform rows
  std::vector<uint16_t> curves, plain, node_tones, colour, vivid_start, vivid_target, output;
};

// A look's file (PrintKind::built_in_file).
std::string look_file(const std::string& id) { return kSp3000Dir + id + ".bin"; }

// The look id from its embedded file, profiles/sp3000_looks/<id>.bin. False, with why in err, when the file is missing
// or its header, its sizes, its id or its length are not the ones above.
bool read_look(const std::string& id, Look& out, std::string& err) {
  const std::string path = look_file(id);
  const EmbeddedFile* f = nullptr;
  const std::vector<EmbeddedFile> files = print_data_files();
  for (const EmbeddedFile& e : files)
    if (path == e.name) f = &e;
  if (!f) return err = path + " is not built in", false;
  const unsigned char* p = (const unsigned char*)f->data;
  const size_t size = (size_t)f->size;
  auto u32 = [p](size_t at) {
    return (uint32_t)p[at] | (uint32_t)p[at + 1] << 8 | (uint32_t)p[at + 2] << 16 | (uint32_t)p[at + 3] << 24;
  };
  auto f64 = [p](size_t at) {
    uint64_t bits = 0;
    for (int i = 7; i >= 0; --i) bits = bits << 8 | p[at + i];
    double v;
    std::memcpy(&v, &bits, 8);
    return v;
  };
  size_t at = kSp3000HeaderSize;
  auto next = [p, &at](size_t n) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (uint16_t)(p[at + 2 * i] | p[at + 2 * i + 1] << 8);
    at += 2 * n;
    return v;
  };
  const size_t n3 = (size_t)3 * kSp3000PieceN * kSp3000PieceN * kSp3000PieceN;
  const size_t t3 = (size_t)3 * kSp3000TableN * kSp3000TableN * kSp3000TableN;
  const size_t total =
      kSp3000HeaderSize + 2 * (n3 + (size_t)3 * kSp3000CurveRows + t3 + (size_t)3 * kSp3000TableN + 3 * n3);
  if (size < kSp3000HeaderSize || std::memcmp(p, kSp3000Magic, 8) != 0)
    return err = path + " does not begin with the magic NGSP3KLK", false;
  if (u32(8) != kSp3000Version)
    return err = path + " is version " + std::to_string(u32(8)) + "; this negicc reads version 1", false;
  bool sizes = u32(12) == kSp3000HeaderSize && f64(16) == kSp3000ToneHi && f64(24) == kSp3000CodeHi &&
               u32(48) == (uint32_t)kSp3000TableN && u32(52) == (uint32_t)kSp3000PieceN &&
               u32(56) == (uint32_t)kSp3000CurveRows;
  for (int k = 0; k < 4; ++k) sizes = sizes && u32(60 + 4 * k) == kSp3000Denominators[k];
  if (!sizes) {
    return err = path + " has a header size, range, grid, curve rows or scale other than this negicc's (160; 991, "
                 "1020; 45, 45, 256; 65535, 32768, 64, 256)", false;
  }
  if (size != total)
    return err = path + " is " + std::to_string(size) + " bytes, not the " + std::to_string(total) + " expected", false;
  Look l;
  l.id.assign((const char*)p + 76, strnlen((const char*)p + 76, 32));
  l.name.assign((const char*)p + 108, strnlen((const char*)p + 108, 48));
  l.density_lo = f64(32);
  l.density_hi = f64(40);
  if (l.id != id) return err = path + " holds the look \"" + control_escaped(l.id) + "\", not its file's name", false;
  if (l.name.empty() || !(l.density_hi > l.density_lo))
    return err = path + " has no name or no rising density axis", false;
  l.curves = next((size_t)3 * kSp3000CurveRows);
  l.plain = next(t3);
  l.node_tones = next((size_t)3 * kSp3000TableN);
  l.colour = next(n3);
  l.vivid_start = next(n3);
  l.vivid_target = next(n3);
  l.output = next(n3);
  out = std::move(l);
  return true;
}

// The looks, read once, on first use; a file that cannot be read is left out, with a warning (as a built-in print
// profile that cannot be read is left out).
const std::vector<Look>& looks() {
  static const std::vector<Look> all = [] {
    std::vector<Look> v;
    for (const char* id : kSp3000Ids) {
      Look l;
      std::string err;
      if (read_look(id, l, err)) v.push_back(std::move(l));
      else log_warn("The look %s cannot be read: %s\n", id, err.c_str());
    }
    return v;
  }();
  return all;
}

const Look* look_data(const std::string& id) {
  for (const Look& l : looks())
    if (id == l.id) return &l;
  return nullptr;
}

// The look at tone T (each channel's T, before saturation) through S and a colour table (node(i): its output codes
// at node i), as XYZ D50.
template <typename Node>
void look_xyz(const Look& d, const double s[9], const double t[3], const Node& colour, double xyz[3]) {
  double ts[3], code[3], srgb[3];
  for (int r = 0; r < 3; ++r)
    ts[r] = std::min(std::max(s[r * 3] * t[0] + s[r * 3 + 1] * t[1] + s[r * 3 + 2] * t[2], 0.0), kToneClamp);
  piece_lookup(kSp3000PieceN, kSp3000ToneHi, ts, colour, code);
  for (double& v : code) v = std::min(std::max(v, 0.0), kOutputCodeClamp);
  auto output = [&](size_t i, double v[3]) {
    for (int c = 0; c < 3; ++c) v[c] = d.output[3 * i + c] * kSp3000SrgbScale;
  };
  piece_lookup(kSp3000PieceN, kSp3000CodeHi, code, output, srgb);
  double lin[3];
  for (int c = 0; c < 3; ++c) lin[c] = negicc::srgb_decode(std::min(std::max(srgb[c], 0.0), kSrgbClamp) / 255.0);
  negicc::linear_srgb_to_pcs(lin, xyz);
}

// The look's table at its settings (sp3000_print_kind's build). At saturation 0 and vividness 0 the table is the plain
// table as loaded, and nothing is computed. Otherwise each node is the plain table plus the change the settings make
// there, max(plain + adj - base, 0), with base the look at zero settings and adj the look at its settings, both from
// the stored pieces at the node's tones: the pieces' own sampling error largely cancels in adj - base. When every row
// of S is the same (saturation -9), the node is adj alone: S t is then grey, far from a coloured node's t, so the
// sampling error in plain - base no longer cancels and would bring back a colour that depends on the node's balance;
// adj alone depends on the mean tone only, which is what holding g and b at 1 needs.
void build_look(PrintMaterial& m) {
  const Look* d = look_data(m.id);
  if (!d || m.settings.size() != 3) return;
  const int k = (int)m.settings[0], v = (int)m.settings[1];
  double s[9];
  saturation_matrix(k, s);
  // The gains g and b act on the layers before S. When every row of S is the same, S gives one tone in all three
  // channels whatever the layers' balance, so g and b change no colour, only lightness, which A sets: the print's
  // search holds them at 1. Of every setting only saturation -9 does this: the rule's rows are equal only where
  // 1 + 0.04 k = -0.02 k (k = -50/3, outside -9 to 9), and vividness acts after S.
  m.gains_held = std::equal(s, s + 3, s + 3) && std::equal(s, s + 3, s + 6);
  if (k == 0 && v == 0) return;
  const double w = vividness_weight(v);
  const double identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  auto colour = [d](size_t i, double out[3]) {
    for (int c = 0; c < 3; ++c) out[c] = d->colour[3 * i + c] * kSp3000CodeScale;
  };
  auto blended = [d, w, v, &colour](size_t i, double out[3]) {
    if (v == 0) return colour(i, out);
    for (int c = 0; c < 3; ++c) {
      const double v0 = d->vivid_start[3 * i + c] * kSp3000CodeScale;
      const double v1 = d->vivid_target[3 * i + c] * kSp3000CodeScale;
      out[c] = std::min(std::max(v0 + w * (v1 - v0), 0.0), kCodeClamp);
    }
  };
  const int n = kSp3000TableN;
  // Each node is written by one iteration and reads only the look's data: no two threads touch the same element.
  // Measured (AGENTS.md, threads) at 1 to 32 threads, it takes the program's thread count.
#pragma omp parallel for collapse(2) schedule(static)
  for (int r = 0; r < n; ++r) {
    for (int g = 0; g < n; ++g) {
      for (int b = 0; b < n; ++b) {
        const double t[3] = {d->node_tones[3 * r] * kSp3000CodeScale, d->node_tones[3 * g + 1] * kSp3000CodeScale,
                             d->node_tones[3 * b + 2] * kSp3000CodeScale};
        double adj[3], base[3];
        look_xyz(*d, s, t, blended, adj);
        const size_t at = 3 * (((size_t)r * n + g) * n + b);
        if (m.gains_held) {
          for (int c = 0; c < 3; ++c) m.table[at + c] = adj[c];
          continue;
        }
        look_xyz(*d, identity, t, colour, base);
        for (int c = 0; c < 3; ++c)
          m.table[at + c] = std::max(d->plain[at + c] * kSp3000TableScale + adj[c] - base[c], 0.0);
      }
    }
  }
}

// A look as a table material: its curves (printing density pd to the table's coordinate) as a curve per layer on
// log exposure 0.70 - pd (ascending, aim 0), its plain table, its white the PCS's (the table is media-relative to its
// lightest node by the print ICC), viewed under D50; its print matrices for the bundle's film (table_print_matrices).
PrintMaterial look_material(const Look& d, const ProfileBundle& bundle) {
  PrintMaterial m;
  m.id = d.id;
  m.name = d.name;
  m.viewing_illuminant = "D50";
  m.kind = &sp3000_print_kind();
  const int rows = kSp3000CurveRows;
  const double step = (d.density_hi - d.density_lo) / (rows - 1);
  m.log_exposure.resize(rows);
  for (int c = 0; c < 3; ++c) m.curves[c].resize(rows);
  for (int i = 0; i < rows; ++i) {
    const int row = rows - 1 - i;   // the densest row first: log exposure ascending
    m.log_exposure[i] = m.grey_density - (row == rows - 1 ? d.density_hi : d.density_lo + row * step);
    for (int c = 0; c < 3; ++c) m.curves[c][i] = d.curves[3 * row + c] * kSp3000CurveScale;
  }
  m.table_n = kSp3000TableN;
  m.table.resize((size_t)3 * kSp3000TableN * kSp3000TableN * kSp3000TableN);
  for (size_t i = 0; i < m.table.size(); ++i) m.table[i] = d.plain[i] * kSp3000TableScale;
  for (int c = 0; c < 3; ++c) m.white[c] = negicc::kPcsWhite[c];
  viewing_to_srgb(m.white, m.to_srgb);
  table_print_matrices(bundle, m);
  return m;
}

std::vector<PrintMaterial> builtin_looks(const ProfileBundle* bundle, const std::string& id) {
  static const ProfileBundle no_bundle;
  std::vector<PrintMaterial> out;
  // An id that is no look's reads no look's file.
  if (!id.empty() && std::find(std::begin(kSp3000Ids), std::end(kSp3000Ids), id) == std::end(kSp3000Ids)) return out;
  for (const Look& l : looks())
    if (id.empty() || l.id == id) out.push_back(look_material(l, bundle ? *bundle : no_bundle));
  return out;
}

// The CLF's description of a look's tables, naming each setting that is not its default.
std::string look_clf_tables(const PrintMaterial& m) {
  std::string s = "The 1D and 3D tables are those of the print material " + m.name +
                  " built into neg_process, which mimics the SP-3000 look";
  std::string given;
  const std::vector<PrintKey>& keys = m.kind->keys;
  for (size_t k = 0; k < keys.size() && k < m.settings.size(); ++k) {
    if (m.settings[k] == keys[k].fallback) continue;
    char buf[64];
    snprintf(buf, sizeof buf, keys[k].whole ? "%s %.0f" : "%s %g", keys[k].name, m.settings[k]);
    given += (given.empty() ? "" : " and ") + std::string(buf);
  }
  return s + (given.empty() ? "." : ", at " + given + ".");
}

}  // namespace

const PrintKind& sp3000_print_kind() {
  static const PrintKind kind{
      "built-in SP-3000 look (sp3000_nega_standard, sp3000_nega_soft)",
      {{"saturation", true, -9, 9, 0,
        "the colour's strength, a 3x3 on the look's tone with 1 + 0.04 k on its diagonal and -0.02 k off it; -9 leaves "
        "no colour, and the print's search then holds g and b at 1",
        nullptr},
       {"vividness", true, -50, 50, 0,
        "the look's colour table blended towards a more vivid one, 5 % of the way per step up and 2.5 % away from it "
        "per step down",
        nullptr},
       {"pre_flash", false, 0.0, kMaxPrintPreflash, 0.0,
        "a uniform exposure before the picture, as a fraction of the exposure that prints its 18 % grey: it softens "
        "the highlights and lowers the white a little, and the print's search measures its A with the flash in",
        apply_print_preflash}},
      builtin_looks,
      look_file,
      build_look,
      "built in",
      "Print material built into negicc; it mimics the SP-3000 look.",
      look_clf_tables};
  return kind;
}

}  // namespace negicc
