// negicc #513 item 2: apply_print_settings, which negicc.h declares for any caller, reads a setting's value by the same
// rule as split_print_value (a finite number written out in full, not hexadecimal, without leading space) and refuses
// any other text, leaving the material unchanged. Before, it converted the text with an unchecked strtod: "abc" and ""
// gave 0, "0.05abc" 0.05 and "0x1p-5" 0.03125, all taken. -0 is taken as 0 and recorded as 0 (not "-0").
#include "negicc.h"

#include <cmath>
#include <cstdio>

using namespace negicc;

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

int main() {
  int fail = 0;
  std::string err;
  PrintMaterial base;
  if (!load_print_material(PrintChoice{"kodak_2383", {}}, ProfileBundle(), base, err)) {
    std::printf("FAIL kodak_2383 does not load: %s\n", err.c_str());
    return 1;
  }
  for (const char* text : {"abc", "", "0.05abc", "0x1p-5", "0X1P-5", " 0.05", "inf", "nan", "1e999"}) {
    PrintMaterial m = base;
    err.clear();
    const bool taken = apply_print_settings(PrintChoice{"kodak_2383", {{"pre_flash", text}}}, m, err);
    if (taken || err.find("is not a number") == std::string::npos || m.settings != base.settings) {
      std::printf("FAIL pre_flash=\"%s\": taken %d, settings %g, err \"%s\"\n", text, taken,
                  m.settings.empty() ? NAN : m.settings[0], err.c_str());
      fail = 1;
    }
    PrintChoice c;
    if (split_print_value(std::string("kodak_2383,pre_flash=") + text, c, err) && *text) {
      std::printf("FAIL split_print_value takes pre_flash=\"%s\"\n", text);
      fail = 1;
    }
  }
  PrintMaterial m = base;
  err.clear();
  if (!apply_print_settings(PrintChoice{"kodak_2383", {{"pre_flash", "0.05"}}}, m, err) || m.settings.size() != 1 ||
      m.settings[0] != 0.05) {
    std::printf("FAIL pre_flash=0.05 not taken as 0.05: %s\n", err.c_str());
    fail = 1;
  }
  m = base;
  err.clear();
  if (!apply_print_settings(PrintChoice{"kodak_2383", {{"pre_flash", "-0.0"}}}, m, err) || m.settings.size() != 1 ||
      std::signbit(m.settings[0]) || print_settings_record(m) != "{\"pre_flash\": 0}") {
    std::printf("FAIL pre_flash=-0.0 not taken as 0: %s, record %s\n", err.c_str(), print_settings_record(m).c_str());
    fail = 1;
  }
  if (!fail) std::printf("print_settings_test: all assertions passed.\n");
  return fail;
}
