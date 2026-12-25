# spektrafilm profiles

This directory holds unmodified datasheet print material profiles (`profiles/`) and colour negative film profiles
(`films/`) from [spektrafilm](https://github.com/andreavolpato/spektrafilm) and
[Negs](https://github.com/noahhaasis/negs), plus spektrafilm's Schott KG3 heat-filter table (`kg3.h`).

## Print material profiles (`profiles/`)

The first eight print profiles below are from [spektrafilm](https://github.com/andreavolpato/spektrafilm) by Andrea
Volpato, unmodified, from commit `3bb2c2d2801ff68b92019cf1dbcbb133d60832bc` (`src/spektrafilm/data/profiles/`). The
five profiles marked as from [Negs](https://github.com/noahhaasis/negs) are by Noah Haasis, unmodified, from commit
`8ec02cf1d61f1f392588f8812a0ac193a5141d72` (`data/profiles/`). `SHA256SUMS` has each file's hash.

`neg_process` builds them in. With `--print <material> -P srgb` on a profile set it computes from one of them a
print ICC and writes the print itself as a picture; for a density file written with `--print <material>` it computes
a CLF that renders the file as a print on that material (`print_clf.cc`, and "Print emulation" in
`DESIGN.md`). `--print` alone lists them.

| File | Print material |
|---|---|
| `profiles/kodak_portra_endura.json` | Kodak Professional Portra Endura (paper) |
| `profiles/kodak_supra_endura.json` | Kodak Professional Supra Endura (paper) |
| `profiles/kodak_ultra_endura.json` | Kodak Professional Ultra Endura (paper) |
| `profiles/kodak_endura_premier.json` | Kodak Professional Endura Premier (paper) |
| `profiles/kodak_ektacolor_edge.json` | Kodak Ektacolor Edge (paper) |
| `profiles/fujifilm_crystal_archive_typeii.json` | Fujifilm Crystal Archive Type II (paper) |
| `profiles/kodak_2383.json` | Kodak Vision 2383 (print film) |
| `profiles/kodak_2393.json` | Kodak Vision Premier 2393 (print film) |
| `profiles/agfa_print_cp30.json` | Agfa Print CP30 (print film, from `noahhaasis/negs`) |
| `profiles/fujifilm_eterna_cp_3513di.json` | Fujifilm Eterna-CP 3513DI (print film, from `noahhaasis/negs`) |
| `profiles/fujifilm_eterna_cp_3514di.json` | Fujifilm Eterna-CP 3514DI (print film, from `noahhaasis/negs`) |
| `profiles/fujifilm_eterna_cp_3521xd.json` | Fujifilm Eterna-CP 3521XD (print film, from `noahhaasis/negs`) |
| `profiles/fujifilm_eterna_cp_3523xd.json` | Fujifilm Eterna-CP 3523XD (print film, from `noahhaasis/negs`) |

The five profiles marked as from [Negs](https://github.com/noahhaasis/negs) (`data/profiles/` at commit
`8ec02cf1d61f1f392588f8812a0ac193a5141d72`) were prepared by Noah Haasis from the manufacturers' datasheets with
spektrafilm's profile-creation method (by Andrea Volpato) and released under CC BY-SA 4.0.

**Licence.** The profiles are under CC BY-SA 4.0 (`SPEKTRAFILM_LICENSE.txt`), not under negicc's licence. A CLF that
`neg_process` writes with one carries that notice for its two tables, the curve per layer and the colour cube, which
derive from this data (crediting both Noah Haasis / Negs and Andrea Volpato / spektrafilm for the five Negs profiles).
Its matrices are computed and are not under that licence, and neither are the pictures made through a CLF. The same
holds for a print ICC: those `neg_process` computes from these profiles, or from one given as a file, carry the notice
in their copyright tag for their table and input curves, which derive from this data; the pictures made through one are
not under that licence.

`NEGS_NOTICE.txt` records the source, authorship and CC BY-SA 4.0 terms for the five Negs print film profiles, shipped
in the release archive as `NOTICE.negs-profiles.txt` beside `LICENSE.spektrafilm`. `FILM_MODEL_NOTICE.txt` quotes the
source, licence and modification that each profile bundle's `film_model` block (its film stock's dye spectra and base,
from spektrafilm's film profiles) states, for the release archive, which carries it as `NOTICE.film-model.txt` beside
this licence as `LICENSE.spektrafilm`.

The profiles are models built from datasheets and have not been compared with real prints.

## Colour negative film profiles (`films/`)

Thirteen colour negative film profiles from [spektrafilm](https://github.com/andreavolpato/spektrafilm) by Andrea
Volpato, unmodified, from commit `3bb2c2d2801ff68b92019cf1dbcbb133d60832bc` (`src/spektrafilm/data/profiles/`),
under CC BY-SA 4.0 (`SPEKTRAFILM_LICENSE.txt`). `neg_process` builds them in for print emulation (`--film_stock <id>`
or `--film_stock <path.json>`, `--list_profiles` lists them); because they have no measured scene ICC brackets,
`--scene` requires a profiled bundle.

| File | Film stock |
|---|---|
| `films/fujifilm_c200.json` | Fujifilm C200 |
| `films/fujifilm_pro_400h.json` | Fujifilm Pro 400H |
| `films/fujifilm_xtra_400.json` | Fujifilm X-Tra 400 |
| `films/kodak_gold_200.json` | Kodak Gold 200 |
| `films/kodak_portra_800.json` | Kodak Portra 800 |
| `films/kodak_portra_800_push1.json` | Kodak Portra 800 (Push 1) |
| `films/kodak_portra_800_push2.json` | Kodak Portra 800 (Push 2) |
| `films/kodak_ultramax_400.json` | Kodak Ultramax 400 |
| `films/kodak_verita_200d.json` | Kodak Verita 200D |
| `films/kodak_vision3_50d.json` | Kodak Vision3 50D |
| `films/kodak_vision3_200t.json` | Kodak Vision3 200T |
| `films/kodak_vision3_250d.json` | Kodak Vision3 250D |
| `films/kodak_vision3_500t.json` | Kodak Vision3 500T |

`kg3.h` is spektrafilm's Schott KG3 heat filter transmission
(`src/spektrafilm/data/filters/heat_absorbing/schott/KG3.csv` at the same commit, row for row, under spektrafilm's
GPL-3.0), the filter of the TH-KG3 printer lamp the profiles name; `print_material.cc` reads it as spektrafilm does.
The header says how it was exported.

To add a print material, copy its spektrafilm profile into `profiles/`, add its hash to `SHA256SUMS`, and rebuild.
To add a datasheet colour negative film stock, copy its spektrafilm profile into `films/`, add its hash to
`SHA256SUMS`, and rebuild.
