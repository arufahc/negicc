# SP-3000 looks

These files mimic the SP-3000 look: `sp3000_nega_standard.bin` ("SP-3000 Nega Standard look") and
`sp3000_nega_soft.bin` ("SP-3000 Nega Soft look"). They are generated outside this repository, resampled onto
negicc's grids, and `sp3000_emulation.cc` reads them. Each file stands alone: 2,735,716 bytes, a 160-byte header and
then seven arrays of `uint16`. Every number is little-endian.

| offset | type | field |
| ---: | :--- | :--- |
| 0 | `char[8]` | magic `NGSP3KLK` |
| 8 | `uint32` | format version, 1 |
| 12 | `uint32` | header size, 160: the offset of the first array |
| 16 | `float64` | `tone_hi`, 991 |
| 24 | `float64` | `code_hi`, 1020 |
| 32 | `float64` | `density_lo`: the printing density of curve row 0 |
| 40 | `float64` | `density_hi`: the density of the last row |
| 48 | `uint32` | `table_n`, 45 |
| 52 | `uint32` | `piece_n`, 45 |
| 56 | `uint32` | `curve_rows`, 256 |
| 60 | `uint32[4]` | scale denominators: curves 65535, plain 32768, tones and codes 64, sRGB 256 |
| 76 | `char[32]` | id, NUL-padded |
| 108 | `char[48]` | name, NUL-padded |
| 156 | 4 bytes | zero |

A stored number `v` means `v / denominator`. Each 3D table has `n` nodes a side, with red the slowest index and the
channel the fastest: element `3 * ((r * n + g) * n + b) + c`.

| offset | array | numbers | values |
| ---: | :--- | :--- | :--- |
| 160 | curves | `curve_rows x 3` | coordinate |
| 1,696 | plain | `table_n^3 x 3` | XYZ |
| 548,446 | node tones | `table_n x 3` | tone |
| 548,716 | colour | `piece_n^3 x 3` | output code |
| 1,095,466 | vivid start | `piece_n^3 x 3` | output code |
| 1,642,216 | vivid target | `piece_n^3 x 3` | output code |
| 2,188,966 | output | `piece_n^3 x 3` | sRGB code |

- **curves**: per channel, printing density to the plain table's coordinate (0 to 1). The rows are evenly spaced from
  `density_lo` to `density_hi`.
- **plain**: XYZ (D50) at each node. This is the look at zero settings, and negicc prints through it as it is.
- **node tones**: the tone `T` at each of the `table_n` coordinates, per channel.
- **colour**: tone to output code, on a grid uniform in `T` from 0 to `tone_hi`.
- **vivid start** and **vivid target**: the same grid, between which `vividness` blends the colour table.
- **output**: output code to sRGB code (0 to 255), on a grid uniform from 0 to `code_hi`. It is the same in both files.

With settings, negicc rebuilds the plain table from the node tones, `saturation`, the colour, vividness and output
tables (see the comment at `build_look` in `sp3000_emulation.cc`).

**Example.** The plain table's XYZ at node (r, g, b) = (22, 22, 22) of `sp3000_nega_standard.bin` starts at byte
1,696 + 6 * ((22 * 45 + 22) * 45 + 22) = 275,068. The three `uint16` there are (6122, 6337, 4974), so XYZ =
(6122, 6337, 4974) / 32768 = (0.1868, 0.1934, 0.1518).
