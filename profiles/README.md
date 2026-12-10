# Film Profiles

Each directory is a profile set (a bundle) for one film stock, camera and scanning light: one ICC profile per
calibration bracket (`Target_<n>.icc`) and a `bundle.json`. Its README says how it was built. The profile sets are
built into `neg_process`, which picks one with `--film_stock` and `--light_source` (`--list_profiles` lists them).

The `film_model` block of each `bundle.json` holds the film's dye spectra from [spektrafilm](https://github.com/andreavolpato/spektrafilm) (Andrea Volpato), under CC BY-SA 4.0, modified for negicc: dye spectra and base resampled to 1 nm, gaps held at the nearest measured value; the other fields of the profile left out. That licence covers the block only, not the rest of the bundle or its `Target_<n>.icc`.
