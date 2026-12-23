# PNW data and pretraining sets

These scripts prepare the US Pacific Northwest (PNW-ML) data for transfer to
Central Asia. Run the commands below from the repository root.

| Script | Purpose |
|---|---|
| `analyze_pnw_metadata.py` | Inspect the original PNW metadata and plot its distributions |
| `compare_pnw_asia.py` | Compare PNW with the Asia Phase 1 catalog and station availability |
| `pnw_pretrain_analysis.py` | Select candidate pretraining sets A–E |
| `extract_pnw_subset.py` | Extract set A with membership flags for B–E |

The saved candidate tables describe the following selection:

| Set | Selection | Traces | Earthquakes | Explosions |
|---|---|---:|---:|---:|
| A | All quality traces, at most 3 per event | 64,949 | 57,121 | 7,828 |
| B | A with at most 5 earthquake events per swarm/sequence | 59,240 | 51,412 | 7,828 |
| C | Diverse earthquake selection with a 1.5× explosion-event target | 22,549 | 14,721 | 7,828 |
| D | Diverse earthquake selection with a 1× explosion-event target | 17,527 | 9,699 | 7,828 |
| E | Independently repeat the diverse selection within A's BH/HH pool | 11,019 | 7,005 | 4,014 |

All sets are subsets of A. E uses the same selection policy as C within a
different pool; **E is not necessarily a subset of C**. Comparing C with E
changes both the available channels and the selected event population, so it
does not isolate the effect of channel type alone. The ratios above target
event counts, rather than the final trace counts.

The extracted dataset has 3 components in ZNE order, 4,500 samples per trace
(90 seconds at 50 Hz), and the P arrival at sample 750. Each metadata row keeps
the original source trace name and the `set_A` through `set_E` flags.

## Reproduce the selection and extraction

Selection needs the original `comcat_metadata.csv`. Extraction also needs the
original `comcat_waveforms.hdf5` (about 62.7 GB). Neither source file is included
in this repository. The shared, finished `pnw_pretrain` dataset can be used for
training without repeating extraction.

```sh
python pnw/pnw_pretrain_analysis.py --csv /path/to/comcat_metadata.csv --out pnw/pretrain_out
python pnw/extract_pnw_subset.py --metadata /path/to/comcat_metadata.csv --waveforms /path/to/comcat_waveforms.hdf5 --sets pnw/pretrain_out --out data/pnw/pnw_pretrain
```

The first command also creates the `candidate_*.csv` trace lists used by the
second command. For a smoke test, use a separate output directory:

```sh
python pnw/extract_pnw_subset.py --metadata /path/to/comcat_metadata.csv --waveforms /path/to/comcat_waveforms.hdf5 --sets pnw/pretrain_out --limit 100 --out data/pnw/pnw_smoke
```

A limited run does not verify the full dataset. Keep the original source
waveform file after a limited run. Existing output files are protected by
default. To deliberately rebuild an output directory, add `--overwrite` to
the extraction command; this replaces its existing dataset files. Input files
cannot be overwritten, even with `--overwrite`.

`compare_pnw_asia.py` additionally needs the original Phase 1
`usable_events_<year>.csv`, `stations.csv`, and `stations_channels.csv` files.
The saved comparison tables are in `compat_out/`; the saved selection tables
are in `pretrain_out/`.
