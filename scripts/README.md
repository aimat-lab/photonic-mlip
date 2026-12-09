# Numbers and figures of the paper

`numbers/make_numbers.py` extracts every number quoted in the paper and its Supplementary Information from the data and
writes `numbers.json` (value, printed text and source of each number), `numbers.tex` (one `\defval` per number) and
`SOURCES.md`. The figure scripts in `figures/` read the same data and `numbers.json`.

```bash
export PHOTOMLIP_DATA=/path/to/paper_bundle   # unpacked paper_bundle of the Zenodo record
export PHOTOMLIP_OUT=/path/to/output
cd numbers && ../../photomlip/.venv/bin/python make_numbers.py
cd ../figures && for f in fig*.py; do ../../photomlip/.venv/bin/python "$f"; done
```

`fig6.py` also draws Supplementary Fig. 6. `figures/prep_hist.py` computed the distance histograms of Figs. 2 and 4
(`paper/figures/data/` in the bundle) from the trajectories of the `md_reference` and `md_photonic` parts.
