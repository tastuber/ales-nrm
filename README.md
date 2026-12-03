# ales-nrm

<!-- docs-intro-start -->

Data reduction pipeline for LMIRCam/ALES non-redundant aperture masking
(NRM) observations at the Large Binocular Telescope Interferometer (LBTI).

## Prerequisites

Currently, the pipeline requires reduced image cubes from the ALES
[`nales`](https://github.com/jordan-stone/nales) pipeline,
thus fits files with the three dimensions spatial × spatial ×
wavelength.

<!-- docs-intro-end -->

## Installation

<!-- docs-install-start -->

I strongly recommend to execute the following steps in a virtual environment.
The SAMpy and development installs below use dependency groups (`--group`),
which require pip ≥ 25.1 (to upgrade, run:
`python -m pip install --upgrade pip`).\
Execute in console:

```
git clone https://github.com/tastuber/ales-nrm.git
cd ales-nrm
```

### User installation
```
pip install .
```

### SAMpy (required for observable extraction)

Extracting observables requires [SAMpy](https://github.com/jordan-stone/SAMpy).
It is installed from GitHub at a tested commit. This requires `git`.
```
pip install . --group sampy
```
Without SAMpy, all other functionality works.

### Development installation
```
pip install -e . --group dev --group sampy
```
Omit `--group sampy` to develop without SAMpy, and deselect the
SAMpy tests with `pytest -m "not sampy"`.

<!-- docs-install-end -->

## Documentation

Find the API documentation
[here](https://ales-nrm.readthedocs.io/en/latest/index.html).

## Status

<!-- docs-citation-start -->

The project is in early development. If you would like to get involved, please contact [the owner](mailto:tstuber@arizona.edu).

## Citation

If you use this package in your research, please cite the SPIE proceedings paper of [Stuber et al. 2026](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/14148/141480E/Spectrally-dispersed-non-redundant-aperture-masking-interferometry-in-the-thermal/10.1117/12.3103092.full).

<!-- docs-citation-end -->

## Further reading

- ALES: [Skemer et al. 2018](https://ui.adsabs.harvard.edu/abs/2018SPIE10702E..0CS/abstract), [Stone et al. 2022](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/12184/2630308/On-sky-performance-and-results-of-the-recently-upgraded-ALES/10.1117/12.2630308.full)
- LMIRCam: [Leisenring et al. 2012](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/8446/1/On-sky-operations-and-performance-of-LMIRcam-at-the-Large/10.1117/12.924814.full)
- LBTI: [Ertel et al. 2020](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/11446/2561849/Overview-and-prospects-of-the-LBTI-beyond-the-completed-HOSTS/10.1117/12.2561849.full), [Ertel et al. 2023](https://hal.science/AO4ELT7/hal-04419775)
