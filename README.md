# Scientific Data Analysis Tools

Python and Jupyter notebooks for processing, visualizing, and analyzing experimental data from spectroscopy, surface science, and microscopy measurements.

The repository organizes analysis workflows by experimental technique. Each directory contains the notebooks and supporting code for that technique. Individual tools may have different input formats, dependencies, and analysis options.

## Analysis programs

| Directory | Technique | Typical analysis applications |
|---|---|---|
| `Circular Dichroism (CD) Spectroscopy/` | Circular dichroism (CD) | Inspect and analyze CD spectra. |
| `Fluorescence Spectroscopy/` | Fluorescence spectroscopy | Process fluorescence spectra, evaluate spectral features, and perform intensity-based analyses, including anisotropy where supported. |
| `Scanning Electron Microscopy (SEM)/` | Scanning electron microscopy (SEM) | Segment nanoparticles, measure projected particle sizes, and visualize size distributions. |
| `Sum Frequency Generation (SFG) Spectroscopy/` | Sum-frequency generation (SFG) spectroscopy | Visualize and analyze SFG spectra. |
| `Temperature Programmed Desorption (TPD)/` | Temperature-programmed desorption (TPD) | Process and analyze desorption profiles. |
| `Transmission Absorption Spectroscopy (TAS)/` | Transient absorption spectroscopy (TAS) | Inspect and analyze time-dependent absorption measurements. |
| `UV-Vis Spectroscopy/` | UV–visible spectroscopy | Process absorption spectra and examine spectral peaks. |
| `X-Ray Photoelectron Spectroscopy (XPS)/` | X-ray photoelectron spectroscopy (XPS) | Inspect and analyze photoelectron spectra. |

> **Note:** The descriptions above summarize the intended scientific applications. Specific capabilities, accepted file formats, and available exports depend on the implementation in each folder.

## Repository organization

```text
Scientific-Data-Analysis/
├── Circular Dichroism (CD) Spectroscopy/
├── Fluorescence Spectroscopy/
├── Scanning Electron Microscopy (SEM)/
├── Sum Frequency Generation (SFG) Spectroscopy/
├── Temperature Programmed Desorption (TPD)/
├── Transmission Absorption Spectroscopy (TAS)/
├── UV-Vis Spectroscopy/
├── X-Ray Photoelectron Spectroscopy (XPS)/
└── README.md
```

Several workflows use a lightweight Jupyter notebook as the interface, with most analysis code in a Python module inside a local `tools/` directory. This keeps the notebook easy to run and the analysis code easier to maintain. Not all folders necessarily use the same layout.

## Getting started

1. **Clone or download** this repository.
2. **Create or activate** a Python environment with JupyterLab or Jupyter Notebook installed.
3. **Install the dependencies** required by the specific analysis program. Common packages across these workflows may include:

   ```bash
   python -m pip install jupyterlab numpy pandas scipy matplotlib ipywidgets
   ```

   Some programs additionally require packages such as `opencv-python` and `scikit-image`. Consult the imports or local documentation for the program you intend to run.
4. **Launch JupyterLab** from the repository directory:

   ```bash
   jupyter lab
   ```

5. Open the notebook in the relevant technique folder and run its cells. Use its file-selection controls, where provided, to load experimental data.

### Notebook and module pattern

For tools that separate the interface from the implementation, the notebook may look like this:

```python
from importlib import reload
from tools import sem

reload(sem)
sem_ui = sem.UI()
```

This example applies to the SEM tool when its module is named `tools/sem.py`. Other techniques may use different module names and entry points.

## SEM nanoparticle-size analysis

The SEM workflow includes an interactive interface for dark nanoparticles on a lighter image background. Its analysis includes:

- Image loading and selection
- Local contrast enhancement and background correction
- Threshold-based particle segmentation
- Watershed separation of touching regions
- Red overlays for accepted particle regions
- Equivalent circular diameter measurements and particle-size histograms
- Exclusion of image-edge particles and instrument annotation strips
- CSV measurement export and PNG figure export

The equivalent circular diameter is calculated from the segmented projected area, $A$:

$$
d_{\mathrm{ECD}} = 2\sqrt{\frac{A}{\pi}}
$$

**Calibration:** Enter the correct nanometers-per-pixel value before interpreting physical sizes. The default of `1 nm/pixel` is a placeholder. Inspect segmentation overlays before using measurements for quantitative comparisons.

## Data quality and reproducibility

- Check image and spectral preprocessing against the original measurements.
- Record calibration values, analysis settings, and software versions when reporting results.
- Use consistent settings when comparing similar datasets, unless a documented reason requires changes.
- Review automatically detected peaks, fitted features, or segmented particles before drawing scientific conclusions.
- Keep raw experimental data unchanged and save processed results separately.

## Contributing and maintenance

Improvements, bug reports, and additional analysis routines are welcome through the repository's normal GitHub workflow. When changing an analysis module, verify that existing notebook controls and exports continue to work.

## License

No license is specified here. Add a `LICENSE` file to the repository if you intend to define reuse and redistribution terms.
