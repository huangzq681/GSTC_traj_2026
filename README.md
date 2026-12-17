# Global Surface Temperature Centroid (GSTC)

## Overview

This repository provides Python code associated with the following publication:

Huang, Z., et al. (2026). *Narrowing seasonal trajectory of the global surface temperature centroid under anthropogenic warming*. npj Climate and Atmospheric Science.

https://doi.org/10.1038/s41612-026-01602-6

This study applies the seasonal centroid-trajectory framework developed by Mahecha et al. (2026) to global surface temperature to investigate the seasonal redistribution of Earth's thermal structure and its response to anthropogenic warming.

## Methodological Attribution

The conceptual and methodological foundation of this study is the seasonal centroid-trajectory framework originally developed by Mahecha et al. (2026) to characterize global vegetation phenology.

Our study builds directly on their framework, including the representation of seasonal centroid trajectories in three-dimensional Cartesian coordinates, the definition and interpretation of characteristic points along the seasonal trajectory, and the regional contribution experiment based on climatological seasonal-cycle replacement.

Several aspects of the analytical workflow and visualization design were also adapted from their original study.

We gratefully acknowledge the pioneering intellectual and methodological contributions of Mahecha et al. (2026).

## Code Provenance and Modifications

The core Python routines for calculating the Global Surface Temperature Centroid (GSTC) were adapted from the original Julia implementation developed by Mahecha et al. (2026).

The original computational workflow is publicly available at:

- Original GitHub repository:
  https://github.com/mafla/GreenWaveTrajectory

- Archived original implementation (Zenodo):
  https://doi.org/10.5281/zenodo.18430946

The adaptation involves translating relevant computational routines from Julia into Python and modifying them to accommodate global surface temperature datasets and temperature-specific analyses.

The scientific application developed in our study focuses on:

- The seasonal migration of the global surface temperature centroid.
- Long-term changes in the seasonal migration range.
- The asymmetric evolution of its northern and southern extrema.
- Detection and attribution of changes associated with anthropogenic forcing.
- The contrasting influences of greenhouse gases and anthropogenic aerosols.
- Future changes under different emission scenarios.

## References

### Original methodological framework

Mahecha, M. D., et al. (2026).
Accelerated north–east shift of the global green wave trajectory.
*Proceedings of the National Academy of Sciences*, 123, e2515835123.

https://doi.org/10.1073/pnas.2515835123

### Original computational workflow

Mahecha, M., Kraemer, G., Reinhardt, M., & Montero Loaiza, D. (2026).
*The GreenWave Trajectory: Analysis Workflow and Reproducible Figures*.
Zenodo.

https://doi.org/10.5281/zenodo.18430946

### Temperature-based application

Huang, Z., et al. (2026).
Narrowing seasonal trajectory of the global surface temperature centroid under anthropogenic warming.
*npj Climate and Atmospheric Science*.

https://doi.org/10.1038/s41612-026-01602-6

## License and Acknowledgements

The original GreenWaveTrajectory code is distributed under the MIT License.

Copyright (c) 2026 Miguel Mahecha

The original copyright and permission notice is reproduced in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
and applies to the portions of this repository derived from the original implementation.

We sincerely thank Mahecha et al. for developing the original seasonal centroid-trajectory framework and for making their computational workflow publicly available.

Users of this repository are encouraged to cite both the original methodological framework and computational workflow, as well as the temperature-based application, where applicable.
