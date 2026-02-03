# FITS Plate Solver (Astrometry.net)

A simple Python tool that:

- Reads a FITS image
- Extracts RA/Dec from header WCS (if present)
- Renders a PNG preview from FITS data
- Submits the image to astrometry.net for plate solving
- Downloads the solved WCS FITS
- Downloads the annotated solution image

This is useful for validating or correcting telescope pointing and for adding WCS
to FITS images that do not already have a reliable solution.

---

## Requirements

- Python 3.10+
- astropy
- numpy
- matplotlib
- requests

Install dependencies:

```bash
pip install astropy numpy matplotlib requests
