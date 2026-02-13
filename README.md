# Single-Lens Fresnel Diffraction Demo

This script simulates Fresnel diffraction from an object, a thin lens, and the resulting field along the optical axis. It generates a GIF showing intensity patterns from the object plane to the imaging plane.

## What it does

- Builds a simple object (text, double slit, or circular aperture).
- Propagates the field to the lens using Fresnel diffraction.
- Applies a thin-lens phase mask.
- Propagates to the image plane and records intermediate planes.
- Saves the intensity stack as a GIF for teaching/demo slides.

## Quick start

1. Create/activate a Python environment.
2. Install dependencies from `requirements.txt`.
3. Run the script.

The script defaults to a text object and writes `diffraction.gif` in this folder.

## Example usage

- Text object with labels on each plane:
  - `--object-kind text --object-text MONASH --annotate`
- Double slit:
  - `--object-kind slits`
- Circular aperture:
  - `--object-kind aperture`
- Virtual optical bench background:
  - `--scene --scene-size 1280x720 --plane-height 220 --plane-scale 1.3 --object-size-mm 12.7 --aperture-diameter-mm 25.4`

## Key parameters

- `--wavelength` (meters): optical wavelength (default 532 nm).
- `--z1` (meters): object-to-lens distance.
- `--focal-length` (meters): lens focal length.
- `--z2` (meters): lens-to-image distance (computed from thin lens if omitted).
- `--planes`: number of z-planes in the GIF.
- `--dx`: pixel pitch for sampling.
- `--grid-size`: grid resolution (NxN).
- `--object-size-mm`: real-world height of the object panel.
- `--aperture-diameter-mm`: real-world lens aperture diameter.

## Notes

- If `z1` equals `focal-length`, the imaging plane is at infinity; provide `--z2` manually.
- Use `--log-boost` to adjust contrast of faint diffraction rings.
