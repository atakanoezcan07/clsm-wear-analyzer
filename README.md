# CLSM Wear Analyzer

Desktop app (Python / Tkinter) that measures **wear volume and specific wear rate** from confocal laser scanning microscope (CLSM) height maps of rotating ball-on-disc tests. It reads Keyence `.vk4` files directly.

Written for my M.Sc. thesis at RWTH Aachen (NiCr–Cr₃C₂ HVOF / laser-clad coatings on copper, tested on an Rtec MFT-5000 tribometer).

## What it does

**Disc wear track, two methods per image**
- **Line (2D profiles):** draw lines across the track, align the reference line on the unworn surface, and the app integrates the worn cross-section area *A*. Disc volume is *V = 2πR·Ā*.
- **Area (3D volume):** mark the two track edges as arcs (3 clicks each). The unworn areas on both sides are used to fit the reference surface, and the worn area is integrated pixel by pixel.
  - Arc centres are fitted with the centre-line radius fixed to the test radius *R*. A free circle fit over ~1.4 mm of track is unstable.
  - Disc volume can be taken from either *2πR·Ā* or the volume per angle *2π·ΣV/ΣΔθ* (cylindrical integral). You choose in Settings. Both agree within ±1 % per image.

**Ball wear scar**
- Volume from the scar diameter (ASTM spherical-cap formula), from a sphere–plane fit, or from the 3D pixel sum of the height data. This also handles tilted scars.

**Results**
- Specific wear rate *k = V / (F·s)* per image and per sample. Test parameters can be given with units: load, radius, velocity or rpm, duration or distance.
- Exports CSV tables, figures, an interactive 3D view and a comparison of samples (`compare_k.py`).
- Selections are saved as JSON next to the data, so every measurement can be reopened and checked.

## Run

```bash
pip install -r requirements.txt
python CLSM_Wear_Analyzer.py
```

Standalone app: `build_windows.bat` (Windows `.exe`) or `bash build_mac.sh` (macOS `.app`), both via PyInstaller.

## Files

| File | Content |
|---|---|
| `CLSM_Wear_Analyzer.py` | GUI, workflow, results |
| `clsm_core.py` | `.vk4` reading, sample/folder handling |
| `wear_volume_3d.py`, `track_edges.py` | 3D area method, reference-surface fit, arc fit with fixed *R* |
| `line_method.py` | 2D profile method |
| `ball_scar.py`, `ball_3d.py` | ball scar detection and volume |
| `view_3d.py` | 3D surface viewer |
| `compare_k.py`, `compare_line_area.py` | sample comparison, line vs area check |
| `thesis_figs.py`, `thesis_style.py`, `plot_3d_csv_thesis.py` | publication figures |

## License

MIT
