MedVision Plus
Touch-free MRI and CT exploration with a reproducible U-Net segmentation demo

MedVision Plus lets you navigate an imaging volume with hand gestures, voice commands or a keyboard. Select a point in one slice to locate it in the other two planes, rotate the 3D surface, and compare a model prediction with its reference mask.

Research and education only. The bundled model was trained on synthetic lesions. Its scores measure overlap on generated examples. Clinical performance has not been established.

Quick start · Demo · Controls · Results · Architecture · Training
Quick start
Use 64-bit Python 3.10–3.12 and a browser with WebGL 2 support. The Windows launcher installs CPU PyTorch, VTK and the other dependencies into a project-specific virtual environment. Allow several GB of free disk space and internet access for the first installation.

From the project folder in PowerShell, run
.\Start-Windows.cmd
You can also double-click Start-Windows.cmd. The browser should open automatically. If it does not, copy the address printed in the terminal. The server chooses a free port on 127.0.0.1. Leave the terminal open while using the viewer and press Ctrl+C to stop it.

The compiled frontend, sample brain template and synthetic checkpoint are included. You can run the demo without Node.js, a GPU, a webcam or an API key.
Try the demo
1. Select Synthetic lesion B in the study menu. Leave the probability cutoff at 50% and click Run U-Net.
2. Choose Compare masks. Green marks overlap, orange marks extra predictions and violet marks missed reference voxels.
3. Select Side by side to compare the original slice with its overlay. Both views share the same coordinates and zoom.
4. Rotate the 3D view and lower Shell opacity. The orange mesh shows the prediction, including isolated errors. The outer shell follows an intensity threshold and does not identify a specific anatomical structure.
5. Choose Uncertainty map to highlight scores between 0.40 and 0.60 in amber. This fixed band is an uncalibrated indicator of ambiguity.
6. Click Save PDF to export a representative axial slice, its mask comparison and whole-volume metrics.
Experiment: Increase the probability cutoff to 75% and rerun the model. Compare changes in predicted volume, extra voxels and missed voxels. The surface threshold changes only the 3D shell. The probability cutoff changes which voxels enter the predicted mask.
Controls
Action	Mouse or keyboard	Hands-free input
Navigate slices	Select a plane and press ← or →, or drag its slider	Pinch and move horizontally, or say “next slice” or “previous slice”
Zoom	Press + or −	Pinch and move vertically, or say “zoom in” or “zoom out”
Select a plane	Click a slice	Say “axial”, “sagittal” or “coronal”
Freeze or resume	Press Space with the page background focused	Hold a fist for one second, or say “freeze” or “unlock”
Reset	Select Reset view while unlocked	Say “reset”


Click Camera and allow webcam access. Start with an open hand and release the pinch between movements. Click Voice for each English command. The browser may send speech to an online service. Keep spoken commands free of sensitive information.
Segmentation results
The bundled 2D U-Net processes axial slices and combines their predictions into a volume. Training used generator seeds 0–31. The three held-out examples below use seeds 100–102 from the same synthetic generator. The table reports whole-volume results at a 0.50 cutoff with the included checkpoint.
Synthetic case	Seed	Dice	Intersection over union
A	100	0.9651	0.9325
B	101	0.9710	0.9435
C	102	0.9625	0.9277


Reading the numbers
In case B, the model predicted 3.325 mL against a reference of 3.250 mL. The difference was +0.075 mL. Looking at overlap separately matters because extra and missed regions can cancel each other in the total volume.
Measurement	Calculation
Dice	2 × TP / (2 × TP + FP + FN)
Intersection over union	TP / (TP + FP + FN)
Volume in mL	foreground voxels × spacing X × spacing Y × spacing Z / 1000


TP counts overlapping voxels, FP counts extra predictions and FN counts missed reference voxels. Both overlap metrics return 1 when both masks are empty. Synthetic spacing is 1 mm along each axis. Metrics use the full mask even when the displayed mesh is simplified.
Architecture
```mermaid
flowchart TD
    A[Study selector or local import] --> B[FastAPI study service]
    B --> C[NiBabel and pydicom]
    C --> D[Linked React slice views]
    C --> E[VTK surface extraction]
    E --> F[Three.js viewer]
    G[Synthetic demo or paired research case] --> H[PyTorch U-Net]
    H --> I[Prediction and reference comparison]
    I --> D
    I --> F
    I --> J[Metrics and ReportLab PDF]
    K[MediaPipe and voice commands] --> D
```
Component	Responsibility
[run.py](run.py)	FastAPI routes, local study cache, segmentation responses and browser startup
[imaging.py](imaging.py)	Image geometry, orientation, display normalization and VTK mesh extraction
[studio.jsx](studio.jsx)	React interface, synchronized crosshairs, overlays and Three.js rendering
[controls.js](controls.js)	MediaPipe landmarks, gesture interpretation and voice command mapping
[model.py](model.py)	Synthetic generator, U-Net, inference and overlap metrics
[research.py](research.py)	Separate training and evaluation pipeline for paired MRI and masks
[results.py](results.py)	Volume calculations, agreement counts and PDF generation


Supported studies and privacy
Input	Supported workflow
MNI152 T1 template	Explore three planes and a 3D intensity surface
Bundled CT and MR examples	View individual DICOM slices in 2D
NIfTI-1	Import a single 3D scalar volume in a .nii or .nii.gz file
Classic DICOM	Select all single-frame MONOCHROME2 slices from one CT or MR series together
Synthetic lesions A–C	Run the bundled U-Net, compare masks and export results
Paired research MRI	Supply a registered reference mask and a separately trained checkpoint


- Import study opens files for viewing. The bundled synthetic model does not run on arbitrary uploaded scans.
- Imports support up to 900 files, 256 MiB total and 48 million voxels. Expanded NIfTI files must also fit the 256 MiB limit. Mixed DICOM series and enhanced multiframe studies are unsupported.
- Display normalization maps intensities to 8-bit values. Brightness and contrast do not provide calibrated CT windowing.
- Use only authorized, de-identified data. The server keeps the latest four display volumes in memory. A custom paired case remains in memory until shutdown.
- Keep private scans, reports, trained research weights and identifying screenshots out of Git. Check staged files before pushing.
Train on paired research data
This optional workflow requires your own authorized MRI volumes and matching masks. Each case must contain co-registered, axis-aligned 3D files with matching dimensions and affine transforms. The viewer requires millimetres in the MRI header. Positive labels merge into one foreground class.

Example folder layout
data/
├── train/
│   └── case01/
│       ├── image.nii.gz
│       └── mask.nii.gz
└── test/
    └── case99/
        ├── image.nii.gz
        └── mask.nii.gz
Keep patients separate across training, validation and test sets. Each training case must contain foreground labels. Choose thresholds and hyperparameters on validation data before evaluating the test cases.

Run these commands after the Windows launcher has installed dependencies.
.\.venv\Scripts\python.exe research.py train data/train --epochs 10
.\.venv\Scripts\python.exe research.py evaluate data/test/case99 --weights research.pt --output results
.\.venv\Scripts\python.exe run.py --case data/test/case99 --weights research.pt
Training uses 128 × 128 axial slices and combines binary cross-entropy with soft Dice loss. Evaluation writes metrics.json, prediction.nii.gz and reference.nii.gz to the output directory. The viewer applies the selected cutoff to cached model scores.

Use trusted checkpoints only. Keep research.pt separate from the bundled phantom.pt. This workflow has been smoke-tested on generated pairs. No real-patient benchmark is included.
Development
Run the automated tests from PowerShell.
.\.venv\Scripts\python.exe -m unittest -v test_medvision
The [test suite](test_medvision.py) covers demo loading, DICOM slice ordering, NIfTI orientation, overlap metrics, paired training, report generation and voxel spacing.

Rebuild the browser bundle only after editing the frontend source.
npm ci
npx esbuild studio.jsx --bundle --minify --outfile=web/studio.js
Author and acknowledgements
Developed by Arathy Rajeev.