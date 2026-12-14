\# AI Virtual Pen Studio



Real-time hand-landmark air canvas and shape recognition studio built with \*\*Python\*\*, \*\*OpenCV\*\*, \*\*MediaPipe\*\*, and \*\*NumPy\*\*.



\## Key Features

\- \*\*Index-Finger Air Drawing:\*\* Smooth anti-aliased strokes in live webcam feed or switchable \*\*Dark / White Board\*\* modes (`\[B]`).

\- \*\*Two-Finger Toolbar Selection:\*\* Hover with index + middle fingers over the top glass bar to switch colors (`YEL`, `BLU`, `GRN`, `RED`), toggle \*\*Eraser (`ERS`)\*\*, \*\*Undo (`UN`)\*\*, \*\*Snap AI Shape (`SNAP`)\*\*, \*\*Save (`SAVE`)\*\*, or \*\*Clear (`CLEAR`)\*\*.

\- \*\*AI Shape Recognition \& Snap (`\[S]`):\*\* Recognizes rough sketches (\*\*Line\*\*, \*\*Heart\*\*, \*\*Circle\*\*, \*\*Triangle\*\*, \*\*Square/Rectangle\*\*) and snaps them into clean geometric figures.

\- \*\*Controls \& Shortcuts:\*\* Fullscreen toggle (`\[F]`), brush size (`\[+]` / `\[-]`), undo (`\[Z]`), clear (`\[C]`), and quit (`\[Q]`).



\## Setup \& Run (Windows PowerShell)

```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

python -m pip install -r requirements.txt

python src\\air\_canvas.py

