# PPE Safety Platform

Detects workers missing a helmet or safety vest in construction-site video,
saves snapshot evidence, and shows live alerts and statistics on a dashboard.

![PPE Safety Platform demo](docs/demo.gif)

## Dashboard
![Dashboard](docs/dashboard.png)

## Features

- Live video monitoring with violation boxes and snapshot alerts
- "This video / All time" statistics, charts and zones
- YOLOv8 detector plus a person gate that discards no-helmet detections
  that are not on a person's head (for example a cement-mixer drum)
- Person-ID tracking: each worker raises at most one alert per violation type
  (falls back to box matching when a violation is not inside a tracked person)
- SQLite alert history, upload size limit and video-source validation

## Stack

YOLOv8 (Ultralytics) · FastAPI · SQLAlchemy / SQLite · React + Vite · Recharts

## Model results

Roboflow dataset, 4 classes (helmet, no-helmet, vest, no-vest), 640 px,
yolov8n, 50 epochs, batch 16. Test set: 556 images, unchanged between versions.

| Model                   | mAP50 | no-helmet mAP50 | no-vest mAP50 | no-helmet recall |
| ----------------------- | ----- | --------------- | ------------- | ---------------- |
| V2                      | 0.758 | 0.452           | 0.699         | 0.286            |
| V3 (+70 hard negatives) | 0.738 | 0.421           | 0.655         | 0.316            |

V3 adds 70 frames (caps, turbans and objects mistaken for heads), added to the
train split only. Test mAP dropped slightly, so I also checked behaviour on
real videos.

## Alert precision (manual review)

I reviewed every alert raised on held-out videos test1-test3:

| Model                   | Correct / alerts                                                                       |
| ----------------------- | -------------------------------------------------------------------------------------- |
| V2                      | 12/12                                                                                  |
| V3                      | 15/15 (3 extra alerts, all correct)                                                    |
| V3 + person-ID tracking | 17/18 (the one false alert: a worker in a yellow reflective jacket flagged as no-vest) |

Caveats:

- Small samples (15 and 18 alerts; 95% intervals are roughly 80-100% and 74-99%).
- Reviewed by the author. Each row is a separate review run, so counts differ.
- Precision says nothing about missed violations (recall).
- Frames from test4-test10 were used to build V3's training data, so only
  test1-test3 are held out.
- An earlier review, before the person gate, found 21/22 alerts correct across
  10 videos. The one error was a drum flagged as no-helmet. The gate was designed
  after seeing that error, so re-measuring on the same video would be optimistic.

## Known limitations

- Caps, turbans and scarves were often read as helmets. V3 targets this, but I
  have not yet measured it on unseen footage.
- Low no-helmet recall (about 0.3 on the test set), worse in dark scenes.
- Yellow or green jackets can trigger false no-vest alerts.
- The person tracker is simple, so a worker who is lost and re-detected can
  get a new ID and raise another alert.
- The live dashboard and the offline evaluation use slightly different
  pipelines (contrast enhancement, hit thresholds, frame sampling).
- Uploaded videos for live monitoring are downscaled to at most 960 px wide
  and roughly 15 fps so they can run on a CPU.

## What I learned

Hard negatives, keeping a fixed test set, avoiding data leakage, and checking
behaviour on real videos instead of trusting one mAP number.

## Run locally

Tested on Windows with Python 3.14 and Node.js (other versions not tested).

```powershell
# backend
cd backend
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app
```

```powershell
# frontend (second terminal)
cd frontend
copy .env.example .env
npm install
npm run dev
```

Open http://localhost:5173 and upload an MP4. Notes:

- The detector weights are in `backend/models/`. The person model
  (`yolov8n.pt`) is downloaded automatically on first run, so internet is needed once.
- Test videos are not included. Put your own clips in `backend/test_videos/`.

Reproduce the offline evaluation:

```powershell
$env:PPE_MODEL="models/v3_n640_best.pt"
python test_all.py
python review_alerts.py --contains "v3_test1_"
```

## Roadmap

Compliance %, CSV export and history page, tests, Docker and CI, Telegram alerts.

## Dataset

Assembled and annotated in Roboflow (own workspace, 4 classes). Original image
sources and their licenses were not recorded, so the dataset is not
redistributed here, only the trained weights. V3 adds 70 hard-negative frames
from my own test videos.

## License

AGPL-3.0. See [LICENSE](LICENSE). Ultralytics YOLOv8 is also AGPL-3.0.

