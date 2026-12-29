# Status: our own hand-joint model, benchmark and model selector

Branch [`feat/model-benchmark`](https://github.com/erdemylmaz/hand_gesture_control/tree/feat/model-benchmark) on Erdem's fork of
`BerkayYagizEren/hand_gesture_control`. [Pull request #1](https://github.com/BerkayYagizEren/hand_gesture_control/pull/1) to Berkay's repo is open.
Erdem's session keeps this file current; teammates post their own updates in [`status/`](status/README.md).

**Last update: 29 Dec 2026, 23:40 (Istanbul)**

## What you need to do now

| Who | Task | How |
|---|---|---|
| Berkay | Review and merge [the pull request](https://github.com/BerkayYagizEren/hand_gesture_control/pull/1) | GitHub |
| Everyone | Paste the [agent prompt](docs/team/agent-prompt.md) into your coding agent: it sets up the branch, lets you test the app with our model and collects the numbers for your part | [`docs/team/agent-prompt.md`](docs/team/agent-prompt.md) |
| Everyone | Write your part of the report and slides from the result files | [Report page](docs/report/index.html), tables below |
| Everyone | Post a short update in `status/<your-name>.md` when you finish something | [`status/README.md`](status/README.md) |

The joint labelling is done: Berkay labelled all 200 frames (25 Dec). Thank you.

## Goal

The course project is to train our own hand-joint extractor and show it against the MediaPipe API the prototype uses,
on the same data and hardware. Plan and requirements: [`specs/model-benchmark.md`](specs/model-benchmark.md).

| Model | Output | Candidates (pilots) |
|---|---|---|
| Joint extractor (the main model) | hand box + 21 joints | YOLO26n-pose, YOLO26s-pose, YOLO11n-pose |
| Joint-to-gesture classifier | gesture from the 21 joints | small MLP (trained, see results) |
| Gesture detector (second approach) | hand box + gesture class, no joints | YOLO26n, YOLO26s, YOLO11n, YOLOv10n |
| Hand detector | hand box | YOLOv10n |

References, not trained by us: MediaPipe Hand Landmarker (the API we replace), the HaGRID authors' YOLOv10n hand and
gesture detectors.

## Where things stand

| Item | State |
|---|---|
| Spec | Done |
| App: model menu on the HUD (`b`, `v`, `c` keys), `--backend`, `--compare`, `--classifier learned`, MediaPipe fallback in mouse mode | Done, tested |
| App: our ONNX models in the app, 2D pinch rule, no click on fingertips the model is unsure of | Done, tested |
| Data: 60,000-image HaGRIDv2 subset (512 px) for the pilots; the whole train split (821,458 images) on Drive for the full runs | Done |
| Image benchmark on 6,000 HaGRID test images | Done for every model |
| Joint-to-gesture classifier | Trained, results below |
| Webcam clip: Erdem, normal light, 48 prompts, 14,339 frames | Recorded; every model benchmarked |
| Pilot training of our 8 models | Done (20 Dec) |
| Full training of YOLO26n on the whole train split | Done (21 Dec, 12 epochs) |
| Full training of YOLO26s on the whole train split | Stopped at 5 of 9 epochs (29 Dec); not part of the results |
| Hand-labelled joints, 200 frames | Done: Berkay labelled all 5 parts; every joint model scored on them |
| Pull request to Berkay's repo | Open: [#1](https://github.com/BerkayYagizEren/hand_gesture_control/pull/1) (29 Dec) |

## Results

Every number comes from a file in [`benchmarks/results/`](benchmarks/results) or
[`training/results/pilots/`](training/results/pilots). Report page with charts:
[`docs/report/index.html`](docs/report/index.html) (open it in a browser).

### Joint accuracy against hand-labelled joints

200 frames of Erdem's webcam clip (normal light), the 21 joints clicked by hand by Berkay; joints he could not see were
left out (568 of 4,200). The labelling page shows only the image: no model output, no suggested point. A joint is
right when it lies within 5% (or 10%) of the hand size from the label; the hand size is the longer side of the box
around the labelled joints (about 100 px here). A frame where a model finds no hand counts all its joints as wrong.

| Model | Mean error | Median error (share of hand size) | Joints within 5% | Within 10% | Frames without a hand |
|---|---|---|---|---|---|
| MediaPipe (reference) | 1.8 px | 1.1% | **93.5%** | 98.8% | 0 |
| **YOLO26n, full** | 3.6 px | 1.6% | **81.9%** | 90.9% | 0 |
| YOLO26s, pilot | 4.0 px | 2.0% | 79.2% | 88.8% | 2 |
| YOLO11n, pilot | 6.0 px | 2.7% | 73.5% | 85.3% | 0 |
| YOLO26n, pilot | 8.6 px | 2.5% | 72.0% | 84.5% | 17 |

Joints within 5%, by the pose the frame was prompted for:

| Model | Open palm | Pointing | Two fingers | Three fingers | Pinch | Middle pinch | Thumbs up | Fist |
|---|---|---|---|---|---|---|---|---|
| MediaPipe | 98% | 99% | 96% | 97% | 97% | 91% | 89% | 68% |
| YOLO26n, full | 97% | 92% | 95% | 95% | 95% | 73% | 56% | 11% |
| YOLO26s, pilot | 99% | 89% | 93% | 94% | 89% | 68% | 47% | 10% |

What this shows: with open fingers our full model comes close to MediaPipe (1 to 3 points behind, 7 on pointing). It fails where fingers are curled
or hidden (fist, thumbs up, middle pinch): that is also why it hits the middle pinch (right click) only 1 of 3 times on
the clip. Limits: one labeller (no second labeller to check his clicks against), one person's hand, one clip, normal
light. The labels are genuine: on hard frames (fist, thumbs up) the clicks follow the visible knuckles and differ from
MediaPipe, while on open hands both agree to about a pixel. Files: `benchmarks/results/joints__*__labels-full.json`.

### Full training

YOLO26n, trained on all 821,458 HaGRIDv2 train images for 12 epochs (warm start from its pilot, 14.8 h on a Colab L4).
Files: `training/results/pilots/joints-yolo26n-full.json`, `benchmarks/results/*joints-yolo26n-full*`. Model: Drive
`hand-gesture/export/joints-yolo26n-full.onnx`; in the app's model menu as "YOLO26n joints, full".

| Model | Joint mAP50-95 (HaGRID test) | Box mAP50-95 | Hand-labelled joints within 5% | Mac speed | Clip: hand found | Clip: poses right | Clip: actions hit | Middle pinch |
|---|---|---|---|---|---|---|---|---|
| MediaPipe (reference) | – | – | 93.5% | 126 fps | 100% | 85.1% | 25 of 33 | 3 of 3 |
| **YOLO26n, full** | **0.622** | 0.843 | 81.9% | 53 fps | 99.9% | 83.8% | 25 of 33 | 1 of 3 |
| YOLO26n, pilot | 0.517 | 0.815 | 72.0% | 45 fps | 94.0% | 57.3% | 25 of 33 | 0 of 3 |
| YOLO26s, pilot | 0.587 | 0.833 | 79.2% | 31 fps | 99.0% | 74.0% | 26 of 33 | 1 of 3 |

Clip numbers use the app's rule classifier. With the learned classifier the full model gets 70.0% of poses right, so
the rules stay the better choice for our joints. Media mode is the full model's weak side: 11 wrong media actions
during tasks (MediaPipe 5) and 2 at rest (MediaPipe 0).

Wrong clicks fixed (22 Dec): the full model first fired 30 wrong mouse actions during tasks (MediaPipe 9) and 8
unwanted clicks at rest (MediaPipe 7), almost all left clicks from brief false pinches. On those frames the model is
unsure where the thumb or index tip is (keypoint confidence mostly below 0.99; on real pinches it is 0.997 or more),
while the pinch distance does not separate them. A pinch is now called only when both fingertips are at 0.99 or
above (`min_tip_confidence` in `models/backends.json`, on for this model only). The limit was chosen on the clip's
first repeat only and checked on repeats 2 and 3 (`python -m benchmarks.tools.tip_gate`). Result on the clip: 4 wrong
mouse actions during tasks, 0 unwanted clicks at rest, every pinch still hit, poses right unchanged. A review on 29 Dec
found that an unsure fingertip could turn a right click into a left click when both fingers were near the thumb; the
closer finger now picks the click before the check (no change on the clip).

YOLO26s: 9 epochs were planned. Colab took its GPU machine back on 22 Dec after epoch 5 (joint mAP50-95 0.638 on the
validation images, already above YOLO26n's final 0.621 there). The resume needs a new L4 machine and a Drive sign-in;
Colab refused L4 machines all evening on 29 Dec, and the server keeps asking. It costs about 21 of the 27 units above
the 44.5-unit floor. Before training resumes, the epoch-5 checkpoint is exported as a model too, so a second loss still
leaves a usable YOLO26s.

### Hand detection on the HaGRID test images (one metric for every model)

6,000 images, 8,309 hands, 2,059 people not seen in training; a box is found at IoU 0.5.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| MediaPipe (app threshold 0.5) | 0.961 | 0.865 | 0.910 |
| HaGRID authors' hand detector, YOLOv10n | 0.966 | 0.998 | 0.982 |
| YOLO26n joints, full | 0.990 | 0.991 | 0.991 |
| YOLO26s joints, pilot | 0.992 | 0.989 | 0.990 |
| YOLO26n joints, pilot | 0.989 | 0.984 | 0.986 |
| YOLO11n joints, pilot | 0.991 | 0.990 | 0.991 |
| YOLOv10n hand box, pilot | 0.992 | 0.991 | 0.991 |

MediaPipe's and the authors' rows come from our image benchmark at the app's threshold; ours are the precision and
recall Ultralytics reports on the same test images, at the confidence where its F1 is highest. MediaPipe misses small,
far-away hands (recall 0.667 on small hands); every detector trained on HaGRID finds almost all of them.

**Joints to app poses** (on MediaPipe joints, test hands):

| Classifier | App poses right | Unmapped gestures that trigger an action |
|---|---|---|
| Hand-written rules (the app today) | 79.9% | 52.4% |
| Our learned classifier (MLP) | 93.6% | 5.9% |

## Pilot results

Eight pilots, same settings for each: 48,000 training images, 16 epochs, 512 px, one T4 on Colab. Accuracy is on the
6,000 HaGRID test images (Ultralytics mAP). Speed is the MacBook (Apple M5, CPU, 640×480 frames, mean of 300 frames).
The clip is Erdem's webcam take (normal light, 48 prompts, 14,339 frames). MediaPipe is the reference row.

**Joint models** (hand box + 21 joints). Clip columns: rules / learned classifier.

| Model | Box mAP50-95 | Joint mAP50-95 | Training | Mac speed | Clip: hand found (pose frames) | Clip: poses right | Clip: actions hit | Clip: unwanted mouse actions at rest | Clip: middle pinch hit |
|---|---|---|---|---|---|---|---|---|---|
| MediaPipe (reference) | – | – | – | 7.9 ms, 126 fps | 100.0% (100.0%) | 85.1% / 84.1% | 25 / 26 of 33 | 7 / 7 | 3 of 3 |
| YOLO26n-pose | 0.815 | 0.517 | 1.9 h | 22.2 ms, 45 fps | 94.0% (91.2%) | 57.3% / 57.8% | 25 / 21 of 33 | 4 / 4 | 0 of 3 |
| YOLO26s-pose | 0.833 | 0.587 | 2.9 h | 32.6 ms, 31 fps | 99.0% (98.5%) | 74.0% / 58.0% | 26 / 21 of 33 | 8 / 8 | 1 of 3 |
| YOLO11n-pose | 0.834 | 0.447 | 1.1 h | 10.9 ms, 91 fps | 100.0% (100.0%) | 55.0% / 34.9% | 24 / 22 of 33 | 18 / 17 | 2 of 3 |

**Gesture and hand detectors** (box + gesture class, no joints; the app uses them in media mode only, so the clip has 18
action prompts for them). For MediaPipe the clip columns count the same 18 media prompts.

| Model | Box mAP50 | Box mAP50-95 | Training | Mac speed | Clip: hand found | Clip: poses right | Clip: actions hit | Clip: unwanted media actions at rest |
|---|---|---|---|---|---|---|---|---|
| MediaPipe (reference) | – | – | – | 7.9 ms, 126 fps | 100.0% | 85.1% | 11 of 18 | 0 |
| HaGRID authors' gesture detector, YOLOv10n (reference) | – | – | – | 22.6 ms, 44 fps | 100.0% | 74.8% | 12 of 18 | 6 |
| YOLO26n | 0.995 | 0.849 | 1.2 h | 12.9 ms, 78 fps | 95.6% | 71.9% | 11 of 18 | 0 |
| YOLO26s | 0.998 | 0.864 | 2.0 h | 23.8 ms, 42 fps | 93.2% | 72.5% | 13 of 18 | 0 |
| YOLO11n | 0.995 | 0.849 | 0.9 h | 47.0 ms, 21 fps | 99.4% | 83.1% | 12 of 18 | 1 |
| YOLOv10n | 0.997 | 0.849 | 1.3 h | 18.0 ms, 55 fps | 96.8% | 82.3% | 12 of 18 | 0 |
| YOLOv10n hand box (no gesture class) | 0.990 | 0.844 | 1.2 h | – | – | – | – | – |

"–": not measured. MediaPipe and the authors' model were not trained by us and have no score on this mAP. The hand box
pilot has no speed or clip run. The clip runs also log their own timings, but they vary too much between runs of the
same model (joints-yolo26n: 5.5 fps with rules, 30.7 fps with the learned classifier), so speed comes from the separate
speed run. Unwanted media actions at rest for the joint models: 0 for MediaPipe and YOLO26n, 2 for YOLO26s, 1 for
YOLO11n (rules).

What we found:

- YOLO26n-pose and YOLO26s-pose were both picked for a full run (YOLO26s was stopped at 5 of 9 epochs). YOLO26n runs in real time on the MacBook (45 fps) and has the fewest unwanted
  mouse actions at rest (4, MediaPipe 7). YOLO26s-pose has the best joints (0.587) but is slower (31 fps) and took 1.5
  times as long to train. YOLO11n-pose is faster, but its joints are weaker (0.447) and it fired 18 unwanted mouse
  actions at rest.
- Our joint models still trail MediaPipe on the clip. YOLO26n found the hand on 91.2% of pose frames (MediaPipe 100%)
  and got the poses right 57.3% of the time (MediaPipe 85.1%).
- No joint model handles the middle pinch yet: YOLO26n hit it 0 of 3 times, MediaPipe 3 of 3.
- The learned classifier does not help our joints yet (it was trained on MediaPipe's joints).
- These are pilots: 16 epochs on 48,000 images. The full run trains on the whole train split, starting from the pilot.

HaGRID's joint labels were made by MediaPipe, so on HaGRID our joints can only be scored as "agreement with MediaPipe".
The hand-labelled frames are what can show real joint accuracy.

## Joint labelling

Done: Berkay labelled all 5 parts (200 frames, 25 Dec, about 22 s per frame); the results are
[above](#joint-accuracy-against-hand-labelled-joints). The steps stay here for a second labeller: a second set of
labels on the same frames would show how much two people's clicks differ.

200 frames from the webcam clip, split into 5 parts of 40. Each part is one web page with its frames built in: open it
in Chrome, Safari or Firefox, no install, no Python, works offline.

| Part | Labeller | State |
|---|---|---|
| 1 to 5 | Berkay | Done (25 Dec) |

1. Get `joint-labelling-pack.zip` (14 MB) from the Drive link Erdem shares (file `hand-gesture/joint-labelling-pack.zip`)
   and unzip it. It holds the 5 pages and a README in English and Turkish.
2. Open `label-part-<your part>-of-5.html`. Type your name.
3. Click the 21 joints in the order the page asks: wrist, then each finger from its base to its tip, thumb first. The
   hand diagram highlights the next joint.
   - `u` undo, `h` joint hidden, `s` skip a frame without a clear hand, `Enter` save and next, `b` previous frame.
   - Mouse wheel zooms at the cursor; drag with the right button or Shift to move; `z` shows the whole frame.
   - Blurred joints: click where they are. Mark `h` only when you cannot see the joint at all.
4. Your work is kept in the browser as you go, so you can close the page and come back on the same computer and browser.
5. When the page says the part is done, click **Download labels** and send the downloaded
   `labels-part-<n>-<name>.json` (a few KB) to Erdem.

The frames show Erdem's face: keep the pack inside the team. Erdem merges the returned files with
`.venv/bin/python -m benchmarks.tools.label_pack import <files>` and the joint comparison runs on them.

## Set up the branch

macOS with Python 3.12 (the app uses macOS input APIs; labelling only needs a browser).

```sh
git clone https://github.com/BerkayYagizEren/hand_gesture_control.git   # skip if you have it
cd hand_gesture_control
git remote add erdem https://github.com/erdemylmaz/hand_gesture_control.git
git fetch erdem
git switch -c feat/model-benchmark --track erdem/feat/model-benchmark
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-models.txt
.venv/bin/python -m pytest -q                        # about 1,410 tests, about 20 s
.venv/bin/python -m src.main --list-backends         # models the app can use
.venv/bin/python -m src.main --camera builtin        # the app on the MacBook camera
```

Our trained model files (`models/weights/*.onnx`) are not in git. They are in the Drive folder
**hand-gesture / export** (shared by Erdem); copy them into `models/weights/`.

Agents (Claude Code, Codex, Cursor): [`AGENTS.md`](AGENTS.md) has the rules and commands, and
[`docs/team/agent-prompt.md`](docs/team/agent-prompt.md) is a prompt to paste into a teammate's agent.

## Data and links

| What | Where |
|---|---|
| HaGRIDv2 (dataset, licence a CC BY-SA 4.0 variant) | https://github.com/hukenovs/hagrid |
| 512 px images (one 128 GB zip; we read only our 60k images from it, on Colab) | https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/hagridv2_512.zip |
| Annotations with joints (719 MB) | https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip |
| Our subset: list of the 60k images | [`training/manifests/subset-v1.json.gz`](training/manifests/subset-v1.json.gz) |
| Our subset: images and labels (3.8 GB tar) | Drive folder **hand-gesture** (Erdem shares on request) |
| Pilot results, checkpoints, exported models | Drive folder **hand-gesture** (`results/`, `runs/`, `export/`) |

Do not download the dataset onto a laptop: it is 128 GB, and everything we need is on Drive.

## What comes next

1. [Pull request #1](https://github.com/BerkayYagizEren/hand_gesture_control/pull/1) to Berkay's repo; Berkay reviews and merges.
2. YOLO26s full is stopped at 5 of 9 epochs and not part of the results. Its checkpoint stays on Drive
   (`hand-gesture/runs/joints-yolo26s-full/weights/last.pt`); finishing it would need paid GPU time.
3. Report and presentation: each work package owner writes their part from the result files.
4. Optional, for a stronger benchmark: a second webcam take (dim light or far from the camera) and a second labeller.
5. Not done: curled fingers (fist, thumbs up, middle pinch) are where our joints fail; more training data or epochs
   for those poses would be the next model work.

## Decisions so far

- HaGRIDv2 at 512 px, a seeded 60,000-image subset balanced over the 34 classes, official split by person.
- Pilots first, with the same budget for every candidate; full training only after the comparison.
- Our joint model is 2D. The app's 3D-based rules run on a flat estimate, plus a 2D pinch rule.
- A gesture detector gives no joints, so mouse mode falls back to MediaPipe with it.
- MediaPipe stays the default model of the app. The new packages are optional (`requirements-models.txt`).
- Model weights, the dataset, webcam clips and labelling frames are never committed.
- One webcam take (normal light) is enough for now; dim and far takes are optional.
- Labelling parts were assigned one per team member; Berkay labelled all five (25 Dec).
- Both YOLO26n-pose and YOLO26s-pose are trained fully; the app's model menu will offer both (Erdem, 20 Dec;
  YOLO26s full later stopped, see 29 Dec).
  YOLO26n is the fast option, YOLO26s the more accurate one.
- The full run uses the whole HaGRIDv2 train split and starts from the pilot's weights (warm start).
- Budget for both full runs: 150 Colab units, split so both get 12 epochs (about 51 and 84 units).
- YOLO26s: 9 epochs (58 units) after the idle night cost about 40 units; the 44.5-unit floor stays (22 Dec).
- Our fingertip-confidence gate (no pinch below 0.99) is on for the full YOLO26n model only (22 Dec); each model gets
  its own limit, chosen on the clip's first repeat with `benchmarks.tools.tip_gate`.
- YOLO26s full stops at 5 of 9 epochs and is not part of the results: no more paid GPU time for the project, the
  YOLO26s rows stay the pilot (Erdem, 29 Dec, replacing the same day's decision to resume it).
- The pull request goes against Berkay's `main` and includes his 5 unmerged commits from `feat/fantasy-mode` and
  `feat/swap-mode` (Erdem, 22 Dec).

## Open points for the team

1. Ultralytics (used for training) is AGPL-3.0; the README says MIT and the repo has no licence file.
2. Where trained weights live long term (Drive for now).

## Log

- 29 Dec, late: no more paid GPU time for the project (Erdem); YOLO26s full stopped at 5 of 9 epochs and taken out
  of the model menu.
- 29 Dec: Berkay's 200 hand-labelled frames in; MediaPipe and all four joint models scored on them (MediaPipe 93.5%
  of joints within 5% of the hand size, YOLO26n full 81.9%). A review fix: an unsure fingertip can no longer swap left
  and right click. Colab refused an L4 all evening; YOLO26s full stopped at 5 of 9 epochs, not part of the results
  (no paid GPU time).
- 23 Dec: the YOLO26s resume failed: no Drive sign-in came, and the script did not notice, so the GPU machine billed
  idle for about 4.5 h (about 12.5 units). The resume now waits for the sign-in and stops the machine on every failure.
- 22 Dec, 22:37: Colab took the YOLO26s machine back after epoch 5 of 9.
- 22 Dec, 15:00: wrong clicks of the full YOLO26n model fixed: a pinch needs confident fingertips (30 wrong mouse
  actions during tasks to 4, 8 unwanted clicks at rest to 0).
- 22 Dec, 13:15: YOLO26s full training started (9 epochs). Its first GPU machine sat idle overnight because the
  dataset copy hung; about 40 units lost. The copy now runs in the background on the machine.
- 21 Dec: YOLO26n full run finished (joint mAP50-95 0.622, 83.8% poses right on the clip).
- 20 Dec, 23:37: full dataset on Drive (34 shards, 98 GB); YOLO26n full training started on an L4, YOLO26s next.
- 20 Dec, 21:45: pilot results added here and on the report page; full training of joints-yolo26n started (whole train
  split, warm start from the pilot, up to 90 units; decided by Erdem).
- 20 Dec, 20:23: speed of MediaPipe and the 8 ONNX models measured on the MacBook (M5).
- 20 Dec: webcam clip benchmarked with the 7 joint and gesture pilots and the authors' gesture detector (rules), and
  with MediaPipe and the 3 joint models using the learned classifier.
- 20 Dec, 04:24: the last of the 8 pilots finished; all ran 16 epochs.
- 19 Dec, 17:30: first webcam clip recorded and benchmarked; MediaPipe image baseline and learned classifier done;
  labelling pack ready; first pilot at epoch 13/16.
- 19 Dec, 16:00: app model menu, ONNX backends, benchmarks and training code on the branch; pilots started on Colab.
- 19 Dec, afternoon: project audit, dataset located, spec written, Colab set up.
