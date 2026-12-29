# Prompt for a teammate's coding agent

The joint labelling is done; this prompt is for what comes after it. Paste the block below into Claude Code, Codex or
Cursor, opened in an empty folder or in your `hand_gesture_control` clone. Replace `<NAME>` with your name and
`<MY PART>` with the part of the report and slides you write.

```text
I am <NAME>, a member of the CENG391 "Hand Gesture Recognition for Device Control" team (Berkay Yağız Eren, Can Yılmaz,
Erdem Yılmaz, Ömer Berker Dönmez, Umut Saraç). Our own hand-joint model, its benchmark against the MediaPipe API and a
model selector in the app are finished and waiting for review in pull request #1:
https://github.com/BerkayYagizEren/hand_gesture_control/pull/1
Help me catch up, test the app and prepare my part of the report and slides (<MY PART>). Do the steps in order and
report back briefly after each.

Facts as of 29 Dec 2026 (if STATUS.md in the repo says otherwise, STATUS.md wins):
- Main model: YOLO26n-pose trained by us on all 821,458 HaGRIDv2 train images (12 epochs, 14.8 h on a Colab L4).
- 200 frames with all 21 joints clicked by hand (by Berkay): 81.9% of our joints lie within 5% of the hand size of the
  label, MediaPipe 93.5%. Close to MediaPipe on open hands, far behind on curled fingers (fist 11% against 68%,
  thumbs up 56% against 89%).
- Webcam take run through the real app pipeline: poses right 83.8% (MediaPipe 85.1%), actions hit 25 of 33 (25),
  wrong mouse actions 4 (9), unwanted clicks at rest 0 (7), right click (middle pinch) 1 of 3 (3 of 3),
  wrong media actions 11 (5).
- Hand detection on 6,000 HaGRID test images: F1 0.991 (MediaPipe 0.910; ours at Ultralytics' best-F1 point,
  MediaPipe at the app's threshold).
- Speed on a MacBook (Apple M5, CPU): 53 fps (MediaPipe 126).
- Second model YOLO26s-pose: its full training was stopped at 5 of 9 epochs and is not part of the results; the
  YOLO26s numbers are from its pilot.

1. Get the code. If this folder has no clone: git clone https://github.com/BerkayYagizEren/hand_gesture_control.git
   and cd into it. If PR #1 is already merged, stay on main and git pull. Otherwise:
   git remote add erdem https://github.com/erdemylmaz/hand_gesture_control.git (skip if it exists), git fetch erdem,
   git switch -c feat/model-benchmark --track erdem/feat/model-benchmark (if the branch exists:
   git switch feat/model-benchmark && git pull).
2. Read AGENTS.md and follow its rules for the whole session. Then read STATUS.md and specs/model-benchmark.md. Tell me
   in at most 8 lines: the goal, what was built, the main results, what is still running and what the team needs from
   me now.
3. Set up and check: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-models.txt,
   then .venv/bin/python -m pytest -q, and tell me the result line (expected: about 1,411 passed). If python3.12 is
   missing, tell me how to install it and ask before installing anything. Do not fix failing tests in files we did not
   change; report them.
4. Model files. Our trained models (models/weights/*.onnx) are not in git. Ask me for the folder where I downloaded
   them from Erdem's shared Drive folder hand-gesture/export. Copy at least joints-yolo26n-full.onnx (about 13 MB, our
   main model) into models/weights/; the others are optional. Run .venv/bin/python -m src.main --list-backends and tell
   me which models are available.
5. Let me test the app. Check that my terminal app has Camera and Accessibility permission (System Settings > Privacy &
   Security, as the README explains) and tell me how to grant it if it is missing. Start
   .venv/bin/python -m src.main --camera builtin --backend joints-yolo26n-full
   and tell me the keys: b switches the model (MediaPipe is the reference), v shows two models side by side, c switches
   the pose classifier, m switches the mode, q or Esc quits. Ask me to try every gesture the README lists, in mouse mode
   and in media mode, with our model and with MediaPipe, and write down what I say worked and what did not. Never
   record the camera, save frames or take screenshots of me.
6. Only if I am Berkay: help me review pull request #1. Run gh pr checkout 1 -R BerkayYagizEren/hand_gesture_control,
   run the tests once, and summarise the change by area (app, model backends, benchmarks, training, docs, result
   files). It also contains my 5 unmerged commits from feat/fantasy-mode and feat/swap-mode. Point me to the two open
   questions in the PR: the licence (Ultralytics is AGPL-3.0, the README says MIT, the repo has no licence file) and
   where assets/sounds/chidori.mp3 and rasengan.mp3 come from. I merge it myself on GitHub; you never merge, push to
   main or force-push.
7. My part of the report and slides (<MY PART>). I write the text myself. You collect the facts and numbers for my part
   from STATUS.md, docs/report/index.html, benchmarks/results/*.json and training/results/pilots/*.json, each with the
   file it comes from, and you check every number I write against those files. Keep these limits in what I write: one
   webcam take (one person, normal light), one labeller for the 200 hand-labelled frames, HaGRID's joints were made by
   MediaPipe (joint scores on HaGRID are agreement with MediaPipe, not accuracy), the hand detection protocols differ as
   above, and YOLO26s full was stopped at 5 of 9 epochs and is not part of the results.
8. Write status/<my first name in lower case>.md from the template in status/README.md: what I did, my app test notes
   from step 5 and what is next. Commit only that file on a new branch and open a pull request with gh against
   erdemylmaz/hand_gesture_control branch feat/model-benchmark, or against Berkay's main if PR #1 is merged. If I have
   no fork or no gh login, show me the text to send to Erdem instead.

Rules for the whole session: never commit records/, models/weights/, datasets, checkpoints or anything that shows a
face; never push to main or force-push; never start training, Colab sessions or a download of HaGRID (128 GB); numbers
only from the result files; ask me before anything that writes outside this repo.
```
