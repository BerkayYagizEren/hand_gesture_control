"""Chooses `min_tip_confidence` for a joint model from a webcam clip: one repeat chooses, the others check.

    .venv/bin/python -m benchmarks.tools.tip_gate --backend joints-yolo26n-full

Runs the backend over the clip with the gate off and records, per frame, the pose the rule classifier gives
(stateless, no voting) and the keypoint confidence of the thumb tip and of the fingertip of that click. A frame
is a real pinch when it lies in the active phase of a PINCH or MIDDLE_PINCH prompt and the classifier calls that
pinch; a false pinch is a pinch called anywhere else (other prompts, rest, countdowns). For each limit the
script counts the real and false pinch frames whose two tips are at or above it. The limit is chosen on the
choosing repeat only: the highest one that keeps at least `--keep` of its real pinch frames. The other repeats
then show what it does on frames it was not chosen on. Writes `benchmarks/results/tipgate__<backend>__<clip>.json`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from benchmarks.clips.labels import find_clips
from benchmarks.clips.timing import git_state, now_iso
from benchmarks.clips.video import iter_frames

DEFAULT_LIMITS = (0.5, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def frame_repeats(segments, frame_count: int) -> list[int]:
    """The repeat of the last segment cued at or before each frame (frames before the first: its repeat)."""
    ordered = sorted(segments, key=lambda s: s.cue_frame)
    repeats, index, current = [], 0, ordered[0].repeat if ordered else 1
    for frame in range(frame_count):
        while index < len(ordered) and ordered[index].cue_frame <= frame:
            current = ordered[index].repeat
            index += 1
        repeats.append(current)
    return repeats


def pinch_windows(segments) -> dict[int, str]:
    """Frame -> the pinch it prompts, for the active phase [GO, end) of PINCH and MIDDLE_PINCH prompts."""
    windows = {}
    for segment in segments:
        if segment.target in ("PINCH", "MIDDLE_PINCH"):
            for frame in range(segment.start_frame, segment.end_frame):
                windows[frame] = segment.target
    return windows


def count(frames: Sequence[dict], limit: float) -> dict:
    kept = [f for f in frames if f["tips"] >= limit]
    return {"real": sum(f["real"] for f in kept), "false": sum(not f["real"] for f in kept)}


def choose(frames: Sequence[dict], limits: Sequence[float], keep: float) -> float | None:
    real = sum(f["real"] for f in frames)
    if not real:
        return None
    good = [limit for limit in limits if count(frames, limit)["real"] >= keep * real]
    return max(good) if good else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks.tools.tip_gate", description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", required=True)
    parser.add_argument("--clips", type=Path, default=Path("records/clips"))
    parser.add_argument("--choose-repeat", type=int, default=1)
    parser.add_argument("--keep", type=float, default=0.97, help="share of real pinch frames the limit must keep")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    from src.vision.backends import create_backend
    from src.vision.backends.joints_onnx import JointsOnnxBackend
    from src.vision.classifier import Pose, PoseClassifier
    from src.vision.detector import HandLandmark

    tips = {Pose.PINCH: int(HandLandmark.INDEX_FINGER_TIP), Pose.MIDDLE_PINCH: int(HandLandmark.MIDDLE_FINGER_TIP)}
    thumb = int(HandLandmark.THUMB_TIP)
    seen: list = []
    original = JointsOnnxBackend._uncertain

    def record(self, keypoints):  # the gate off: keep every confidence, mark nothing uncertain
        seen.append(keypoints[:, 2].copy() if keypoints.shape[1] >= 3 else None)
        return frozenset()

    JointsOnnxBackend._uncertain = record
    rules = PoseClassifier()
    output = {}
    try:
        for clip in find_clips(args.clips):
            repeats = frame_repeats(clip.segments, clip.frame_count)
            windows = pinch_windows(clip.segments)
            backend = create_backend(args.backend)
            if not isinstance(backend, JointsOnnxBackend):
                raise SystemExit(f"{args.backend} is not an ONNX joint model")
            frames = []
            try:
                for index, image in enumerate(iter_frames(clip)):
                    seen.clear()
                    result = backend.detect(image, int(clip.timestamps[index] * 1000))
                    for hand, confidences in zip(result.hands, list(seen)):
                        pose = rules.classify(hand).pose
                        if pose in tips and confidences is not None:
                            frames.append({"frame": index, "repeat": repeats[index], "pose": pose.name,
                                           "real": windows.get(index) == pose.name,
                                           "tips": round(float(min(confidences[thumb], confidences[tips[pose]])), 5)})
            finally:
                backend.close()
            chosen_on = [f for f in frames if f["repeat"] == args.choose_repeat]
            held_out = [f for f in frames if f["repeat"] != args.choose_repeat]
            limit = choose(chosen_on, DEFAULT_LIMITS, args.keep)
            table = {str(limit_): {"choosing_repeat": count(chosen_on, limit_), "other_repeats": count(held_out, limit_)}
                     for limit_ in (0.0, *DEFAULT_LIMITS)}
            result = {
                "meta": {"benchmark": "tipgate", "backend": args.backend, "clip": clip.clip_id, "choose_repeat": args.choose_repeat,
                         "keep": args.keep, "classifier": "rules, stateless (no voting)", "app": git_state(), "run_at": now_iso()},
                "chosen_limit": limit,
                "pinch_frames": {"choosing_repeat": count(chosen_on, 0.0), "other_repeats": count(held_out, 0.0)},
                "by_limit": table,
                "frames": frames,
            }
            path = args.out / f"tipgate__{args.backend}__{clip.clip_id}.json"
            path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
            output[clip.clip_id] = limit
            print(f"{clip.clip_id}: chosen limit {limit} on repeat {args.choose_repeat}")
            for key, row in table.items():
                print(f"  {key:>6}: repeat {args.choose_repeat} real {row['choosing_repeat']['real']:4d} false "
                      f"{row['choosing_repeat']['false']:4d} | other repeats real {row['other_repeats']['real']:4d} "
                      f"false {row['other_repeats']['false']:4d}")
    finally:
        JointsOnnxBackend._uncertain = original
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
