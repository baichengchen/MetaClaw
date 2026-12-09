"""Make a captioned edit of actual recorded Studio UI clips, without cropping.

The raw recording remains untouched. Solver-wait intervals outside the captured
chapters are omitted explicitly; no generated UI or numerical frames are used.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import textwrap


def run(command: list[str], log: Path) -> None:
    with log.open("wb") as output:
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)


def filter_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def probe(ffprobe: str, path: Path) -> dict:
    return json.loads(subprocess.check_output(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], text=True))


def video_filter(title: Path, caption: Path, font: Path, bold: Path) -> str:
    return ("scale=1920:900:force_original_aspect_ratio=decrease,"
            "pad=1920:1080:(ow-iw)/2:60:color=0xf7f2ea,setsar=1,"
            f"drawtext=fontfile='{filter_path(bold)}':textfile='{filter_path(title)}':"
            "fontsize=31:fontcolor=0x473728:x=56:y=12,"
            f"drawtext=fontfile='{filter_path(font)}':textfile='{filter_path(caption)}':"
            "fontsize=26:fontcolor=0x473728:x=56:y=978:line_spacing=8,"
            "fps=24,format=yuv420p")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--supplemental-capture", type=Path, help="Optional normal-UI read-only review of the same completed jobs")
    parser.add_argument("--primary-checkpoint", action="store_true", help="Use only the completed antenna checkpoint of a later-failed capture")
    parser.add_argument("--continuation-capture", type=Path, help="Completed explicit layout refinement of the original saved source")
    parser.add_argument("--completed-review-clips", action="store_true", help="Use completed plot-review clips while retaining a later redundant restoration failure")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    args = parser.parse_args()
    if not args.ffmpeg or not args.ffprobe:
        raise ValueError("Installed FFmpeg and FFprobe are required")
    capture = json.loads(args.capture.read_text(encoding="utf-8-sig"))
    if capture.get("schema") != "metahz.studio-video-capture/1" or capture.get("status") != "captured" and not args.primary_checkpoint:
        raise ValueError("Only a completed actual Studio capture can be assembled")
    if args.primary_checkpoint:
        checkpoint = capture.get("primary_workflow_complete")
        if capture.get("status") != "failed" or not checkpoint or capture.get("failure_chapter") != "Run real layout EM" or capture.get("blocked"):
            raise ValueError("Only the explicitly completed antenna checkpoint may be retained from this failed layout take")
        capture = {**capture, "chapters": capture["chapters"][:checkpoint["chapter_count"]]}
    elif capture.get("blocked") or capture.get("errors"):
        raise ValueError("Resolve recording errors and blocked requests before delivery")
    captures = [(args.capture, capture)]
    review_failure_notes = None
    native_jobs = [{**row, "source_capture": str(args.capture.resolve())} for row in capture.get("jobs", [])]
    known_jobs = {row["job_id"] for row in native_jobs}
    if args.continuation_capture:
        continuation = json.loads(args.continuation_capture.read_text(encoding="utf-8-sig"))
        same_identity = all(continuation.get(k) == capture.get(k) for k in ("origin", "runtime", "frontend_version", "installed_suite"))
        if (continuation.get("schema") != "metahz.studio-video-capture/1" or continuation.get("status") != "captured" or continuation.get("workflow") != "layout_refinement" or not same_identity
            or continuation.get("errors") or continuation.get("blocked") or not continuation.get("layout_circuit_comparison")
            or Path(continuation.get("original_capture", "")).resolve() != args.capture.resolve()):
            raise ValueError("The continuation must be a completed exact-source layout refinement")
        captures.append((args.continuation_capture, continuation))
        native_jobs.extend({**row, "source_capture": str(args.continuation_capture.resolve())} for row in continuation["jobs"])
        known_jobs.update(row["job_id"] for row in continuation["jobs"])
        counts = {family: sum(row["family"] == family for row in native_jobs) for family in ("antenna", "circuit", "layout_em")}
        if counts != {"antenna": 1, "circuit": 3, "layout_em": 2} or len(known_jobs) != len(native_jobs):
            raise ValueError("Combined refinement footage exceeds or differs from the approved native budget")
    if args.supplemental_capture:
        supplemental = json.loads(args.supplemental_capture.read_text(encoding="utf-8-sig"))
        same_identity = all(supplemental.get(k) == capture.get(k) for k in ("origin", "runtime", "frontend_version", "installed_suite"))
        review_complete = supplemental.get("status") == "captured"
        if args.completed_review_clips:
            expected_titles = ["Review the completed direct response", "Review the completed matching response", "Review the completed layout network"]
            errors = supplemental.get("errors", [])
            if (supplemental.get("status") != "failed" or [row["title"] for row in supplemental.get("chapters", [])] != expected_titles
                or len(errors) != 1 or "#rfic-ads-tab-layout" not in errors[0] or "Timeout 45000ms" not in errors[0]):
                raise ValueError("Review checkpoint must contain exactly the completed three plots and the known later restoration timeout")
            review_complete = True
            review_failure_notes = {"source_status": "failed", "selection": "Only the three completed read-only plot chapters are included. The later redundant source-tab restoration check is excluded; original and public source returns passed independently.", "retained_errors": errors}
        if (supplemental.get("schema") != "metahz.studio-video-capture/1" or not review_complete
            or supplemental.get("mode") != "review" or supplemental.get("jobs") or supplemental.get("blocked")
            or supplemental.get("errors") and not args.completed_review_clips or not same_identity or not set(supplemental.get("reviewed_jobs", [])) <= known_jobs):
            raise ValueError("Supplemental footage must be a clean read-only review of these exact completed jobs")
        captures.append((args.supplemental_capture, supplemental))
    rows = []
    for capture_path, document in captures:
        source = Path(document["raw_video"])
        if not source.is_absolute() or not source.is_file():
            raise ValueError("The uncut actual video is missing")
        source_seconds = float(probe(args.ffprobe, source)["format"]["duration"])
        prior = 0.0
        for row in document["chapters"]:
            start, stop = row["start_seconds"], row["end_seconds"]
            if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (start, stop)):
                raise ValueError("Finite chapter times are required")
            if start < prior - 0.001 or stop - start < 0.8 or stop > source_seconds + 0.5:
                raise ValueError("Chapter interval overlaps, is too short, or escapes the raw recording")
            if not isinstance(row["title"], str) or len(row["title"]) > 90:
                raise ValueError("Bounded chapter title required")
            if not isinstance(row["caption"], str) or len(row["caption"]) > 260:
                raise ValueError("Bounded explanatory caption required")
            prior = stop
            rows.append((row, source, source_seconds, capture_path))
    if not rows or len(rows) > 50:
        raise ValueError("A bounded nonempty actual chapter list is required")
    if args.supplemental_capture:
        targets = {
            "Review the completed direct response": "Direct antenna baseline",
            "Review the completed matching response": "Matched response",
            "Review the completed layout network": "Evaluate the imported layout network",
        }
        reviews = {entry[0]["title"]: entry for entry in rows if entry[3] == args.supplemental_capture}
        ordered = []
        for entry in rows:
            if entry[3] == args.supplemental_capture:
                continue
            ordered.append(entry)
            for review_title, target in targets.items():
                if entry[0]["title"] == target and review_title in reviews:
                    ordered.append(reviews.pop(review_title))
        rows = ordered + list(reviews.values())
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    font = Path("C:/Windows/Fonts/segoeui.ttf")
    bold = Path("C:/Windows/Fonts/segoeuib.ttf")
    if not font.is_file() or not bold.is_file():
        raise ValueError("The recorded Windows typeface is unavailable")
    clips = []
    chapters = []
    total = 0.0
    for index, (row, source, source_seconds, capture_path) in enumerate(rows, 1):
        start = max(0.0, row["start_seconds"])
        seconds = min(row["end_seconds"], source_seconds) - start
        title = out / f"{index:02d}-title.txt"
        caption = out / f"{index:02d}-caption.txt"
        title.write_bytes(f"{index:02d}. {row['title']}".encode("utf-8"))
        wrapped = textwrap.wrap(row["caption"], 118)
        if len(wrapped) > 2:
            raise ValueError("Caption needs more than two readable lines")
        caption.write_bytes("\n".join(wrapped).encode("utf-8"))
        clip = out / f"{index:02d}.mp4"
        # The entire viewport fits inside a 1920x900 content rectangle.
        # The header/footer are explanatory media, never edits to the app UI.
        vf = video_filter(title, caption, font, bold)
        run([args.ffmpeg, "-hide_banner", "-loglevel", "warning", "-nostdin", "-threads", "4", "-ss", str(start),
             "-i", str(source), "-t", str(seconds), "-vf", vf, "-an", "-c:v", "libx264",
             "-threads", "4", "-preset", "medium", "-crf", "17", "-movflags", "+faststart", str(clip)], out / f"{index:02d}-encode.log")
        clips.append(clip)
        chapters.append({"title": row["title"], "caption": row["caption"], "raw_start_seconds": start,
                         "raw_end_seconds": start + seconds, "source_capture": str(capture_path.resolve()),
                         "raw_video": str(source), "edit_start_seconds": total, "edit_end_seconds": total + seconds})
        total += seconds
    listing = out / "clips.ffconcat"
    listing.write_text("ffconcat version 1.0\n" + "".join(f"file '{c.as_posix()}'\n" for c in clips), encoding="utf-8")
    movie = out / "EM_and_RFIC_Studio_workflow.mp4"
    run([args.ffmpeg, "-hide_banner", "-loglevel", "warning", "-nostdin", "-safe", "0", "-f", "concat", "-i", str(listing),
         "-c", "copy", "-movflags", "+faststart", str(movie)], out / "concat.log")
    run([args.ffmpeg, "-hide_banner", "-v", "error", "-xerror", "-threads", "4", "-i", str(movie), "-f", "null", "-"], out / "decode.log")
    info = probe(args.ffprobe, movie)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    if video["codec_name"] != "h264" or (video["width"], video["height"]) != (1920, 1080):
        raise ValueError("Encoded video has unexpected codec or dimensions")
    observed = float(info["format"]["duration"])
    if abs(observed - total) > max(0.5, len(clips) / 24):
        raise ValueError("Encoded duration differs from the explicit edit")
    stills = out / "review"
    stills.mkdir()
    for index, row in enumerate(chapters, 1):
        at = (row["edit_start_seconds"] + row["edit_end_seconds"]) / 2
        run([args.ffmpeg, "-hide_banner", "-v", "error", "-nostdin", "-ss", str(at), "-i", str(movie),
             "-frames:v", "1", str(stills / f"{index:02d}.png")], out / f"{index:02d}-still.log")
    receipt = {"schema": "metahz.studio-video-edit/1", "source_capture": str(args.capture.resolve()),
               "primary_checkpoint_only": args.primary_checkpoint,
               "completed_review_clips_only": args.completed_review_clips, "review_source_notes": review_failure_notes,
               "continuation_capture": str(args.continuation_capture.resolve()) if args.continuation_capture else None,
               "raw_video": capture["raw_video"], "supplemental_capture": str(args.supplemental_capture.resolve()) if args.supplemental_capture else None,
               "video": str(movie), "seconds": observed, "dimensions": [1920, 1080],
               "native_job_counts": {family: sum(row.get("family") == family for row in native_jobs) for family in ("antenna", "circuit", "layout_em")},
               "native_jobs": native_jobs,
               "codec": "h264", "audio": False, "full_decode_passed": True, "chapters": chapters,
               "visual_review": "pending", "scope": "Edited actual UI footage; no numerical or physical qualification is inferred.",
               "editing": "All viewport content retained. Header/captions added outside the app image. Inter-chapter waiting/navigation omitted. Labelled read-only response reviews are placed beside their corresponding earlier evaluations; raw-source times are retained per clip."}
    (out / "EDIT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"video": str(movie), "seconds": observed, "chapters": len(chapters), "visual_review": "pending"}))


if __name__ == "__main__":
    main()
