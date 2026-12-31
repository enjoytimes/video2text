#!/usr/bin/env bash
# Caption videos with video2text, one folder per video.
#
#   caption.sh [-c HINT] [--force] [--] FILE...
#
# For each FILE (video, audio or .srt): create <dir>/<stem>/ next to it, move the
# file in (skipped if it already sits in a folder named <stem>), then run
# video2text with --bilingual-md into that folder. A file whose report.json says
# "complete" for that same file is skipped unless --force; an unfinished run is
# simply run again (video2text resumes a saved recognition). The whole batch is
# checked before anything is moved. Files run one at a time (the models need the
# memory); a failure does not stop the batch.
# Ends with one "RESULT<TAB>status<TAB>folder" line per file.
set -uo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
[[ -f "$repo/pyproject.toml" ]] || { echo "error: video2text repo not found at $repo" >&2; exit 2; }

hint="" force=0 files=()
while (($#)); do
  case "$1" in
    -c) hint="${2:?-c needs a value}"; shift 2 ;;
    --force) force=1; shift ;;
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    --) shift; files+=("$@"); break ;;
    *) files+=("$1"); shift ;;
  esac
done
((${#files[@]})) || { echo "usage: caption.sh [-c HINT] [--force] [--] FILE..." >&2; exit 2; }

py() { (cd "$repo" && uv run --quiet python -I -c "$@"); }

# Output stem exactly as video2text names files (talk.en.srt / talk.english.SRT -> talk).
stem_of() {
  py 'import sys; from pathlib import Path; from video2text.srt import srt_stem
p = Path(sys.argv[1]); print(srt_stem(p) if p.suffix.lower() == ".srt" else p.stem)' "$1"
}

# "complete" only if report.json is a finished run for exactly this input file
# (same path, size and modification time) and every output it lists still exists.
report_status() {
  py 'import json, os, sys
from pathlib import Path
rep, inp = Path(sys.argv[1]), Path(sys.argv[2])
try:
    r = json.loads(rep.read_text(encoding="utf-8"))
except Exception:
    r = {}
if not isinstance(r, dict) or (r.get("video") or r.get("srt")) != str(inp):
    print("none"); raise SystemExit
status = r.get("status", "complete")  # reports from before "status" existed were written last
ident = r.get("input")
if ident is not None:
    st = inp.stat()
    if ident.get("size") != st.st_size or ident.get("mtime_ns", st.st_mtime_ns) != st.st_mtime_ns:
        status = "changed"
stem = rep.name[: -len(".report.json")]
outputs = r.get("outputs") or ["zh.md"]
if status == "complete" and not all((rep.parent / f"{stem}.{k}").is_file() for k in outputs):
    status = "incomplete"
print(status)' "$1" "$2"
}

statuses=() folders=() srcs=() bases=() stems=() keys=()
failed=0
# --- preflight: resolve every file and check the batch before moving anything ---
for f in "${files[@]}"; do
  [[ "$f" == -* ]] && f="./$f"   # "-clip.mp4" would be read as an option by dirname/basename
  status="" folder="$f"
  if [[ ! -f "$f" ]]; then
    echo "error: not a file: $f" >&2; status="missing"
  elif lower="$(tr '[:upper:]' '[:lower:]' <<<"$f")"; [[ "$lower" == *.en-zh.srt || "$lower" == *.ja-zh.srt ]]; then
    echo "error: $f is a bilingual subtitle file; pass the video or the single-language .srt" >&2; status="refused"
  else
    src="$(cd "$(dirname -- "$f")" && pwd)/$(basename -- "$f")"
    base="$(basename -- "$src")" parent="$(dirname -- "$src")"
    stem="$(stem_of "$src")" || stem=""
    if [[ -z "$stem" ]]; then
      echo "error: could not work out the output name for $f" >&2; status="failed"
    else
      [[ "$(basename -- "$parent")" == "$stem" ]] && folder="$parent" || folder="$parent/$stem"
      key="$folder/$stem"
      for j in "${!keys[@]}"; do
        if [[ "${keys[$j]}" == "$key" ]]; then
          # Which of the two is meant is the user's call: refuse both.
          echo "error: two inputs in this batch would both write $key.*" >&2
          status="conflict"; statuses[$j]="conflict"
        fi
      done
      # Another input with the same stem already lives in that folder (talk.mp4 vs talk.mov).
      if [[ -z "$status" && -d "$folder" ]]; then
        for other in "$folder/$stem".*; do
          [[ -f "$other" ]] || continue
          ob="$(basename -- "$other")"
          case "$ob" in
            "$base"|"$stem".en.srt|"$stem".zh.srt|"$stem".en-zh.srt|"$stem".ja-zh.srt|"$stem".*.md|"$stem".report.json|"$stem".16k.wav|."$stem".*) ;;
            *) echo "error: $folder already holds $ob; $base would overwrite its captions" >&2; status="conflict" ;;
          esac
        done
      fi
      keys+=("$key")
    fi
  fi
  [[ -n "$status" ]] && failed=1
  statuses+=("$status") folders+=("$folder") srcs+=("${src:-}") bases+=("${base:-}") stems+=("${stem:-}")
done

# --- run ---
for i in "${!files[@]}"; do
  [[ -n "${statuses[$i]}" ]] && continue
  src="${srcs[$i]}" base="${bases[$i]}" stem="${stems[$i]}" folder="${folders[$i]}"
  if [[ "$(dirname -- "$src")" != "$folder" ]]; then
    if [[ -e "$folder/$base" ]]; then
      echo "error: $folder/$base already exists; not overwriting" >&2
      statuses[$i]="conflict"; failed=1; continue
    fi
    if ! { mkdir -p -- "$folder" && mv -- "$src" "$folder/"; }; then
      statuses[$i]="failed"; failed=1; continue
    fi
  fi
  if [[ $force -eq 0 && "$(report_status "$folder/$stem.report.json" "$folder/$base")" == "complete" ]]; then
    echo "skip: $folder already has finished captions for $base (use --force to redo)" >&2
    statuses[$i]="skipped"; continue
  fi
  echo "=== $base -> $folder" >&2
  args=("$folder/$base" -o "$folder" --bilingual-md)
  [[ -n "$hint" ]] && args+=(-c "$hint")
  if (cd "$repo" && uv run video2text "${args[@]}"); then
    statuses[$i]="ok"
  else
    statuses[$i]="failed"; failed=1
  fi
done

for i in "${!files[@]}"; do printf 'RESULT\t%s\t%s\n' "${statuses[$i]}" "${folders[$i]}"; done
exit $failed
