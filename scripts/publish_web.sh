#!/usr/bin/env bash
# Put the project on the web at https://dummy-arm-watch.vercel.app (Vercel project dummy-arm-watch):
#   /        one page with everything: links, the README rendered, every project file to download
#   /app/    the app: the same app.py run inside the visitor's browser (stlite = Streamlit on Pyodide)
# No server is needed and anyone with the link can open it. Run: scripts/publish_web.sh   (needs vercel CLI, logged in)
# To build without publishing, and check the site on this computer first:
#   scripts/publish_web.sh --build-only   and then   python3 -m http.server 8800 -d .web-build   (open /app/)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/.web-build"
rm -rf "$OUT"; SITE="$OUT/app"; mkdir -p "$SITE/data"
cp "$ROOT/app.py" "$ROOT/features.py" "$SITE/"
cp "$ROOT/data/dummy_arm_clean_log.csv" "$SITE/data/"
mkdir -p "$SITE/models" && cp "$ROOT/models/shoulder_lift_m3.joblib" "$ROOT/models/shoulder_lift_m3_band.json" \
  "$ROOT/models/m3_comparison.csv" "$ROOT/models/m3_model_info.json" "$ROOT/models/m3_analysis.json" \
  "$ROOT/models/m3_new_runs.json" "$SITE/models/"
# The browser reads parquet with fastparquet, which breaks on the dot in "observation.state":
# the web copies name it "observation_state" (app.py renames it back).
"$ROOT/.venv/bin/python" - "$ROOT/data" "$SITE/data" <<'PY'
import sys, pathlib, pyarrow.parquet as pq
src, dst = map(pathlib.Path, sys.argv[1:])
for f in src.glob("*.parquet"):
    t = pq.read_table(f)
    pq.write_table(t.rename_columns([c.replace("observation.state", "observation_state") for c in t.column_names]), dst / f.name)
PY
cat > "$SITE/index.html" <<'HTML'
<!doctype html>
<html lang="he">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dummy Arm Watch</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@1.11.0/build/stlite.css" />
</head>
<body>
  <div id="root"></div>
  <script type="module">
    import { mount } from "https://cdn.jsdelivr.net/npm/@stlite/browser@1.11.0/build/stlite.js";
    mount({
      requirements: ["pandas", "fastparquet", "scikit-learn", "joblib"],
      entrypoint: "app.py",
      files: {
        "app.py": { url: "app.py" },
        "features.py": { url: "features.py" },
        "data/dummy_arm_clean.parquet": { url: "data/dummy_arm_clean.parquet" },
        "data/dummy_arm_clean_log.csv": { url: "data/dummy_arm_clean_log.csv" },
        "data/m3_predictions.parquet": { url: "data/m3_predictions.parquet" },
        "data/m3_new_runs_predictions.parquet": { url: "data/m3_new_runs_predictions.parquet" },
        "models/shoulder_lift_m3.joblib": { url: "models/shoulder_lift_m3.joblib" },
        "models/shoulder_lift_m3_band.json": { url: "models/shoulder_lift_m3_band.json" },
        "models/m3_comparison.csv": { url: "models/m3_comparison.csv" },
        "models/m3_model_info.json": { url: "models/m3_model_info.json" },
        "models/m3_analysis.json": { url: "models/m3_analysis.json" },
        "models/m3_new_runs.json": { url: "models/m3_new_runs.json" },
      },
    }, document.getElementById("root"));
  </script>
</body>
</html>
HTML
# The project page and the files (from the last commit, so it matches what was handed in)
mkdir -p "$OUT/files"
git -C "$ROOT" archive --format=zip --prefix=dummy-arm-watch/ -o "$OUT/files/dummy-arm-watch.zip" HEAD
git -C "$ROOT" archive HEAD | tar -x -C "$OUT/files"
python3 "$ROOT/scripts/project_page.py" "$ROOT/README.md" "$OUT/files" > "$OUT/index.html"
if [[ "${1:-}" == "--build-only" ]]; then echo "built in $OUT, not published"; exit 0; fi
vercel deploy --prod --yes --project dummy-arm-watch --cwd "$OUT" "$@"
