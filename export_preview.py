"""Export a self-contained, prerecorded demo using the trained artifact."""

import argparse
import json
from pathlib import Path
import re

from artifact import load_artifact
from data import demo_batch
from monitor import monitor

STATIC = Path(__file__).resolve().parent


def export(artifact_path: Path, output: Path) -> None:
    artifact = load_artifact(artifact_path)
    replay = {"/model-card": {k: artifact[k] for k in ("model_version", "artifact_sha256", "report")}}
    for scenario in ("stable", "shifted"):
        replay[f"/demo/batches/{scenario}"] = monitor(demo_batch(scenario), artifact["monitor"])
    html = (STATIC / "live-dashboard.html").read_text()
    css = (STATIC / "demo.css").read_text()
    js = (STATIC / "demo.js").read_text()
    js = "const replay = " + json.dumps(replay).replace("<", "\\u003c") + ";\n" + js
    html = html.replace('<link rel="stylesheet" href="/assets/demo.css">', f'<style>\n{css}\n</style>')
    html = html.replace('<script defer src="/assets/demo.js"></script>', "")
    html = html.replace('<a href="/docs">Explore the API ↗</a>', "<p><strong>Prerecorded replay.</strong> Buttons display saved outputs of the seeded run. This page does not call an API or train a model.</p>")
    html = html.replace("Run one 256-event batch", "Compare saved outputs for a 256-event batch")
    html = re.sub(
        r'<section class="panel" aria-labelledby="score-title">.*?</section>',
        '<section class="panel"><div class="aside-heading">03 / LIVE MODEL</div>'
        '<h2>Want to score your own event?</h2>'
        '<p>Run the FastAPI demo locally with the commands in the repository README.</p></section>',
        html, flags=re.DOTALL,
    )
    html = html.replace("</body>", f"<script>\n{js}\n</script>\n</body>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=Path("build/model.json"))
    parser.add_argument("--output", type=Path, default=Path("index.html"))
    args = parser.parse_args()
    export(args.artifact, args.output)
    print(f"Wrote prerecorded replay: {args.output}")


if __name__ == "__main__":
    main()
