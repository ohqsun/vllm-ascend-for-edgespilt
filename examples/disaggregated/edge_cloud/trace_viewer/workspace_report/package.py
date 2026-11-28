# SPDX-License-Identifier: Apache-2.0
"""Assemble a file:// report from verified trace chunks, including a portable ZIP."""

import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ASSETS = ("index.html", "report.css", "app.js", "interaction.js", "controls.js")
PROFILES = ("trace-thread", "trace-base", "trace-joint")


def assemble(output):
    output = Path(output)
    manifest = output / "data" / "manifest.js"
    script = manifest.read_text(encoding="utf8")
    prefix = "window.study="
    if not script.startswith(prefix) or not script.endswith(";"):
        raise ValueError("invalid report manifest")
    rows = json.loads(script[len(prefix) : -1])["rows"]
    chunks = [r["key"] for r in rows] + ["hw-" + mode for mode in PROFILES]
    if len(set(chunks)) != len(chunks):
        raise ValueError("duplicate trace key")
    files = [manifest] + [output / "data" / (key + ".js") for key in chunks]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    for name in ASSETS:
        shutil.copyfile(Path(__file__).with_name(name), output / name)
        files.append(output / name)
    target = output.with_name(output.name + ".zip")
    with NamedTemporaryFile(dir=target.parent, suffix=".zip", delete=False) as fp:
        temp = Path(fp.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for path in files:
                archive.write(path, path.relative_to(output).as_posix())
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    import sys

    print(assemble(sys.argv[1]))
