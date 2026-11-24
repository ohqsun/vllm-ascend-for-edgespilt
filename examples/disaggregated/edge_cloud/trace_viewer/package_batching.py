# SPDX-License-Identifier: Apache-2.0
"""Package the standalone HTML and verified source event archives for offline transfer."""

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

from .batching_data import file_digest


def package(evidence, page, output):
    evidence = evidence.resolve()
    manifest = evidence / "SHA256SUMS"
    inputs = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, raw = line.split("  ", 1)
        name = PurePosixPath(raw)
        path = (evidence / name).resolve()
        if name.is_absolute() or ".." in name.parts or "\\" in raw or not path.is_relative_to(evidence):
            raise ValueError("archive manifest names files outside the experiment")
        if file_digest(path) != digest:
            raise ValueError(f"archived evidence checksum differs for {name}")
        inputs[name.as_posix()] = path
    inputs["SHA256SUMS"] = manifest
    inputs["verification.json"] = evidence / "verification.json"
    digest = file_digest(page)
    qa_path = evidence / "web-qa.json"
    if qa_path.is_file() and json.loads(qa_path.read_bytes()).get("page_sha256") == digest:
        inputs["web-qa.json"] = qa_path
    verification = json.loads(inputs["verification.json"].read_bytes())
    required = {"qualified-summary.json", "suffix-audit-all.json", "runtime-source.tar.gz",
                "analysis-source.tar.gz", "source-ids.json"}
    archives = [name for name in inputs if name.startswith("raw/") and name.endswith(".tar.gz")]
    if not required.issubset(inputs) or len(archives) != verification["archives"]:
        raise ValueError("the evidence manifest does not cover the reported archives")
    destination = output.resolve()
    if destination == page.resolve() or destination in inputs.values():
        raise ValueError("the output archive would overwrite a source file")
    instructions = (
        "# Ascend 端侧合批实验的离线阅读包\n\n"
        "解压后，用支持 gzip DecompressionStream 的浏览器打开 [index.html](index.html)。"
        "HTML 本身已内嵌时间线、汇总与端侧实现代码，单独复制也能阅读。\n\n"
        f"- 汇总保留 {verification['formal_replays']} 轮的提交偏差。"
        f"时间线提供 {verification['selected_formal_replays']} 轮入选回放，"
        "每个配置的回放选择器显示原始实验来源与轮号。\n"
        "- 点击一个 A/B 层段可查看同周期各段的继承、补入和冻结后排队。点击一个端侧批可查看实际成员。"
        "单请求页可定位 128 个输出 token 和各自的工作步骤。\n"
        "- “优化实现与收益”包含前缀、末层、两项组合的测量及实测版本的源代码。"
        "页面内可查看关键函数，亦可下载完整 Python 模块。\n"
        "- [逐轮对照](evidence/qualified-summary.json)、[输出核对](evidence/verification.json)、"
        "[设备事件审计](evidence/suffix-audit-all.json) 和 [原始回放](evidence/raw/) 随包提供。\n"
        "- [运行源码快照](evidence/runtime-source.tar.gz)、[分析源码快照](evidence/analysis-source.tar.gz)、"
        "[文件级源码标识](evidence/source-ids.json) 和 [原始证据文件摘要](evidence/SHA256SUMS) 可用于复核。\n"
    )
    if "web-qa.json" in inputs:
        instructions += "- 本版的离线浏览器检查见 [web-qa.json](evidence/web-qa.json)。\n"
    instructions += f"\n本包 index.html 的 SHA-256 为 {digest}。\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as bundle:
            bundle.write(page, "index.html")
            bundle.writestr("阅读说明.md", instructions)
            for name, path in sorted(inputs.items()):
                compression = zipfile.ZIP_STORED if name.endswith(".gz") else zipfile.ZIP_DEFLATED
                bundle.write(path, "evidence/" + name, compress_type=compression)
        with zipfile.ZipFile(temporary) as bundle:
            bad = bundle.testzip()
            if bad is not None:
                raise ValueError(f"packaged file failed CRC verification: {bad}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("page", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    package(args.evidence, args.page, args.archive)
    print(f"{args.archive} ({args.archive.stat().st_size:,} bytes)")
