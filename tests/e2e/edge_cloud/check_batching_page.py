# SPDX-License-Identifier: Apache-2.0
"""Exercise the shipped offline HTML in a fresh Chromium profile (requires websocket-client)."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket


def until(predicate, timeout=35):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            value = predicate()
        except (FileNotFoundError, ConnectionError, urllib.error.URLError, IndexError):
            value = None
        if value:
            return value
        time.sleep(.08)
    raise TimeoutError("timed out waiting for browser state")


class Browser:
    def __init__(self, ws):
        self.ws = ws
        self.sequence = 0
        self.errors = []
        self.external = set()

    def command(self, method, params=None):
        self.sequence += 1
        request = self.sequence
        self.ws.send(json.dumps({"id": request, "method": method, "params": params or {}}))
        while True:
            event = json.loads(self.ws.recv())
            if event.get("method") == "Runtime.exceptionThrown":
                self.errors.append(event["params"]["exceptionDetails"])
            if event.get("method") == "Network.requestWillBeSent":
                url = event["params"]["request"]["url"]
                if url.startswith(("http:", "https:")):
                    self.external.add(url)
            if event.get("id") == request:
                if "error" in event:
                    raise RuntimeError(event["error"])
                return event["result"]

    def js(self, code):
        answer = self.command("Runtime.evaluate", {"expression": code, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in answer:
            raise RuntimeError(answer["exceptionDetails"])
        return answer.get("result", {}).get("value")

    def select(self, case, ordinal):
        self.js(f"""document.querySelector('#case').value={json.dumps(case)};
            document.querySelector('#case').dispatchEvent(new Event('change'));
            document.querySelector('#round').value='{ordinal}';
            document.querySelector('#round').dispatchEvent(new Event('change'));""")
        self.ready()

    def ready(self):
        def loaded():
            value = self.js("""({ready:document.querySelector('.instrument')?.dataset.busy==='false'
                && document.querySelectorAll('[data-rq-control^="token-"]').length===128
                && !document.querySelector('#loading').textContent,
                status:document.querySelector('#loading')?.textContent})""")
            if self.errors or (value.get("status") or "").startswith("回放加载失败"):
                raise AssertionError((value, self.errors))
            return value.get("ready", False)
        until(loaded)

    def check(self, code, name):
        if not self.js(code):
            raise AssertionError(name)

    def screenshot(self, path):
        result = self.command("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        path.write_bytes(base64.b64decode(result["data"]))


def exercise(browser, page, proof, screenshots, downloads):
    b = browser
    for domain in ("Page", "Runtime", "Network"):
        b.command(domain + ".enable")
    b.command("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
    b.command("Page.navigate", {"url": page.resolve().as_uri()})
    b.ready()
    b.check("""document.querySelector('#case').value==='combined'
        && document.querySelector('#saving').textContent==='58.45%'
        && document.querySelectorAll('script[type="application/octet-stream"]').length===18
        && document.querySelectorAll('#attempts tbody tr').length===27""", "offline summary")
    if screenshots:
        b.screenshot(screenshots / "desktop.png")
    runs = b.js("JSON.parse(document.getElementById('reportData').textContent).index.runs")
    results = {}
    for key, row in runs.items():
        b.select(row["case"], row["ordinal"])
        label = b.js("document.querySelector('#requestSource').textContent")
        if f"{row['source']} r{row['round']}" not in label:
            raise AssertionError(f"wrong run for {key}: {label}")
        expected = f"{row['cloud_ms']/1000:.2f} s"
        b.check(f"document.querySelector('#runStats').textContent.includes({json.dumps(expected)})", "real run time")
        b.check("document.querySelector('[data-rq-control=request]').options.length===64", "all requests")
        results[key] = expected
    b.select("combined", 2)
    b.js("document.querySelector('#cycle').click()")
    b.check("""document.querySelector('#detail h3').textContent.includes('B · 纯 decode')
           && document.querySelector('#detail').textContent.includes('继承 / 补入')
           && document.querySelectorAll('#detail details:not(.cycle-detail) tbody tr').length===4
           && document.querySelector('#detail .cycle-detail tbody tr.focus')
           && document.querySelector('#detail .cycle-detail').textContent.includes('冻结后仍在等待')""", "B, ranks and cycle queues")
    b.js("document.querySelector('#edgeGroup').click()")
    b.check("""document.querySelector('#detail h3').textContent.includes('末层')
          && document.querySelector('#detail').textContent.includes('2、4、6、8')
          && document.querySelectorAll('#detail [data-ri]').length>1""", "real multi-cut group")
    b.js("document.querySelector('#detail [data-ri]').click();document.querySelector('[data-rq-control=token-127]').click()")
    b.check("document.querySelector('.rq-stepmeta').textContent.includes('输出 #128')", "member and token drilldown")
    b.js("document.querySelector('#gap').click()")
    b.check("document.querySelector('#detail').textContent.includes('与就绪队列重叠')", "gap evidence")
    b.js("document.querySelector('#longItl').click()")
    b.check("document.querySelector('#detail h3').textContent.includes('最长相邻')", "longest ITL")
    b.js("""window.drawLabels={};window.origText=CanvasRenderingContext2D.prototype.fillText;
        CanvasRenderingContext2D.prototype.fillText=function(t,x,y,...rest){
            if(this.canvas.id==='tracks'&&x===5)window.drawLabels[t]=y;
            return window.origText.call(this,t,x,y,...rest)};
        document.querySelector('#ranks').click();document.querySelector('#wire').click();document.querySelector('#fit').click();""")
    until(lambda: b.js("Number.isFinite(window.drawLabels['代理 · 上行'])&&Number.isFinite(window.drawLabels['云卡 · rank 3'])"))
    # Native pointer input checks the actual hit testing and pointer capture path.
    b.js("document.querySelector('#tracks').scrollIntoView({block:'center'})")
    x, y = b.js("""(() => {const r=document.querySelector('#tracks').getBoundingClientRect();
        return [r.left+133+(r.width-142)*.52,r.top+window.drawLabels['代理 · 上行']];})()""")
    for kind in ("mousePressed", "mouseReleased"):
        b.command("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
    b.check("document.querySelector('#detail h3').textContent.includes('TCP 转发器')", "network block drilldown")
    b.check("document.querySelector('#gapList details').textContent.includes('最短驻留')", "TCP aggregate")
    x, y = b.js("""(async()=>{const e=document.querySelector('#trace-combined-2');
        const raw=Uint8Array.from(atob(e.textContent),c=>c.charCodeAt(0));
        const d=await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
        const ri=Number(document.querySelector('[data-rq-control=request]').value), t=d.requests[ri].received[64];
        const box=document.querySelector('#tracks').getBoundingClientRect();
        return [box.left+133+(box.width-142)*t/d.duration_ms, box.top+window.drawLabels['所选请求 · 收 token']];})()""")
    for kind in ("mousePressed", "mouseReleased"):
        b.command("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
    b.check("document.querySelector('#detail h3').textContent.includes('客户端收到 token')", "selected token lane")
    b.js("document.querySelector('#compare').click()")
    b.ready()
    b.check("document.querySelector('#runStats').textContent.includes('native r3')", "native aligned reference")
    b.select("native", 1)
    b.js("document.querySelector('#cycle').click()")
    b.check("""document.querySelector('#detail h3').textContent.includes('forward')
            && document.querySelector('#edgeGroup').disabled && document.querySelector('#compare').disabled""", "native only")
    b.select("prefix", 1)
    b.js("document.querySelector('#edgeGroup').click()")
    b.check("document.querySelector('#detail h3').textContent.includes('前缀')", "prefix ablation")
    b.js("document.querySelector('#attempts [data-trial=\"serial-3\"]').click()")
    b.ready()
    b.check("document.querySelector('#requestSource').textContent.includes('serial-extra1 r2')", "arrival audit navigation")
    b.js("document.querySelector('[data-chart-case=combined]').click()")
    b.ready()
    if b.js("document.querySelector('#compare').checked"):
        b.js("document.querySelector('#compare').click()")
        b.ready()
    b.js("document.querySelector('#fit').click();window.scrollTo(0,0)")
    b.command("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": False})
    until(lambda: b.js("document.querySelector('#tracks').getBoundingClientRect().width<390"))
    if screenshots:
        b.screenshot(screenshots / "mobile.png")
        b.js("document.querySelector('#timeline').scrollIntoView()")
        b.screenshot(screenshots / "mobile-timeline.png")
    if not b.js("document.documentElement.scrollWidth<=window.innerWidth+1"):
        excess = b.js("""Array.from(document.querySelectorAll('body *')).filter(n =>
            n.getBoundingClientRect().right>innerWidth+1 && !n.closest('.tablebox,.rq-tablescroll,.rq-tokenchart'))
            .slice(0,15).map(n=>[n.tagName,n.id,n.className,Math.round(n.getBoundingClientRect().right)])""")
        widths = b.js("""({viewport:innerWidth,root:document.documentElement.scrollWidth,
            wide:[...document.querySelectorAll('body *')].filter(n=>n.scrollWidth>n.clientWidth+5 && n.clientWidth)
            .map(n=>[n.tagName,n.id,n.className,n.clientWidth,n.scrollWidth,getComputedStyle(n).overflowX]).slice(0,60)})""")
        raise AssertionError(("mobile page width", excess, widths))
    b.check("document.querySelector('#matrix .tablebox').scrollWidth>=document.querySelector('#matrix .tablebox').clientWidth", "mobile tables")
    downloads.mkdir()
    b.command("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(downloads)})
    b.js("document.querySelector('#downloads button').click()")
    downloaded = until(lambda: (downloads / "qualified-summary.json").is_file())
    if not downloaded or len(json.loads((downloads / "qualified-summary.json").read_bytes())["cases"]) != 6:
        raise AssertionError("invalid offline summary download")
    b.js("""document.querySelector('#whichCode').value='2';
        document.querySelector('#whichCode').dispatchEvent(new Event('change'));""")
    b.check("document.querySelector('#sourceExcerpt').textContent.includes('def edge_tail_batch')", "measured code excerpt")
    b.js("document.querySelector('#saveCode').click()")
    until(lambda: (downloads / "worker.py").is_file())
    source = (downloads / "worker.py").read_bytes()
    expected_blob = b.js("JSON.parse(document.querySelector('#reportData').textContent).implementation.modules['worker.py'].blob")
    if hashlib.sha1(f"blob {len(source)}\0".encode() + source, usedforsecurity=False).hexdigest() != expected_blob:
        raise AssertionError("downloaded source differs from measured Git blob")
    if b.errors or b.external:
        raise AssertionError((b.errors, b.external))
    with page.open("rb") as html:
        digest = hashlib.file_digest(html, "sha256").hexdigest()
    record = {"browser": b.command("Browser.getVersion")["product"], "opened_via": "file://", "page_sha256": digest,
              "desktop": [1440, 1000], "mobile_viewport": [390, 844], "checked_rounds": results,
              "checked_features": ["64 requests and 128 outputs per run", "four-rank B and inherited members",
                                   "edge group across four cuts", "128th token waterfall", "internal gap evidence",
                                   "longest ITL", "TCP block and rank tracks", "native overlay", "native-only timeline",
                                   "prefix-only group", "top-up run selection", "mobile overflow", "cycle freeze queues",
                                   "selected client token lane", "TCP aggregate", "offline JSON download", "measured source download"],
              "uncaught_errors": b.errors, "external_requests": sorted(b.external)}
    proof.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("proof", type=Path)
    parser.add_argument("--browser", type=Path, default=Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="batch-report-browser-", ignore_cleanup_errors=True) as profile:
        process = subprocess.Popen([str(args.browser), "--headless=new", "--disable-gpu", "--no-first-run",
            "--no-default-browser-check", "--disable-background-networking", "--remote-debugging-address=127.0.0.1",
            "--remote-debugging-port=0", "--user-data-dir="+profile, "about:blank"], stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ws = None
        try:
            port = until(lambda: (Path(profile)/"DevToolsActivePort").read_text().splitlines()[0])
            tabs = until(lambda: json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2)))
            endpoint = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
            ws = websocket.create_connection(endpoint, suppress_origin=True, timeout=40, http_no_proxy=["localhost","127.0.0.1"])
            exercise(Browser(ws), args.page, args.proof, args.screenshots, Path(profile) / "exported-json")
        finally:
            if ws:
                try:
                    ws.send('{"id":999999,"method":"Browser.close"}')
                finally:
                    ws.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)


if __name__ == "__main__":
    main()
