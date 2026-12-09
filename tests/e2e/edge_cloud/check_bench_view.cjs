// SPDX-License-Identifier: Apache-2.0
// node check_bench_view.cjs timeline.html <split R1> <native R1> <split R2> <native R2>
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

(async () => {
    const [html, ...files] = process.argv.slice(2).map(f => path.resolve(f));
    assert.equal(files.length, 4);
    const browser = await chromium.launch({channel: process.env.BROWSER_CHANNEL || "chrome"});
    try {
        for (const width of [1440,390]) {
            const context = await browser.newContext({offline:true, viewport:{width,height:900}});
            const page = await context.newPage();
            const errors = [];
            page.on("pageerror", e => errors.push(e.message));
            await page.goto(pathToFileURL(html).href);
            const ready = () => page.waitForFunction(() => !!pair.ref && ui.lanes.some(l=>l.type==="header"),null,{timeout:90000});
            await page.locator("#files").setInputFiles(files.slice(0,2));
            await ready();
            assert.equal(await page.locator("#run option").count(),2);
            assert.match(await page.locator("#comparison").innerText(),/输出 token/);
            await page.click("#gap");
            assert.equal(JSON.parse(await page.locator("#event").innerText()).空档.kind,"internal");
            await page.click("#locate");
            assert.ok(JSON.parse(await page.locator("#event").innerText()).动作.length);
            await page.selectOption("#phase","decode");
            await page.click("#focus");
            assert.ok(JSON.parse(await page.locator("#waterfall").innerText()).请求);
            await page.click("#first");
            await page.click("#all");
            // Pick one actual CPU event and one device rank using known event coordinates.
            await page.selectOption("#phase","all");
            for(const kind of ["host","rank"]) {
                const point=await page.evaluate(async kind=>{
                    const lane=ui.lanes.find(l=>l.backend==="main"&&l.entries?.some(e=>e.kind===kind&&e.e>e.s));
                    const e=lane.entries.find(e=>e.kind===kind&&e.e>e.s);
                    ui.focus(e.s,e.e);await new Promise(requestAnimationFrame);await new Promise(requestAnimationFrame);
                    return {x:ui.x((e.s+e.e)/2),y:lane.y+lane.height/2};
                },kind);
                await page.locator("#tracks").click({position:point});
                const event=JSON.parse(await page.locator("#event").innerText());
                assert.ok(event.动作.ranks.length);
            }
            await page.locator("#files").setInputFiles(files.slice(2));
            await page.waitForFunction(()=>catalog.size===4);
            await page.selectOption("#run",{index:2});
            await page.waitForFunction(()=>pair.main.trial===pair.ref?.trial && runKey(pair.main)===$("run").value);
            assert.equal(await page.locator("#run option").count(),4);
            await page.selectOption("#ref","");
            await page.waitForFunction(()=>pair.main&&!pair.ref);
            await page.locator("#files").setInputFiles({name:"bad.json",mimeType:"application/json",buffer:Buffer.from("{}")});
            await page.waitForFunction(()=>$("messages").textContent.includes("schema"));
            assert.equal(await page.locator("#run option").count(),4);
            assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true);
            await page.locator("summary").first().click();
            const download=page.waitForEvent("download");
            await page.click("#saveConfig");
            assert.equal((await download).suggestedFilename(),"experiment.json");
            await page.click("#clear");
            assert.equal(await page.locator("#run option").count(),0);
            assert.deepEqual(errors,[]);
            await context.close();
            console.log("Offline viewer passed at "+width+" px");
        }
    } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
