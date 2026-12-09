/* SPDX-License-Identifier: Apache-2.0 */
"use strict";
const $ = id => document.getElementById(id);
const T = window.TraceTimeline;
const catalog = new Map();
let pair = {}, generation = 0, importing = 0;
const fmt = n => Number.isFinite(n) ? n.toLocaleString("zh-CN",{maximumFractionDigits:3}) : "—";
const json = (id,value) => { $(id).textContent = JSON.stringify(value,null,2); };
const option = (select, value, label) => select.add(new Option(label, value));
const p95 = a => a.sort((x,y)=>x-y)[Math.ceil(a.length*.95)-1];
const runKey = d => [d.backend,d.origin_ns,d.trace_sha256,d.trial].join("/");
$("editor").value=$("preset").textContent.trim();
function configText(text){
    const c=JSON.parse(text);
    if(c?.schema!==1 || !Array.isArray(c.cases) || !c.workload || !c.layout)throw Error("请选择包含 cases、workload、layout 的实验配置");
    return JSON.stringify(c,null,2)+"\n";
}
$("openConfig").onchange=async()=>{
    const file=$("openConfig").files[0];if(!file)return;
    try{$("editor").value=configText(await file.text());$("cfgmsg").textContent="已读取 "+file.name;}
    catch(e){$("cfgmsg").textContent=e.message;}
    $("openConfig").value="";
};
$("saveConfig").onclick=()=>{
    try{
        const text=configText($("editor").value), a=document.createElement("a");
        a.href=URL.createObjectURL(new Blob([text],{type:"application/json"}));a.download="experiment.json";a.click();
        setTimeout(()=>URL.revokeObjectURL(a.href),2000);$("cfgmsg").textContent="已导出配置。可使用 bench check 检查路由、容量和请求参数。";
    }catch(e){$("cfgmsg").textContent="配置无效 · "+e.message;}
};
function lanes(d) {
    const host = [], split = d.backend === "fixed-ab";
    const missing = (title,description) => ({title,description,type:"missing",height:25});
    if (split) {
        const cols=Object.fromEntries(d.step_columns.map((v,i)=>[v,i]));
        const ingress=[];
        for (const [ri,q] of d.requests.entries()) for (const [si,step] of q.steps.entries()) {
            const s=step[cols.ingress], e=step[cols.enqueued];
            if(Number.isFinite(s)&&Number.isFinite(e))ingress.push({s,e,ri,si,phase:step[cols.phase],kind:"ingress",color:"#917151"});
        }
        host.push(T.intervalLane("云收包 → 入队",ingress,"span"));
        for (const [label,start,end] of [["选批与冻结","prep","freeze"],["提交调用","submit","returned"]]) {
            const entries=[], seen=new Set();
            d.actions.forEach((a,idx)=>{
                if (!Number.isFinite(a[start]) || !Number.isFinite(a[end])) return;
                const key=[a.cycle,a[start],a[end]].join("/");
                if (!seen.has(key)) entries.push({s:a[start],e:a[end],idx,kind:"host",color:"#976e94",phase:a.group_submit?null:a.phase});
                seen.add(key);
            });
            host.push(entries.length ? T.intervalLane("云 CPU · "+label,entries,"span") : missing("云 CPU · "+label,"该轮未采集起止时间"));
        }
    } else host.push(missing("原生 CPU · 调度","该轮未采集主机调度起止时间"));
    const base = T.collect(d,true,!!d.link_chunks.length,host);
    if (!d.link_chunks.length) base.push(missing("链路分块","该轮未采集代理分块区间"));
    const cards = d.design?.physical_cloud || d.design?.cloud_devices;
    for (const l of base) {
        if (l.title.startsWith("云 NPU · rank ") && cards) {
            const i=Number(l.title.split(" ").pop());
            l.title="云 "+(d.design?.physical_cloud?"物理卡 ":"可见卡 ")+cards[i]+" · rank "+i;
        }
        if (l.queue) {
            l.title="就绪 · "+d.cuts.join("/");
            l.description+="；列顺序为切点 "+d.cuts.join(" / ");
        }
    }
    if (!split || !d.groups?.length) return base;
    const result=[], ix=Object.fromEntries(d.step_columns.map((f,i)=>[f,i]));
    for (const [card,cuts] of d.groups) {
        const batches=new Map();
        for (const [ri,q] of d.requests.entries()) {
            if ((q.card ?? (cuts.includes(q.cut)?card:null)) !== card) continue;
            for (const [si,step] of q.steps.entries()) {
                for (const kind of ["prefix","tail"]) {
                    const s=step[ix[kind+"_start"]], e=step[ix[kind+"_end"]];
                    if (!Number.isFinite(s)||!Number.isFinite(e)) continue;
                    const key=[kind,s,e].join("/");
                    if (!batches.has(key)) batches.set(key,{s,e,kind:"edge_rpc",method:kind,card,
                        phase:step[ix.phase],color:T.colors[kind],members:[]});
                    const batch=batches.get(key);
                    if(batch.phase!==step[ix.phase])batch.phase="mixed";
                    batch.members.push([ri,si]);
                }
            }
        }
        for (const [kind,label] of [["prefix","前缀"],["tail","末层"]])
            result.push(T.intervalLane("端 "+card+" · "+label+" RPC",[...batches.values()].filter(b=>b.method===kind),"span"));
    }
    return [...result,...base.filter(l=>!l.title.startsWith("端卡 RPC"))];
}
function inspect(e,side,lane) {
    const d=pair[side], a=d.actions[e.idx], fields={回放:d.label,泳道:lane,原点_ns:d.origin_ns};
    if (Number.isFinite(e.s)) Object.assign(fields,{开始_ms:e.s,结束_ms:e.e,跨度_ms:e.e-e.s});
    if (["host","action","rank"].includes(e.kind)) {
        Object.assign(fields,{来源:d.backend==="native"?"rank-*.jsonl / native_batch":"cloud.jsonl / plan、completed",
            动作:a,rank字段:d.rank_columns,所选rank:e.rank,
            成员:a.members.map(([ri,si],i)=>[d.requests[ri].id,si,i<(a.inherited||0)?"继承":"加入或调度"])});
    } else if(e.kind==="gap") {
        const g=d.gaps[e.idx];
        Object.assign(fields,{空档:g,前一动作:d.actions[g.left]?.stage,后一动作:d.actions[g.right]?.stage,
            前轮次:d.actions[g.left]?.cycle,后轮次:d.actions[g.right]?.cycle});
    } else if (e.kind==="link") Object.assign(fields,{来源:"link-chunks.jsonl",字段:d.link_chunk_columns,记录:d.link_chunks[e.idx]});
    else if (e.kind==="edge_rpc") Object.assign(fields,{端卡:e.card,来源:"端侧 prefix/tail 主机起止记录",成员:e.members.map(([r,s])=>[d.requests[r].id,s])});
    else if (e.ri!=null) Object.assign(fields,{请求:d.requests[e.ri].id,步:e.si,token序号:e.token==null?null:e.token+1});
    else Object.assign(fields,{说明:e.description,值:e.point,最近变化_ms:e.changed});
    json("event",fields);
}
const ui = new T.Timeline(inspect,(a,b)=>{$("window").textContent="共同视窗　"+fmt(a)+" – "+fmt(b)+" ms";},
    {collect:lanes,title:(d,side)=>(side==="main"?"主回放　":"对照　")+d.label,shadeOutside:true});
async function read(file) {
    const magic=new Uint8Array(await file.slice(0,2).arrayBuffer());
    let stream=file.stream();
    if (magic[0]===31 && magic[1]===139) {
        if (!window.DecompressionStream) throw Error("浏览器缺少 gzip 解码，可将文件解压为 JSON 再载入");
        stream=stream.pipeThrough(new DecompressionStream("gzip"));
    }
    const d=await new Response(stream).json();
    if (d?.schema!==1 || d.time_unit!=="ms" || !["fixed-ab","native"].includes(d.backend) ||
        !Number.isFinite(d.duration_ms) || d.duration_ms<=0 || !d.actions?.length || !d.requests?.length ||
        !d.trace_sha256 || !d.summary || !d.origin_ns || !d.link ||
        !["step_columns","rank_columns","queue","client_pending","gaps","cuts","link_chunks","link_chunk_columns"].every(k=>Array.isArray(d[k])))
        throw Error("需要 schema 1 的完整时间线，包含设备区间、请求和计时单位 ms");
    d.label ||= [d.experiment || file.name,d.condition || d.backend,d.trial].join(" / ");
    return d;
}
function metadata(d,file) {
    return {file,label:d.label,backend:d.backend,trace:d.trace_sha256,work:d.workload_sha256,delay:d.link.one_way_ms,
        repeat:d.trial.match(/(?:^|-)r(\d+)$/)?.[1],tp:d.tp,model:d.design?.model,dtype:d.design?.dtype,trial:d.trial,
        experiment:d.experiment,checkpoint:d.service_config?.checkpoint};
}
function match(a,b) {
    return a && b && a.backend!=="native" && b.backend==="native" && a.trace===b.trace && a.delay===b.delay &&
        a.tp===b.tp && a.model===b.model && a.dtype===b.dtype && a.repeat===b.repeat &&
        (!a.checkpoint || !b.checkpoint || a.checkpoint===b.checkpoint);
}
function selectRef() {
    const k=$("run").value, a=catalog.get(k);
    const matches=[...catalog].filter(([id,b])=>id!==k && match(a,b));
    $("ref").value=(matches.find(([,b])=>a.experiment===b.experiment)||matches[0])?.[0]||"";
}
function menu() {
    const k=$("run").value, old=$("ref").value;
    $("run").replaceChildren(); $("ref").replaceChildren();option($("ref"),"","无对照");
    for (const [id,m] of catalog) for (const select of [$("run"),$("ref")]) option(select,id,m.label);
    const newCandidate=catalog.get(k)?.backend==="native" && !old &&
        [...catalog].find(([,m])=>match(m,catalog.get(k)));
    $("run").value=newCandidate?.[0] || (catalog.has(k)?k:([...catalog].find(([,m])=>m.backend!=="native")||[...catalog][0]||[""])[0]);
    if(old && catalog.has(old)) $("ref").value=old; else selectRef();
}
$("files").onchange=async()=>{
    const batch=++importing, errors=[];
    const files=[...$("files").files];$("files").value="";$("feedback").textContent="正在读取实验文件…";
    for(const file of files) {
        try {
            const d=await read(file);if(batch!==importing)return;
            catalog.set(runKey(d),metadata(d,file));
        } catch(e){if(batch!==importing)return;errors.push(file.name+" · "+e.message);}
    }
    if(batch!==importing)return;
    $("messages").textContent=errors.join("\n");
    $("feedback").textContent="已载入 "+catalog.size+" 次独立回放";
    menu();await display();
};
async function display() {
    const id=++generation,k=$("run").value,r=$("ref").value;
    if(!k)return;
    try {
        const keys=[k,...(r&&r!==k?[r]:[])];
        const loaded=await Promise.all(keys.map(key=>Object.values(pair).find(d=>runKey(d)===key) || read(catalog.get(key).file)));
        if(id!==generation)return;
        pair={main:loaded[0]};if(loaded.length===2)pair.ref=loaded[1];
        $("work").classList.remove("hidden");
        $("ref").querySelectorAll("option").forEach(o=>o.disabled=o.value===k);
        $("comparison").textContent=comparison(loaded);
        ui.setPair(pair,"both");
        $("side").replaceChildren();for(const [s,d] of Object.entries(pair))option($("side"),s,d.label);
        const cycles=new Map();
        for(const a of pair.main.actions) {
            if(!cycles.has(a.cycle))cycles.set(a.cycle,new Set());
            cycles.get(a.cycle).add(a.phase);
        }
        $("cycle").replaceChildren();for(const [n,p] of cycles)option($("cycle"),n,n+" · "+[...p].join("/"));
        $("gap").disabled=!pair.main.gaps.some(g=>g.kind==="internal");
        $("event").textContent="点击泳道中的区间查看原始字段和成员。";
        requests();metrics();
        json("config",loaded.map(d=>({回放:d.label,后端:d.backend,原点_ns:d.origin_ns,trace_sha256:d.trace_sha256,
            负载签名:d.workload_sha256,TP:d.tp,切点:d.cuts,单向延迟_ms:d.link.one_way_ms,服务实测配置:d.service_config,配置:d.design||"归档未附完整配置"})));
    }catch(e){if(id===generation){$("work").classList.add("hidden");$("messages").textContent="绘制失败 · "+e.message;}}
}
function comparison(ds) {
    if(ds.length===1)return "当前显示单个回放。载入同负载、同延迟和同轮号的原生数据可自动配对。";
    const [a,b]=ds, differences=[];
    if(a.trace_sha256!==b.trace_sha256)differences.push(a.workload_sha256 && a.workload_sha256===b.workload_sha256?
        "工作负载匹配，原始轨迹的切点或序列化不同":"请求轨迹 SHA-256 不同");
    for(const [key,x,y] of [["单向延迟",a.link.one_way_ms,b.link.one_way_ms],["TP",a.tp,b.tp],
        ["模型路径",a.design?.model,b.design?.model],["精度",a.design?.dtype,b.design?.dtype]])if(x!==y)differences.push(key+"不同");
    const header=d=>JSON.stringify(d.design?.physical_cloud||d.design?.cloud_devices||null);
    if(header(a)!==header(b))differences.push("云卡映射不同");
    if(a.service_config?.checkpoint!==b.service_config?.checkpoint)differences.push("checkpoint 签名不同或缺失");
    if(a.trial!==b.trial)differences.push("实际轮号或条件标签不同");
    if(!a.design?.model || !b.design?.model)differences.push("归档缺少模型配置");
    const tokens=new Map(b.requests.map(q=>[q.id,q.tokens]));
    const same=a.requests.filter(q=>{const other=tokens.get(q.id);return other?.length===q.tokens.length&&q.tokens.every((t,i)=>t===other[i]);}).length;
    return (differences.length?"对照差异　"+differences.join("；"):"请求轨迹、轮次、TP、模型路径、精度与配置延迟匹配。")+
        "　输出 token 全序列一致的请求 "+same+" / "+a.requests.length+"（对照 "+b.requests.length+"）。";
}
function metrics() {
    const t=$("metrics"), ds=Object.values(pair);t.replaceChildren();
    function row(vals,header=false){const r=t.insertRow();for(const v of vals){const cell=document.createElement(header?"th":"td");cell.textContent=v;r.append(cell);}}
    row(["指标",...ds.map(d=>d.label)],true);
    const add=(name,f)=>row([name,...ds.map(d=>fmt(f(d)))]);
    add("观测墙钟 / ms",d=>d.duration_ms);
    for(const [key,title] of [["cloud_ms","累计云执行"],["busy_union_ms","云覆盖并集"],["leading_ms","前导空档"],["internal_gap_ms","内部空档"],["trailing_ms","尾部空档"]])
        add(title+" / ms",d=>d.summary[key]);
    for(const [same,label] of [[true,"轮内"],[false,"轮间"]])
        add("云"+label+"空档 / ms",d=>d.gaps.reduce((n,g)=>n+(g.kind==="internal"&&
            (d.actions[g.left].cycle===d.actions[g.right].cycle)===same?g.end-g.start:0),0));
    add("时钟误差上界 / µs",d=>d.summary.clock_error_us_max);
    const clients=new Set(ds.flatMap(d=>d.requests.map(q=>q.edge)));
    for(const edge of clients) {
        const group=d=>d.requests.filter(q=>q.edge===edge);
        add(edge+" · TTFT P95 / ms",d=>p95(group(d).map(q=>q.received[0]-q.submitted)));
        add(edge+" · ITL P95 / ms",d=>p95(group(d).flatMap(q=>q.received.slice(1).map((t,i)=>t-q.received[i]))));
    }
}
function requests(){
    const d=pair[$("side").value];$("request").replaceChildren();
    d.requests.forEach((q,i)=>option($("request"),i,q.id+" · 切 "+q.cut));$("step").value=0;stepView(false);
}
function stepView(focus){
    const side=$("side").value,d=pair[side],ri=Number($("request").value),q=d.requests[ri];
    const i=Math.max(0,Math.min(q.steps.length-1,Math.trunc(Number($("step").value)||0)));
    $("step").max=q.steps.length-1;$("step").value=i;
    const fields=Object.fromEntries(d.step_columns.map((k,j)=>[k,q.steps[i][j]]));
    json("waterfall",{请求:q.id,入口:q.edge,切点:q.cut,端卡:q.card,输入token:q.prompt,输出token:q.received.length,
        TTFT_ms:q.received[0]-q.submitted,提交_ms:q.submitted,工作步:i,打点:fields,会话打点:q.session});
    if(focus){const acts=fields.actions.map(idx=>d.actions[idx]);ui.markRequest(side,ri);
        ui.focus(fields.prefix_queue??acts[0].start,fields.token_time??fields.done??acts.at(-1).end);}
}
$("run").onchange=()=>{selectRef();display();};$("ref").onchange=display;
$("clear").onclick=()=>{++generation;++importing;catalog.clear();pair={};ui.pair=null;ui.cache.clear();ui.lanes=[];menu();
    $("work").classList.add("hidden");$("comparison").textContent=$("messages").textContent="";$("feedback").textContent="已清空。";};
$("side").onchange=requests;$("request").onchange=()=>{$("step").value=0;stepView(false);};
$("step").onchange=()=>stepView(false);$("focus").onclick=()=>stepView(true);
$("phase").onchange=()=>{ui.phase=$("phase").value;ui.redraw();};
$("all").onclick=()=>ui.fit();$("plus").onclick=()=>ui.zoom(.5);$("minus").onclick=()=>ui.zoom(2);
$("first").onclick=()=>ui.range(0,Object.values(pair).reduce((mx,d)=>d.requests.reduce((m,q)=>Math.max(m,q.received[0]),mx),0));
$("locate").onclick=()=>{const actions=pair.main.actions.filter(a=>String(a.cycle)===$("cycle").value);
    ui.focus(Math.min(...actions.map(a=>a.prep??a.start)),Math.max(...actions.map(a=>a.retire??a.end)));
    json("event",{轮次:actions[0].cycle,动作:actions.map(a=>({层段:a.stage,相位:a.phase,开始_ms:a.start,结束_ms:a.end,成员数:a.members.length}))});};
$("gap").onclick=()=>{const d=pair.main;let idx=-1;
    d.gaps.forEach((g,i)=>{if(g.kind==="internal"&&(idx<0||g.end-g.start>d.gaps[idx].end-d.gaps[idx].start))idx=i;});
    if(idx>=0){const g=d.gaps[idx];ui.focus(g.start,g.end);inspect({kind:"gap",idx,s:g.start,e:g.end},"main","最大内部空档");}};
