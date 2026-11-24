/* SPDX-License-Identifier: Apache-2.0 */
(() => {
    "use strict";
    const $=id=>document.getElementById(id), H=JSON.parse($("metadata").textContent);
    const {Timeline,colors,cutColors}=window.TraceTimeline;
    const escape=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
    const F=(x,p=1)=>Number.isFinite(x)?x.toLocaleString("en-US",{minimumFractionDigits:p,maximumFractionDigits:p}):"—";
    const sec=(ms,p=2)=>F(ms/1000,p)+" s", ms=(v,p=2)=>F(v,p)+" ms", pct=(v,w)=>F(100*v/w,1)+"%";
    const backendName=b=>b==="native"?"原生 TP4":"固定 A→B";
    const P={prefill:"纯 prefill",decode:"纯 decode",mixed:"混合批"};
    const table=(headers,rows)=>'<div class="table-wrap"><table><thead><tr>'+headers.map(h=>"<th>"+h+"</th>").join("")+"</tr></thead><tbody>"+rows.map(row=>"<tr>"+row.map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("")+"</tbody></table></div>";
    const dl=rows=>"<dl>"+rows.map(([k,v])=>"<dt>"+escape(k)+"</dt><dd>"+escape(v)+"</dd>").join("")+"</dl>";
    const tag=(color,txt)=>'<span><i class="swatch" style="background:'+color+'"></i>'+escape(txt)+'</span>';
    const state={delay:10,view:"fixed-ab",req:"fixed-ab",gap:"fixed-ab",pair:null,ri:0,si:0};
    let serial=0;
    const cache=new Map();
    async function readDataset(delay,backend) {
        const key=backend+"-40rps-d"+delay+"-r1";
        if(!cache.has(key))cache.set(key,(async()=>{
            if(!window.DecompressionStream)throw Error("此浏览器未提供 gzip 解压，可使用新版 Edge、Chrome 或 Firefox 打开。");
            const bytes=Uint8Array.from(atob($("data-"+key).textContent.trim()),c=>c.charCodeAt(0));
            const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
            return new Response(stream).json();
        })());
        return cache.get(key);
    }
    const tl=new Timeline(showEvent,(l,r)=>{$("rangeText").textContent=F(l/1000,3)+" – "+F(r/1000,3)+" s";});
    function metrics() {
        const s=state.pair["fixed-ab"].summary,n=state.pair.native.summary;
        const values=[
            ["分段 / 原生云时间",F(s.cloud_ms/n.cloud_ms,2)+"×",sec(s.cloud_ms)+" / "+sec(n.cloud_ms)],
            ["分段云内部空档",sec(s.internal_gap_ms),pct(s.internal_gap_ms,s.wall_ms)+" 的客户端观察窗口"],
            ["首 token 延迟 P95",sec(s.ttft_ms.p95),"原生 "+sec(n.ttft_ms.p95)],
            ["相邻 token 间隔 P95",ms(s.itl_ms.p95,0),"原生 "+ms(n.itl_ms.p95,1)]
        ];
        $("kpis").innerHTML=values.map(([label,value,sub])=>'<div class="kpi"><span class="label">'+label+'</span><strong>'+value+'</strong><small>'+sub+'</small></div>').join("");
    }
    function setView(b,fit=true) {
        state.view=b;document.querySelectorAll("[data-view]").forEach(x=>x.setAttribute("aria-pressed",x.dataset.view===b));
        tl.setView(b,fit);if(b!=="both"){state.req=b;state.gap=b;$("gapBackend").value=b;$("reqBackend").value=b;}
        if(!state.pair)return;
        const focusData=state.pair[b==="native"?"native":"fixed-ab"];
        $("largestGap").disabled=!focusData.gaps.some(g=>g.kind==="internal");
        renderGaps();renderRequest();legend();
        const primary=b==="native"?"native":"fixed-ab", a=state.pair[primary].actions[0];
        if(a)showEvent({kind:"action",idx:0,s:a.start,e:a.end},primary,"首个设备事件");
    }
    function legend(){
        const b=state.view,items=b==="native"?[]:[tag(colors.A1,"A1"),tag(colors.A2,"A2"),tag(colors.A3,"A3"),tag(colors.B,"B")];
        if(b!=="fixed-ab")items.push(tag(colors.forward,"forward"),tag(colors.sample,"sample"));
        items.push(tag(colors.gap,"云组内部空档"));
        if(b!=="native")state.pair["fixed-ab"].cuts.forEach((c,i)=>items.push(tag(cutColors[i],"队列 c="+c)));
        $("legend").innerHTML=items.join("")+"<span>远景按每个像素内的真实时间覆盖比例着色</span>";
    }
    function showEvent(e,backend,title) {
        const d=state.pair?.[backend];if(!d)return;
        let heading=title,more="",fields=[["起点",ms(e.s,3)],["终点",ms(e.e,3)],["经过",ms(e.e-e.s,3)]];
        const memberLinks=[];
        if(e.kind==="action"||e.kind==="rank"||e.kind==="prep"){
            const a=d.actions[e.idx];heading=e.kind==="rank"?"rank "+e.rank+" · "+a.stage:e.kind==="prep"?"CPU 冻结选批":a.stage+" · "+P[a.phase];
            fields.push(["周期 / 批号",a.cycle],["成员数 / token 数",a.members.length+" / "+a.tokens]);
            if(a.inherited!=null)fields.push(["继承 / 新入",a.inherited+" / "+(a.members.length-a.inherited)]);
            if(e.kind==="rank"){const rr=a.ranks[e.rank];fields.push(["校时半区间",F(rr[2],1)+" µs"]);
                if(rr[3]!=null)fields.push(["布局事件",ms(rr[3],3)]);}
            a.members.forEach(([ri,si],i)=>memberLinks.push('<button data-ri="'+ri+'" data-si="'+si+'" title="查看此请求的执行步">'+escape(d.requests[ri].id)+" · "+si+(a.inherited!=null?(i<a.inherited?" 继承":" 补入"):"")+"</button>"));
            more='<div class="kicker">参与请求与执行步</div><div class="members">'+memberLinks.join("")+'</div>';
        } else if(e.kind==="gap"){
            const g=d.gaps[e.idx];heading="云组内部空档";
            fields.push(["前 / 后事件",d.actions[g.left]?.stage+" / "+d.actions[g.right]?.stage]);
            if(g.ready_ms!=null)fields.push(["与就绪队列重叠",ms(g.ready_ms)],["与选批重叠",ms(g.plan_ms)],
                ["与提交后待启动重叠",ms(g.rpc_to_start_ms)],["与端工作线程重叠",ms(g.edge_worker_ms)]);
            more="<p>这是设备事件包络之间的时间。各条证据可同时出现，详情中的重叠时长分别计算。</p>";
        } else if(e.kind==="link"){
            const c=d.link_chunks[e.idx];heading="TCP 转发器 · "+(c[1]==="upload"?"上行":"下行");
            fields.push(["连接编号",c[0]],["数据长度",F(c[2],0)+" B"]);more="<p>读到应用数据至交给写端的时间。连接编号独立于模型请求 ID。</p>";
        } else if(e.kind==="prefix"||e.kind==="tail"){
            heading=e.kind==="prefix"?"端侧前缀 RPC":"端侧末层 RPC";fields.push(["请求",d.requests[e.ri].id],["步号",e.si]);
            more='<button data-ri="'+e.ri+'" data-si="'+e.si+'">查看该请求路径</button>';
        } else if(e.kind==="curve"){
            fields=[["观测时刻",ms(e.s,3)],["计数",e.point.join(" / ")]];more="<p>"+escape(e.description)+"。"+(e.point.length===4?"四个入口依次为 2、4、6、8。":"")+"</p>";
        }
        $("detail").innerHTML='<div class="kicker">'+backendName(backend)+' · 事件详情</div><h3>'+escape(heading)+'</h3>'+dl(fields)+more+(e.e>e.s?'<p><button id="eventFocus">放大此区间</button></p>':"");
        $("eventFocus")?.addEventListener("click",()=>tl.focus(e.s,e.e));
        $("detail").querySelectorAll("button[data-ri]").forEach(x=>x.addEventListener("click",()=>pickRequest(backend,+x.dataset.ri,+x.dataset.si,true)));
    }
    function renderGaps() {
        const d=state.pair[state.gap],s=d.summary;
        const stats=[["组区间并集",sec(s.busy_union_ms)],["内部空档",sec(s.internal_gap_ms)],["首段前",ms(s.leading_ms,1)],["末段后",ms(s.trailing_ms,1)],["包络重叠",ms(s.overlap_ms,1)]];
        if(s.ready_in_internal_gap_ms!=null)stats.push(["内部空档中有就绪成员",sec(s.ready_in_internal_gap_ms)]);
        $("gapStats").innerHTML=stats.map(([k,v])=>"<span>"+k+" <b>"+v+"</b></span>").join("");
        const gaps=d.gaps.map((g,i)=>({g,i})).filter(x=>x.g.kind==="internal").sort((a,b)=>(b.g.end-b.g.start)-(a.g.end-a.g.start)).slice(0,8);
        const head=["起点（s）","前一段 / 后一段","时长（ms）","有队列（ms）","提交后待启动（ms）","端线程执行（ms）"];
        $("gapTable").innerHTML=gaps.length?table(head,gaps.map(({g,i})=>['<button class="rowBtn" data-gap="'+i+'">'+F(g.start/1000,3)+"</button>",escape(d.actions[g.left]?.stage)+" / "+escape(d.actions[g.right]?.stage),F(g.end-g.start,3),F(g.ready_ms,3),F(g.rpc_to_start_ms,3),F(g.edge_worker_ms,3)])):'<p class="analysis-body muted">本次没有测得组级内部空档。四卡各 rank 的独立区间可在时间线上展开。</p>';
        $("gapTable").querySelectorAll("[data-gap]").forEach(x=>x.addEventListener("click",()=>{
            const i=+x.dataset.gap,g=d.gaps[i];if(state.view!=="both"&&state.view!==d.backend)setView(d.backend);
            tl.focus(g.start,g.end);showEvent({kind:"gap",idx:i,s:g.start,e:g.end},d.backend,"内部空档");$("timeline").scrollIntoView();
        }));
    }
    function pickRequest(b,ri,si,scroll) {
        state.req=b;state.ri=ri;state.si=si;$("reqBackend").value=b;renderRequest();
        if(scroll)$("request").scrollIntoView();
    }
    function renderRequest() {
        if(!state.pair)return;
        const b=state.req,d=state.pair[b];state.ri=Math.min(state.ri,d.requests.length-1);
        state.si=Math.min(state.si,d.requests[state.ri].steps.length-1);
        window.RequestView.render({container:$("requestView"),data:d,requestIndex:state.ri,stepIndex:state.si,
            onPick:(r,s)=>pickRequest(b,r,s,false),onFocus:(s,e)=>{if(state.view!=="both"&&state.view!==b)setView(b);tl.focus(s,e);$("timeline").scrollIntoView();}});
    }
    const quant=(a,p)=>a.length?[...a].sort((x,y)=>x-y)[Math.ceil(a.length*p/100)-1]:null;
    function cutStats(d,cut) {
        const rs=d.requests.filter(r=>r.cut===cut), tt=rs.map(r=>r.received[0]-r.submitted),
            it=rs.flatMap(r=>r.received.slice(1).map((v,i)=>v-r.received[i]));
        return [quant(tt,50),quant(tt,95),quant(it,50),quant(it,95)];
    }
    function renderAnalysis() {
        const s=state.pair["fixed-ab"],n=state.pair.native,ss=s.summary,ns=n.summary;
        const old=H.historical.conditions["40rps-d"+state.delay],pair=H.pairs["40rps-d"+state.delay+"-r1"];
        const phases={};for(const d of [s,n])for(const a of d.actions){const st=phases[a.stage]||=( {prefill:0,mixed:0,decode:0} );st[a.phase]+=a.end-a.start;}
        const stages=[...Object.entries(ss.by_stage),...Object.entries(ns.by_stage)];
        const max=Math.max(ss.cloud_ms,ns.cloud_ms);
        const bars=[["固定 A→B",ss],["原生 TP4",ns]].map(([k,x])=>'<div class="barrow"><span>'+k+'</span><div class="barline">'+Object.entries(x.by_stage).map(([stage,z])=>'<i title="'+stage+' '+sec(z.ms)+'" style="width:'+100*z.ms/max+'%;background:'+colors[stage]+'"></i>').join("")+'</div><b class="mono">'+sec(x.cloud_ms)+'</b></div>').join("");
        const stageTab=table(["层段","调用次数","累计（s）","均次（ms）","纯 decode 平均成员","prefill / mixed / decode（s）"],stages.map(([st,v])=>[escape(st),F(v.count,0),F(v.ms/1000,3),F(v.ms/v.count,2),v.pure_decode_count?F(v.pure_decode_members/v.pure_decode_count,2):"—",[phases[st].prefill,phases[st].mixed,phases[st].decode].map(x=>F(x/1000,2)).join(" / ")]));
        const b=ss.by_stage.B, nf=ns.by_stage.forward, A=ss.cloud_ms-b.ms;
        const rows=s.cuts.map(c=>{const a=cutStats(s,c),b=cutStats(n,c);return [c,...a.map((x,i)=>F(x,1)+" / "+F(b[i],1))];});
        const net=[s,n].map(d=>[backendName(d.backend),F(d.link.upload.bytes/1048576,3),F(d.link.download.bytes/1048576,3),F(d.link.upload.mean_ms,3),F(d.link.download.mean_ms,3)]);
        const sm=ss.session_ms||{},dm=ss.step_ms?.decode||{};
        const ordered=[...s.requests].sort((a,b)=>a.submitted-b.submitted);
        const admissionGroups=[ordered.slice(0,32),ordered.slice(32)].map((group,i)=>{
            const waits=group.map(r=>r.session.edge_kv_admitted-r.session.edge_received);
            const ttft=group.map(r=>r.received[0]-r.submitted);
            return [i===0?"先提交的 32 条":"后提交的 32 条",waits.filter(v=>v>1000).length,
                    F(quant(waits,50)/1000,3),F(quant(waits,95)/1000,3),F(quant(ttft,50)/1000,3)];
        });
        const cols=Object.fromEntries(s.step_columns.map((v,i)=>[v,i]));
        const starts=[],ends=[],c4start=[],c4end=[];
        for(const r of s.requests)for(const step of r.steps){starts.push(step[cols.upload]);ends.push(step[cols.ingress]);
            if(r.cut===8){c4start.push(step[cols.upload]);c4end.push(step[cols.ingress]);}}
        for(const a of [starts,ends,c4start,c4end])a.sort((x,y)=>x-y);
        const before=(arr,t)=>{let l=0,h=arr.length;while(l<h){const m=(l+h)>>>1;if(arr[m]<=t)l=m+1;else h=m;}return l;};
        const bfreeze=s.actions.filter(a=>a.stage==="B"&&a.phase==="decode").map(a=>a.freeze);
        const outstanding=bfreeze.map(t=>before(starts,t)-before(ends,t));
        const c4pend=bfreeze.map(t=>before(c4start,t)-before(c4end,t));
        const paths=[["端申请 KV 至获准",sm.edge_before_kv],["云应用收到 open 至发送准入",sm.cloud_admission],
            ["端前缀队列",dm.prefix_queue],["端前缀 RPC",dm.prefix_rpc],["端发起上传至云应用 ingress",dm.upload_to_ingress],
            ["云 ingress 至入队",dm.ingress_to_enqueue],["云入口入队至首次选中",dm.entry_queue],["云 egress 至端侧末层入队",dm.egress_to_edge],
            ["端末层队列",dm.tail_queue],["端末层 RPC",dm.tail_rpc],["端发起上传至收到返回",dm.cloud_roundtrip]];
        const differences=[];
        const nr=new Map(n.requests.map(r=>[r.id,r]));
        s.requests.forEach((r,i)=>{const ref=nr.get(r.id);const off=r.tokens.findIndex((v,j)=>ref.tokens[j]!==v);
            if(off!==-1)differences.push([r.id,off+1,r.tokens[off],ref.tokens[off],r.tokens.filter((v,j)=>v!==ref.tokens[j]).length]);});
        const latestLearn='本轮 B 执行 '+F(b.count,0)+' 次，原生完整模型运行 '+F(nf.count,0)+' 批。B 的纯 decode 批次平均 '+F(b.pure_decode_members/b.pure_decode_count,2)+' 条请求，原生为 '+F(nf.pure_decode_members/nf.pure_decode_count,2)+' 条。相对于原生云时间，A1–A3 占 '+F(A/ns.cloud_ms,3)+' 倍，B 占 '+F(b.ms/ns.cloud_ms,3)+' 倍。';
        let longest={itl:-1};
        s.requests.forEach((r,ri)=>r.received.slice(1).forEach((end,j)=>{
            const start=r.received[j]; if(end-start>longest.itl)longest={itl:end-start,start,end,ri,j};
        }));
        const lr=s.requests[longest.ri];longest.si=lr.steps.findIndex(step=>step[cols.token_time]===longest.end);
        const cause=H.longest_itl?.["40rps-d"+state.delay];
        let tail=escape(lr.id)+" 的第 "+(longest.j+1)+" → "+(longest.j+2)+" 个输出相隔 <b>"+sec(longest.itl,3)+"</b>。";
        if(cause)tail+="其中 "+sec(cause.entry_wait_ms,3)+" 在云入口等待。期间 "+escape(cause.stage)+" 的 "+cause.stage_decisions+" 次选段中，有 "+cause.full_size_prefill_as_postpick_head+" 次队首是占满本段 token 预算的 prefill 块。";
        let headEvidence="";
        if(cause){
            const reasons=Object.entries(cause.recorded_block_reasons||{}).map(([r,c])=>{
                const [key,st]=r.split("@");
                return c+" 次"+(key==="deep_entry_reservation"?"为深入口预留容量":key==="token_limit"?"触及 "+(["A1","A2","A3","B"][+st]||st)+" token 上限":escape(key));});
            const sample=cause.representative_decisions?.[0];
            headEvidence="<h3>最长 ITL 中的队首阻塞</h3><p>"+tail+" 原始调度记录的首个拒绝原因分别为"+reasons.join("、")+"。</p>"+
                (sample?"<p>例如周期 "+sample.cycle+" 中，已继承 "+sample.inherited_tokens+" 个 token，供队首使用的余量为 "+sample.remaining_tokens_after_selection+
                 "，队首的 "+escape(sample.head_request)+" / 步 "+sample.head_step+" 需要 "+sample.head_tokens+" 个 token。</p>":"")+
                table(["等待的队首","工作步","阶段","所需 token","出现次数","继承后剩余范围"],cause.head_cases.slice(0,8).map(h=>[
                    escape(h.request_id),h.step_index,escape(h.phase),h.tokens,h.decisions,h.spare_after_inherited_minmax.join(" – ")]));
        }
        $("tailExplanation").innerHTML=tail;
        $("tailCase").onclick=()=>{
            if(state.view==="native")setView("fixed-ab");
            $("phase").value="all";tl.phase="all";tl.focus(longest.start,longest.end);
            pickRequest("fixed-ab",longest.ri,Math.max(0,longest.si),false);
            $("detail").innerHTML='<div class="kicker">固定 A→B · 请求长尾</div><h3>最长客户端 ITL</h3><p>'+tail+'</p>'+
                dl([["客户端起点",ms(longest.start,3)],["客户端终点",ms(longest.end,3)],["入口",lr.cut],["工作单元",longest.si]])+
                '<button id="tailDrill">查看此步瀑布</button>';
            $("tailDrill").onclick=()=>$("request").scrollIntoView();$("timeline").scrollIntoView();
        };
        $("analysis").innerHTML='<div class="analysis-body"><h3>128/128 的累计云执行成本</h3><div class="bars">'+bars+'</div><p>'+latestLearn+'</p>'+stageTab+
            '<h3>为什么此前短请求会出现约三倍</h3><p>同为 40 请求/秒、单向 '+state.delay+' ms 时，旧轨迹每个请求输入 11–15 个 token、输出 8 个。三轮平均 B 为 <b>'+sec(old.stages.B.ms_per_trace,3)+'</b>，A1–A3 为 '+sec(old.split_ms_per_trace-old.stages.B.ms_per_trace,3)+'，原生完整模型为 <b>'+sec(old.native_ms_per_trace,3)+'</b>。B 的调用次数是原生的 '+F(old.b_calls_per_native_batch,2)+' 倍，单次 B 的时间是原生完整一批的 '+F(old.b_ms_per_call_over_native_ms_per_batch,2)+' 倍。两者的乘积解释了 B 的份额，另加 A 段后得到 <b>'+F(old.ratio,3)+' 倍</b>。</p>'+
            '<p>旧 B 纯 decode 平均 '+F(old.stages.B.pure_decode_mean_sequences,2)+' 条，原生为 '+F(old.native.pure_decode_mean_sequences,2)+' 条。B 冻结时，端已标记上传、云应用尚未记录 ingress 的工作单元中位数为 '+F(old.uploaded_not_yet_at_ingress_at_pure_decode_b_freeze.all.p50,0)+' 条。这段时间跨端协议、套接字和云端收包。队列外的等待与组内设备耗时应分别解读。</p>'+
            headEvidence+'<h3>接纳与单个 decode 步</h3><p>在本轮 '+F(bfreeze.length,0)+' 次纯 decode 的 B 冻结时，端已发起上传但云应用尚未记录 ingress 的单元中位数为 '+F(quant(outstanding,50),0)+' 条，切分点 8 占 '+F(quant(c4pend,50),0)+' 条。时间线中的“已发起 · 待云收包”和“云入口 · 就绪数”分别显示这两次观测边界。</p>'+
            table(["按实际提交顺序分组","端 KV 等待超过 1 s 的请求","KV 等待 P50（s）","KV 等待 P95（s）","TTFT P50（s）"],admissionGroups)+
            '<p>以下前两行按会话统计，其余按单个 decode 工作单元统计。总往返覆盖多个子区间。</p>'+
            table(["观测区间","样本数","P50（ms）","P95（ms）","最大（ms）"],paths.map(([label,q])=>[label,F(q?.count,0),F(q?.p50,2),F(q?.p95,2),F(q?.max,2)]))+
            '<h3>四个入口的客户端时延</h3><p>每端 16 个请求。下列每格按分段 / 原生排列，单位为 ms。原生列按同一批请求的来源端分组。</p>'+
            table(["切分点","TTFT P50","TTFT P95","ITL P50","ITL P95"],rows)+
            '<h3>真实转发流量</h3>'+table(["路径","上行 MiB","下行 MiB","上行平均等待（ms）","下行平均等待（ms）"],net)+
            '<h3>逐 token 校验</h3><p>完整相同的请求 <b>'+pair.matching_requests+'/64</b>，匹配位置 <b>'+F(pair.matching_tokens,0)+'/8,192</b>。两条路径均按请求验证 128 个输入位置及后续 127 个单 token 步。</p>'+
            (differences.length?table(["请求","首个不同的输出序号","分段 token ID","原生 token ID","不同位置数"],differences):"")+'</div>';
        $("methodText").innerHTML='<div class="methodgrid"><p><strong>工作量与资源</strong><br>每个后端使用同一份 64 请求轨迹，16 波在 1.506 秒内提交。每条占用最多 255 个已计算 KV 位置。分段页池中有 64 个可分配页，每会话预留 2 页。物理端卡 0，云卡 4–7 为固定 TP4。0 和 10 ms 各测一轮，每个后端先用 4 条独立会话预热。</p>'+
            '<p><strong>分段和原生的边界</strong><br>端与云通过双向 TCP 代理交换 hidden/residual，每个工作单元有一次应用往返。原生客户端经过同类代理上传提示并接收流式输出。网络泳道显示单块数据在转发器中的实测驻留。它与请求 ID 没有一一对应关系。</p>'+
            '<p><strong>设备和主机时钟</strong><br>云累计按四卡设备事件包络逐次求和；并集只计算一次重叠。端卡泳道使用工作线程 RPC 的主机时间。当前时延组合的最大单 rank 校时半区间为分段 '+F(ss.clock_error_us_max,1)+' µs、原生 '+F(ns.clock_error_us_max,1)+' µs。单核或所有计算引擎的逐周期忙闲需独立 profiler 追踪。</p>'+
            '<p><strong>独立回放与到达偏差</strong><br>对照泳道分别以各自的首条实际提交对齐。正式轮的发包偏差 P95 为分段 '+ms(pair.split_lateness_ms.p95)+'、原生 '+ms(pair.native_lateness_ms.p95)+'。本轮是单次观测，客户端 TTFT/ITL 没有预设 SLO。</p></div>'+
            '<p><a href="README.md">实验报告与复现命令</a> · <a href="current-analysis.json">当前逐项核算</a> · <a href="previous-analysis.json">旧三轮归因</a> · <a href="raw-trials.tar.gz">原始设备与客户端事件</a></p>';
    }
    async function selectDelay(delay){
        const id=++serial;state.delay=delay;$("status").textContent="正在展开 "+delay+" ms 的实测记录…";
        document.querySelectorAll("[data-delay]").forEach(x=>x.setAttribute("aria-pressed",+x.dataset.delay===delay));
        try {
            const [s,n]=await Promise.all([readDataset(delay,"fixed-ab"),readDataset(delay,"native")]);
            if(id!==serial)return;
            state.pair={"fixed-ab":s,native:n};state.ri=0;state.si=0;tl.setPair(state.pair);setView(state.view);
            metrics();renderAnalysis();$("status").textContent="";
        } catch(e) { if(id===serial)$("status").textContent="读取失败："+e.message;console.error(e); }
    }
    document.querySelectorAll("[data-delay]").forEach(b=>b.onclick=()=>selectDelay(+b.dataset.delay));
    document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>setView(b.dataset.view));
    $("ranks").onchange=e=>{tl.ranks=e.target.checked;tl.setView(state.view);};
    $("wire").onchange=e=>{tl.wire=e.target.checked;tl.setView(state.view);};
    $("phase").onchange=e=>{tl.phase=e.target.value;tl.redraw();};
    $("fit").onclick=()=>tl.fit();$("zoomin").onclick=()=>tl.zoom(.5);$("zoomout").onclick=()=>tl.zoom(2);
    $("exampleCycle").onclick=()=>{
        if(!state.pair)return;
        const b=state.view==="native"?"native":"fixed-ab",d=state.pair[b],target=b==="native"?"forward":"B";
        const candidates=d.actions.map((a,i)=>({a,i})).filter(({a})=>a.stage===target&&a.phase==="decode");
        if(!candidates.length)return;
        const best=candidates.reduce((p,q)=>q.a.members.length>p.a.members.length?q:p);
        const chain=d.actions.filter(a=>a.cycle===best.a.cycle);
        $("phase").value="all";tl.phase="all";
        tl.focus(Math.min(...chain.map(a=>a.start)),Math.max(...chain.map(a=>a.end)));
        showEvent({kind:"action",idx:best.i,s:best.a.start,e:best.a.end},b,"纯 decode 合批");
    };
    $("largestGap").onclick=()=>{
        if(!state.pair)return;
        const b=state.view==="native"?"native":"fixed-ab",d=state.pair[b];
        const internal=d.gaps.map((g,i)=>({g,i})).filter(x=>x.g.kind==="internal");
        if(!internal.length)return;
        const {g,i}=internal.reduce((p,q)=>q.g.end-q.g.start>p.g.end-p.g.start?q:p);
        tl.focus(g.start,g.end);showEvent({kind:"gap",idx:i,s:g.start,e:g.end},b,"最大内部空档");
    };
    $("gapBackend").onchange=e=>{state.gap=e.target.value;if(state.pair)renderGaps();};
    $("reqBackend").onchange=e=>{state.req=e.target.value;state.si=0;renderRequest();};
    selectDelay(10);
})();
