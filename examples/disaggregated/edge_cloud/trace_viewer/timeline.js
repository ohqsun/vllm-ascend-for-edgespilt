/* SPDX-License-Identifier: Apache-2.0 */
(() => {
    "use strict";
    const colors = {A1:"#54a7b0", A2:"#308698", A3:"#1a7382", B:"#00695e", forward:"#5865a9",
        sample:"#a26ea1", prefix:"#398559", tail:"#77a04a", upload:"#3189a4", download:"#7997c2",
        gap:"#d39640", prep:"#829696", pending:"#7b6794"};
    const cutColors = ["#458f8f","#7566a2","#b17528","#445f99"];
    const bb = b => b === "native" ? "原生" : "分段";
    const fmt = n => n.toLocaleString("en-US",{maximumFractionDigits:2});
    const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
    function upper(list, value, getter) {
        let lo=0, hi=list.length;
        while(lo < hi) { const m=(lo+hi)>>>1; if(getter(list[m]) <= value) lo=m+1; else hi=m; }
        return lo;
    }
    function intervalLane(title, entries, type, description) {
        entries.sort((a,b)=>a.s-b.s || a.e-b.e);
        let max=-Infinity;
        const ends=entries.map(a=>(max=Math.max(max,a.e)));
        return {title, entries, type, description, ends, height:25};
    }
    function outstanding(events){
        events.sort((a,b)=>a[0]-b[0]);
        const rows=[];let active=0;
        for(let i=0;i<events.length;){
            const time=events[i][0];
            do {active+=events[i++][1];} while(i<events.length&&events[i][0]===time);
            rows.push([time,active]);
        }
        return rows;
    }
    function collect(d, ranks, wire, hostLanes) {
        const split=d.backend==="fixed-ab", lanes=[], by={}, cols=Object.fromEntries(d.step_columns.map((v,i)=>[v,i]));
        const add=(key,a)=>{(by[key] ||= []).push(a);};
        d.actions.forEach((a,j)=>{
            const color=colors[a.stage] || "#36848a";
            add(a.stage,{s:a.start,e:a.end,kind:"action",idx:j,color,phase:a.phase});
            if(!hostLanes && split && a.freeze>a.prep) add("prep",{s:a.prep,e:a.freeze,kind:"prep",idx:j,color:colors.prep,phase:a.phase});
            if(ranks) a.ranks.forEach((r,i)=>add("rank"+i,{s:r[0],e:r[1],kind:"rank",rank:i,idx:j,color,phase:a.phase}));
        });
        if(split) {
            const kv=[],uploads=[];
            for(const r of d.requests){
                const x=r.session;
                if(x.edge_received!=null&&x.edge_kv_admitted!=null)
                    kv.push([x.edge_received,1],[x.edge_kv_admitted,-1]);
                for(const step of r.steps){
                    const u=step[cols.upload],v=step[cols.ingress];
                    if(u!=null&&v!=null)uploads.push([u,1],[v,-1]);
                }
            }
            lanes.push({type:"curve",title:"端侧 · 等待 KV",data:outstanding(kv),series:1,height:31,description:"已到端进程、尚未取得本会话 KV 配额的请求"});
            if(d.edge_calls) d.edge_calls.forEach((call,idx)=>{
                add(call.method,{s:call.start,e:call.end,kind:"edge_group",idx,color:colors[call.method],phase:call.phase});
            });
            else for(const [ri,r] of d.requests.entries()) for(const [si,step] of r.steps.entries()) {
                for(const [key,left,right] of [["prefix","prefix_start","prefix_end"],["tail","tail_start","tail_end"]]) {
                    const s=step[cols[left]], e=step[cols[right]];
                    if(s!=null && e!=null) add(key,{s,e,kind:key,ri,si,color:colors[key],phase:step[cols.phase]});
                }
            }
            const edgeLabel=hostLanes?"端卡 RPC":"端卡";
            lanes.push(intervalLane(edgeLabel+" · 前缀",by.prefix||[],"span"),intervalLane(edgeLabel+" · 末层",by.tail||[],"span"));
            lanes.push({type:"curve",title:"已发起 · 待云收包",data:outstanding(uploads),series:1,height:34,
                        description:"端已发起上传、云控制器尚未记录 ingress 的工作单元"});
        }
        if(wire) {
            const ix=Object.fromEntries(d.link_chunk_columns.map((v,i)=>[v,i]));
            (d.link_chunks||[]).forEach((c,i)=>add(c[ix.direction],{s:c[ix.start],e:c[ix.end],idx:i,kind:"link",color:colors[c[ix.direction]]}));
            for(const [key,title] of [["upload","代理 · 上行"],["download","代理 · 下行"]]) lanes.push(intervalLane(title,by[key]||[],"span"));
        }
        if(hostLanes) lanes.push(...hostLanes);
        else if(split) lanes.push(intervalLane("CPU · 冻结选批",by.prep||[],"span"));
        const stages = split ? d.cuts.map((cut,i) => {
            const last = i === d.cuts.length - 1;
            const stage = last ? "B" : "A" + (i + 1);
            const end = last ? (d.model_depth ? d.model_depth - 1 : "L−1") : d.cuts[i + 1];
            return [stage, stage + " · 第 " + (cut + 1) + "–" + end + " 层"];
        }) : [["forward","原生 · forward"],["sample","原生 · sample"]];
        for(const [stage,label] of stages) lanes.push(intervalLane(label,by[stage]||[],"span"));
        if(ranks) for(let i=0;i<d.tp;i++) lanes.push(intervalLane((hostLanes?"云 NPU":"云卡")+" · rank "+i,by["rank"+i]||[],"span"));
        lanes.push(intervalLane("云组 · 内部空档",d.gaps.flatMap((g,i)=>g.kind==="internal"?[{s:g.start,e:g.end,idx:i,kind:"gap",color:colors.gap}]:[]),"gap"));
        if(split) lanes.push({type:"curve",title:"云入口 · 就绪数",data:d.queue,series:d.cuts.length,queue:true,height:43,description:"已入队、尚未首次获选的工作单元"});
        lanes.push({type:"curve",title:"客户端 · 在途数",data:d.client_pending,series:1,height:32,description:"已提交、尚未收到最后一个 token 的请求"});
        for(const l of lanes) {
            l.backend=d.backend;
            if(l.type==="curve") l.maximum=l.data.reduce((peak,p)=>Math.max(peak,...p.slice(1)),1);
        }
        return lanes;
    }
    function visible(l,lft,rgt) {
        const first=upper(l.ends,lft-1e-7,e=>e), stop=upper(l.entries,rgt,e=>e.s);
        return [first,stop];
    }
    const rgbCache=new Map();
    function pixels(ctx,entries,first,stop,lo,hi,left,width,y,height,phase){
        // Integrate the covered fraction of each screen pixel. Giving every
        // subpixel gap or CPU event a minimum width would invent busy time.
        const bins=Math.max(1,Math.ceil(width)),rgba=new Float64Array(bins*4);
        const scale=width/(hi-lo);
        let until=lo;
        for(let i=first;i<stop;i++){
            const a=entries[i];if(a.phase&&phase!=="all"&&a.phase!==phase)continue;
            const l=Math.max(lo,a.s,until),r=Math.min(hi,a.e);
            if(r<=l)continue;until=r;
            let rgb=rgbCache.get(a.color);
            if(!rgb){rgb=[1,3,5].map(j=>parseInt(a.color.slice(j,j+2),16));rgbCache.set(a.color,rgb);}
            const x=(l-lo)*scale,z=(r-lo)*scale;
            for(let j=Math.max(0,Math.floor(x));j<Math.min(bins,Math.ceil(z));j++){
                const w=Math.min(z,j+1)-Math.max(x,j),off=j*4;
                rgba[off]+=w;
                for(let c=0;c<3;c++)rgba[off+c+1]+=w*rgb[c];
            }
        }
        for(let j=0;j<bins;j++){
            const off=j*4,alpha=rgba[off];if(alpha<=0)continue;
            ctx.fillStyle="rgba("+[1,2,3].map(c=>Math.round(rgba[off+c]/alpha)).join(",")+","+Math.min(1,alpha)+")";
            ctx.fillRect(left+j,y,1,height);
        }
    }
    class Timeline {
        constructor(onSelect,onRange,options={}) {
            this.options=options;
            this.main=document.querySelector("#tracks"); this.over=document.querySelector("#overview");
            this.onSelect=onSelect; this.onRange=onRange; this.lo=0; this.hi=1; this.max=1;
            this.view="fixed-ab"; this.phase="all"; this.ranks=false; this.wire=false; this.lanes=[];
            this.cache=new Map(); this.selection=null; this.cursor=null;
            for(const [canvas,overview] of [[this.main,false],[this.over,true]]) {
                canvas.addEventListener("wheel",e=>{
                    if(!this.pair) return; e.preventDefault();
                    const p=this.xy(e,canvas), t=overview?this.absolute(p.x):this.time(p.x);
                    this.zoom(e.deltaY>0?1.42:1/1.42,t);
                },{passive:false});
                canvas.addEventListener("pointerdown",e=>{
                    if(!this.pair) return;
                    const p=this.xy(e,canvas); this.drag={x:p.x,y:p.y,lo:this.lo,hi:this.hi,overview};
                    canvas.setPointerCapture(e.pointerId);
                });
                canvas.addEventListener("pointermove",e=>{
                    const p=this.xy(e,canvas); if(!this.pair) return;
                    if(this.drag) {
                        if(overview) { this.brush=[this.absolute(this.drag.x),this.absolute(p.x)]; this.redraw(); }
                        else if(Math.abs(this.drag.x-p.x)>2) {
                            const shift=(this.drag.x-p.x)*(this.drag.hi-this.drag.lo)/this.plotw;
                            this.range(this.drag.lo+shift,this.drag.hi+shift);
                        }
                    } else if(!overview) { this.cursor=p.x>=this.left?this.time(p.x):null; this.redraw(); }
                });
                canvas.addEventListener("pointerleave",()=>{this.cursor=null;this.redraw();});
                canvas.addEventListener("pointercancel",()=>{this.drag=null;this.brush=null;this.redraw();});
                canvas.addEventListener("pointerup",e=>{
                    if(!this.drag) return;
                    const p=this.xy(e,canvas), dx=Math.abs(p.x-this.drag.x);
                    if(overview) {
                        const t=this.absolute(p.x);
                        if(dx>5){const u=this.absolute(this.drag.x);this.range(Math.min(t,u),Math.max(t,u));}
                        else { const w=Math.min(this.hi-this.lo,this.max/4);this.range(t-w/2,t+w/2); }
                    } else if(dx<5) this.hit(p);
                    this.drag=null;this.brush=null;this.redraw();
                });
            }
            this.main.addEventListener("keydown",e=>{
                const delta=(this.hi-this.lo)*0.2;
                if(e.key==="ArrowLeft"||e.key==="ArrowRight"){const x=e.key==="ArrowLeft"?-delta:delta;this.range(this.lo+x,this.hi+x);}
                else if(e.key==="+"||e.key==="=")this.zoom(.5);
                else if(e.key==="-")this.zoom(2);
                else if(e.key==="Home")this.fit();
                else return; e.preventDefault();
            });
            new ResizeObserver(()=>this.redraw()).observe(this.main.parentElement);
        }
        xy(e,canvas) {const r=canvas.getBoundingClientRect();return {x:e.clientX-r.left,y:e.clientY-r.top};}
        absolute(x){return clamp((x-this.left)/this.plotw,0,1)*this.max;}
        time(x){return this.lo+(x-this.left)/this.plotw*(this.hi-this.lo);}
        x(t){return this.left+(t-this.lo)/(this.hi-this.lo)*this.plotw;}
        setPair(pair,view=this.view){
            this.pair=pair;this.cache.clear();this.selection=null;this.marked={};this.overKey=null;
            this.cursor=null;this.drag=null;this.brush=null;this.setView(view,true);
        }
        markRequest(backend,ri){
            if(!this.pair?.[backend]?.requests[ri]||this.marked[backend]===ri)return;
            this.marked[backend]=ri;this.setView(this.view);
        }
        setView(view,fit=false){
            this.view=view;if(!this.pair)return;
            this.lanes=[];this.active=view==="both"?(this.options.collect?Object.keys(this.pair):["fixed-ab","native"]):[view];
            this.max=Math.max(...this.active.map(b=>this.pair[b].duration_ms));
            for(const b of this.active){
                const k=[b,this.ranks,this.wire].join("-");
                if(!this.cache.has(k)){
                    const lanes=(this.options.collect||collect)(this.pair[b],this.ranks,this.wire);
                    for(const lane of lanes)lane.backend=b;
                    this.cache.set(k,lanes);
                }
                const title=this.options.title?this.options.title(this.pair[b],b):bb(b)+(b==="native"?" · 完整模型":" · 固定 A→B");
                this.lanes.push({type:"header",title,height:25},...this.cache.get(k));
                const ri=this.marked?.[b];
                if(ri!=null){
                    const req=this.pair[b].requests[ri];
                    const entries=req.received.map((t,token)=>({s:t,e:t,kind:"client_token",ri,token,color:"#225cb3"}));
                    const lane=intervalLane("所选请求 · 收 token",entries,"points");
                    lane.backend=b;this.lanes.push(lane);
                }
            }
            if(fit)this.fit();else this.range(this.lo,this.hi);
        }
        range(l,r){
            if(!Number.isFinite(l)||!Number.isFinite(r))return;
            const w=clamp(r-l,Math.min(1,this.max),this.max);
            this.lo=clamp(l,0,Math.max(0,this.max-w));this.hi=this.lo+w;
            this.onRange(this.lo,this.hi);this.redraw();
        }
        zoom(f,at=(this.hi+this.lo)/2){this.range(at+(this.lo-at)*f,at+(this.hi-at)*f);}
        fit(){this.range(0,this.max);}
        focus(s,e){const pad=Math.max(1,(e-s)*.23);this.range(s-pad,e+pad);}
        redraw(){if(this.frame)return;this.frame=requestAnimationFrame(()=>{this.frame=null;this.draw();});}
        context(c,h) {
            const w=Math.max(50,c.getBoundingClientRect().width),dpr=Math.min(2,window.devicePixelRatio||1);
            if(c.width!==Math.round(w*dpr)||c.height!==Math.round(h*dpr)) {
                c.style.height=h+"px";c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);
            }
            const ctx=c.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
            ctx.font='12px "Segoe UI","Microsoft YaHei",sans-serif';ctx.textBaseline="middle";
            return [ctx,w];
        }
        draw(){
            if(!this.pair)return;
            const h=24+this.lanes.reduce((a,l)=>a+l.height,0),[ctx,w]=this.context(this.main,h);
            const left=this.left=this.options.collect?(w<510?116:158):(w<510?107:133);const plot=this.plotw=Math.max(15,w-left-9);
            const raw=(this.hi-this.lo)/Math.max(2,Math.floor(plot/95));
            const base=10**Math.floor(Math.log10(raw)), tick=[1,2,5,10].find(s=>s*base>=raw)*base;
            const ticks=[];for(let t=Math.ceil(this.lo/tick)*tick;t<=this.hi+1e-7;t+=tick)ticks.push(t);
            ctx.fillStyle="#45636b";for(const t of ticks){let label=tick<1000?fmt(t)+" ms":fmt(t/1000)+" s";ctx.fillText(label,clamp(this.x(t)+2,left,w-58),11);}
            let y=24;
            for(const l of this.lanes){
                l.y=y; const mid=y+l.height/2;
                if(l.type==="header"){ctx.fillStyle="#e7efed";ctx.fillRect(0,y,w,l.height);ctx.fillStyle="#315854";ctx.fillText(l.title,5,mid);y+=l.height;continue;}
                ctx.fillStyle=l.type==="gap"?"#fff9eb":"#fafcfb";ctx.fillRect(left,y,plot,l.height-1);
                ctx.fillStyle="#324c55";ctx.fillText(l.title,5,l.type==="curve"?mid-5:mid,left-10);
                if(l.type==="curve"){ctx.fillStyle="#657a80";ctx.fillText("0 – "+l.maximum,5,mid+9);}
                ctx.save();ctx.beginPath();ctx.rect(left,y,plot,l.height);ctx.clip();
                ctx.strokeStyle="#dde7e4";ctx.lineWidth=.7;
                for(const t of ticks){const x=this.x(t);ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,y+l.height);ctx.stroke();}
                if(l.type==="missing"){
                    ctx.fillStyle="#64747b";ctx.fillText(l.description,left+6,mid,plot-12);
                } else if(l.type==="curve") {
                    const pts=l.data, begin=Math.max(0,upper(pts,this.lo,p=>p[0])-1),end=upper(pts,this.hi,p=>p[0]);
                    for(let j=1;j<=l.series;j++){
                        const yy=n=>y+l.height-4-(l.height-8)*n/l.maximum;
                        ctx.strokeStyle=l.series===1&&!l.queue?colors.pending:cutColors[(j-1)%cutColors.length];ctx.lineWidth=1.3;ctx.beginPath();
                        let prev=0;ctx.moveTo(left,yy(prev));
                        for(let i=begin;i<end;i++){const p=pts[i],x=Math.max(left,this.x(p[0]));ctx.lineTo(x,yy(prev));prev=p[j];ctx.lineTo(x,yy(prev));}
                        ctx.lineTo(left+plot,yy(prev));ctx.stroke();
                    }
                } else {
                    const [i0,i1]=visible(l,this.lo,this.hi);
                    if(l.type==="points"){
                        for(let j=i0;j<i1;j++){
                            ctx.fillStyle=l.entries[j].color;
                            ctx.fillRect(this.x(l.entries[j].s),y+5,1,l.height-10);
                        }
                    } else if(i1-i0>Math.max(50,plot/4)){
                        pixels(ctx,l.entries,i0,i1,this.lo,this.hi,left,plot,y+5,l.height-10,this.phase);
                    } else for(let j=i0;j<i1;j++){const a=l.entries[j];
                        if(a.e<this.lo || (a.phase && this.phase!=="all" && a.phase!==this.phase))continue;
                        const x=this.x(a.s), ew=this.x(a.e)-x;ctx.fillStyle=a.color;ctx.fillRect(x,y+5,ew,l.height-10);
                        if(this.selection?.entry===a){ctx.strokeStyle="#111d28";ctx.lineWidth=2;ctx.strokeRect(x,y+3,ew,l.height-6);}
                    }
                }
                if(this.options.shadeOutside){
                    const finish=Math.max(left,this.x(this.pair[l.backend].duration_ms));
                    if(finish<left+plot){ctx.fillStyle="#e2e6e7";ctx.fillRect(finish,y,left+plot-finish,l.height-1);}
                }
                ctx.restore();y+=l.height;
            }
            if(this.cursor!==null && this.cursor>=this.lo && this.cursor<=this.hi){
                const x=this.x(this.cursor);ctx.strokeStyle="#182c39";ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(x,18);ctx.lineTo(x,h);ctx.stroke();ctx.setLineDash([]);
                const label=fmt(this.cursor)+" ms";ctx.font='12px Consolas,monospace';const tw=ctx.measureText(label).width+8,tx=clamp(x+3,left,w-tw);
                ctx.fillStyle="#1c3943";ctx.fillRect(tx,0,tw,18);ctx.fillStyle="white";ctx.fillText(label,tx+4,9);
            }
            const [ov,ow]=this.context(this.over,48);ov.fillStyle="#3f5e67";ov.fillText("全程导航",5,22);ov.fillStyle="#edf3f1";ov.fillRect(left,5,plot,35);
            const summaryKey=this.active.map(b=>this.pair[b].origin_ns).join("-")+"-"+this.max+"-"+plot;
            if(this.overKey!==summaryKey){
                this.overKey=summaryKey;
                this.overImage=document.createElement("canvas");this.overImage.width=Math.ceil(plot);this.overImage.height=24;
                const c=this.overImage.getContext("2d");
                for(const [bi,b] of this.active.entries()){
                    const spans=this.pair[b].actions.map(a=>({s:a.start,e:a.end,color:colors[a.stage]||"#36848a"})).sort((x,z)=>x.s-z.s);
                    pixels(c,spans,0,spans.length,0,this.max,0,plot,1+bi*10,8,"all");
                }
            }
            ov.drawImage(this.overImage,left,11);
            const [from,to]=(this.brush?[Math.min(...this.brush),Math.max(...this.brush)]:[this.lo,this.hi]);
            const l=left+from/this.max*plot,r=left+to/this.max*plot;ov.fillStyle="#dde7e3bb";ov.fillRect(left,5,l-left,35);ov.fillRect(r,5,Math.max(0,ow-r-9),35);
            ov.strokeStyle="#235c54";ov.lineWidth=1.5;ov.strokeRect(l,5,Math.max(1,r-l),35);
        }
        hit(p){
            const lane=this.lanes.find(l=>l.type!=="header"&&p.y>=l.y&&p.y<l.y+l.height);
            if(!lane||p.x<this.left)return;const t=this.time(p.x);
            if(this.options.shadeOutside && t>this.pair[lane.backend].duration_ms)return;
            if(lane.type==="missing"){this.onSelect({kind:"missing",description:lane.description},lane.backend,lane.title);return;}
            if(lane.type==="curve"){
                const idx=upper(lane.data,t,v=>v[0])-1;
                this.onSelect({kind:"curve",s:t,e:t,changed:idx>=0?lane.data[idx][0]:null,point:idx>=0?lane.data[idx].slice(1):Array(lane.series).fill(0),description:lane.description},lane.backend,lane.title);
                return;
            }
            const eps=(this.hi-this.lo)*2/this.plotw,[i0,i1]=visible(lane,t-eps,t+eps);
            let best,dist=Infinity;
            for(let i=i0;i<i1;i++){const a=lane.entries[i];if(a.phase&&this.phase!=="all"&&a.phase!==this.phase)continue;
                const dx=Math.max(0,a.s-t,t-a.e);
                if(dx<dist){best=a;dist=dx;}
            }
            if(best){this.selection={entry:best};this.onSelect(best,lane.backend,lane.title);this.redraw();}
        }
    }
    window.TraceTimeline={Timeline,colors,cutColors,collect,intervalLane};
})();
