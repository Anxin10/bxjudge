// /judge/ page: per-round Live view (original video + overlays) and Background flow.
const NS='http://www.w3.org/2000/svg';
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fx=()=>window.BXFX||{count:(el,v,d)=>{el.textContent=Number(v).toFixed(d??2);},glitch(){},reveal(){},flowDots(){},on:()=>false};
const STAGE_X={detect:10,track:132,geometry:254,identity:376,finish:498};
const REASON_TEXT={
 two_bey_tracking_requires_review:'兩顆追蹤過程紀錄',two_bey_unassigned_identity_unknown:'有未指派觀測、身分不明',
 two_bey_singleton_segment:'只追到單顆片段',two_bey_unassigned_observations:'有未指派的候選觀測',
 calibration_low_score:'場地校正分數低',calibration_geometry_missing:'場地幾何缺失',calibration_relocated:'場地校正重新定位',
 geometry_window_from_battle_start:'自開戰格起計場地幾何',launch_timing_unknown:'發射時機未觀測',
 identity_unanchored:'X／B 身分未錨定',identity_inferred_from_observed_pair:'依雙顆觀測推斷身分',
 identity_relinked:'已執行 E11 身分重連',identity_relink_forced:'身分重連（強制配對）',
 identity_relink_trajectory:'身分重連（軌跡續接）',identity_relink_colour:'身分重連（外觀比對）',
 identity_relink_dropped:'身分重連（略過雜訊框）',
 track_missing:'軌跡缺失',track_evidence_missing:'軌跡證據缺失',
 track_lost:'追蹤中斷',track_evidence_gap:'軌跡證據有缺口',finish_unknown:'終結方式未知',id_swap_risk:'可能身分互換',
 stadium_motion_unknown:'場地晃動原因未知',stop_evidence_missing:'停轉證據缺失',
 landing_timing_unknown:'落地時間不明',launch_release_unobserved:'沒看到發射放開',shake_cause_unknown:'場地晃動原因不明',
 shake_by_bey_impact:'陀螺撞擊造成晃動',shake_not_by_launcher_body:'晃動非發射器造成',identity_after_merge_unknown:'交疊後身分不明',
 identity_recovered_after_merge:'交疊後身分已恢復',air_evidence_incomplete:'空中證據不完整',pocket_entry_unconfirmed:'入袋未確認',
 exit_returned:'出界後復活回場',position_unknown:'位置不明',track_evidence_duplicate:'軌跡證據重複',finish_candidate_voided:'終結候選被撤銷',
 after_finish:'終結後',video_anomaly:'影像異常'
};
const ANOMALY_TEXT={content_jump:'影像跳動異常',freeze:'畫面凍結異常',timestamp_gap:'時間戳缺口異常'};
const FRAME_CODE=new Set(['geometry_window_from_battle_start','shake_by_bey_impact','shake_not_by_launcher_body','shake_cause_unknown','stadium_motion_unknown']);
function reasonText(code){
 const [head,side]=String(code).split('@'),[base,...rest]=head.split(':');
 const stopMatch=base.match(/^([XB])_stop_(.+)$/);
 if(stopMatch){
  const [,who,kind]=stopMatch;
  if(kind==='still')return `靜止停轉（${who}）`;
  if(kind==='reversed')return `慢速反轉停轉（${who}）`;
  return `停轉判定（${who}：${kind}）`;
 }
 if(base==='video_anomaly'){
  const label=ANOMALY_TEXT[rest[0]]||'影像異常';
  const where=side?`（f${side}）`:'';
  return `${label}${where}`;
 }
 const t=REASON_TEXT[base];
 if(!t)return null;
 const sub=base==='after_finish'?(reasonText(rest.join(':'))||rest.join(':')):'';
 const countTag=base.startsWith('identity_relink_')&&rest.length===1&&/^\d+$/.test(rest[0])?` ×${rest[0]}`:'';
 const where=side?(/^\d+$/.test(side)?`${FRAME_CODE.has(base)?'f':'#'}${side}`:side.replace(/^([XB]):(\d+)$/,'$1 · f$2')):'';
 return `${t}${countTag}${sub?`：${sub}`:''}${where?`（${where}）`:''}`;
}
function noteLabel(item){
 if(item.category==='resolved'&&item.code==='id_swap_risk')return '碰撞接近（已由 E11 重連處理）';
 if(item.category==='advisory'&&String(item.code).startsWith('track_evidence_gap@')){
  const who=String(item.code).split('@')[1]||'';
  const dur=item.gap_s!=null?` · ${Number(item.gap_s).toFixed(2)}s`:'';
  return `軌跡短暫遮擋（${who}${dur}）`;
 }
 const base=reasonText(item.code)||item.code;
 return item.count>1?`${base} ×${item.count}`:base;
}
function noteDetail(item){
 if(item.category==='video_anomaly'&&item.first_span){
  const span=item.last_span?`f${item.first_span} … f${item.last_span}`:`f${item.first_span}`;
  return `${item.code} · ${span}`;
 }
 return item.code;
}

let index=null,data=null,cache=new Map(),raf=0,scrubbing=false,autoStop=true,activeGeomKey=null;
const RATE_KEY='bxjudge.playbackRate', VALID_RATES=[0.25,0.5,1,2,4];
let currentRate=(()=>{try{const r=Number(localStorage.getItem(RATE_KEY));return VALID_RATES.includes(r)?r:1;}catch{return 1;}})();
function applyRate(rate){
 currentRate=VALID_RATES.includes(Number(rate))?Number(rate):1;
 try{localStorage.setItem(RATE_KEY,String(currentRate));}catch{}
 const v=$('video');if(v){v.defaultPlaybackRate=currentRate;v.playbackRate=currentRate;}
 const grp=$('rate-group');
 if(grp)for(const b of grp.querySelectorAll('[data-rate]')){
  const active=Number(b.dataset.rate)===currentRate;
  b.classList.toggle('active',active);
  b.setAttribute('aria-pressed',String(active));
 }
}
function syncScrubber(){
 const v=$('video'),sc=$('scrubber'),tm=$('scrubber-time'),sp=$('scrubber-span');
 if(!v||!sc)return;
 const dur=Number.isFinite(v.duration)&&v.duration>0?v.duration:0;
 sc.disabled=!dur;
 if(dur){
  sc.max=String(dur);
  if(!scrubbing)sc.value=String(Math.min(dur,Math.max(0,v.currentTime||0)));
 }else{
  sc.max='1';sc.value='0';
 }
 if(tm)tm.textContent=`${(v.currentTime||0).toFixed(2)} / ${dur.toFixed(2)}s`;
 if(sp){
  if(dur&&data&&data.t_launch!=null&&data.t_end!=null){
   const off=data.media_offset||0;
   const a=Math.max(0,Math.min(dur,data.t_launch+off));
   const b=Math.max(a,Math.min(dur,data.t_end+off));
   sp.style.left=`${(a/dur)*100}%`;
   sp.style.width=`${Math.max(0.8,((b-a)/dur)*100)}%`;
   sp.style.display='block';
  }else{
   sp.style.display='none';
  }
 }
}
function stepFrame(delta){
 const v=$('video');
 if(!v||!data||!Number.isFinite(v.duration)||v.duration<=0)return;
 v.pause();
 const dt=1/(data.fps||30);
 const next=Math.max(0,Math.min(v.duration,(v.currentTime||0)+delta*dt));
 autoStop=!(data.t_end!=null&&next-(data.media_offset||0)>data.t_end+1.5);
 v.currentTime=next;
 syncScrubber();
 draw();
}

async function getJSON(url){const r=await fetch(url,{cache:'no-store'});if(!r.ok)throw Error(`${url} ${r.status}`);return r.json();}

function el(tag,attrs,parent){const n=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs||{}))n.setAttribute(k,v);if(parent)parent.append(n);return n;}

function renderList(){
 const list=$('round-list');
 list.innerHTML=index.rounds.map(r=>`<button type="button" role="tab" class="${r.state}" data-key="${esc(r.key)}"><b>${esc(r.video.replace(/\.mp4$/,''))} · R${r.round}</b><small>${r.state==='review'?`覆核 · ${r.reason_count} 項`:`${esc(r.finish_label)} · ${esc(r.winner||'—')}`}</small></button>`).join('');
 list.addEventListener('click',e=>{const b=e.target.closest('button[data-key]');if(b)location.hash=b.dataset.key;});
}

function flow(d){
 const svg=$('flow');svg.innerHTML='';
 const defs=el('defs',{},svg);
 const f=el('filter',{id:'glow',x:'-30%',y:'-30%',width:'160%',height:'160%'},defs);
 el('feGaussianBlur',{stdDeviation:'3',result:'b'},f);const m=el('feMerge',{},f);el('feMergeNode',{in:'b'},m);el('feMergeNode',{in:'SourceGraphic'},m);
 const stages=Object.fromEntries(d.stages.map(s=>[s.id,s]));
 const firstFlag=d.stages.find(s=>s.status==='flag');
 const blocking=Array.isArray(d.blocking_reasons)?d.blocking_reasons:(d.reasons||[]);
 const edges=[];
 const keys=Object.keys(STAGE_X);
 keys.forEach((k,i)=>{if(i<keys.length-1)edges.push([`M${STAGE_X[k]+104} 52H${STAGE_X[keys[i+1]]}`,'']);});
 edges.push(['M602 52C620 52 618 28 636 28',d.state==='judged'?'':'dim']);
 edges.push(['M602 52C620 52 618 90 636 90',d.state==='review'?'':'dim']);
 edges.push(['M688 112V172H462','loop']);
 edges.push(['M300 172H62V76','loop']);
 for(const [p,c] of edges)el('path',{d:p,class:`edge ${c}`},svg);
 function node(x,y,w,h,label,sub,cls){const g=el('g',{class:`node ${cls}`},svg);el('rect',{x,y,width:w,height:h,rx:8},g);const t=el('text',{x:x+10,y:y+19},g);t.textContent=label;const s=el('text',{x:x+10,y:y+36,class:'sub'},g);s.textContent=sub;return g;}
 for(const k of keys){
  const s=stages[k]||{status:'ok',reasons:[],label:k};
  node(STAGE_X[k],30,104,44,s.label,s.status==='flag'?`! ${s.reasons.length} 項`:'✓ 通過',`${s.status} ${firstFlag&&firstFlag.id===k?'active':''}`);
 }
 node(636,8,116,40,'Output 判定',d.state==='judged'?'採用':'未採用',d.state==='judged'?'ok active':'idle');
 node(636,70,116,42,'Fallback 覆核',d.state==='review'?(blocking.length?`${blocking.length} 項覆核`:'條件覆核'):'無',d.state==='review'?'flag active':'idle');
 node(300,150,162,44,'人工證據庫',`${Object.values(index.stores).reduce((a,b)=>a+b,0)} 份已存`,'store');
 if(stages.other)node(10,150,180,44,'其他原因',`! ${stages.other.reasons.length} 項`,'flag');
 const core=node(132,150,140,44,'核心引擎','locked · VLM 關','core');core.setAttribute('opacity','.85');
 fx().flowDots(svg);
}

function details(d){
 const conf=d.confidence;
 const blocking=Array.isArray(d.blocking_reasons)?d.blocking_reasons:(d.reasons||[]);
 const notes=Array.isArray(d.info_reasons)?d.info_reasons:[];
 const noteCount=Number.isFinite(d.info_count)?d.info_count:notes.reduce((a,n)=>a+(n.count||1),0);
 $('round-title').textContent=`${d.video} · 第 ${d.round} 回合`;
 const live=$('live');live.dataset.state=d.state;
 $('state-tag').textContent=d.state==='review'?'REVIEW · 待覆核':'EMIT · 已判定';
 $('detail-kv').innerHTML=[
  ['偵測器',d.detector.kind||'—'],['權重',d.detector.weights||'—'],
  ['場地校正',`${d.calibration.id||'—'} · ${d.calibration.kind||''} ${d.calibration.score!=null?Number(d.calibration.score).toFixed(2):''}`],
  ['幾何參照',d.geometry.status==='launch_reference'?(Array.isArray(d.geometry.frames)&&d.geometry.frames.length?`即時逐格追蹤（${d.geometry.frames.length} 筆校正關鍵格；發射參照 f${d.geometry.sample_frame}）`:`固定發射參照 f${d.geometry.sample_frame}；僅在該格顯示，非逐格對位`):'當格沒有可用幾何參照'],
  ['軌跡點',Object.entries(d.tracks).map(([k,v])=>`${k||'未指派'} ${v.length}`).join(' · ')||'無'],
  ['候選框影格',d.boxes.length],
  ['發射／終結',`${d.t_launch!=null?d.t_launch.toFixed(2):'—'}s → ${d.t_end!=null?d.t_end.toFixed(2):'—'}s`]
 ].map(([k,v])=>`<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('');
 const checks=$('checks');
 checks.innerHTML=d.stages.map(s=>`<li class="${s.status==='flag'?'flag':''}">${esc(s.label)}${s.status==='flag'?` <small class="c-orange">${s.reasons.length} 項</small>`:''}</li>`).join('');
 fx().reveal(checks);
 $('out-main').textContent=d.finish?`${d.finish_label} · ${d.winner||'—'}`:'未判定';
 $('out-sub').textContent=d.finish?`${d.points} 分${d.reviewed?' · 已人工覆核':''}`:'沒有可採用的自動勝負';
 const meter=$('meter');
 meter.querySelector('b').style.left=`${Math.min(100,d.threshold*100)}%`;
 meter.querySelector('i').style.width='0%';
 requestAnimationFrame(()=>requestAnimationFrame(()=>{meter.querySelector('i').style.width=`${Math.max(2,Math.min(100,conf*100))}%`;}));
 fx().count($('conf'),conf,2);
 $('th').textContent=d.threshold.toFixed(2);
 $('th-sign').textContent=d.above_threshold?'≥':'<';
 $('fb-state').textContent=d.state==='review'?'需要人工覆核':'未觸發';
 const reasonsEl=$('reasons');
 if(blocking.length){
  reasonsEl.innerHTML=blocking.map(r=>{const lbl=reasonText(r);return `<li class="flag"><span>${esc(lbl||r)}${lbl?`<br><small class="mono c-grey">${esc(r)}</small>`:''}</span></li>`;}).join('');
 }else if(d.state==='review'){
  reasonsEl.innerHTML=`<li class="idle">無單一阻擋項目${!d.above_threshold?'（信心分數低於門檻）':'（請展開下方過程紀錄確認）'}</li>`;
 }else{
  reasonsEl.innerHTML='<li class="idle">沒有覆核原因</li>';
 }
 fx().reveal(reasonsEl);
 let notesBox=$('reason-notes'),notesSum=$('reason-notes-summary'),notesList=$('reason-notes-list');
 if(!notesBox&&reasonsEl?.parentElement){
  notesBox=document.createElement('details');notesBox.id='reason-notes';notesBox.className='reason-notes';notesBox.hidden=true;
  notesSum=document.createElement('summary');notesSum.id='reason-notes-summary';
  notesList=document.createElement('ul');notesList.id='reason-notes-list';notesList.className='checklist notes-list';
  notesBox.append(notesSum,notesList);reasonsEl.parentElement.append(notesBox);
 }
 if(notesBox&&notesSum&&notesList){
  notesBox.open=false;
  if(notes.length){
   notesBox.hidden=false;
   notesSum.textContent=`過程紀錄與備註（${notes.length} 類${noteCount>notes.length?` · 共 ${noteCount} 筆`:''}）`;
   notesList.innerHTML=notes.map(item=>{
    const lbl=noteLabel(item),det=noteDetail(item);
    return `<li class="note"><span>${esc(lbl)}${lbl!==det?`<br><small class="mono c-grey">${esc(det)}</small>`:''}</span></li>`;
   }).join('');
  }else{
   notesBox.hidden=true;notesList.innerHTML='';
  }
 }
 $('stores').innerHTML=Object.entries(index.stores).map(([k,v])=>`<li><span>${esc(k)}</span><b>${v}</b></li>`).join('')||'<li>無</li>';
 $('top-reasons').textContent=`整個 run：${index.review_count}／${index.round_count} 回合待覆核。`;
 const bar=$('bx-status');bar.dataset.state=d.state;
 const items=bar.querySelectorAll('span');
 const set=(i,label,val)=>{items[i].innerHTML=`${esc(label)} <b>${esc(val)}</b>`;};
 set(0,'回合',`${d.video.replace(/\.mp4$/,'')} R${d.round}`);
 set(1,'信心',`${conf.toFixed(2)} ${d.above_threshold?'≥':'<'} ${d.threshold.toFixed(2)}`);
 set(2,'Fallback',d.state==='review'?`ON · ${blocking.length}`:'OFF');
 set(3,'證據庫',Object.values(index.stores).reduce((a,b)=>a+b,0));
 if(!items[4]){const s=document.createElement('span');s.className='st-state';bar.append(s);}
 bar.querySelector('.st-state').textContent=d.state==='review'?'REVIEW':'EMIT';
 if(d.state==='review'){fx().glitch($('bx-title'));fx().glitch(bar.querySelector('.st-state'));}
 for(const b of document.querySelectorAll('#round-list button'))b.setAttribute('aria-current',String(b.dataset.key===d.key));
 const cur=document.querySelector(`#round-list button[data-key="${CSS.escape(d.key)}"]`),list=$('round-list');if(cur)list.scrollTo({left:cur.offsetLeft-list.offsetLeft-8,behavior:'auto'});
}

function polyCentroid(pts){
 if(!pts||!pts.length)return [0,0];
 let sx=0,sy=0;for(const [x,y] of pts){sx+=x;sy+=y;}
 return [sx/pts.length,sy/pts.length];
}

function canonicalMaskZones(w,h){
 const s=Math.min(w,h)/720,tx=x=>+(w/2+(x-640)*s).toFixed(1),ty=y=>+(h/2+(y-360)*s).toFixed(1);
 const map=pts=>pts.map(([x,y])=>[tx(x),ty(y)]);
 const bowl=[];for(let i=0;i<48;i++){const a=(i/48)*Math.PI*2;bowl.push([tx(640+214*Math.cos(a)),ty(323+214*Math.sin(a))]);}
 return {
  calibrated:false,
  stadium:map([[376,58],[904,58],[942,96],[942,624],[904,662],[376,662],[338,624],[338,96]]),
  battle_area:bowl,
  over_left:map([[370,446],[456,512],[422,630],[396,630],[370,602]]),
  over_right:map([[910,446],[824,512],[858,630],[884,630],[910,602]]),
  xtreme:map([[496,556],[566,576],[714,576],[784,556],[812,640],[468,640]]),
  dividers:[map([[464,512],[494,524],[456,646],[422,646]]),map([[816,512],[786,524],[824,646],[858,646]])],
 };
}

function buildRailRingPath(bowlPts,cx,cy,notchAngle){
 const samples=72,outer=[],inner=[];
 const norm=a=>{let d=a-notchAngle;while(d>Math.PI)d-=Math.PI*2;while(d<-Math.PI)d+=Math.PI*2;return Math.abs(d);};
 const radiusAt=ang=>{
  let best=0,bestDiff=9;
  for(const [px,py] of bowlPts){
   const pa=Math.atan2(py-cy,px-cx);
   let diff=Math.abs(pa-ang);if(diff>Math.PI)diff=Math.PI*2-diff;
   if(diff<bestDiff){bestDiff=diff;best=Math.hypot(px-cx,py-cy);}
  }
  return best||180;
 };
 for(let i=0;i<samples;i++){
  const ang=(i/samples)*Math.PI*2,r=radiusAt(ang),da=norm(ang);
  let kIn=1.01,kOut=1.115;
  if(da<0.15){kIn=0.81;kOut=0.915;}
  else if(da<0.27){const t=(da-0.15)/0.12;kIn=0.81+0.20*t;kOut=0.915+0.20*t;}
  outer.push(`${(cx+r*kOut*Math.cos(ang)).toFixed(1)},${(cy+r*kOut*Math.sin(ang)).toFixed(1)}`);
  inner.push(`${(cx+r*kIn*Math.cos(ang)).toFixed(1)},${(cy+r*kIn*Math.sin(ang)).toFixed(1)}`);
 }
 inner.reverse();
 return `M ${outer.join(' L ')} Z M ${inner.join(' L ')} Z`;
}

function warpZones(baseZones,h){
 if(!baseZones||!h)return null;
 const out={};
 for(const [name,pts] of Object.entries(baseZones)){
  const warped=[];
  for(const [x,y] of pts){
   const w=h[6]*x+h[7]*y+h[8];
   if(!w)return null;
   warped.push([Math.round(((h[0]*x+h[1]*y+h[2])/w)*10)/10,Math.round(((h[3]*x+h[4]*y+h[5])/w)*10)/10]);
  }
  out[name]=warped;
 }
 return out;
}
function liveGeometryAt(d,sourceFrame){
 const geom=d.geometry;
 if(!geom||!Array.isArray(geom.frames)||!geom.frames.length||!geom.base_zones)return null;
 const fs=geom.frames;
 let lo=0,hi=fs.length-1,ans=-1;
 while(lo<=hi){
  const mid=(lo+hi)>>1;
  if(fs[mid][0]<=sourceFrame){ans=mid;lo=mid+1;}else hi=mid-1;
 }
 if(ans<0)return {key:'static',zones:geom.zones,live:false,frame:geom.sample_frame};
 const entry=fs[ans];
 if(!entry[1])return {key:`lost:${entry[0]}`,zones:geom.zones,live:false,lost:true,frame:sourceFrame};
 const warped=warpZones(geom.base_zones,entry[1]);
 if(!warped)return {key:'static',zones:geom.zones,live:false,frame:geom.sample_frame};
 return {key:`live:${entry[0]}`,zones:warped,live:true,frame:sourceFrame};
}
function renderRefMask(g,d,zonesOverride,captionText){
 const [w,h]=d.coordinate_size;
 const srcZones=zonesOverride||(d.geometry&&d.geometry.zones);
 const z=(srcZones&&srcZones.battle_area)?{calibrated:true,...srcZones}:canonicalMaskZones(w,h);
 const toPath=pts=>pts.map(([x,y],i)=>`${i?'L':'M'}${x},${y}`).join(' ')+' Z';
 if(z.stadium){
  el('path',{d:`M0,0 H${w} V${h} H0 Z ${toPath(z.stadium)}`,class:'ref-mask-cutout'},g);
  el('polygon',{points:z.stadium.map(p=>p.join(',')).join(' '),class:'ref-mask-shell'},g);
 }
 if(z.battle_area)el('polygon',{points:z.battle_area.map(p=>p.join(',')).join(' '),class:'ref-mask-bowl'},g);
 for(const k of ['over_left','over_right'])if(z[k])el('polygon',{points:z[k].map(p=>p.join(',')).join(' '),class:'ref-mask-over'},g);
 if(z.xtreme)el('polygon',{points:z.xtreme.map(p=>p.join(',')).join(' '),class:'ref-mask-xtreme'},g);
 for(const div of (z.dividers||[]))el('polygon',{points:div.map(p=>p.join(',')).join(' '),class:'ref-mask-divider'},g);
 const [bx,by]=polyCentroid(z.battle_area);
 const [xx,xy]=z.xtreme?polyCentroid(z.xtreme):[bx,by+200];
 const notchAngle=Math.atan2(by-xy,bx-xx);
 // The real green rail: the stadium model's rail through this round's fit. Without a
 // fitted rail nothing is drawn; only the uncalibrated schematic keeps its drawn ring.
 if(z.rail&&z.rail.length>=8){
  el('polygon',{points:z.rail.map(p=>p.join(',')).join(' '),class:'ref-mask-rail-line'},g);
 }else if(!z.calibrated&&z.battle_area&&z.battle_area.length>=6){
  el('path',{d:buildRailRingPath(z.battle_area,bx,by,notchAngle),class:'ref-mask-rail'},g);
 }
 const br=Math.max(16,Math.round(Math.min(w,h)*0.032));
 const badge=(pt,num)=>{
  if(!pt)return;
  const bg=el('g',{class:'ref-mask-badge'},g);
  el('circle',{cx:pt[0].toFixed(1),cy:pt[1].toFixed(1),r:br},bg);
  const tx=el('text',{x:pt[0].toFixed(1),y:pt[1].toFixed(1)},bg);
  tx.style.fontSize=`${Math.round(br*1.15)}px`;tx.textContent=num;
 };
 badge([bx,by],'1');
 if(z.over_left)badge(polyCentroid(z.over_left),'2');
 if(z.over_right)badge(polyCentroid(z.over_right),'2');
 if(z.xtreme)badge([xx,xy],'3');
 const cap=el('text',{x:w-14,y:h-12,class:'ref-mask-caption'},g);
 cap.textContent=captionText||(z.calibrated?'參考圖遮罩（依發射參照幾何投射，非逐格對位）':'參考圖遮罩（標準正射示意，本回合無可用場地幾何）');
}

function renderZonePolygons(zonesEl,zonesObj){
 zonesEl.innerHTML='';
 for(const [name,pts] of Object.entries(zonesObj||{}))el('polygon',{points:pts.map(p=>p.join(',')).join(' '),class:`ov-zone ${name}`},zonesEl);
}

function setupOverlay(d){
 const svg=$('overlay');svg.innerHTML='';activeGeomKey=null;
 const [w,h]=d.coordinate_size;svg.setAttribute('viewBox',`0 0 ${w} ${h}`);svg.setAttribute('preserveAspectRatio','xMidYMid meet');
 const defs=el('defs',{},svg);
 const pat=el('pattern',{id:'hatch',width:'8',height:'8',patternUnits:'userSpaceOnUse',patternTransform:'rotate(45)'},defs);
 el('rect',{width:'8',height:'8',fill:'rgba(241,230,210,.08)'},pat);el('line',{x1:'0',y1:'0',x2:'0',y2:'8',stroke:'rgba(201,191,168,.42)','stroke-width':'2'},pat);
 const f=el('filter',{id:'glow',x:'-40%',y:'-40%',width:'180%',height:'180%'},defs);
 el('feGaussianBlur',{stdDeviation:'5',result:'b'},f);const m=el('feMerge',{},f);el('feMergeNode',{in:'b'},m);el('feMergeNode',{in:'SourceGraphic'},m);
 const mask=el('g',{id:'g-ref-mask'},svg);
 renderRefMask(mask,d);
 const zones=el('g',{id:'g-zones'},svg);
 renderZonePolygons(zones,d.geometry.zones);
 el('g',{id:'g-trails'},svg);el('g',{id:'g-boxes'},svg);
}

function sourceBoxes(d,t){
 const b=d.boxes;if(!b.length)return null;
 const sourceFrame=Math.round(t*d.fps);
 let lo=0,hi=b.length-1;
 while(lo<hi){const mid=(lo+hi)>>1;if(b[mid][1]<sourceFrame)lo=mid+1;else hi=mid;}
 return b[lo][1]===sourceFrame?b[lo]:null;
}

function trailSegments(tracks,t){
 const segments=new Map();
 for(const [side,points] of Object.entries(tracks))for(const p of points){
  if(p[0]>t||p[0]<t-1.5)continue;
  if(!Number.isInteger(p[4])||!Number.isInteger(p[7]))throw Error('軌跡缺少實體／連續區間標記');
  const key=`${side}:${p[4]}:${p[7]}`;
  if(!segments.has(key))segments.set(key,{side,entity:p[4],points:[]});
  segments.get(key).points.push(p);
 }
 return Array.from(segments.values());
}

function draw(){
 if(!data)return;
 const d=data,t=$('video').currentTime-(d.media_offset||0);
 const sourceFrame=Math.round(t*d.fps);
 $('clock').textContent=`${t.toFixed(2)}s · f${sourceFrame}`;
 syncScrubber();
 const trails=$('g-trails'),boxes=$('g-boxes'),refMask=$('g-ref-mask'),zonesEl=$('g-zones'),maskToggle=$('show-ref-mask');trails.innerHTML='';boxes.innerHTML='';
 const liveGeom=liveGeometryAt(d,sourceFrame);
 if(liveGeom&&refMask&&zonesEl){
  if(activeGeomKey!==liveGeom.key){
   activeGeomKey=liveGeom.key;
   refMask.innerHTML='';
   const cap=liveGeom.live?'參考圖遮罩（即時逐格場地追蹤）':(liveGeom.lost?'參考圖遮罩（本格幾何暫失，沿用發射參照）':'參考圖遮罩（依發射參照幾何投射，非逐格對位）');
   renderRefMask(refMask,d,liveGeom.zones,cap);
   renderZonePolygons(zonesEl,liveGeom.zones);
  }
 }
 if(refMask)refMask.style.display=(!maskToggle||maskToggle.checked)?'':'none';
 const hasLiveFrames=Boolean(liveGeom&&liveGeom.live);
 zonesEl.style.display=$('show-zones').checked&&d.geometry.status==='launch_reference'&&(hasLiveFrames||sourceFrame===d.geometry.sample_frame)?'':'none';
 if($('show-trails').checked)for(const seg of trailSegments(d.tracks,t)){
  if(seg.points.length>1)el('polyline',{points:seg.points.map(p=>`${p[1]},${p[2]}`).join(' '),class:`ov-trail ${seg.side||'unknown'}`},trails);
 }
 const frame=sourceBoxes(d,t);
 if(frame){
  const items=frame[2].filter(b=>b[5]==='primary'||$('show-candidates').checked);
  const lead=items.filter(b=>b[5]==='primary').sort((a,b)=>b[4]-a[4])[0];
  const showBeyMask=!$('show-bey-mask')||$('show-bey-mask').checked;
  for(const b of items.sort((a,b)=>(a[5]==='primary')-(b[5]==='primary'))){
   const [x1,y1,x2,y2,score,kind,label]=b,w=x2-x1,h=y2-y1,primary=kind==='primary';
   if(!primary||showBeyMask){
    el('rect',{x:x1,y:y1,width:w,height:h,rx:3,class:`ov-box ${kind} ${b===lead?'lead':''}`},boxes);
    if(primary){
     el('ellipse',{cx:(x1+x2)/2,cy:(y1+y2)/2,rx:w*0.42,ry:h*0.42,class:'ov-ring'},boxes);
     if(b===lead){const k=Math.min(w,h)*0.3;el('path',{class:'ov-corner',d:[[x1-6,y1-6,1,1],[x2+6,y1-6,-1,1],[x1-6,y2+6,1,-1],[x2+6,y2+6,-1,-1]].map(([cx,cy,dx,dy])=>`M${cx+dx*k} ${cy}H${cx}V${cy+dy*k}`).join('')},boxes);}
    }
   }
   const text=primary?`${label} · bey · ${score.toFixed(2)}`:`${String(label).replace(/_/g,' ')} ${score.toFixed(2)}`;
   const g=el('g',{class:`ov-label ${primary?'':'candidate'}`},boxes);
   // Keep labels readable when the frame is drawn small (narrow screens).
   const k=Math.max(1,Math.min(2.6,d.coordinate_size[0]/($('overlay').clientWidth||d.coordinate_size[0])*0.7));
   const fs=(primary?15:13)*k,th=fs+7*k,tw=text.length*fs*0.62+12*k,ly=Math.max(0,y1-th-4);
   const lx=Math.max(0,Math.min(x1,d.coordinate_size[0]-tw));
   el('rect',{x:lx,y:ly,width:tw,height:th,rx:3},g);
   const tx=el('text',{x:lx+6*k,y:ly+th-5*k,'font-size':fs},g);tx.style.fontSize=fs+'px';tx.textContent=text;
  }
 }
}

function loop(){draw();if(!$('video').paused)raf=requestAnimationFrame(loop);}

function setupVideo(d){
 const v=$('video'),empty=$('video-empty'),msg=$('video-empty-msg')||empty;
 cancelAnimationFrame(raf);
 autoStop=true;
 const off=d.media_offset||0,start=Math.max(0,(d.t_launch??0)+off-1);
 empty.hidden=true;
 if(!d.src){v.removeAttribute('src');v.load();empty.hidden=false;msg.textContent='未附原影片（不在本次 run 的 videos.json 允許清單）';syncScrubber();draw();return;}
 if(v.getAttribute('src')!==d.src){v.src=d.src;}
 const seek=()=>{v.defaultPlaybackRate=currentRate;v.playbackRate=currentRate;v.currentTime=start;syncScrubber();draw();};
 if(v.readyState>=1)seek();else v.addEventListener('loadedmetadata',seek,{once:true});
 v.onerror=()=>{empty.hidden=false;msg.textContent='原影片無法載入；疊加資料仍可在暫停時檢視。';syncScrubber();};
}

let activeRun=null;
function apiPath(rel){return activeRun?`/api/dispatch/runs/${encodeURIComponent(activeRun)}/${rel}`:rel;}

async function select(key){
 if(!index.rounds.some(r=>r.key===key))key=index.rounds[0]?.key;
 if(!key)return;
 const cacheKey=`${activeRun||''}:${key}`;
 if(!cache.has(cacheKey))cache.set(cacheKey,await getJSON(apiPath(`data/${encodeURIComponent(key)}.json`)));
 data=cache.get(cacheKey);
 details(data);flow(data);setupOverlay(data);setupVideo(data);
}

async function initRuns(){
 const requested=new URLSearchParams(location.search).get('run');
 try{
  const out=await getJSON('/api/dispatch/runs');
  const runs=out.runs||[];
  if(!runs.length){if(requested)activeRun=requested;return;}
  activeRun=runs.some(r=>r.id===requested)?requested:(requested||out.active||runs[0].id);
  const block=$('run-switcher-block'),sel=$('run-select');
  if(block&&sel){
   sel.innerHTML=runs.map(r=>`<option value="${esc(r.id)}"${r.id===activeRun?' selected':''}>${esc(r.label)} · ${r.review_count}/${r.round_count} 待覆核</option>`).join('');
   block.hidden=false;
   sel.addEventListener('change',()=>{
    const u=new URL(location.href);u.searchParams.set('run',sel.value);u.hash='';location.href=u.href;
   });
  }
 }catch{if(requested)activeRun=requested;}
}

async function main(){
 await initRuns();
 try{index=await getJSON(apiPath('index.json'));}catch(e){$('round-title').textContent='無法讀取回合資料：'+e.message;return;}
 if(!index.rounds.length){$('round-title').textContent='這個 run 沒有回合';return;}
 renderList();
 const v=$('video'),sc=$('scrubber');
 applyRate(currentRate);
 $('rate-group')?.addEventListener('click',e=>{const b=e.target.closest('button[data-rate]');if(b)applyRate(Number(b.dataset.rate));});
 $('play').addEventListener('click',()=>{if(v.paused){v.playbackRate=currentRate;v.play().catch(()=>{});}else v.pause();});
 $('step-prev')?.addEventListener('click',()=>stepFrame(-1));
 $('step-next')?.addEventListener('click',()=>stepFrame(1));
 sc?.addEventListener('pointerdown',()=>{scrubbing=true;});
 sc?.addEventListener('input',()=>{
  scrubbing=true;
  const next=Number(sc.value);
  if(Number.isFinite(next)){
   autoStop=!(data&&data.t_end!=null&&next-(data.media_offset||0)>data.t_end+1.5);
   v.currentTime=next;
   draw();
  }
 });
 sc?.addEventListener('change',()=>{scrubbing=false;syncScrubber();draw();});
 window.addEventListener('pointerup',()=>{if(scrubbing){scrubbing=false;syncScrubber();}});
 v.addEventListener('durationchange',syncScrubber);
 v.addEventListener('play',()=>{v.playbackRate=currentRate;$('play').textContent='暫停';loop();});
 v.addEventListener('pause',()=>{$('play').textContent='播放回合';draw();});
 v.addEventListener('seeked',draw);
 v.addEventListener('timeupdate',()=>{syncScrubber();if(autoStop&&data&&data.t_end!=null&&v.currentTime-(data.media_offset||0)>data.t_end+1.5&&!v.paused)v.pause();});
 $('to-launch').addEventListener('click',()=>{if(data){autoStop=true;v.currentTime=Math.max(0,(data.t_launch??0)+(data.media_offset||0)-0.2);}});
 $('to-end').addEventListener('click',()=>{if(data){autoStop=false;v.currentTime=Math.max(0,(data.t_end??0)+(data.media_offset||0)-0.2);}});
 document.addEventListener('keydown',e=>{
  if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement?.tagName)&&document.activeElement!==sc)return;
  if(e.key==='ArrowLeft'){e.preventDefault();stepFrame(-1);}
  else if(e.key==='ArrowRight'){e.preventDefault();stepFrame(1);}
  else if(e.key===' '&&document.activeElement!==sc){e.preventDefault();$('play').click();}
 });
 const beyMask=$('show-bey-mask');
 if(beyMask){
  try{const saved=localStorage.getItem('bxjudge.showBeyMask');if(saved!==null)beyMask.checked=saved==='1';}catch{}
  beyMask.addEventListener('change',()=>{try{localStorage.setItem('bxjudge.showBeyMask',beyMask.checked?'1':'0');}catch{}draw();});
 }
 for(const id of ['show-ref-mask','show-candidates','show-zones','show-trails'])$(id)?.addEventListener('change',draw);
 document.addEventListener('bxfx',()=>{if(data)flow(data);});
 window.addEventListener('hashchange',()=>select(decodeURIComponent(location.hash.slice(1))));
 await select(decodeURIComponent(location.hash.slice(1)));
}
main();
