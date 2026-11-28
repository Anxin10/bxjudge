export const options = {
 relation:[['unreviewed','尚未選擇'],['same','同一顆'],['different','不同顆'],['uncertain','看不清／無法判定']],
 scope:[['unreviewed','尚未選擇'],['same_round','同一回合'],['different_round','不同回合／重新發射'],['unknown','看不清／不知道']],
 side_before:[['unreviewed','未標記'],['X','X'],['B','B'],['unknown','不知道']],
 side_after:[['unreviewed','未標記'],['X','X'],['B','B'],['unknown','不知道']],
 visibility_before:[['unreviewed','未標記'],['visible','可見'],['partially_occluded','部分遮擋'],['unusable','畫面不可用'],['unknown','不知道']],
 visibility_after:[['unreviewed','未標記'],['visible','可見'],['partially_occluded','部分遮擋'],['unusable','畫面不可用'],['unknown','不知道']],
 collision:[['unreviewed','未標記'],['yes','確認有碰撞'],['no','確認沒有碰撞'],['unknown','不知道']]
};
const choiceTone = {
 same:'ok', same_round:'ok', visible:'ok', no:'ok', X:'ok',
 different:'warn', different_round:'warn', unusable:'warn', yes:'warn', B:'coral',
 uncertain:'muted', unknown:'muted', partially_occluded:'muted'
};
export function blankCase(id){return {case_id:id,reviewed:false,...Object.fromEntries(Object.keys(options).map(k=>[k,'unreviewed'])),note:''};}
export function validateDraft(cases,manifest){
 if(!Array.isArray(cases)||cases.length!==manifest.cases.length)throw Error('草稿片段數量不符');
 for(let i=0;i<cases.length;i++){
  const c=cases[i];
  if(!c||c.case_id!==manifest.cases[i].case_id||typeof c.reviewed!=='boolean'||typeof c.note!=='string'||c.note.length>4000)throw Error('草稿欄位不符');
  if(Object.keys(c).sort().join('|')!==Object.keys(blankCase(c.case_id)).sort().join('|'))throw Error('草稿含未知欄位');
  for(const [k,values] of Object.entries(options))if(!values.some(v=>v[0]===c[k]))throw Error('草稿選項無效');
 }
 return cases;
}
export function stats(cases){return {reviewed:cases.filter(c=>c.reviewed).length,uncertain:cases.filter(c=>c.reviewed&&c.relation==='uncertain').length};}
export function payload(cases,sha,parent){
 for(const c of cases)if(c.reviewed&&(c.relation==='unreviewed'||c.scope==='unreviewed'))throw Error('請為已確認的組別選擇同物件關係及同回合狀態；不清楚可選未知');
 return {schema:'bxjudge.reid-review-labels.v1',manifest_sha256:sha,submitted_at:new Date().toISOString(),supersedes:parent,cases:structuredClone(cases)};
}
export function exportText(data){return JSON.stringify(data,null,2)+String.fromCharCode(10);}
const escapeText=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function originBanner(c){
 const f1=c.before?.frame, f2=c.after?.frame;
 const hasFrames=Number.isFinite(f1)&&Number.isFinite(f2);
 const df=hasFrames?f2-f1:null;
 const first=c.clip?.first_source_frame, last=c.clip?.last_source_frame;
 const range=Number.isFinite(first)&&Number.isFinite(last)?`短片範圍 f${first}–f${last}`:'同組短片';
 if(df===0){
  return `<div class="origin-banner same-frame"><span class="tag c-cyan bg-cyan">同片同影格 · Δ=0 格</span><span>原片 <code class="mono">${escapeText(c.video)}</code> · ${range} · 青框 ① 與珊瑚框 ② 都是 <b>f${f1}</b> 同一張畫面上的兩個候選框（非不同影片）</span></div>`;
 }
 if(hasFrames){
  return `<div class="origin-banner diff-frame"><span class="tag c-gold bg-gold">同一支短片 · 前後相隔 ${Math.abs(df)} 格</span><span>原片 <code class="mono">${escapeText(c.video)}</code> · ${range} · 青框 ① <b>f${f1}</b> → 珊瑚框 ② <b>f${f2}</b>（皆擷取自左側同一段短片）</span></div>`;
 }
 return `<div class="origin-banner"><span class="tag c-gold bg-gold">同一支短片</span><span>原片 <code class="mono">${escapeText(c.video)}</code></span></div>`;
}
function clipControls(c,i){
 const f1=c.before?.frame, f2=c.after?.frame;
 const sameFrame=Number.isFinite(f1)&&Number.isFinite(f2)&&f1===f2;
 const seekBtns=sameFrame
  ? `<button type="button" class="clip-btn" data-seek="${f1}" data-i="${i}">跳到 ①② (f${f1})</button>`
  : `${Number.isFinite(f1)?`<button type="button" class="clip-btn cyan" data-seek="${f1}" data-i="${i}">跳到 ① (f${f1})</button>`:''}${Number.isFinite(f2)?`<button type="button" class="clip-btn coral" data-seek="${f2}" data-i="${i}">跳到 ② (f${f2})</button>`:''}`;
 return `<div class="clip-controls"><button type="button" class="clip-btn" data-toggle-play="1" data-i="${i}">▶ 播放／暫停</button>${seekBtns}<span class="rate-group" role="group" aria-label="播放速度"><button type="button" class="rate-btn" data-rate="0.25" data-i="${i}">0.25×</button><button type="button" class="rate-btn" data-rate="0.5" data-i="${i}">0.5×</button><button type="button" class="rate-btn active" data-rate="1" data-i="${i}">1×</button><button type="button" class="rate-btn" data-rate="2" data-i="${i}">2×</button><button type="button" class="rate-btn" data-rate="4" data-i="${i}">4×</button></span></div>`;
}
function mount(){
 const {manifest,sha}=JSON.parse(document.getElementById('data').textContent);
 const saveURL=new URL('save',document.baseURI).pathname,savedURL=new URL('saved',document.baseURI).pathname;
 const key='bxjudge.reid-review.'+sha;
 let cases=manifest.cases.map(c=>blankCase(c.case_id)),parent=null;
 let originalRaw=null,blocked=false,storageAvailable=true,persisted=false,saving=false;
 const status=document.getElementById('status'),error=document.getElementById('error');
 try{
  originalRaw=localStorage.getItem(key);
  if(originalRaw!==null){
   const draft=JSON.parse(originalRaw);
   if(!draft||draft.manifest_sha256!==sha||!(draft.parent===null||/^[a-f0-9]{64}$/.test(draft.parent)))throw Error('草稿版本或修訂來源不符');
   cases=validateDraft(draft.cases,manifest);parent=draft.parent;persisted=true;
  }
 }catch(e){
  if(originalRaw!==null){
   blocked=true;
   error.textContent='原草稿無法驗證，表單已鎖定，原始資料未覆寫：'+e.message+'。可匯出原始草稿，或明確載入專案已存版本。';
  }else{
   storageAvailable=false;
   error.textContent='此瀏覽器無法讀取持久草稿；變更只在記憶體，請勿直接關頁，請保存到專案或匯出備份。';
  }
 }
 const controls=document.getElementById('cases');
 const jumps=document.getElementById('case-jumps');
 function select(i,name,title,compact=false){
  const opts=options[name];
  const btns=opts.filter(([v])=>v!=='unreviewed').map(([v,t])=>`<button type="button" class="seg-btn${compact?' compact':''}" data-i="${i}" data-field-btn="${name}" data-choice="${v}" data-tone="${choiceTone[v]||'muted'}" aria-pressed="false">${t}</button>`).join('');
  return `<div class="field-group"><span class="field-title">${title}</span><div class="seg-group" role="group" aria-label="${title}">${btns}</div><select class="sr-select" data-i="${i}" data-field="${name}" aria-label="${title}">${opts.map(([v,t])=>`<option value="${v}">${t}</option>`).join('')}</select></div>`;
 }
 function endpoint(c,which,label,kind){
  const e=c[which],b=e.box;const pad=45;
  const x=Math.max(0,b[0]-pad),y=Math.max(0,b[1]-pad),w=b[2]-b[0]+2*pad,h=b[3]-b[1]+2*pad;
  const bw=b[2]-b[0],bh=b[3]-b[1],k=Math.min(bw,bh)*0.28;
  const corners=[[b[0],b[1],1,1],[b[2],b[1],-1,1],[b[0],b[3],1,-1],[b[2],b[3],-1,-1]].map(([cx,cy,dx,dy])=>`M${cx+dx*k} ${cy}H${cx}V${cy+dy*k}`).join('');
  const scoreTxt=Number.isFinite(Number(e.score))?` ${Number(e.score).toFixed(2)}`:'';
  const deltaTag=which==='after'&&Number.isFinite(c.before?.frame)&&Number.isFinite(e.frame)
   ?(e.frame===c.before.frame?' · 同一影格':` · +${e.frame-c.before.frame} 格`):'';
  return `<figure class="ep ep-${kind}"><svg viewBox="${x} ${y} ${w} ${h}" role="img" aria-label="片段${label}來源影格${e.frame}"><image href="${escapeText(e.image)}" width="${c.source_size[0]}" height="${c.source_size[1]}" class="src"/><rect class="ov-box primary" x="${b[0]}" y="${b[1]}" width="${bw}" height="${bh}"/><path class="ov-corner" d="${corners}"/><g class="ov-label"><rect x="${b[0]}" y="${Math.max(y,b[1]-22)}" width="${Math.min(w,96)}" height="20"/><text x="${b[0]+5}" y="${Math.max(y,b[1]-22)+15}">${label}${scoreTxt}</text></g></svg><figcaption><strong>${which==='before'?'青框':'珊瑚框'} ${label}</strong> · 同片 f${e.frame}${deltaTag} · <a href="${escapeText(e.image)}" target="_blank" rel="noopener">原圖 ↗</a></figcaption></figure>`;
 }
 controls.innerHTML=manifest.cases.map((c,i)=>`<article class="panel bx-block case" id="case-${i}" data-i="${i}" data-state="review"><header><span class="block-label live">Case ${i+1}</span><h2>第 ${i+1} 組 · ${escapeText(c.video)}</h2><span class="tag state-text case-state">待核對</span></header>${originBanner(c)}<div class="case-grid"><div class="stage-col"><div class="stage"><video controls preload="metadata" src="${escapeText(c.clip.path)}"></video><div class="scan" aria-hidden="true"></div></div>${clipControls(c,i)}</div><div class="endpoints">${endpoint(c,'before','①','a')}${endpoint(c,'after','②','b')}</div></div><p class="muted case-hint">①② 只是同片段內的兩個候選框編號，與 X／B 側別無關；影片左上角為原始來源影格。</p><div class="controls main-controls">${select(i,'relation','1. 兩段是否同一顆？（必填）')}${select(i,'scope','2. 前後是否屬同一回合？（必填）')}</div><details class="extra-details"><summary>選填：標記 X／B、可見性、碰撞與補充說明</summary><div class="controls extra-controls">${select(i,'side_before','青框 ① 身分',true)}${select(i,'side_after','珊瑚框 ② 身分',true)}${select(i,'visibility_before','青框 ① 可見性',true)}${select(i,'visibility_after','珊瑚框 ② 可見性',true)}${select(i,'collision','這段是否確有碰撞？',true)}</div><label class="note-label">補充說明<textarea data-i="${i}" data-field="note" maxlength="4000" rows="2" placeholder="例如：陀螺被手遮擋、畫面太糊…"></textarea></label></details><label class="confirm confirm-toggle"><input type="checkbox" data-i="${i}" data-field="reviewed"><span>這組已核對完成（看不清也可以勾選確認）</span></label><details><summary>來源與程式拒絕原因</summary><p>${escapeText(c.reasons.join('；'))}</p><small>原生 ID ${c.native_ids.join(' → ')}；候選 scope 尚未確認。你對同回合的標記不會自動建立全場範圍或改判決。</small></details></article>`).join('');
 if(jumps){
  jumps.innerHTML=manifest.cases.map((c,i)=>`<button type="button" class="jump-pill" data-jump="${i}" data-state="review">第 ${i+1} 組 · ${escapeText(c.video.replace('.mp4','').slice(-6))} <em class="jump-mark">待核對</em></button>`).join('');
 }
 function render(){
  for(const el of controls.querySelectorAll('[data-field]')){
   const c=cases[Number(el.dataset.i)];if(!c)continue;
   el.disabled=blocked;
   if(el.type==='checkbox')el.checked=c[el.dataset.field];else el.value=c[el.dataset.field];
  }
  for(const btn of controls.querySelectorAll('[data-field-btn]')){
   const c=cases[Number(btn.dataset.i)];if(!c||!btn.dataset.fieldBtn)continue;
   const active=c[btn.dataset.fieldBtn]===btn.dataset.choice;
   btn.disabled=blocked;
   if(btn.setAttribute)btn.setAttribute('aria-pressed',String(active));
   if(btn.classList)btn.classList.toggle?.('active',active);
  }
  document.getElementById('save').disabled=blocked||saving;
  document.getElementById('restore').disabled=saving||!saved.length;
  document.getElementById('export').textContent=blocked?'匯出原始草稿':'匯出 JSON 備份';
  const s=stats(cases);
  document.getElementById('progress').textContent=blocked?'原草稿待處理，核對表單鎖定':`已核對 ${s.reviewed}／${cases.length} 組；其中 ${s.uncertain} 組看不清（不是判對）`;
  for(const art of controls.querySelectorAll('article.case')){
   if(!art.querySelector)continue;
   const c=cases[Number(art.dataset.i)];if(!c)continue;
   art.dataset.state=c.reviewed?'judged':'review';
   const st=art.querySelector('.case-state');if(st)st.textContent=c.reviewed?'已核對 ✓':'待核對';
   const cf=art.querySelector('.confirm-toggle');if(cf&&cf.classList)cf.classList.toggle('checked',c.reviewed);
  }
  if(jumps&&jumps.querySelectorAll){
   for(const pill of jumps.querySelectorAll('[data-jump]')){
    const c=cases[Number(pill.dataset.jump)];if(!c)continue;
    pill.dataset.state=c.reviewed?'judged':'review';
    const mk=pill.querySelector?.('.jump-mark');if(mk)mk.textContent=c.reviewed?'✓':'待核對';
   }
  }
  const bar=document.getElementById('reid-status');
  if(bar&&bar.dataset){bar.dataset.state=blocked||s.reviewed<cases.length?'review':'judged';const v=bar.querySelectorAll('b');if(v[0])v[0].textContent=blocked?'鎖定':`${s.reviewed}／${cases.length}`;}
 }
 function remember(){
  if(blocked)return false;
  if(!storageAvailable){persisted=false;return false;}
  try{
   localStorage.setItem(key,JSON.stringify({manifest_sha256:sha,parent,cases}));persisted=true;return true;
  }catch(e){
   persisted=false;storageAvailable=false;
   error.textContent='此瀏覽器無法持久保存草稿；目前變更只在記憶體，請保存到專案或匯出備份，請勿直接關頁。';
   return false;
  }
 }
 function markDirty(){
  if(blocked)return;
  status.textContent=remember()?'草稿已變更，尚未保存到專案。':'變更只在此頁記憶體，尚未保存到專案；請勿關頁，先保存或匯出備份。';
 }
 function seekCaseVideo(i,targetFrame){
  const art=controls.querySelector?.(`article.case[data-i="${i}"]`);
  const video=art?.querySelector?.('video');
  const clip=manifest.cases[i]?.clip;
  if(!video||!clip)return;
  const doSeek=()=>{
   if(!Number.isFinite(video.duration)||video.duration<=0)return;
   const span=Math.max(1,(clip.frame_count||1)-1);
   const ratio=Math.min(1,Math.max(0,(targetFrame-clip.first_source_frame)/span));
   video.pause();
   video.currentTime=ratio*video.duration;
  };
  if(video.readyState>=1)doSeek();else{video.addEventListener('loadedmetadata',doSeek,{once:true});video.load();}
 }
 controls.addEventListener('click',e=>{
  const target=e.target?.closest?.('button');if(!target)return;
  if(target.dataset.fieldBtn){
   if(blocked)return;
   const idx=Number(target.dataset.i),field=target.dataset.fieldBtn,val=target.dataset.choice;
   cases[idx][field]=cases[idx][field]===val?'unreviewed':val;
   markDirty();render();return;
  }
  if(target.dataset.seek!==undefined){
   seekCaseVideo(Number(target.dataset.i),Number(target.dataset.seek));return;
  }
  if(target.dataset.togglePlay){
   const art=controls.querySelector?.(`article.case[data-i="${target.dataset.i}"]`);
   const video=art?.querySelector?.('video');if(!video)return;
   const r=Number(video.dataset.rate)||1;
   video.defaultPlaybackRate=r;video.playbackRate=r;
   if(video.paused)video.play().catch(()=>{});else video.pause();
   return;
  }
  if(target.dataset.rate){
   const idx=Number(target.dataset.i),rate=Number(target.dataset.rate);
   const art=controls.querySelector?.(`article.case[data-i="${idx}"]`);
   const video=art?.querySelector?.('video');
   if(video){video.dataset.rate=String(rate);video.defaultPlaybackRate=rate;video.playbackRate=rate;}
   for(const b of art?.querySelectorAll?.('[data-rate]')||[])b.classList.toggle('active',Number(b.dataset.rate)===rate);
  }
 });
 if(jumps&&jumps.addEventListener){
  jumps.addEventListener('click',e=>{
   const btn=e.target?.closest?.('[data-jump]');if(!btn)return;
   document.getElementById('case-'+btn.dataset.jump)?.scrollIntoView?.({behavior:'smooth',block:'start'});
  });
 }
 controls.addEventListener('change',e=>{
  const el=e.target;if(blocked||!el.dataset.field)return;
  cases[Number(el.dataset.i)][el.dataset.field]=el.type==='checkbox'?el.checked:el.value;
  markDirty();render();
 });
 controls.addEventListener('input',e=>{
  const el=e.target;if(blocked||el.dataset.field!=='note')return;
  cases[Number(el.dataset.i)].note=el.value;markDirty();
 });
 document.getElementById('save').addEventListener('click',async()=>{
  if(blocked||saving)return;
  error.textContent='';
  try{
   const p=payload(cases,sha,parent);if(!stats(cases).reviewed)throw Error('尚未確認任何一組');
   saving=true;render();
   const response=await fetch(saveURL,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});
   const result=await response.json();
   if(!response.ok||!result.saved)throw Error(result.error||'沒有收到儲存成功回執');
   parent=result.sha256;remember();
   status.textContent=`已保存 ${result.reviewed_cases} 組到專案：${result.filename}；SHA-256 ${result.sha256}。舊版保留。`;
   if(JSON.stringify(cases)!==JSON.stringify(p.cases))status.textContent+=' 頁面另有較新的未存修改，請再次保存。';
   await refreshSaved().catch(()=>{error.textContent='已保存到專案，但版本清單更新失敗；請重新載入清單。';});
  }catch(e){
   error.textContent=e.message+(persisted?'；此瀏覽器版本仍在，尚未保存到專案。':'；目前變更只在記憶體，請勿關頁或重新載入，先匯出備份。');
  }finally{saving=false;render();}
 });
 document.getElementById('export').addEventListener('click',()=>{
  try{
   // Backup must also be possible for an incomplete or invalid draft.
   const data=blocked?originalRaw:exportText({schema:'bxjudge.reid-review-labels.v1',manifest_sha256:sha,submitted_at:new Date().toISOString(),supersedes:parent,cases:structuredClone(cases)});
   const url=URL.createObjectURL(new Blob([data],{type:'application/json'})),link=document.createElement('a');
   link.href=url;link.download=(blocked?'reid-original-draft-':'reid-labels-')+sha.slice(0,16)+'.json';link.click();
   setTimeout(()=>URL.revokeObjectURL(url),1000);
   status.textContent=blocked?'已要求下載原始草稿，原資料與表單鎖定均保留；這不代表專案保存。':'已要求下載JSON備份；這不代表已儲存到專案。';
  }catch(e){error.textContent=e.message;}
 });
 let saved=[];
 async function refreshSaved(){
  const response=await fetch(savedURL);if(!response.ok)throw Error('無法讀取已存版本清單');
  saved=(await response.json()).snapshots;const select=document.getElementById('saved');
  select.innerHTML=saved.length?saved.map((x,i)=>`<option value="${i}">${escapeText(x.payload.submitted_at)} · ${x.reviewed_cases}組 · ${x.sha256.slice(0,10)}</option>`).join(''):'<option>目前尚無專案保存版本</option>';
  document.getElementById('restore').disabled=saving||!saved.length;
 }
 document.getElementById('restore').addEventListener('click',()=>{
  if(saving)return;
  const chosen=saved[Number(document.getElementById('saved').value)];
  if(!chosen||!confirm('載入會取代此頁目前草稿；專案歷史版本不會刪除。無法驗證的原草稿會先另存瀏覽器備份，備份失敗就不取代。是否載入？'))return;
  try{
   const next=structuredClone(validateDraft(chosen.payload.cases,manifest));
   if(blocked){
    const backupKey=key+'.recovery.'+crypto.randomUUID();
    localStorage.setItem(backupKey,originalRaw);
    localStorage.setItem(key,JSON.stringify({manifest_sha256:sha,parent:chosen.sha256,cases:next}));
    blocked=false;storageAvailable=true;persisted=true;
   }
   cases=next;parent=chosen.sha256;error.textContent='';remember();render();
   status.textContent='已載入專案版本 '+parent+'；之後修改另存新版本。'+(persisted?'':' 此頁只在記憶體中，請勿直接關頁。');
  }catch(e){error.textContent=e.message+'；沒有取代原始草稿。';}
 });
 render();
 if(blocked)status.textContent='原草稿未覆寫，請先處理版本差異。';
 refreshSaved().catch(e=>{error.textContent+=' '+e.message+'；仍可匯出備份，不要把記憶體內容當成專案已存版本。';});
}
if(typeof document!=='undefined')mount();
