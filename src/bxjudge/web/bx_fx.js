// BXJudge workbench motion layer. Everything here is decoration: with motion off
// (toggle or prefers-reduced-motion) every value is set immediately and stays readable.
(function(){
 const KEY='bxjudge.fx';
 function stored(){try{return localStorage.getItem(KEY);}catch(e){return null;}}
 function store(v){try{localStorage.setItem(KEY,v);}catch(e){}}
 const reduced=()=>typeof matchMedia==='function'&&matchMedia('(prefers-reduced-motion: reduce)').matches;
 const on=()=>document.body.classList.contains('fx-on');
 function apply(enabled){
  document.body.classList.toggle('fx-on',enabled);
  for(const b of document.querySelectorAll('.fx-toggle')){
   b.setAttribute('aria-pressed',String(enabled));b.textContent=enabled?'動效：開':'動效：關';
  }
 }
 function count(el,value,digits,suffix){
  digits=digits??2;suffix=suffix??'';
  const done=()=>{el.textContent=Number(value).toFixed(digits)+suffix;};
  if(!on()||!Number.isFinite(value))return done();
  const start=performance.now(),dur=700,from=0;
  // Overshoot slightly then settle, like a value being computed.
  function frame(now){
   const p=Math.min(1,(now-start)/dur),e=1-Math.pow(1-p,3),wobble=p<1?Math.sin(p*9)*(1-p)*0.06:0;
   el.textContent=(from+(value-from)*e+wobble*Math.abs(value||1)).toFixed(digits)+suffix;
   if(p<1)requestAnimationFrame(frame);else done();
  }
  requestAnimationFrame(frame);
 }
 function glitch(el){
  if(!el||!on())return;
  el.classList.remove('glitch');void el.offsetWidth;el.classList.add('glitch');
  setTimeout(()=>el.classList.remove('glitch'),450);
 }
 function reveal(list){
  const items=[...list.children];
  if(!on()){items.forEach(i=>i.style.opacity='');return;}
  items.forEach((item,i)=>{item.style.opacity='0';setTimeout(()=>{item.style.transition='opacity .25s';item.style.opacity='';},90*i+120);});
 }
 function flowDots(svg){
  for(const old of svg.querySelectorAll('.dot'))old.remove();
  let i=0;
  for(const path of svg.querySelectorAll('path.edge')){
   const dot=document.createElementNS('http://www.w3.org/2000/svg','circle');
   dot.setAttribute('r','4');dot.setAttribute('class','dot');
   dot.style.offsetPath=`path("${path.getAttribute('d')}")`;
   dot.style.setProperty('--dur',(path.classList.contains('loop')?5:2.4)+'s');
   dot.style.setProperty('--delay',(i++*0.35)+'s');
   if(path.classList.contains('loop'))dot.style.fill='var(--coral)';
   path.after(dot);
  }
 }
 // Version of the code the workbench server runs (from /api/version); absent on static copies.
 function showVersion(){
  if(typeof fetch!=='function')return;
  fetch('/api/version',{cache:'no-store'}).then(r=>r.ok?r.json():null).then(v=>{
   if(!v||!v.version)return;
   const host=document.querySelector('.bx-top .fx-toggle');if(!host||document.querySelector('.bx-version'))return;
   const tag=document.createElement('span');tag.className='bx-version';
   let text='v'+v.version;
   if(v.commit)text+=' · '+(v.branch||'?')+'@'+v.commit+(v.dirty?'*':'');
   tag.textContent=text;
   tag.title='程式版本 '+text+(v.committed_at?'\n提交時間 '+v.committed_at:'')+(v.dirty?'\n* 有未提交的修改':'');
   host.before(tag);
  }).catch(()=>{});
 }
 function enhanceLegacy(){
  if(document.body.classList.contains('bx')||!document.querySelector('header.bx-top'))return;
  document.body.classList.add('bx-legacy');
  const path=location.pathname||'';
  if(path.startsWith('/identity-audit')){
   const caseSel=document.getElementById('case');
   const hostBar=caseSel?.closest('.bar');
   if(caseSel&&hostBar&&!document.querySelector('.bx-origin-note')){
    const note=document.createElement('div');
    note.className='bx-origin-note';
    note.innerHTML='<span class="tag c-gold bg-gold">片段來源說明</span><span>本頁下拉選單的 <b>片段 1</b>（<code>20261001_201622.mp4</code>）與 <b>片段 2</b>（<code>20261001_201712.mp4</code>）源自<b>兩支不同原片</b>，可點右側按鈕快速切換。</span>';
    const switcher=document.createElement('span');
    switcher.style.cssText='display:inline-flex;gap:6px;margin-left:auto;flex-wrap:wrap';
    const syncBtns=()=>{
     const opts=[...caseSel.options];
     if(!opts.length)return;
     switcher.innerHTML='';
     opts.forEach((opt,idx)=>{
      const b=document.createElement('button');b.type='button';
      b.textContent=`片段 ${idx+1}：${opt.textContent.split('·')[0].trim().replace('.mp4','')}`;
      if(String(idx)===String(caseSel.value))b.classList.add('bx-seg-active');
      b.addEventListener('click',()=>{caseSel.value=String(idx);caseSel.dispatchEvent(new Event('change'));syncBtns();});
      switcher.appendChild(b);
     });
    };
    note.appendChild(switcher);
    hostBar.before(note);
    caseSel.addEventListener('change',syncBtns);
    new MutationObserver(syncBtns).observe(caseSel,{childList:true});
    syncBtns();
   }
   const playBtn=document.getElementById('play');
   if(playBtn&&!document.getElementById('audit-rate-group')){
    const rates=[0.25,0.5,1,2,4];
    let cur=1;try{const s=Number(localStorage.getItem('bxjudge.playbackRate'));if(rates.includes(s))cur=s;}catch{}
    window.__bxAuditRate=cur;
    const grp=document.createElement('span');grp.id='audit-rate-group';grp.className='rate-group';grp.setAttribute('role','group');grp.setAttribute('aria-label','播放倍速');
    rates.forEach(r=>{
     const b=document.createElement('button');b.type='button';b.className='rate-btn'+(r===cur?' active':'');
     b.dataset.rate=String(r);b.textContent=r+'×';
     b.addEventListener('click',()=>{
      window.__bxAuditRate=r;try{localStorage.setItem('bxjudge.playbackRate',String(r));}catch{}
      for(const x of grp.querySelectorAll('.rate-btn'))x.classList.toggle('active',x===b);
     });
     grp.appendChild(b);
    });
    playBtn.after(grp);
   }
  }else if(path.startsWith('/two-bey')){
   const h1=document.querySelector('body > h1');
   if(h1&&!document.querySelector('.bx-origin-note')){
    const note=document.createElement('div');
    note.className='bx-origin-note';
    note.innerHTML='<span class="tag c-gold bg-gold">片段來源說明</span><span>上方兩支影片源自<b>兩支不同原片</b>（<code>20261001_201622.mp4</code> 第 1 段 vs <code>20261001_201712.mp4</code> 第 1 段）；下方折疊內的「<code>20261001_201712.mp4</code> · 紀錄第 2 段」則與上方第 1 段<b>源自同一支原片</b>。</span>';
    h1.after(note);
   }
   for(const v of document.querySelectorAll('article video')){
    if(v.nextElementSibling?.classList.contains('bx-video-bar'))continue;
    const bar=document.createElement('div');bar.className='bx-video-bar';
    const playBtn=document.createElement('button');playBtn.type='button';playBtn.textContent='▶ 播放／暫停';
    let rate=1;try{const s=Number(localStorage.getItem('bxjudge.playbackRate'));if([0.25,0.5,1,2,4].includes(s))rate=s;}catch{}
    v.defaultPlaybackRate=rate;v.playbackRate=rate;
    v.addEventListener('play',()=>{v.playbackRate=rate;});
    playBtn.addEventListener('click',()=>{v.playbackRate=rate;if(v.paused)v.play().catch(()=>{});else v.pause();});
    bar.appendChild(playBtn);
    const grp=document.createElement('span');grp.className='rate-group';grp.setAttribute('role','group');grp.setAttribute('aria-label','播放倍速');
    [0.25,0.5,1,2,4].forEach(r=>{
     const rb=document.createElement('button');rb.type='button';rb.className='rate-btn'+(r===rate?' active':'');
     rb.dataset.rate=String(r);rb.textContent=r+'×';
     rb.addEventListener('click',()=>{rate=r;v.defaultPlaybackRate=r;v.playbackRate=r;try{localStorage.setItem('bxjudge.playbackRate',String(r));}catch{}for(const x of grp.querySelectorAll('.rate-btn'))x.classList.toggle('active',x===rb);});
     grp.appendChild(rb);
    });
    bar.appendChild(grp);
    v.after(bar);
   }
  }
 }
 function init(){
  enhanceLegacy();
  showVersion();
  const pref=stored();
  apply(pref?pref==='on':!reduced());
  document.addEventListener('click',e=>{
   const b=e.target.closest&&e.target.closest('.fx-toggle');if(!b)return;
   const next=!on();store(next?'on':'off');apply(next);
   document.dispatchEvent(new CustomEvent('bxfx',{detail:{on:next}}));
  });
 }
 window.BXFX={init,count,glitch,reveal,flowDots,on};
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
