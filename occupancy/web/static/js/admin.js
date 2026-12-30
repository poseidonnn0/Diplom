'use strict';
let statusData, source, baseLayout, draft=[], selected=0, frame=null, threshold=.5, toolsMode='move';
let drag=null, snapshots=[], request=0, follow=false, streamTimer, busy=false, fresh=false, isFallback=false;
let changeTo=null, editingSource=false;
const palette=['#26D2AE','#FFB23E','#9594FF','#FF6F89','#68CBFF','#DFC442'];
const coords=['x1','y1','x2','y2'];
const limit=(v,min=0,max=1)=>Math.min(max,Math.max(min,v));
const selectedZone=()=>draft[selected];
const cleanZone=z=>({name:z.name.trim(),capacity:Number(z.capacity),color:z.color,
  x1:+z.x1.toFixed(5),y1:+z.y1.toFixed(5),x2:+z.x2.toFixed(5),y2:+z.y2.toFixed(5)});
const snapshot=()=>JSON.stringify({zones:draft.map(cleanZone),threshold});
const changed=()=>baseLayout&&snapshot()!==baseLayout.original;
const invalid=()=>!draft.length||draft.some(z=>!z.name.trim()||z.name.length>80||!Number.isInteger(z.capacity)||z.capacity<1||z.capacity>10000||
  !/^#[\da-f]{6}$/i.test(z.color)||coords.some(k=>!Number.isFinite(z[k])||z[k]<0||z[k]>1)||z.x2-z.x1<.01||z.y2-z.y1<.01)||
  new Set(draft.map(z=>z.name.trim().toLowerCase())).size!==draft.length;
function remember(){
  const item=JSON.stringify({draft,selected,threshold});
  if(snapshots.at(-1)!==item)snapshots.push(item);
  if(snapshots.length>40)snapshots.shift();
}
function pauseFollow(){
  clearTimeout(streamTimer);follow=false;$('freeze').replaceChildren(icon('play'),'Обновлять');
}
function manualEdit(){
  pauseFollow();remember();
}
function boundaries(node,z){
  Object.assign(node.style,{left:z.x1*100+'%',top:z.y1*100+'%',width:(z.x2-z.x1)*100+'%',height:(z.y2-z.y1)*100+'%'});
}
function fields(){
  const z=selectedZone();
  if(!z)return;
  for(let key of ['name','capacity','color'])$(key).value=z[key];
  coords.forEach(k=>$(k).value=+(100*z[k]).toFixed(2));
  $('confidence').value=Math.round(threshold*100);
}
function showState(){
  const dirty=changed();
  $('apply').disabled=!dirty||invalid()||editingSource;
  $('undo').disabled=!snapshots.length;
  $('reset').disabled=!dirty;
  $('unsaved').textContent=dirty?'Есть правки':'Схема загружена';
  $('raise').disabled=selected===0;$('lower').disabled=selected===draft.length-1;
  $('remove').disabled=draft.length===1;
  $('add').disabled=draft.length>=24;
  $('test-link').href='/admin/tests#'+source.code;
}
function renderPeople(){
  const visible=frame?.points?.filter(p=>p.score>threshold);
  $('people').replaceChildren();
  $('threshold').textContent=num(threshold)+' — '+(threshold<.25?'больше кандидатов':threshold>=.7?'строгий отбор':'обычный отбор');
  $('count-total').textContent=visible?'Найдено '+visible.length:'Нет результата';
  const tally=draft.map(()=>0);
  let outside=0;
  if(visible)for(const p of visible){
    const idx=draft.findIndex(z=>p.x>=z.x1&&p.y>=z.y1&&p.x<=z.x2&&p.y<=z.y2);
    if(idx<0)outside++;else tally[idx]++;
    if($('boxes').checked){
      let b=el('span',{class:'person-box'});
      const [x1,y1,x2,y2]=p.rect;boundaries(b,{x1,y1,x2,y2});$('people').append(b);
    }
    if($('dots').checked)$('people').append(el('span',{class:'person-dot',style:`--hue:${draft[idx]?.color||'#465069'};left:${100*p.x}%;top:${100*p.y}%`}));
  }
  let note='Нажмите «Найти людей» для сверки с ручным подсчётом.';
  if(visible){
    note=`В зонах ${visible.length-outside} из ${visible.length}. Вне границ ${outside}.`;
    const n=$('manual');
    if(n.value!==''&&n.validity.valid){
      const diff=visible.length-Number(n.value);
      note+=' '+(diff>0?`Лишних детекций по числу — ${diff}.`:diff<0?`Недосчёт — ${-diff}.`:'Числа совпадают. Проверьте также положение рамок.');
    }
    if(frame.live)note+=' Порог применяется к текущему кадру. Для ручной сверки нажмите «Пауза».';
  }
  $('difference').textContent=note;
  return visible?tally:null;
}
function renderEditor(sync=true){
  if(!source||!baseLayout)return;
  const counts=renderPeople();
  const overlay=$('drawing'),list=$('zone-list');
  const locations=[],items=[];
  let overlap=false;
  for(const [i,z] of draft.entries()){
    if(draft.slice(0,i).some(b=>Math.min(z.x2,b.x2)>Math.max(z.x1,b.x1)+.0001&&Math.min(z.y2,b.y2)>Math.max(z.y1,b.y1)+.0001))overlap=true;
    const label=z.name||'Без названия';
    const box=el('div',{class:'region'+(i===selected?' chosen':''),'data-zone':i,'aria-hidden':'true'},
      el('span',{class:'tag',text:label+(counts?' — '+counts[i]:'')}));
    box.style.setProperty('--hue',z.color);
    boundaries(box,z);
    if(i===selected)for(const key of ['nw','ne','sw','se'])box.append(el('i',{class:'grip','data-at':key}));
    locations.push(box);
    items.push(el('button',{class:'zone-line','aria-pressed':String(i===selected),onclick:()=>{
      selected=i;tool('move');renderEditor();
    }},el('i',{style:'background:'+z.color}),el('span',{text:label}),el('b',{},counts?String(counts[i]):'—',el('em',{text:` / ${z.capacity}`}))));
  }
  overlay.replaceChildren(...locations);list.replaceChildren(...items);
  $('overlap').textContent=invalid()?'Проверьте названия, размеры и вместимость. Зоны должны иметь разные названия.':overlap?'Есть пересечения. Точка учитывается в первой подходящей зоне сверху вниз по списку.':'';
  if(sync)fields();
  showState();
}
function tool(mode){
  toolsMode=mode;
  toggleGroup($('tools'),mode);
  $('drawing').classList.toggle('busy',mode==='draw');
  $('edit-tip').textContent=mode==='draw'?'Проведите по кадру от одного угла до другого. Изменится выбранная зона.':
    'Перетаскивайте прямоугольник или его углы. Стрелки сдвигают зону, Shift со стрелками меняет размер.';
}
function relative(e){
  const r=$('drawing').getBoundingClientRect();
  return {x:limit((e.clientX-r.left)/r.width),y:limit((e.clientY-r.top)/r.height)};
}
function move(z,dx,dy){
  dx=limit(dx,-z.x1,1-z.x2);dy=limit(dy,-z.y1,1-z.y2);
  return {...z,x1:z.x1+dx,x2:z.x2+dx,y1:z.y1+dy,y2:z.y2+dy};
}
function stretch(z,corner,x,y){
  const v={...z};
  if(corner.includes('w'))v.x1=limit(x,0,z.x2-.012);
  if(corner.includes('e'))v.x2=limit(x,z.x1+.012,1);
  if(corner.includes('n'))v.y1=limit(y,0,z.y2-.012);
  if(corner.includes('s'))v.y2=limit(y,z.y1+.012,1);
  return v;
}
const draw=$('drawing');
draw.onpointerdown=e=>{
  if(!draft.length||e.button!==0||drag||busy||!fresh)return;
  const box=e.target.closest('.region');
  if(!box&&toolsMode==='move')return;
  if(toolsMode==='move')selected=+box.dataset.zone;
  e.preventDefault();draw.focus({preventScroll:true});
  manualEdit();
  drag={id:e.pointerId,at:e.target.dataset.at,start:relative(e),orig:{...selectedZone()}};
  draw.setPointerCapture(e.pointerId);
  renderEditor();
};
draw.onpointermove=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const {x,y}=relative(e),{orig,start,at}=drag;
  if(toolsMode==='draw'){
    const z={...orig,x1:Math.min(start.x,x),x2:Math.max(start.x,x),y1:Math.min(start.y,y),y2:Math.max(start.y,y)};
    if(z.x2-z.x1>=.012&&z.y2-z.y1>=.012)draft[selected]=z;
  }else if(at)draft[selected]=stretch(orig,at,x,y);
  else draft[selected]=move(orig,x-start.x,y-start.y);
  renderEditor();
};
draw.onpointerup=draw.onpointercancel=draw.onlostpointercapture=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  if(e.type==='pointercancel')draft[selected]=drag.orig;
  drag=null;
  tool('move');renderEditor();
};
draw.onkeydown=e=>{
  const delta={ArrowLeft:[-.005,0],ArrowRight:[.005,0],ArrowUp:[0,-.005],ArrowDown:[0,.005]}[e.key];
  if(!delta||!draft.length)return;
  e.preventDefault();manualEdit();
  const z=selectedZone(),[dx,dy]=delta;
  draft[selected]=e.shiftKey?stretch(z,'se',z.x2+dx,z.y2+dy):move(z,dx,dy);
  renderEditor();
};
function restore(){
  draft=structuredClone(baseLayout.zones);threshold=baseLayout.threshold;
  selected=0;snapshots=[];tool('move');renderEditor();
}
function cameraKind(){
  return {stream:'Видеопоток в помещении',clip:'Видеозапись',snapshot:'Снимки с уличной камеры',configured:'Свой источник'}[source.kind];
}
function showFrame(data){
  frame=data;fresh=true;isFallback=false;
  $('position').textContent=data.live?'Поток':$('seek').value+' %';
  $('frame').style.aspectRatio=data.width+'/'+data.height;
  $('placeholder').hidden=$('fallback').hidden=true;
  $('photo').src=data.image;$('photo').hidden=false;
  $('size').textContent=data.width+' × '+data.height+(data.live||['snapshot','stream'].includes(source.kind)?' — '+new Date(data.measured*1000).toLocaleTimeString('ru-RU',{timeZone:TZ}):'');
  renderEditor(false);
}
function fallback(){
  const v=$('fallback');v.hidden=false;isFallback=true;
  v.onloadedmetadata=()=>{
    v.currentTime=Math.max(0,v.duration-.1)*Number($('seek').value)/100;
    $('frame').style.aspectRatio=v.videoWidth+'/'+v.videoHeight;$('size').textContent=v.videoWidth+' × '+v.videoHeight;
  };
  v.onseeked=()=>{fresh=true;$('placeholder').hidden=true;};
  v.src='/api/admin/sample.mp4';
}
async function preview(detect=false,live=false){
  if(!source||busy||!baseLayout)return;
  const seq=++request;
  busy=true;
  $('frame').classList.add('loading');$('detect').disabled=$('seek').disabled=$('reload-frame').disabled=true;
  setMessage($('errors'),'');
  try{
    const data=await api('/api/admin/preview',{method:'POST',
      body:{code:source.code,detect,fraction:+$('seek').value/100,live}});
    if(seq!==request)return;
    if(data.pending){
      const notice='Загружаю детектор. Кадр с подсчётом появится автоматически.';
      if(fresh)setMessage($('errors'),notice);else $('frame-state').textContent=notice;
      return;
    }
    if(live&&!follow)return;
    data.live=live;showFrame(data);
  }catch(e){
    if(seq!==request)return;
    if(!live && source.code==='sample'&&!detect)fallback();
    if(!fresh)$('frame-state').textContent=e.message;
    setMessage($('errors'),fresh&&live?'Показан последний доступный кадр. '+e.message:e.message,'warn');
    if(live&&/остановлен/.test(e.message))pauseFollow();
  }finally{
    if(seq===request){
      busy=false;$('frame').classList.remove('loading');$('detect').disabled=$('seek').disabled=$('reload-frame').disabled=false;
      if(follow)streamTimer=setTimeout(()=>preview(false,true),3000);
    }
  }
}
async function loadSource(code,explicit=false){
  editingSource=true;
  const seq=++request;
  busy=false;frame=null;fresh=false;isFallback=false;drag=null;baseLayout=null;draft=[];
  pauseFollow();
  $('drawing').replaceChildren();$('people').replaceChildren();$('zone-list').replaceChildren();
  $('photo').hidden=$('fallback').hidden=true;$('photo').removeAttribute('src');$('fallback').removeAttribute('src');
  $('frame').classList.remove('loading');$('size').textContent='';$('manual').value='';
  $('detect').disabled=$('seek').disabled=$('reload-frame').disabled=false;
  $('count-total').textContent='Нет результата';
  $('difference').textContent='';
  $('apply').disabled=true;
  $('placeholder').hidden=false;$('frame-state').textContent='Готовлю схему…';
  source=statusData.options.find(v=>v.code===code&&v.kind!=='counter')||statusData.options[0];
  $('camera').value=source.code;
  $('seek').value=33;$('position').textContent='33 %';
  $('seeking').hidden=source.kind!=='clip';
  $('kind').textContent=cameraKind();
  $('credit').textContent=source.by;
  if(source.page)$('credit').href=source.page;else $('credit').removeAttribute('href');
  try{
    const reply=await api('/api/admin/layout/'+source.code);
    if(seq!==request)return;
    baseLayout=reply;editingSource=false;
    draft=structuredClone(reply.zones);threshold=reply.threshold;
    baseLayout.original=snapshot();
    restore();
    $('freeze').hidden=!reply.live;
    $('purpose').textContent=reply.active?
      'Эта схема используется на обзоре. При смене границ или порога у зон начнётся новая история.':
      (WORK==='demo'?'Разметка действует в тесте источника. На обзоре остаётся имитация. ':'Разметка применяется к отдельному тесту. ')+
      (source.code==='sample'?'Это уличный ролик для настройки.':source.kind==='stream'?'Прямой эфир зала SDC. Один кадр в минуту, возможна задержка.':source.kind==='snapshot'?'Уличная камера подходит для проверки связи.':'Лимиты мест задайте под свою задачу.');
    $('frame-state').textContent='Нажмите «Получить кадр». Подключение только по вашему запросу.';
    if(reply.live){
      follow=true;$('freeze').replaceChildren(icon('pause'),'Пауза');
      if(source.code==='sample')await preview();
      else await preview(false,true);
    }else if(source.code==='sample'||(explicit&&source.kind!=='configured'))await preview();
  }catch(e){setMessage($('errors'),e.message,'error');}
}
function selectCamera(){
  const target=$('camera').value;
  if(changed()){
    $('camera').value=source.code;
    changeTo=target;$('change-dialog').showModal();
  }else loadSource(target,true);
}
$('discard').onclick=()=>{$('change-dialog').close();loadSource(changeTo,true);};
$('stay').onclick=()=>$('change-dialog').close();
$('undo').onclick=()=>{
  if(!snapshots.length)return;
  ({draft,selected,threshold}=JSON.parse(snapshots.pop()));
  renderEditor();
};
$('reset').onclick=restore;
$('add').onclick=()=>{
  if(draft.length>=24)return;
  manualEdit();
  let i=draft.length+1;
  while(draft.some(z=>z.name==='Зона '+i))i++;
  selected=draft.length;
  draft.push({name:'Зона '+i,x1:.26,y1:.26,x2:.68,y2:.70,color:palette[selected%palette.length],capacity:5});
  tool('draw');renderEditor();
  $('zone-list').lastElementChild.scrollIntoView({block:'nearest'});
  $('name').select();
};
$('remove').onclick=()=>{
  if(draft.length<2)return;
  manualEdit();draft.splice(selected,1);selected=Math.min(selected,draft.length-1);renderEditor();
};
function reorder(shift){
  manualEdit();let n=selected+shift;
  [draft[n],draft[selected]]=[draft[selected],draft[n]];
  selected=n;renderEditor();
}
$('raise').onclick=()=>reorder(-1);$('lower').onclick=()=>reorder(1);
$('fit').onclick=()=>{manualEdit();Object.assign(selectedZone(),{x1:0,x2:1,y1:0,y2:1});renderEditor();};
for(const key of ['name','capacity','color',...coords,'confidence']){
  $(key).onfocus=manualEdit;
  $(key).addEventListener('pointerdown',manualEdit);
  $(key).oninput=()=>{
    if(!baseLayout)return;
    if(key==='confidence')threshold=+$('confidence').value/100;
    else if(coords.includes(key)){
      const n=limit(+$(key).value/100);
      const z=selectedZone();
      if(key==='x1')z.x1=Math.min(n,z.x2-.012);
      if(key==='x2')z.x2=Math.max(n,z.x1+.012);
      if(key==='y1')z.y1=Math.min(n,z.y2-.012);
      if(key==='y2')z.y2=Math.max(n,z.y1+.012);
    }else selectedZone()[key]=key==='capacity'?+$(key).value:$(key).value;
    renderEditor(false);
  };
  if(coords.includes(key))$(key).onchange=fields;
}
$('camera').onchange=selectCamera;
$('reload-frame').onclick=()=>{pauseFollow();$('manual').value='';preview();};
$('freeze').onclick=()=>{
  if(follow)pauseFollow();
  else{
    follow=true;$('manual').value='';
    $('freeze').replaceChildren(icon('pause'),'Пауза');preview(false,true);
  }
};
$('seek').oninput=()=>{$('position').textContent=$('seek').value+' %';};
$('seek').onchange=()=>{
  pauseFollow();$('manual').value='';
  if(isFallback)$('fallback').currentTime=Math.max(0,$('fallback').duration-.1)*+$('seek').value/100;
  else preview(!!frame?.points);
};
$('detect').onclick=()=>{
  pauseFollow();
  if(frame?.live){renderEditor(false);toast('Кадр остановлен. Меняйте порог и сверяйте рамки.');return;}
  if(source.kind==='configured')$('manual').value='';
  preview(true);
};
$('manual').onfocus=pauseFollow;
$('manual').oninput=renderPeople;
$('boxes').onchange=$('dots').onchange=renderPeople;
$('apply').onclick=async()=>{
  if(!baseLayout||invalid())return;
  $('apply').disabled=true;
  const code=source.code;
  const payload={...JSON.parse(snapshot()),revision:baseLayout.revision};
  const submitted=snapshot();
  try{
    const result=await api('/api/admin/layout/'+code,{method:'PUT',body:payload});
    if(code!==source.code)return;
    baseLayout={...result,original:submitted};
    if(snapshot()===submitted)restore();else showState();
    setMessage($('errors'),'');
    toast(result.active?'Схема применена к камере':'Схема готова для теста');
  }catch(e){showState();setMessage($('errors'),e.message,'error');}
};
$('test-link').onclick=e=>{
  if(changed()){e.preventDefault();toast('Сохраните схему или сбросьте правки.');}
};
$('save-json').onclick=()=>{
  if(invalid()){toast('Исправьте параметры разметки.');return;}
  download(JSON.stringify({version:1,source:source.code,...JSON.parse(snapshot())},null,2),'zones-'+source.code+'.json','application/json');
};
$('load-json').onclick=()=>$('open-json').click();
$('open-json').onchange=async e=>{
  const file=e.target.files[0];e.target.value='';
  if(!file)return;
  try{
    if(file.size>50000)throw Error();
    const parsed=JSON.parse(await file.text());
    if(parsed.version!==1||parsed.source!==source.code||!Array.isArray(parsed.zones)||!parsed.zones.length||parsed.zones.length>24||
      !Number.isFinite(parsed.threshold)||parsed.threshold<.05||parsed.threshold>.95)throw Error();
    const clean=parsed.zones.map(cleanZone);
    const old=draft;draft=clean;
    const bad=invalid();draft=old;
    if(bad)throw Error();
    manualEdit();draft=clean;threshold=parsed.threshold;selected=0;renderEditor();
    toast('Проверьте границы и сохраните схему.');
  }catch(_){toast('Нужен корректный JSON для этого источника.');}
};
window.addEventListener('beforeunload',event=>{
  if(changed()){event.preventDefault();event.returnValue=true;}
});
bindGroup('tools','move',tool);
async function start(){
  try{
    statusData=await api('/api/admin/status');
    options($('camera'),statusData.options.filter(v=>v.kind!=='counter').map(v=>[v.code,v.title]));
    const code=location.hash.slice(1)||statusData.source.working_code||'sample';
    $('anchor').textContent='Человек относится к зоне по '+(statusData.anchor==='center'?'центру рамки.':'середине нижнего края рамки.')+' В пересечении важен порядок в списке.';
    $('storage-note').textContent=statusData.temporary?'Схема действует до закрытия приложения. JSON можно сохранить по желанию.':'Схема сохраняется в рабочей базе.';
    const fromTests=document.referrer.startsWith(location.origin+'/admin/tests');
    await loadSource(code,Boolean(location.hash.slice(1))&&(fromTests||code===statusData.test.code));
  }catch(e){setMessage($('errors'),e.message,'error');}
}
start();
