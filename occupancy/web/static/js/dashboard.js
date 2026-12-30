'use strict';
let overview, active=null, span=24, timeline, plot, selection, cursor, chosenTime;
let requestNo=0, planNo=0, heatNo=0;
const weekdays=['Пн','Вт','Ср','Чт','Пт','Сб','Вс'];
const colors=['#5b51d9','#11927c','#df874e','#5789cf'];
const hour=n=>pad(n)+':00';
options($('from'),Array.from({length:24},(_,i)=>[i*60,hour(i)]),0);
options($('to'),Array.from({length:24},(_,i)=>[(i+1)*60,hour(i+1)]),1440);
const names={free:'Свободно',moderate:'Умеренно',busy:'Мест мало',unknown:'Нет данных'};

function zoneCard(z,i) {
  const count=z.count, free=count==null?null:Math.max(0,z.capacity-count);
  const title=count==null?'Нет замера':count>z.capacity?`Сверх нормы на ${count-z.capacity}`:`Свободно ${free}`;
  const scale=Math.min(z.capacity,28);
  const seats=el('span',{class:'seats','aria-hidden':'true'});
  for(let k=0;k<scale;k++) seats.append(el('i',{class:z.load!=null&&k<Math.round(z.load*scale)?'filled':''}));
  const card=el('button',{class:'zone','aria-pressed':String(z.id===active),'data-id':z.id,onclick:()=>changeZone(z.id)},
    el('span',{class:'spread'},el('span',{class:'name',text:z.name}),el('span',{class:'pill '+z.status},el('i',{class:'dot'}),names[z.status])),
    el('span',{class:'spread mt-sm'},el('span',{class:'zone-value'},num(count,0),el('span',{text:' / '+z.capacity})),el('span',{class:'note',text:title})),seats);
  card.style.setProperty('--zone',WORK==='demo'?colors[i%colors.length]:z.color);
  card.title=`${z.name} — ${pct(z.load)}, ${z.updated||'нет данных'}, показать на графике`;
  return card;
}
async function loadOverview(manual=false){
  try{
    $('reload').disabled=true;
    overview=await api('/api/overview');
    const o=overview;
    $('clock').textContent=o.now.slice(11);
    $('today').textContent=o.now.slice(0,10)+' — '+(TZ==='Europe/Kaliningrad'?'Калининград':TZ);
    const paused=['error','stopped'].includes(o.source.state);
    const closed=WORK==='demo'&&(+o.now.slice(11,13)<8||+o.now.slice(11,13)>=22);
    $('summary').textContent=(o.total==null?`С показаниями ${o.known} из ${o.zones.length} зон`:
      `${paused?'Последний замер —':closed?'Закрыто —':'Сейчас'} ${o.total} из ${o.capacity} мест занято, ${pct(o.total/o.capacity)}`)+(WORK==='demo'?'. Часы работы 08:00–22:00':'');
    const error=o.source.error?o.source.error+'. Проверьте раздел «Камера и зоны»':
      paused?'Источник обзора выключен. Управление доступно в разделе «Сбор данных».':'';
    setMessage($('dash-error'),error,'warn');
    if(!o.zones.length){$('zones').replaceChildren(empty('Добавьте зоны в разделе «Камера и зоны».'));return;}
    if(!o.zones.some(z=>z.id===active))active=o.zones[0].id;
    const focus=document.activeElement?.dataset.id;
    $('zones').replaceChildren(...o.zones.map(zoneCard));
    if(focus)$('zones').querySelector(`[data-id="${focus}"]`)?.focus({preventScroll:true});
    const old=$('filter-zone').value;
    options($('filter-zone'),[['','Во всех зонах'],...o.zones.map(z=>[z.id,z.name])],old);
    const keepPoint=timeline?.zone?.id===active&&selection!=null?{begin:timeline.labels[selection],date:timeline.days[selection]}:null;
    await Promise.all([loadSeries(keepPoint),$('peaks').hidden?loadPlan():loadPeaks(),loadHeat()]);
    if(manual)toast('Данные обновлены');
  }catch(e){setMessage($('dash-error'),e.message+'. Проверьте, запущен ли сервер','error');}
  finally{$('reload').disabled=false;}
}
function pickPoint(i){
  if(!timeline)return;
  selection=i;
  cursor.index=i;
  const {labels,days,observed,forecast,lo,hi,now_index,zone}=timeline;
  const future=i>=now_index, value=future?forecast[i]:observed[i];
  $('point').value=i;
  $('when').textContent=`${days[i]} ${labels[i]} — ${future?'Прогноз':'Факт'}`;
  $('value').textContent=value==null?'Нет замера':`${num(value,1)} чел.`;
  $('meaning').textContent=value==null?'В этом интервале данных нет':
    future?`Диапазон ${num(lo[i],1)}–${num(hi[i],1)} чел.. В среднем занято ${pct(value/zone.capacity)}`:
      `Среднее за ${STEP} мин — ${pct(value/zone.capacity)} мест`;
  $('point').setAttribute('aria-valuetext',$('when').textContent+' '+$('value').textContent);
  plot.draw();
}
async function loadSeries(focus=null) {
  const id=++requestNo;
  try {
    let a=await api(`/api/zones/${active}/timeline?back_hours=${span===6?3:6}`);
    if(id!==requestNo)return;
    const limit=a.now_index+Math.round(span*60/STEP);
    for(const k of ['days','labels','observed','forecast','lo','hi'])a[k]=a[k].slice(0,limit);
    timeline=a;
    $('chart-title').textContent='Загрузка. '+a.zone.name;
    $('model').textContent=a.has_forecast?(overview.model?.title||'Модель')+`, расчёт в ${a.issued}`:`Завершённые интервалы по ${a.freq_minutes} мин`;
    $('no-forecast').hidden=a.has_forecast;
    $('no-forecast').textContent=WORK==='sample'?'Ролик показывает работу детектора. Для прогноза нужна история минимум за 10 суток. Готовые результаты есть в разделе «Эксперимент».':'Нет свежего прогноза. Нужна обученная модель и свежие замеры. Проверьте источник и эксперимент.';
    $('point').max=a.labels.length-1;
    const marks=[];
    if(a.has_forecast)marks.push({index:a.now_index,text:'Сейчас'});
    cursor={index:null,color:'#5b51d984',solid:true};
    marks.push(cursor);
    plot=makePlot('timeline',a.labels,forecastSeries(a.observed,a.forecast,a.lo,a.hi,
      {label:'Вместимость',data:a.labels.map(()=>a.zone.capacity),color:'#a7afc3'}),
      {marks,pick:pickPoint,labels:a.labels.map((t,i)=>a.days[i]+' '+t),max:a.zone.capacity});
    chartKey($('keys'),plot);
    let at=focus?a.labels.findIndex((t,i)=>t===focus.begin&&a.days[i]===focus.date):-1;
    if(at<0 && a.has_forecast && WORK==='demo'){
      at=a.forecast.reduce((best,n,k)=>n!=null&&(best<0||n>a.forecast[best])?k:best,-1);
    }
    pickPoint(at>=0?at:Math.min(a.labels.length-1,a.now_index+Math.round(60/STEP)-1));
  }catch(e){if(id===requestNo)setMessage($('dash-error'),e.message,'error');}
}
async function changeZone(id,focus=null){
  active=id;markPeak();
  for(const node of $('zones').children)node.setAttribute('aria-pressed',String(+node.dataset.id===id));
  if(innerWidth<651){
    const target=$('zones').querySelector('[aria-pressed=true]');
    if(target)$('zones').scrollLeft+=target.getBoundingClientRect().left-$('zones').getBoundingClientRect().left-3;
  }
  if(focus){span=24;toggleGroup($('range'),span);}
  await Promise.all([loadSeries(focus),loadHeat()]);
  if(focus||innerWidth<860)$('chart-title').closest('section').scrollIntoView({block:'center'});
}
function planItem(item,index) {
  const time=`${item.begin}–${item.finish}`;
  if(index)return el('button',{onclick:()=>changeZone(item.id,item)},el('span',{text:item.zone+' — '+item.date}),el('strong',{text:time+(item.robust?'':' *')}));
  let text=item.robust?`С запасом на ошибку прогноза свободно ${item.seats} из ${item.capacity} мест.`:
    `По средней оценке свободно ${item.expected} мест. При высокой загрузке группе может не хватить места.`;
  return el('button',{class:'plan'+(item.robust?'':' risk'),onclick:()=>changeZone(item.id,item),title:'Показать начало на графике'},
    el('span',{class:'day'},item.zone+' — '+item.day.toLowerCase(),icon('arrow')),el('strong',{text:time}),el('p',{text}));
}
async function loadPlan(){
  let seq=++planNo;
  const root=$('choices'),party=Number($('party').value);
  if(!Number.isInteger(party)||party<1||party>10000){
    root.replaceChildren(sub('Укажите целое число от 1 до 10 000.'));return;
  }
  $('less').disabled=party<=1;$('more').disabled=party>=10000;
  let p=new URLSearchParams({group:party,minutes:$('duration').value,preference:$('priority').value,
    earliest:$('from').value,latest:$('to').value});
  if($('filter-zone').value)p.set('zone_id',$('filter-zone').value);
  try{
    const r=await api('/api/visit?'+p);
    if(seq!==planNo)return;
    $('schedule').textContent=`Время работы ${hour(r.hours.start)}–${hour(r.hours.end)}`;
    if(!r.choices.length){
      root.replaceChildren(empty(r.paused?'Источник выключен. Возобновите показ для выбора времени.':!r.available.length?'Нет свежего прогноза. Для примера откройте демо.':'Подходящего времени нет. Смените период, длительность или зону.'));
      $('reserve').textContent='Для визита проверяются все интервалы подряд в течение суток.';
      return;
    }
    root.replaceChildren(planItem(r.choices[0],0));
    if(r.choices.length>1)root.append(el('details',{class:'alternatives'},
      el('summary',{text:'Ещё варианты — '+(r.choices.length-1)}),...r.choices.slice(1).map((item,i)=>planItem(item,i+1))));
    $('reserve').textContent=(r.available.length<r.requested?`Свежие данные для ${r.available.length} из ${r.requested} зон. `:'')+
      (r.choices.slice(1).some(v=>!v.robust)?'* Возможна нехватка мест. ':'')+'Выберите время, чтобы увидеть его на графике. Это не бронь.';
  }catch(e){if(seq===planNo)root.replaceChildren(sub(e.message));}
}
let peakRequest=0,peakData=null;
function markPeak(){
  for(const button of $('peak-list').querySelectorAll('button'))
    button.setAttribute('aria-pressed',String(+button.dataset.zone===active));
}
function peakCard(row){
  const time=row.date+' '+row.begin;
  const period=row.from_time&&row.from_time.slice(0,5)===row.to_time.slice(0,5)?
    row.from_time.slice(6)+'–'+row.to_time.slice(6):row.from_time+' — '+row.to_time;
  const note=row.high?`${period}, ${row.minutes} мин подряд`:'Ниже выбранного порога';
  const count=peakData.upper?row.upper:row.peak;
  return el('button',{class:'peak-row','data-zone':row.id,onclick:()=>changeZone(row.id,row),title:'Показать пик на графике'},
    el('span',{class:'spread'},el('strong',{text:row.zone}),el('span',{text:pct(row.ratio,1),class:'pill '+(row.high?'warn':'neutral')})),
    sub(time+' — '+num(count,1)+' из '+row.capacity+' мест'),sub(note));
}
async function loadPeaks(){
  const seq=++peakRequest;
  if($('peaks').hidden)return;
  const showUpper=$('peak-mode').value==='upper';
  const threshold=$('peak-threshold').value;
  const list=$('peak-list');
  $('save-peaks').hidden=true;
  try{
    const result=await api('/api/peaks?threshold='+threshold+'&upper='+showUpper);
    if(seq!==peakRequest)return;
    peakData=result;
    const rows=result.zones;
    $('peak-count').textContent=`В часы работы ${hour(result.hours.start)}–${hour(result.hours.end)}. Расчёт для ${rows.length} из ${result.requested} зон.`;
    $('peak-meaning').textContent=(showUpper?'Верхняя граница показывает возможную нагрузку с запасом на ошибку. ':'По ожидаемому числу людей. ')+
      'Период охватывает соседние интервалы у пика с загрузкой от '+threshold+' %. Нажмите зону для просмотра пика.';
    if(!rows.length){
      list.replaceChildren(empty(result.paused?'Источник выключен. Для расчёта возобновите показ.':'Нет свежего прогноза на рабочие часы. Для примера запустите демо.'));
      $('peak-meaning').textContent='';
      return;
    }
    list.replaceChildren(...rows.map(peakCard));
    markPeak();
    $('save-peaks').hidden=false;
  }catch(e){
    if(seq===peakRequest){list.replaceChildren(sub(e.message));$('peak-count').textContent=$('peak-meaning').textContent='';}
  }
}
$('show-peaks').onclick=()=>{
  $('planner').hidden=true;$('peaks').hidden=false;
  $('show-visit').focus({preventScroll:true});
  loadPeaks();
};
$('show-visit').onclick=()=>{
  peakRequest++;$('peaks').hidden=true;$('planner').hidden=false;
  $('show-peaks').focus({preventScroll:true});loadPlan();
};
$('peak-threshold').onchange=$('peak-mode').onchange=loadPeaks;
$('save-peaks').onclick=()=>{
  if(!peakData?.zones.length)return;
  csv([['Режим','Зона','Расчёт','Часовой пояс','Мест','Критерий','Порог, %','Время пика','Прогноз, чел.',
    'Верхняя граница, чел.','Загрузка по критерию, %','Начало периода','Конец периода','Подряд у пика, мин',
    'Всего от порога, мин','Учтено рабочих минут'],...peakData.zones.map(r=>[
      $('mode').textContent.trim(),r.zone,r.issued,TZ,r.capacity,peakData.upper?'Верхняя граница':'Прогноз',
      peakData.threshold,r.date+' '+r.begin,r.peak,r.upper,Math.round(r.ratio*10000)/100,r.from_time,r.to_time,
      r.minutes,r.total_minutes,r.accounted_minutes])],'peaks.csv');
};
async function loadHeat(){
  const req=++heatNo;
  try{
    const a=await api(`/api/zones/${active}/week?weeks=${$('weeks').value}`);
    if(req!==heatNo)return;
    const [start,end]=WORK==='demo'?[8,22]:[0,24];
    $('week-sub').textContent=`${a.zone}, доля занятых мест в среднем за час`;
    const w=$('week');w.replaceChildren(el('span'));w.style.setProperty('--hours',end-start);
    for(let i=start;i<end;i++)w.append(el('span',{text:pad(i)}));
    $('week-info').textContent='Выберите ячейку, чтобы увидеть среднюю загрузку. Штриховка означает пропуск.';
    for(let day=0;day<7;day++){
      w.append(el('span',{text:weekdays[day]}));
      for(let h=start;h<end;h++){
        const val=a.cells[day][h];
        const description=`${weekdays[day]} — ${hour(h)}–${hour(h+1)} — `+(val==null?'нет данных':`занято ${pct(val)}, около ${num(val*a.capacity,1)} чел.`);
        const b=el('button',{class:'heat'+(val==null?' blank':''),title:description,'aria-label':description});
        if(val!=null)b.style.setProperty('--color',`color-mix(in srgb,#5541db ${Math.min(100,val*100)}%,#f0f0fe)`);
        b.onclick=b.onfocus=b.onmouseenter=()=>{
          w.querySelector('.current')?.classList.remove('current');b.classList.add('current');
          $('week-info').textContent=description;
        };
        w.append(b);
      }
    }
  }catch(e){if(req===heatNo)$('week').replaceChildren(sub(e.message));}
}
$('point').oninput=e=>pickPoint(+e.target.value);
bindGroup('range',24,key=>{span=+key;loadSeries();});
$('weeks').onchange=loadHeat;
$('reload').onclick=()=>loadOverview(true);
for(const id of ['duration','filter-zone','priority','from','to'])$(id).onchange=loadPlan;
$('party').oninput=loadPlan;
$('more').onclick=()=>{$('party').stepUp();loadPlan();};
$('less').onclick=()=>{$('party').stepDown();loadPlan();};
$('save-plot').onclick=()=>savePlot('timeline',$('chart-title').textContent,
  `${$('mode').textContent.trim()} — ${overview.now} — ${$('model').textContent}`, 'forecast.png');
loadOverview();
setInterval(()=>{if(!document.hidden&&!document.activeElement?.matches('input,select')&&!$('reload').disabled)loadOverview();},60000);
