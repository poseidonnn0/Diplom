'use strict';
let G,B,V,localTimer,view='rank',set='gym';

const average=values=>{
  const list=values.filter(Number.isFinite);
  return list.length?list.reduce((a,b)=>a+b,0)/list.length:null;
};
const sum=items=>items.reduce((a,b)=>a+b,0);
const multi=(records,keys)=>Object.fromEntries(keys.map(key=>[key,average(records.map(r=>r[key]))]));
const cells=(...labels)=>labels.map(label=>el('td',{},label));
const weekLabel=w=>`${isoDay(w.test_start).slice(0,5)}–${isoDay(w.end)}`;
const effectiveWindows=()=>$('window').value!==''?[G.windows[+$('window').value]]:G.windows;
const metricsFor=(name,h=null)=>{
  const raw=effectiveWindows().map(w=>w.models[name==='auto'?w.selected:name]);
  const records=raw.map(r=>h?r.at[h]:r).filter(Boolean);
  return {...multi(records,['mae','rmse','coverage','bias','interval_width']),
    pairs:sum(records.map(r=>r.pairs)),selection_mae:average(raw.map(r=>r.selection_mae)),name};
};
const lead=h=>Number(h)<4?`${h*15} мин`:`${h/4} ч`;
const labels=()=>Object.entries(G.titles);
const tips={
  mae:'Суммируем расхождения по модулю и делим на число проверенных пар. Например, прогноз 18 при факте 12 даёт ошибку 6 человек. Меньше — лучше.',
  coverage:'Доля фактов внутри диапазона. Ориентир — 80 %. Важна и ширина полосы. Слишком широкая полоса покрывает больше наблюдений, но оставляет мало пользы для планирования.',
  bias:'Ошибка со знаком. Положительное смещение — систематическое завышение, отрицательное — занижение.',
  peak:'Пиком считаем число людей не ниже округлённого вверх 80-го процентиля в обучении. Показатель характеризует работу в часы спроса. Вместимость зала в наборе неизвестна.',
};
function showRanking(){
  const h=$('horizon').value,name=$('candidate').value,w=effectiveWindows(),rows=labels().map(([k])=>metricsFor(k,h));
  const selected=rows.find(r=>r.name===name),naive=rows.find(r=>r.name==='seasonal_naive');
  const error=selected.mae,improvement=naive.mae?1-error/naive.mae:null;
  const best=rows.slice().sort((a,b)=>a.mae-b.mae)[0];
  const winner=w.length===1?w[0].selected:null;
  const totalFacts=sum(w.map(o=>o.test_observed_steps)),totalSlots=w.length*672;
  const title=G.titles[name];
  const coverageGap=(selected.coverage-G.coverage_target)*100;
  const baseline=name==='seasonal_naive';
  $('research-kpis').replaceChildren(
    metric('Ошибка MAE',num(error),'чел. в среднем',tips.mae,true),
    metric('К базовому методу',baseline||improvement==null?'—':pct(Math.abs(improvement),1),
      baseline?'базовый метод':improvement>=0?'меньше ошибка':'больше ошибка','Изменение MAE относительно правила «столько же людей, сколько в тот же час неделю назад».'),
    metric('Покрытие',pct(selected.coverage,1),`при цели 80 %`,tips.coverage),
    metric('Смещение',(selected.bias>0?'+':'')+num(selected.bias),Math.abs(selected.bias)<.005?'без явного сдвига':selected.bias>0?'чел., завышение':'чел., занижение',tips.bias));
  const explainWinner=winner?`По неделе выбора система применила бы метод «${G.titles[winner]}». `:'Периоды имеют одинаковый вес. ';
  const status=best.name===name?'На этом срезе у выбранного метода самая низкая MAE.':
    `Минимальная ошибка у метода «${G.titles[best.name]}» — ${num(best.mae)} чел.`;
  const width=h?'':` Средняя ширина диапазона ${num(selected.interval_width,1)} чел.`;
  $('finding').replaceChildren(el('strong',{text:title+'. '}),explainWinner+status+width+
    (coverageGap<-5?' Интервал часто слишком узок. При планировании закладывайте запас.':''));
  $('pair-note').textContent=`Проверено ${num(selected.pairs,0)} пар «прогноз и факт». В тестовых неделях есть ${num(totalFacts,0)} из ${num(totalSlots,0)} возможных 15-минутных замеров. ${h?'Горизонт до конца интервала '+lead(h)+'.':'Один замер может проверять несколько выпусков.'}`;
  const sort=$('sort').value;
  const score=r=>sort==='coverage'?Math.abs(r.coverage-.8):r[sort];
  const max=Math.max(...rows.map(r=>r.mae));
  $('runs').replaceChildren(...rows.sort((a,b)=>score(a)-score(b)).map(r=>{
    const choose=el('button',{class:'choose','aria-pressed':String(name===r.name),onclick:()=>{
      $('candidate').value=r.name;showRanking();toast('Показатели обновлены, '+G.titles[r.name]);
    }},el('span',{class:'radio'}),G.titles[r.name],
      winner===r.name&&el('span',{class:'pill',text:'Выбор'}));
    const bar=el('span',{class:'bar'},el('i',{style:`--w:${max?100*r.mae/max:0}%`}),el('b',{text:num(r.mae)}));
    return el('tr',{class:r.name===name?'selected':''},...cells(choose,num(r.selection_mae),bar,num(r.rmse),
      (r.bias>0?'+':'')+num(r.bias),pct(r.coverage,1)));
  }));
  const auto=metricsFor('auto',h);
  $('automatic').textContent=`Автовыбор дал MAE ${num(auto.mae)} чел. Метод выбирается до теста по ошибке на всех горизонтах. Лучший результат на тесте известен только после проверки.`;
  $('peak').hidden=!!h;
  const ms=w.map(o=>o.models[name]),threshold=winner?`От ${w[0].peak_threshold} человек`:'Порог отдельно для каждой недели';
  const peaks=sum(ms.map(m=>m.peak_pairs)),missed=sum(ms.map(m=>m.missed_peaks)),falseAlarms=sum(ms.map(m=>m.false_peaks));
  const peakMae=average(ms.map(r=>r.peak_mae));
  $('peak').replaceChildren(
    metric('Ошибка в часы пика',peakMae==null?'—':num(peakMae)+' чел.',threshold,tips.peak),
    metric('Пики замечены',peaks?pct(1-missed/peaks,1):'—',`Пропусков ${num(missed,0)}, ложных тревог ${num(falseAlarms,0)}`,
      'Доля прогнозов, которые верно предсказали высокий спрос среди всех пар с фактическим пиком. Пары по всем неделям объединены.'));
  $('split-line').replaceChildren(...w.map(t=>el('div',{class:'split'},
    ...['Обучение','Выбор','Калибровка','Тест'].map((l,i)=>el('div',{},el('small',{text:l}),
      el('strong',{text:isoDay([t.start,t.selection_start,t.calibration_start,t.test_start][i])}))))));
}
function traceOptions(){
  const previous=$('example').value;
  const items=[];
  for(const w of effectiveWindows()){
    const win=G.windows.indexOf(w);
    for(let d=0;d<7;d++){
      const date=new Date(Date.parse(w.test_start)+d*86400000);
      items.push([win+'-'+d, date.toLocaleDateString('ru-RU',{timeZone:'UTC',weekday:'short',day:'2-digit',month:'long',year:'numeric'})]);
    }
  }
  const pick=items.some(([v])=>v===previous)?previous:items.at(-7)[0];
  options($('example'),items,pick);
  options($('weight-date'),items,pick);
}
function getDay(){
  const [wi,day]=$('example').value.split('-').map(Number);
  return {wi,day,w:G.windows[wi],date:$('example').selectedOptions[0].textContent};
}
function syncDay(source){
  $('example').value=$('weight-date').value=source.value;
  if(view==='method')showAblation();else renderTrace();
}
function renderTrace(){
  const {w,day,date}=getDay();
  const model=$('candidate').value;
  if($('baseline').value===model)$('baseline').value=model==='weekly_profile'?'seasonal_naive':'weekly_profile';
  const alt=$('baseline').value;
  const y=w.actual[day],entry=w.models[model],m=entry.traces[day],base=w.models[alt].traces[day];
  const lower=m.map((v,i)=>Math.max(0,v-entry.radii[i])),upper=m.map((v,i)=>v+entry.radii[i]);
  const labels=m.map((_,i)=>pad(Math.floor(i/4))+':'+pad(i%4*15));
  $('model-legend').textContent=G.titles[model];
  $('base-legend').textContent=G.titles[alt];
  const errors=y.map((v,i)=>v==null?null:Math.abs(m[i]-v));
  const baseError=average(y.map((v,i)=>v==null?null:Math.abs(base[i]-v)));
  const max=Math.max(...errors.filter(Number.isFinite)),worst=errors.indexOf(max);
  const marker={index:worst,color:'#7d73dc',solid:true};
  const items=forecastSeries(y,m,lower,upper,{label:G.titles[alt],data:base,color:'#c48032'});
  items[3].label=G.titles[model];
  function inspect(i){
    marker.index=i;$('trace-time').value=i;
    $('trace-point').textContent=`${labels[i]}, факт ${num(y[i],1)}, прогноз ${num(m[i],1)}, диапазон ${num(lower[i],1)}–${num(upper[i],1)}, ошибка ${num(errors[i],1)} чел.`;
    graph.draw();
  }
  const graph=makePlot('trace',labels,items,{marks:[marker],pick:inspect});
  chartKey($('trace-keys'),graph);
  $('trace-time').oninput=e=>inspect(+e.target.value);
  inspect(Math.max(worst,0));
  $('trace-summary').textContent=worst<0?'За эти сутки нет факта.':
    `${date} средняя ошибка суточного выпуска составила ${num(average(errors))} чел. Для сравнения «${G.titles[alt]}» — ${num(baseError)} чел. Самый большой промах в ${labels[worst]} (${num(max,1)} чел.).`;
  $('trace-png').onclick=()=>savePlot('trace','Campus Gym, '+date,
    'Выпуск в 00:00, местное время зала, шаг 15 мин, людей, источник nsrose7224 / Kaggle','campus-gym.png');
  $('trace-csv').onclick=()=>csv([['Дата','Время','Факт',G.titles[model],'Низ','Верх',G.titles[alt],'Абсолютная ошибка'],
    ...labels.map((t,i)=>[date,t,y[i],m[i],lower[i],upper[i],base[i],errors[i]])],'campus-day.csv');
}
function exportMetrics(){
  if(view==='controls')return gymControls.save();
  const out=[['Неделя с','Неделя по','Метод','Выбран','Горизонт','MAE выбора по всем шагам','MAE теста','RMSE','Смещение','Покрытие, доля','Пар','Источник']];
  for(const w of G.windows)for(const [id,m] of Object.entries(w.models))for(const [h,row] of [['',m],...Object.entries(m.at)]){
    if(row)out.push([w.test_start,w.end,G.titles[id],Number(w.selected===id),h?lead(h):'Все',m.selection_mae,row.mae,row.rmse,row.bias,row.coverage,row.pairs,'Campus Gym, nsrose7224, Kaggle, ODbL']);
  }
  csv(out,'campus-forecasts.csv');
}

const ablationNames={
  equal:'Пять равных весов',frozen:'Веса фиксированы после выбора',without_scale:'Без поправки на спрос',
  without_groups:'Общие веса на все сроки',adaptive:'Полная комбинация'};
const palette=['#6859dd','#2f8198','#da8642','#4270c5','#188672'];
function showAblation(){
  const {wi,day}=getDay();
  const row=B.windows[wi],weights=row.issues[day];
  const legend=el('div',{class:'weight-key row'},...B.experts.map((m,i)=>
    el('span',{class:'row'},el('i',{style:`background:${palette[i]}`}),G.titles[m])));
  const lines=Object.entries(weights).map(([interval,values])=>{
    const bar=el('div',{class:'weight-line'});
    for(const [i,val] of values.entries())bar.append(el('button',{style:`width:${val*100}%;background:${palette[i]}`,
      title:G.titles[B.experts[i]]+', '+pct(val,1),'aria-label':G.titles[B.experts[i]]+', '+pct(val,1),
      onclick:()=>toast(G.titles[B.experts[i]]+', '+pct(val,1)),text:val>=.11?pct(val):''}));
    return el('div',{class:'weight-row'},el('b',{text:interval}),bar);
  });
  $('weights').replaceChildren(legend,...lines);
  const a=Object.values(weights).at(-1),i=a.indexOf(Math.max(...a));
  $('weight-explanation').textContent=`На 6–24 часа самый большой вес получил метод «${G.titles[B.experts[i]]}» (${pct(a[i],1)}). Система проверяет прошлые выпуски за 72 часа. Важность ошибки уменьшается вдвое за сутки. Чем меньше средняя ошибка, тем выше вес.`;
  const periods=B.windows.filter(w=>effectiveWindows().some(t=>t.test_start===w.test_start));
  const stats=Object.keys(ablationNames).map(key=>({key,...multi(periods.map(w=>w.metrics[key]),['mae','rmse','coverage','interval_width'])}));
  $('ablation-info').textContent=`Все горизонты, ${periods.length===1?weekLabel(effectiveWindows()[0]):'8 тестовых недель'}. Для каждого варианта заново рассчитан диапазон.`;
  $('ablation').replaceChildren(...stats.map(s=>el('tr',{class:s.key==='adaptive'?'selected':''},
    ...cells(ablationNames[s.key],num(s.mae,3),num(s.rmse,3),pct(s.coverage,1),num(s.interval_width)))));
  const gain=stats[1].mae-stats[4].mae,delta=stats[3].mae-stats[4].mae;
  const wins=periods.filter(w=>w.metrics.frozen.mae>w.metrics.adaptive.mae).length;
  $('ablation-conclusion').textContent=`По сравнению с фиксированными весами обновление ${gain>0?'снизило':'увеличило'} MAE на ${num(Math.abs(gain),3)} чел. Недель с улучшением — ${wins} из ${periods.length}. Разбиение по горизонтам ${delta>0?'снизило':'увеличило'} MAE на ${num(Math.abs(delta),3)} чел. Эти результаты зависят от выбранных недель.`;
  $('ablation-export').onclick=()=>csv([['Неделя','Вариант','MAE','RMSE','Покрытие, доля','Ширина'],
    ...periods.flatMap(w=>Object.entries(w.metrics).map(([k,m])=>[w.test_start,ablationNames[k],m.mae,m.rmse,m.coverage,m.interval_width]))],'adaptive-check.csv');
}
function renderGym(){
  toggleGroup($('views'),view);
  for(const key of ['rank','replay','method','visits','controls'])$(key).hidden=key!==view;
  for(const id of ['research-kpis','finding','pair-note'])$(id).hidden=view!=='rank';
  const hasLead=view==='rank'||view==='controls';
  $('gym-horizon').hidden=!hasLead;
  $('gym-filters').classList.toggle('short',view!=='rank');
  $('horizon').disabled=!hasLead;
  $('candidate').disabled=view==='method';
  if(!hasLead)$('horizon').value='';
  if(view==='method')$('candidate').value='adaptive';
  gymControls.toggle(view==='controls');
  if(view==='controls')return;
  showRanking();
  if(view==='visits')renderVisits();
  if(view==='replay')renderTrace();
  if(view==='method')showAblation();
}
async function loadResearch(){
  if(!G){
    [G,B]=await Promise.all([api('/static/gym.json'),api('/static/ablation.json')]);
    if(G.csv_sha256!==B.csv_sha256 || G.windows.some((w,i)=>w.test_start!==B.windows[i]?.test_start))
      throw new Error('В отчётах разные наборы дат. Повторите расчёт сопоставимых периодов.');
    options($('candidate'),labels(),'adaptive');
    options($('window'),[['','Все 8 недель'],...G.windows.map((w,i)=>[i,weekLabel(w)])],'');
    if($('check-period'))options($('check-period'),G.windows.map((w,i)=>[i,weekLabel(w)]),G.windows.length-1);
    options($('baseline'),labels(),'weekly_profile');
    if(view==='controls'){
      const params=new URLSearchParams(location.search);
      const index=G.windows.findIndex(w=>w.test_start===params.get('week'));
      const leadValue=params.get('lead');
      if(index>=0)$('window').value=String(index);
      if(['1','4','12','24','48','96'].includes(leadValue))$('horizon').value=leadValue;
    }
    $('hash').textContent='Версии ПО — '+Object.entries(G.software).map(([k,v])=>k+' '+v).join(', ')+'. SHA-256 исходного CSV — '+G.csv_sha256;
    traceOptions();
  }
  renderGym();
}
function renderDetector(){
  const methods={constant:'Медиана первых кадров',default:'YOLO, порог приложения',tuned:'YOLO с подобранным порогом',adjusted:'YOLO, порог и поправка'};
  const key=$('vision-select').value, m=V.metrics[key];
  $('vision-note').textContent=`Mall Dataset, ${num(V.size,0)} кадров, ${V.split} для настройки и ${num(V.size-V.split,0)} для проверки`;
  $('vision-kpi').replaceChildren(
    metric('Ошибка MAE',num(m.mae),'чел. на кадр',tips.mae,true),
    metric('Подсчёт',num(m.predicted,1),'чел. в среднем'),
    metric('По разметке',num(m.fact,1),'чел. в среднем'),
    metric('Смещение',num(m.bias),m.bias<0?'чел., недосчёт':'чел., завышение',tips.bias));
  $('vision-finding').textContent=`Порог приложения ${num(V.default)} пропустил много людей. С порогом ${num(V.threshold)}, выбранным на первых ${V.split} кадрах, MAE изменилась с ${num(V.metrics.default.mae)} до ${num(V.metrics.tuned.mae)} чел. Линейная поправка дополнительно снизила ошибку до ${num(V.metrics.adjusted.mae)} чел. Поправка проверена только на этом ракурсе.`;
  makePlot('detection-chart',V.groups.map(g=>g.start+'–'+g.end),[line('Разметка',V.groups.map(g=>g[key].fact),jade,{pointRadius:3}),
    line('Расчёт',V.groups.map(g=>g[key].predicted),accent,{pointRadius:3})]);
  $('vision-table').replaceChildren(...Object.entries(methods).map(([k,v])=>{
    const r=V.metrics[k];
    const b=el('button',{class:'choose',text:v,onclick:()=>{$('vision-select').value=k;renderDetector();}});
    return el('tr',{class:k===key?'selected':''},...cells(b,num(r.mae),num(r.bias),num(r.rmse),pct(r.within_two,1)));
  }));
  $('vision-detail').textContent=`${V.model}, ${Object.keys(V.threshold_train_mae).length} порогов. Поправка для всего кадра — число детекций × ${num(V.slope,3)} + ${num(V.intercept,3)} с отсечением ниже нуля. Постоянная оценка для сравнения — ${V.constant} чел. Для новой камеры потребуется своя разметка. Это проверка подсчёта людей на кадрах.`;
  $('mall-csv').onclick=()=>csv([['Метод','Кадров','MAE','RMSE','Смещение','Среднее по разметке','Расчёт','Ошибка до 2 чел., доля','Источник'],
    ...Object.entries(methods).map(([k,name])=>{const r=V.metrics[k];return [name,r.n,r.mae,r.rmse,r.bias,r.fact,r.predicted,r.within_two,'Mall Dataset, Chen et al., BMVC 2012'];})],'mall-validation.csv');
}
async function loadLocal(){
  const r=await api('/api/models');
  const source=WORK==='demo'?'Демо с условной посещаемостью':WORK==='sample'?'Тестовый ролик':'Модели рабочей базы';
  $('local-title').textContent=source;
  $('local-note').textContent=`${num(r.data.rows,0)} замеров, ${r.data.start||'—'} – ${r.data.end||'—'}`;
  const active=r.runs.find(x=>x.active);
  $('local-info').textContent=active?`Выбран метод «${active.title}». На тесте средняя ошибка по зонам ${num(active.metrics.mae)} чел. ${WORK==='demo'?'Этот результат описывает имитацию. Откройте Campus Gym для проверки на измерениях.':''}`:
    'Активной модели пока нет. Для ознакомления с результатами выберите эксперимент Campus Gym.';
  $('local-table').hidden=!r.runs.length;
  $('local-runs').replaceChildren(...r.runs.map(x=>el('tr',{class:x.active?'selected':''},
    ...cells(x.title+(x.active?' (активна)':''),num(x.metrics.selection_mae),num(x.metrics.mae),num(x.metrics.rmse),pct(x.metrics.coverage,1)))));
  const running=r.training.state==='running';
  if($('train'))$('train').disabled=running||WORK==='sample'||!r.data.rows;
  setMessage($('train-msg'),r.training.message,r.training.state==='error'?'error':running?'':'ok');
  clearTimeout(localTimer);
  if(running&&set==='local')localTimer=setTimeout(()=>loadLocal().catch(e=>toast(e.message)),2400);
}
async function showDataset(mode){
  set=mode;
  toggleGroup($('datasets'),mode);
  ['local','gym','room','mall','offices','csv'].forEach(k=>$(k).hidden=k!==mode);
  setMessage($('model-error'),'');
  try{
    if(mode==='room')await window.loadOfficeStudy();
    if(mode==='local')await loadLocal();
    if(mode==='offices')await loadOffices();
    if(mode==='mall'){
      V=V||await api('/static/mall.json');
      options($('vision-select'),[['default','Порог приложения'],['tuned','Порог после настройки'],['adjusted','Порог и поправка'],['constant','Постоянное число']],'adjusted');
      renderDetector();
    }
    if(mode==='gym')await loadResearch();
  }catch(e){setMessage($('model-error'),e.message,'error');}
}
if($('train'))$('train').onclick=async()=>{
  $('train').disabled=true;
  const kind=$('train-kind').value;
  try{
    await api('/api/admin/train',{method:'POST',body:{quick:kind==='quick',include_neural:kind==='all',compare:kind==='compare'}});
    await loadLocal();
  }catch(e){setMessage($('train-msg'),e.message,'error');$('train').disabled=false;}
};
$('vision-select').onchange=renderDetector;
$('window').onchange=()=>{
  if($('check-period')&&!$('check-period').disabled&&$('window').value!=='')$('check-period').value=$('window').value;
  traceOptions();renderGym();
};
for(const id of ['candidate','horizon','sort'])$(id).onchange=renderGym;
$('example').onchange=e=>syncDay(e.target);
$('weight-date').onchange=e=>syncDay(e.target);
$('baseline').onchange=renderTrace;
$('metrics-csv').onclick=exportMetrics;
function openResearchLink(){
  view=['#replay','#method','#visits','#controls'].includes(location.hash)?location.hash.slice(1):'rank';
  const mode=['#mall','#local','#offices','#csv','#room'].includes(location.hash)?location.hash.slice(1):'gym';
  if(mode!=='room'&&$('ed-stage').open)$('ed-stage').close();
  showDataset(mode);
}
bindGroup('datasets',set,m=>{window.history.replaceState(null,'','#'+(m==='gym'?view:m));showDataset(m);});
bindGroup('views',view,v=>{view=v;window.history.replaceState(null,'','#'+v);renderGym();});
window.addEventListener('hashchange',openResearchLink);
openResearchLink();
