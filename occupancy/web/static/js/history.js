'use strict';
let H,A,ticket=0,applied;
const out=$('history-error');
function setPeriod(d){
  $('start').value=today(1-d);$('end').value=today();loadHistory();
}
function updateLinks(){
  if(!H||!applied)return;
  const {start,end}=applied;
  const ok=Date.parse(end)-Date.parse(start)<92*86400000&&H.stats.some(s=>s.mean!==null);
  for(const key of ['csv','xlsx']){
    $(key).hidden=!ok;
    if(ok)$(key).href=`/api/export?format=${key}&provenance=true&start=${start}&end=${end}&step=${$('export-step').value}`;
  }
  $('export-hint').textContent=ok?`В файл попадут все зоны за ${isoDay(start)}–${isoDay(end)}. ${WORK==='demo'?'Источник — имитация.':''}`:'Для экспорта выберите до 92 дней с измерениями.';
}
async function loadHistory(){
  const req=++ticket;
  setMessage(out,'');
  const start=$('start').value,end=$('end').value;
  try{
    const h=await api(`/api/history?start=${start}&end=${end}`);
    if(req!==ticket)return;
    H=h;applied={start,end};
    const noData=h.stats.every(s=>s.mean==null);
    $('hist-plot').hidden=$('history-save').hidden=$('history-readout').hidden=noData;
    $('hist-empty').hidden=!noData;
    $('history-info').textContent=`${isoDay(h.start)}–${isoDay(h.end)}, среднее за ${h.step===1440?'сутки':h.step===60?'час':h.step+' мин'}, чел.`;
    $('history-readout').textContent='Выберите точку для сравнения зон. Нажмите на название, чтобы скрыть линию.';
    $('legend').replaceChildren();
    if(!noData){
      const datasets=h.series.map(s=>line(s.name,s.values,s.color,{pointRadius:h.labels.length<45?2:0}));
      const chart=makePlot('history-canvas',h.labels,datasets,{labels:h.labels,pick:i=>{
        $('history-readout').textContent=[h.labels[i],...h.series.map((s,k)=>chart.isDatasetVisible(k)?s.name+' '+num(s.values[i],1):'').filter(Boolean)].join(', ');
      }});
      $('legend').replaceChildren(...h.series.map((s,i)=>{
        const b=el('button',{'aria-pressed':true},el('i',{style:'background:'+s.color}),s.name);
        b.onclick=()=>{
          let value=!chart.isDatasetVisible(i);chart.setDatasetVisibility(i,value);chart.update();
          b.setAttribute('aria-pressed',String(value));
        };
        return b;
      }));
    }
    $('stats').replaceChildren(...h.stats.map(s=>el('tr',{},...[s.zone,num(s.mean,1),num(s.peak,0),s.peak_time||'—',pct(s.busy_share,1)].map(t=>el('td',{text:t})))));
    const priority=h.stats.filter(s=>s.busy_share!=null).sort((a,b)=>b.busy_share-a.busy_share)[0];
    $('hist-conclusion').hidden=noData;
    if(priority)$('hist-conclusion').textContent=priority.busy_share>0?
      `Чаще всего высокая нагрузка встречалась в зоне «${priority.zone}» (${pct(priority.busy_share,1)} замеров). Пик ${priority.peak} чел. пришёлся на ${priority.peak_time}. Проверьте этот час на карте недели перед изменением расписания.`:
      'В выбранный период ни один замер не достиг порога 85 % мест. Проверьте охват по времени перед выводами.';
    updateLinks();
  }catch(e){if(req===ticket)setMessage(out,e.message+'. На экране остаётся предыдущая выборка.','error');}
}
async function loadAudit(){
  const req=++ticket;
  setMessage(out,'');
  try{
    if(!$('audit-zone').options.length){
      const zones=await api('/api/zones');
      options($('audit-zone'),zones.map(z=>[z.id,z.name]));
    }
    let h=$('audit-h').value;
    $('audit-help').textContent=`Шаг ${STEP} мин. Горизонт до конца интервала составляет ${h} шагов. Сравниваем со средним за завершённые ${STEP} мин.`;
    const a=await api(`/api/zones/${$('audit-zone').value}/audit?horizon=${h}&days=${$('audit-days').value}`);
    if(req!==ticket)return;
    A=a;
    $('audit-empty').hidden=!!a.rows.length;
    $('audit-data').hidden=!a.rows.length;
    $('audit-why').textContent=WORK==='demo'?`В этой демонстрации первые пары появятся примерно через ${h*STEP} мин непрерывной работы. После завершения программы они будут удалены.`:
    'Проверьте, что построен прогноз, а источник передаёт показания. Тестовые сеансы в разделе «Сбор данных» изолированы от рабочей истории.';
    if(!a.rows.length)return;
    $('audit-metrics').replaceChildren(
      metric('Проверено',num(a.rows.length,0),'пар с фактом',null,true),
      metric('Ошибка MAE',num(a.mae,2),'человека в среднем','Среднее абсолютное расхождение между прогнозом и измерением.'),
      metric('Покрытие',pct(a.coverage,1),'внутри диапазона','Какая доля наблюдений попала между нижней и верхней границами.'),
      metric('Без замера',a.missing,'пропущены в оценке'));
    const col=name=>a.rows.map(r=>r[name]);
    makePlot('audit-canvas',col('at'),forecastSeries(col('fact'),col('prediction'),col('lo'),col('hi')));
    $('pairs').replaceChildren(...[...a.rows].reverse().map(r=>el('tr',{},
      ...[r.at,r.issued,num(r.prediction),num(r.fact),num(r.error),num(r.lo)+'–'+num(r.hi),r.inside?'Да':'Нет'].map(x=>el('td',{text:x})))));
  }catch(e){if(req===ticket)setMessage(out,e.message,'error');}
}
$('audit-export').onclick=()=>csv([['Зона','Источник','Начало','Выпуск','Шагов','Прогноз','Факт','Разность','Низ','Верх','Попадание'],
  ...A.rows.map(r=>[A.zone,WORK,r.at,r.issued,A.horizon,r.prediction,r.fact,r.error,r.lo,r.hi,Number(r.inside)])],'forecast-audit.csv');
$('history-save').onclick=()=>savePlot('history-canvas','Посещаемость, '+(WORK==='demo'?'имитация':WORK==='sample'?'ролик':'локальная база'),$('history-info').textContent,'history.png');
$('export-step').onchange=updateLinks;
$('period').onsubmit=e=>{e.preventDefault();toggleGroup($('days'),0);loadHistory();};
$('start').value=today(-6);$('end').value=today();
bindGroup('days',7,d=>setPeriod(Number(d)));
options($('audit-h'),[4,12,24,48,96].map(n=>[n,n*STEP%60===0?n*STEP/60+' ч':n*STEP+' мин']));
for(const k of ['audit-zone','audit-days','audit-h'])$(k).onchange=loadAudit;
$('audit-update').onclick=loadAudit;
function pageMode(key){
  $('review').hidden=key!=='audit';$('observations').hidden=key==='audit';
  if(key==='audit')loadAudit();else loadHistory();
}
const initial=location.hash==='#audit'?'audit':'history';
bindGroup('tabs',initial,pageMode);pageMode(initial);
