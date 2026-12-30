'use strict';

if($('csv-method') && new URLSearchParams(location.search).get('compare')==='1'){
  $('csv-method').value='compare';
}

function clearPrediction(){
  Chart.getChart('csv-plot')?.destroy();
  $('csv-result').hidden=true;
  for(const id of ['csv-table','csv-kpis','csv-title','csv-origin','csv-finding','csv-protocol'])$(id).replaceChildren();
  for(const id of ['csv-forecast','csv-png','csv-json'])$(id).onclick=null;
  setMessage($('csv-msg'),'');
}
function clearUpload(){
  clearPrediction();
  $('csv-zone').replaceChildren();
  $('csv-end').value='';
  $('csv-info').textContent='';
  $('csv-setup').hidden=true;
}
function displayPrediction(r){
  const m=r.models[r.selected];
  const label=r.time[0].split(' ');
  const when=isoDay(label[0])+' '+label[1];
  $('csv-result').hidden=false;
  $('csv-title').textContent=`${r.zone}, сутки с ${when}`;
  $('csv-origin').textContent=`${r.source}, ${r.timezone}`;
  $('csv-kpis').replaceChildren(
    metric('MAE теста',num(m.mae),'чел. в среднем',tips.mae,true),
    metric('RMSE',num(m.rmse),'чел. на тесте'),
    metric('Покрытие',pct(m.coverage,1),'при цели 80 %',tips.coverage),
    metric('Ширина',num(m.interval_width),'чел. в среднем'));
  const peak=Math.max(...r.forecast),i=r.forecast.indexOf(peak);
  const best=Object.values(r.models).sort((a,b)=>a.mae-b.mae)[0];
  $('csv-finding').textContent=`Метод «${m.title}» выбран по MAE до теста. `+
    (best!==m?`На тесте меньше всего ошибался метод «${best.title}». `:'')+
    `Наибольшая прогнозная загрузка ${num(peak,1)} чел. в ${r.time[i].slice(11)}. Оценочный диапазон ${num(r.lo[i],1)}–${num(r.hi[i],1)} чел.`;
  const series=forecastSeries([],r.forecast,r.lo,r.hi);
  series.splice(2,1);
  makePlot('csv-plot',r.time.map(t=>t.slice(11)),series,{labels:r.time,marks:[{index:i,text:'Пик'}]});
  $('csv-table').replaceChildren(...Object.entries(r.models).sort(([,a],[,b])=>a.selection_mae-b.selection_mae).map(([k,v])=>
    el('tr',{class:k===r.selected?'selected':''},...cells(v.title,num(v.selection_mae,3),num(v.mae,3),num(v.rmse,3),pct(v.coverage,1)))));
  $('csv-protocol').textContent=`История с ${isoDay(r.start.slice(0,10))}. Обучение ${r.days-3*r.block_days} сут., выбор, калибровка и тест по ${r.block_days} сут. Доли измеренных шагов по этапам — ${r.shares.map(v=>pct(v,1)).join(', ')}. Пар на тесте ${num(m.pairs,0)}. Используется проверенная модель с обновлённой историей.`;
  $('csv-png').onclick=()=>savePlot('csv-plot',r.zone+', '+m.title,`${when}, ${r.timezone}, шаг 15 мин, ${r.source}`,'forecast-day.png');
  $('csv-json').onclick=()=>download(JSON.stringify(r,null,2),'experiment.json','application/json');
  $('csv-forecast').onclick=()=>csv([['Начало интервала','Часовой пояс','Зона','Модель','Прогноз','Нижняя граница','Верхняя граница','Источник'],
    ...r.time.map((t,i)=>[t,r.timezone,r.zone,m.title,r.forecast[i],r.lo[i],r.hi[i],r.source])],'next-day.csv');
  $('csv-result').scrollIntoView({block:'start',behavior:'smooth'});
}
async function sendHistory(inspect){
  if(inspect)clearUpload();else clearPrediction();
  const file=$('csv-file').files[0];
  $('csv-clear').disabled=!file;
  if(!file)return;
  if(file.size===0||file.size>8*1024*1024){setMessage($('csv-msg'),'Нужен непустой CSV до 8 МБ.','error');return;}
  const params=new URLSearchParams({inspect});
  if(!inspect){
    params.set('zone',$('csv-zone').value);
    params.set('quick',$('csv-method').value==='quick');
    params.set('compare',$('csv-method').value==='compare');
    if($('csv-end').value)params.set('end',$('csv-end').value);
  }
  const controls=['csv-file','csv-zone','csv-end','csv-run','csv-clear','csv-method'];
  controls.forEach(id=>$(id).disabled=true);
  setMessage($('csv-msg'),inspect?'Читаю заголовки, даты и список зон…':'Сравниваю методы на одних и тех же датах. Это может занять несколько минут.');
  try{
    const response=await fetch('/api/admin/experiment/csv?'+params,{method:'POST',headers:{'Content-Type':'text/csv'},body:file,cache:'no-store'});
    const r=await response.json();
    if(!response.ok)throw Error(typeof r.detail==='string'?r.detail:'Не удалось прочитать CSV. Проверьте даты и заголовки.');
    setMessage($('csv-msg'),'');
    if(inspect){
      options($('csv-zone'),r.zones.map((z,i)=>[i,z]),0);
      Object.assign($('csv-end'),{min:r.first,max:r.last,value:r.campus?'2016-12-25':r.last});
      $('csv-info').textContent=`Строк ${num(r.rows,0)}, ${isoDay(r.first)} – ${isoDay(r.last)}, ${r.timezone}. `+
        (r.campus?'Распознан исходный Campus Gym. Из-за больших пропусков в 2017 году выбран конец последней тестовой недели.':'Выберите зону и последнюю дату наблюдений.');
      $('csv-setup').hidden=false;
    }else displayPrediction(r);
  }catch(e){setMessage($('csv-msg'),e.message,'error');}
  finally{controls.forEach(id=>$(id).disabled=false);}
}
$('csv-file').onchange=()=>sendHistory(true);
$('csv-run').onclick=()=>sendHistory(false);
$('csv-clear').onclick=()=>{$('csv-file').value='';$('csv-clear').disabled=true;clearUpload();toast('Файл и расчёт убраны со страницы');};
for(const id of ['csv-zone','csv-method','csv-end'])$(id).onchange=clearPrediction;
