'use strict';

let officeReport,visitRequest=0;
const officeTitles={
  adaptive:'Адаптивная комбинация',zero:'Всегда пусто',seasonal_naive:'Сезонная наивная',
  weekly_profile:'Типовой профиль недели',scaled_profile:'Профиль с поправкой на спрос',
  gradient_boosting:'Градиентный бустинг',sarima:'SARIMA',
};
async function loadOffices(){
  if(!officeReport){
    officeReport=await api('/static/offices.json');
    const rooms=Array.from(new Set(officeReport.periods.filter(r=>r.models).map(r=>r.room))).sort();
    options($('office-room'),[['','Все офисы'],...rooms.map(k=>[k,'Офис '+k])],'');
    options($('office-model'),Object.entries(officeTitles),'adaptive');
  }
  renderOffices();
}
function renderOffices(){
  const {periods}=officeReport;
  const room=$('office-room').value,scope=$('office-scope').value,method=$('office-model').value;
  const subset=periods.filter(r=>!room||room===r.room),usable=subset.filter(r=>r.models);
  const count=new Set(usable.map(r=>r.test_start)).size;
  const records=Object.keys(officeTitles).map(key=>{
    const metrics=usable.map(r=>r.models[key][scope]);
    return {key,...multi(metrics,['mae','rmse','coverage','occupancy','recall','false_alarm','width']),
      pairs:sum(metrics.map(r=>r.pairs)),recallN:metrics.filter(r=>Number.isFinite(r.recall)).length};
  });
  records.sort((a,b)=>a.mae-b.mae);
  const cur=records.find(r=>r.key===method),best=records[0];
  $('office-intro').textContent=`Ольборгский университет, Дания, 2023 год, ${count} тестовых недель, шаг 15 минут`;
  $('office-kpis').replaceChildren(
    metric('Ошибка MAE',num(cur.mae,3),'чел. в среднем',tips.mae,true),
    metric('Есть люди',pct(cur.occupancy,1),'по счётчику','Доля пар, в которых среднее показание счётчика за 15 минут достигло 0,5 человека.'),
    metric('Присутствие',pct(cur.recall,1),'замечено моделью','Доля замеченных присутствий, усреднённая по сочетаниям комнаты и недели, где люди были хотя бы раз.'),
    metric('Покрытие',pct(cur.coverage,1),`ширина ${num(cur.width)} чел.`,tips.coverage));
  const comparison=method==='zero'?'Постоянный ноль пропускает все случаи присутствия.':
    `Для сравнения, ответ «всегда пусто» даёт MAE ${num(records.find(r=>r.key==='zero').mae,3)}, но пропускает всех людей.`;
  $('office-finding').textContent=`По MAE здесь лидирует «${officeTitles[best.key]}» с ошибкой ${num(best.mae,3)} чел. ${comparison} ${scope==='day'?'Дневное покрытие может отличаться от круглосуточного.':'Ночью большинство офисов пустует. Переключитесь на будние часы для оценки в период активности.'}`;
  const measured=sum(usable.map(r=>scope==='day'?r.day_steps:r.test_steps));
  $('office-size').textContent=`Достаточно наблюдений в ${usable.length} из ${subset.length} сочетаний офиса и недели. Уникальных 15-минутных интервалов по комнатам ${num(measured,0)}, проверенных пар ${num(cur.pairs,0)}.`;
  $('office-table').replaceChildren(...records.map(r=>{
    const b=el('button',{class:'choose','aria-pressed':String(r.key===method),onclick:()=>{$('office-model').value=r.key;renderOffices();}},
      el('span',{class:'radio'}),officeTitles[r.key]);
    return el('tr',{class:r.key===method?'selected':''},...cells(b,num(r.mae,3),num(r.rmse,3),pct(r.recall,1),pct(r.false_alarm,1),pct(r.coverage,1)));
  }));
  $('office-note').textContent=`Для доли замеченных присутствий есть ${cur.recallN} из ${usable.length} сочетаний офиса и недели. Источник — счётчик на базе YOLOv5s. Здесь проверяется прогноз его показаний.`;
  const bands=usable.map(r=>r.models[method][scope]);
  const columns=['coverage','width','interval_score'];
  const overall=multi(bands,columns), grouped=multi(bands.map(b=>b.by_schedule),columns);
  $('office-bands').replaceChildren(...[overall,grouped].map((m,i)=>
    el('tr',{class:i?'selected':''},...cells(i?'По времени суток':'Общий по горизонту',pct(m.coverage,1),num(m.width,3),num(m.interval_score,3)))));
  const shift=(grouped.coverage-overall.coverage)*100;
  const delta=grouped.width-overall.width;
  $('office-change').textContent=officeTitles[method]+', '+(scope==='day'?'будни с 08:00 до 18:00':'все часы')+
    '. Изменение покрытия '+(shift>0?'+':'')+num(shift,1)+' п. п. Ширина '+(Math.abs(delta)<.0005?'осталась прежней':
    (delta>0?'увеличилась':'уменьшилась')+' на '+num(Math.abs(delta),3)+' чел.')+
    ' При сравнении смотрите на интервальную оценку. Чем она меньше, тем лучше.';
  $('office-bands-csv').onclick=()=>csv([['Офис','Неделя с','Период','Метод','Калибровка','Покрытие, доля','Ширина','Интервальная оценка','Возврат к общему, пар','Источник'],
    ...usable.flatMap(r=>{const b=r.models[method][scope];return [b,b.by_schedule].map((m,i)=>[r.room,r.test_start,scope,officeTitles[method],i?'Раздельная':'Общая',m.coverage,m.width,m.interval_score,i?m.fallback:'','AAU, Melgaard et al., doi:10.5281/zenodo.10673763, CC BY 4.0']);})],'aau-intervals.csv');
  $('office-csv').onclick=()=>csv([['Офис','Неделя с','Неделя по','Период','Модель','Проверено пар','MAE','RMSE','Присутствие, доля','Замечено, доля','Ложная тревога, доля','Покрытие, доля','Ширина','Источник'],
    ...usable.flatMap(r=>Object.entries(r.models).map(([k,metrics])=>{
      const m=metrics[scope];
      return [r.room,r.test_start,r.end,scope==='day'?'08–18 будни':'Все часы',officeTitles[k],m.pairs,m.mae,m.rmse,m.occupancy,m.recall,m.false_alarm,m.coverage,m.width,'Melgaard et al., AAU, doi:10.5281/zenodo.10673763, CC BY 4.0'];
    }))],'aau-offices.csv');
}

function clockFromStep(s){return pad(Math.floor(s/4))+':'+pad(s%4*15);}
async function renderVisits(){
  const req=++visitRequest;
  const [start,end]=$('visits-hours').value.split('-'),m=$('candidate').value;
  const params=new URLSearchParams({start,end,model:m,minutes:$('visits-minutes').value,cautious:$('visits-criterion').value});
  if($('window').value!=='')params.set('period',$('window').value);
  $('visits-result').hidden=true;
  $('visits-csv').disabled=true;
  setMessage($('visits-msg'),'Сравниваю варианты визита…');
  try{
    const r=await api('/api/experiment/visits?'+params);
    if(req!==visitRequest)return;
    const n=r.days.length,s=r.stats;
    if(!n){setMessage($('visits-msg'),'В этот период нет полностью измеренных дней. Измените часы или выберите все недели.','warn');return;}
    setMessage($('visits-msg'),'');
    const names={chosen:G.titles[m],naive:'Как неделю назад',profile:'Типовой профиль недели',auto:'Автовыбор на неделе выбора',
      early:'Всегда в '+clockFromStep(r.start*4),late:'Всегда в '+clockFromStep(r.end*4-r.minutes/15),oracle:'Лучший вариант по факту'};
    const startOf=v=>clockFromStep(v.step);
    $('visits-kpis').replaceChildren(
      metric('Средний пик',num(s.chosen.mean_peak),'чел. за визит','Максимум среди средних показаний за 15 минут в выбранном окне. Пики усреднены по дням.',true),
      metric('Как неделю назад',num(s.naive.mean_peak),'чел. за визит','Выбираем время по тем же правилам с прогнозом сезонной наивной модели.'),
      metric('Сверх минимума','+'+num(s.chosen.mean_excess),'чел. к лучшему окну','Лучшую возможность каждого дня находим только после получения всех фактов.'),
      metric('Проверено дней',n+' из '+(n+r.excluded.length),'без пропусков'));
    $('visits-finding').textContent=`По сравнению с выбором по прошлой неделе людей было меньше в ${s.naive.chosen_better} из ${n} дней, столько же в ${s.naive.tied}, больше в ${s.naive.chosen_worse}. Если всегда приходить в ${clockFromStep(r.start*4)}, средний пик составит ${num(s.early.mean_peak)} чел.`;
    $('visits-table').replaceChildren(...Object.entries(names).filter(([k])=>!(m==='seasonal_naive'&&k==='naive'||m==='weekly_profile'&&k==='profile')).map(([k,name])=>
      el('tr',{class:k==='chosen'?'selected':''},...cells(name,num(s[k].mean_peak),num(s[k].mean_excess),s[k].optimal))));
    $('visits-days').replaceChildren(...r.days.map(d=>el('tr',{},...cells(isoDay(d.date),
      ...['chosen','naive','oracle'].flatMap(k=>[startOf(d.values[k]),num(d.values[k].peak,1)])))));
    $('visits-note').textContent=`Начало с шагом 15 минут. Выбираем наименьший максимум ${r.cautious?'верхней границы, при равенстве — самого прогноза':'прогноза'}, затем самое раннее время. При сравнении используем опубликованные прогнозы с округлением до 0,001. При отсутствии хотя бы одного измерения в заданных часах день пропускаем для всех методов.`;
    $('visits-result').hidden=false;
    $('visits-csv').disabled=false;
    $('visits-csv').onclick=()=>csv([['Дата','От','До','Длительность, мин','Критерий','Способ','Автовыбор дня','Приход','Фактический пик','Сверх минимума','Источник'],
      ...r.days.flatMap(d=>Object.entries(names).map(([k,name])=>[d.date,r.start,r.end,r.minutes,r.cautious?'Верхняя граница':'Точечный прогноз',name,G.titles[d.auto],startOf(d.values[k]),d.values[k].peak,d.values[k].excess,'Campus Gym, nsrose7224, ODbL']))],'campus-visits.csv');
  }catch(e){if(req===visitRequest)setMessage($('visits-msg'),e.message,'error');}
}

async function runCheck(){
  const button=$('check-run'),msg=$('check-result');
  const params=new URLSearchParams({period:$('check-period').value,refit:$('check-mode').value});
  button.disabled=$('check-period').disabled=$('check-mode').disabled=true;
  setMessage(msg,'Выполняется локальный расчёт. Можно остаться на этой странице.');
  try{
    const r=await api('/api/admin/experiment/check?'+params,{method:'POST'});
    const intro=r.refit?'Модель обучена заново.':'Проверен сохранённый снимок модели.';
    const verdict=r.match?'Отчёт воспроизведён с учётом округления.':'Есть расхождение. Сравните версии ПО с отчётом.';
    setMessage(msg,`${intro} ${weekLabel(r)}, MAE ${num(r.mae,3)}, RMSE ${num(r.rmse,3)}, покрытие ${pct(r.coverage,1)}, пар ${num(r.pairs,0)}, ${num(r.seconds,1)} с. ${verdict}`,r.match?'ok':'warn');
  }catch(e){setMessage(msg,e.message,'error');}
  finally{button.disabled=$('check-period').disabled=$('check-mode').disabled=false;}
}
if($('check-run'))$('check-run').onclick=runCheck;
for(const id of ['office-room','office-model','office-scope'])$(id).onchange=renderOffices;
for(const id of ['visits-minutes','visits-hours','visits-criterion'])$(id).onchange=renderVisits;
