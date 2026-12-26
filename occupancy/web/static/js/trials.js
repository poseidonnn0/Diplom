'use strict';
let config, test, timer, busy=false, current=0, sequence=0, nextFrame=0;
let layoutData=null;
const bases={reception_time:'Время получения кадра, возможна задержка эфира',publication_time:'Время публикации поставщиком',operator_time:'Время обновления у источника',processing_time:'Время обработки на компьютере'};
const stateLabels={off:'Сбор выключен',starting:'Подключаемся',running:'Идёт тест',retry:'Повторяем запрос',stopping:'Останавливаем',finished:'Тест завершён',error:'Тест прерван'};
const tagNames={stream:'Видеопоток в помещении',clip:'Видеозапись',snapshot:'Уличная камера',counter:'Счётчик в помещении',configured:'Свой источник'};
const human=s=>s%60?`${s} с`:`${s/60} мин`;
const hhmmss=stamp=>new Date(stamp*1000).toLocaleTimeString('ru-RU',{timeZone:TZ});
const findOption=code=>config.options.find(x=>x.code===code);
function configure(defaults=true) {
  const option=findOption($('provider').value);
  if(!option)return;
  const counter=option.kind==='counter';
  $('open-zones').hidden=counter;
  $('open-zones').href='/admin#'+option.code;
  $('type').textContent=tagNames[option.kind];
  $('purpose').textContent=counter?
    (option.code==='bordeaux'?'Данные бассейнов Бордо. Один ответ содержит несколько независимых зон.':'Медиатека Орлеана. Оператор указывает время публикации, точная минута замера неизвестна.'):
    option.kind==='stream'?'Публичная трансляция спортивного зала Michigan Tech. Получаем один кадр за запрос, затем закрываем поток. Время приёма может отличаться от времени съёмки.':
    option.kind==='snapshot'?'Открытая камера NPS. Получаем обновляемый кадр для проверки связи и детектора. Это уличная площадка.':
    option.kind==='configured'?'Источник, который указан в OCC_VIDEO_URL. Включайте только с разрешения владельца камеры.':
    option.code==='sample'?'Пример с улицы из проекта. Работает без сети и камеры. Запись воспроизводится один раз.':
    'Открытый тестовый ролик Intel. Будет прочитан по HTTPS из GitHub без сохранения видео.';
  const source=$('provider-link');
  source.textContent=option.by;
  if(option.page)source.href=option.page;else source.removeAttribute('href');
  const periods=Array.from(new Set([option.seconds,5,10,15,30,60,120,300,600,900])).filter(s=>s>=option.seconds);
  options($('interval'),periods.map(v=>[v,human(v)]),option.seconds);
  if(defaults)$('minutes').value=String(counter?option.seconds===900?30:15:['snapshot','stream'].includes(option.kind)?5:1);
  hint();
}
function hint(){
  const period=+$('interval').value;
  const n=Math.ceil(+$('minutes').value*60/period);
  const clip=findOption($('provider').value)?.kind==='clip';
  $('rate').textContent=`Запросов за сеанс — до ${n}. Первый сразу, затем с интервалом ${human(period)}. `+
    (clip?'В конце ролика тест завершится раньше.':'При повторе времени источника нового замера не будет.');
}
function workMode(){
  const s=config.source;
  const active=!!s.mode&&s.mode!=='off'&&s.state!=='stopped';
  const name=WORK==='demo'?'Имитация посещаемости':WORK==='sample'?'Тестовый ролик из проекта':'Рабочий источник из .env';
  const storage=config.temporary?'Всё в памяти до закрытия приложения.':config.recording?
    'Для рабочего источника включена запись минутных чисел в локальную базу.':'Сохранение показаний на диск отключено.';
  $('work-mode').textContent=name+', '+(active?'показ включён':'показ остановлен')+'. '+storage+
    ' Краткие тесты выше не меняют данные обзора.';
  $('main-stop').hidden=!active;
  $('main-run').hidden=active;
  $('main-run').textContent=WORK==='local'?'Подключить источник из .env':'Запустить показ';
  if($('opens')){
    options($('opens'),Array.from({length:24},(_,i)=>[i,pad(i)+':00']),config.hours.start);
    options($('closes'),Array.from({length:24},(_,i)=>[i+1,pad(i+1)+':00']),config.hours.end);
  }
}
async function switchMain(active){
  if(busy)return;
  busy=true;
  try{
    const mode=active?(WORK==='demo'?'demo':'video'):'off';
    const body={mode};
    if(WORK==='sample')body.url='data/samples/test_video.mp4';
    await api('/api/admin/source',{method:'PUT',body});
    config=await api('/api/admin/status');workMode();
    toast(active?'Показ включён':'Источник обзора остановлен');
  }catch(e){toast(e.message);}finally{busy=false;}
}
const reasons={stopped:'Остановлен вручную',timeout:'Время вышло',end_of_clip:'Конец ролика',unavailable:'Источник недоступен'};
const formatStamp=iso=>new Date(iso).toLocaleString('ru-RU',{timeZone:TZ});
const statLine=s=>`Замеров — ${s.n}, среднее — ${num(s.mean,2)} чел., минимум — ${s.min}, максимум — ${s.max}.`+
  (s.flagged?` Требуют проверки — ${s.flagged}.`:'');
function totals(r){
  return `Запросов с новыми данными — ${r.with_new_data} из ${r.attempts}. Без обновлений — ${r.without_new_data}. Ошибок — ${r.failed}.`+
    (r.interrupted?` Прервано — ${r.interrupted}.`:'')+
    (r.skipped_readings?` Пропущено повторных или старых замеров — ${r.skipped_readings}.`:'');
}
function outcome(r){
  if(!r.readings)return 'Новых замеров нет. Отсутствие данных не означает, что людей было ноль.';
  const flagged=r.statistics.reduce((a,s)=>a+s.flagged,0);
  const verdict=flagged?'У части показаний есть предупреждения. Сверьте их с оператором.':
    r.layout&&r.statistics.every(s=>s.max===0)?'Детектор никого не нашёл в зонах. Проверьте кадр и порог, прежде чем считать помещение пустым.':
    r.with_new_data===1?'Получен один срез. Для проверки обновления нужен ещё один запрос.':
    'Получено несколько срезов. Для оценки ошибки нужны независимые ручные замеры.';
  return verdict+(r.readings>r.rows_in_buffer?` Итог за весь тест учитывает ${r.readings} замеров. На графике и в CSV остались последние ${r.rows_in_buffer}.`:'');
}
function showReport(){
  const r=test.report;
  $('test-report').hidden=!r;
  if(!r){
    for(const id of ['report-result','report-summary','report-detail','series-stats','test-time','series-title'])$(id).textContent='';
    return;
  }
  $('signal-export').hidden=$('series-export').hidden=!r.readings;
  $('report-title').textContent=r.ended_utc?'Итог теста':'С начала теста';
  $('report-result').textContent=reasons[r.end_reason]||'Промежуточный итог';
  $('report-summary').textContent=totals(r);
  $('report-detail').textContent=outcome(r);
}
$('report-export').onclick=()=>{
  const r=test?.report;
  if(!r)return;
  const lines=['Простор. Проверка источника',r.title+', '+tagNames[r.kind],r.attribution,r.page||'',
    '',formatStamp(r.started_utc)+' — '+(r.ended_utc?formatStamp(r.ended_utc):formatStamp(Date.now()))+', '+TZ,
    reasons[r.end_reason]||'Промежуточный итог. Тест ещё идёт.',
    `Задано минут — ${r.minutes_requested}. Интервал между запросами — ${r.interval_seconds} с.`,
    totals(r),`Всего замеров по зонам — ${r.readings}. В буфере — ${r.rows_in_buffer}.`];
  if(r.layout){
    const l=r.layout;
    lines.push('',`YOLO, порог ${num(l.threshold,2)}, привязка по ${l.anchor==='center'?'центру':'нижней середине'} рамки.`,
      'Зоны по порядку приоритета. Координаты углов даны в долях ширины и высоты от левого верхнего угла.');
    for(const z of l.zones)lines.push(`${z.name}   (${num(z.x1,4)} / ${num(z.y1,4)}) — (${num(z.x2,4)} / ${num(z.y2,4)})`);
  }
  for(const s of r.statistics){
    lines.push('',s.zone,statLine(s),bases[s.time_basis],formatStamp(s.first_utc)+' — '+formatStamp(s.last_utc));
  }
  lines.push('',outcome(r),'Среднее рассчитано по замерам без взвешивания по времени. Неполученные значения исключены.',
    'Короткая проверка показывает поступление данных. Для оценки прогноза нужны отдельные недели наблюдений.');
  download('\ufeff'+lines.join('\r\n'),'test-'+test.code+'-summary.txt','text/plain;charset=utf-8');
};
$('signal-export').onclick=()=>{
  const r=test?.report,s=test?.series[current];
  if(!r||!s)return;
  savePlot('signal',r.title+', '+s.label,
    `${formatStamp(r.started_utc)}, ${TZ}, ${bases[s.time_basis]}, замеров на графике — ${s.values.length}`,
    'test-'+test.code+'.png');
};
function showSignals(){
  if(!test.series.length){
    Chart.getChart('signal')?.destroy();
    $('series-list').replaceChildren();
    return;
  }
  current=Math.min(current,test.series.length-1);
  $('series-list').replaceChildren(...test.series.map((s,i)=>{
    const [stamp,value,quality]=s.values.at(-1);
    const choose=el('button',{'aria-pressed':String(i===current),text:s.label,onclick:()=>{current=i;showSignals();}});
    return el('tr',{class:i===current?'current':''},el('td',{},choose),el('td',{text:value+(quality==='ok'?'':' *')}),
      el('td',{text:s.values.length}),el('td',{text:hhmmss(stamp)}));
  }));
  const s=test.series[current], flags=s.values.some(v=>v[2]!=='ok');
  $('series-title').textContent=s.label;
  const stat=test.report?.statistics.find(item=>item.zone===s.label);
  $('series-stats').textContent=stat?statLine(stat):'';
  const dots=s.values.length>80?1.4:3.2;
  makePlot('signal',s.values.map(r=>hhmmss(r[0])),[line('Людей',s.values.map(r=>r[1]),accent,
    {tension:0,cubicInterpolationMode:'default',pointRadius:dots,showLine:s.values.length>1})],{max:Math.max(3,...s.values.map(r=>r[1]))});
  $('test-time').textContent=`${bases[s.time_basis]}. Часовой пояс ${TZ}. `+
    (flags?'* Источник прислал несогласованное значение. Сверьте с оператором.':'Показаны последовательные измерения. Паузы между ними могут различаться.');
}
function monitor(data){
  $('monitor').hidden=!data;
  if(!data){
    $('monitor-img').removeAttribute('src');$('mon-boxes').replaceChildren();return;
  }
  $('monitor-img').src=data.image;
  $('monitor').style.aspectRatio=data.width+'/'+data.height;
  const overlay=$('mon-boxes');
  overlay.replaceChildren();
  const zones=layoutData?.zones||[];
  for(const z of zones){
    const rect=el('div',{class:'region',style:`--hue:${z.color};left:${z.x1*100}%;top:${z.y1*100}%;width:${(z.x2-z.x1)*100}%;height:${(z.y2-z.y1)*100}%;pointer-events:none`},
      el('span',{class:'tag',text:z.name}));
    overlay.append(rect);
  }
  for(const p of data.points||[]){
    const z=zones.find(z=>p.x>=z.x1&&p.x<=z.x2&&p.y>=z.y1&&p.y<=z.y2);
    overlay.append(el('i',{class:'person-dot',style:`--hue:${z?.color||'#65719a'};left:${p.x*100}%;top:${p.y*100}%`}));
  }
}
function render(value){
  const previous=test;
  test=value;
  const option=findOption(test.code);
  const running=test.running;
  $('status').textContent=stateLabels[test.state]||test.state;
  $('status').className='pill '+(test.error?'warn':running?'ok':'neutral');
  for(const key of ['provider','minutes','interval'])$(key).disabled=running||busy;
  $('start-test').hidden=running;$('start-test').disabled=busy;
  $('stop-test').hidden=!running;$('stop-test').disabled=busy||test.state==='stopping';
  $('clear-test').disabled=running||busy||!test.code;
  $('test-heading').textContent=option?.title||'Результаты сеанса';
  $('test-sub').textContent=test.started?`Начало ${hhmmss(test.started)}, ${tagNames[option?.kind]||'Тест'}, в памяти`:'Данные на диск не записываются';
  $('test-kpis').replaceChildren(
    metric('Замеров',test.rows,`лимит ${test.limit}`,null,true),
    metric('Запросов',test.attempts,'с начала теста'),
    metric('Осталось',running?`${pad(Math.floor(test.remaining/60))}:${pad(test.remaining%60)}`:'—','минуты и секунды'));
  $('timer').hidden=!running;
  $('timer').firstElementChild.style.width=100*Math.min(1,Math.max(0,1-test.remaining/(test.minutes*60)))+'%';
  setMessage($('test-warning'),test.error||'','warn');
  $('idle').hidden=!!test.rows;$('trial-data').hidden=!test.rows;
  $('empty-title').textContent=running?'Ожидаем показания':test.code?'Новых замеров нет':'Тест выключен';
  $('empty-prompt').textContent=running?'Для первого кадра могут понадобиться несколько секунд.':test.code?
    'Проверьте источник или запустите тест на локальном ролике.':
    'Выберите источник и нажмите «Запустить тест». Здесь появятся время последнего замера и числа по зонам.';
  showReport();
  if(value.frame||!running||['stopping','retry'].includes(value.state))monitor(value.frame);
  if(!previous||!value.rows||previous.report?.readings!==value.report?.readings||previous.code!==value.code)showSignals();
}
async function update(action='poll'){
  if(busy&&action==='poll')return;
  const seq=++sequence;
  clearTimeout(timer);
  if(action!=='poll'){
    busy=true;
    for(const id of ['start-test','stop-test','clear-test'])$(id).disabled=true;
    setMessage($('trial-error'),'');
  }
  let wait=1250;
  try{
    const url='/api/admin/trials';
    let data;
    if(action==='run'){
      const code=$('provider').value;
      current=0;nextFrame=0;
      layoutData=findOption(code).kind==='counter'?null:await api('/api/admin/layout/'+code);
      data=await api(url,{method:'POST',body:{code,minutes:+$('minutes').value,seconds:+$('interval').value}});
    }else if(action==='clear'){
      data=await api(url,{method:'DELETE'});current=0;layoutData=null;toast('Замеры сеанса очищены');
    }else if(action==='stop')data=await api(url+'/stop',{method:'POST'});
    else{
      const frame=Date.now()>=nextFrame&&findOption(test?.code)?.kind!=='counter'&&!document.hidden;
      data=await api(url+(frame?'?frame=true':''));
      if(data.frame)nextFrame=Date.now()+Math.min(data.seconds*1000,5000);
    }
    if(seq!==sequence)return;
    busy=false;render(data);
    setMessage($('trial-error'),'');
    if(!data.running)return;
  }catch(e){
    if(seq!==sequence)return;
    busy=false;
    setMessage($('trial-error'),e.message,'error');
    if(test)render(test);
    if(!test?.running)return;
    wait=4000;
  }
  timer=setTimeout(()=>update(),wait);
}
$('series-export').onclick=()=>{
  const option=findOption(test.code);
  csv([['Источник','Зона','Тип','Время UTC','Людей','Метод','Тип времени','Качество','Ссылка','Атрибуция'],
    ...test.series.flatMap(s=>s.values.map(([t,v,q])=>[option.title,s.label,s.kind,new Date(t*1000).toISOString(),v,s.method,bases[s.time_basis],q,option.page,option.by]))],
    'test-'+test.code+'.csv');
};
$('provider').onchange=()=>configure();
$('minutes').onchange=hint;$('interval').onchange=hint;
$('start-test').onclick=()=>update('run');
$('stop-test').onclick=()=>update('stop');
$('clear-test').onclick=()=>update('clear');
$('main-stop').onclick=()=>switchMain(false);
$('main-run').onclick=()=>switchMain(true);
if($('save-hours'))$('save-hours').onclick=async()=>{
  try{await api('/api/admin/hours',{method:'PUT',body:{start:+$('opens').value,end:+$('closes').value}});toast('Время работы изменено');}
  catch(e){toast(e.message);}
};
async function start(){
  try{
    config=await api('/api/admin/status');
    const t=config.test;
    const hash=location.hash.slice(1);
    const initial=t.running?t.code:findOption(hash)?hash:t.code||'sample';
    options($('provider'),config.options.map(x=>[x.code,x.title]),initial);
    configure();workMode();
    if(t.running){
      $('minutes').value=String(t.minutes);$('interval').value=String(t.seconds);
      if(findOption(t.code).kind!=='counter')layoutData=await api('/api/admin/layout/'+t.code);
      hint();
    }
    render(t);
    if(t.running)update();
  }catch(e){setMessage($('trial-error'),e.message,'error');}
}
start();
