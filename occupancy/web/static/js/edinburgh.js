'use strict';
(() => {
  const $=id=>document.getElementById('ed-'+id),root=document.querySelector('#office-study');
  const ink='#1c2946',muted='#536481',violet='#5144c5',green='#008477',orange='#b1571d';
  const fmt=(v,k=3)=>v==null?'—':v.toLocaleString('ru-RU',{minimumFractionDigits:k,maximumFractionDigits:k});
  const pc=v=>v==null?'—':fmt(v*100,1)+' %';
  const time=slot=>String(Math.floor(slot/4)).padStart(2,'0')+':'+String((slot%4)*15).padStart(2,'0');
  const interval=(slot,n=1)=>time(slot)+'–'+time(slot+n);
  const date=day=>source.days[day-1].date.split('-').reverse().join('.');
  const put=(id,t)=>{$(id).textContent=t;};
  const hrs={1:'15 минут',4:'1 час',12:'3 часа',16:'4 часа',96:'24 часа'};
  const methods={adaptive:'Адаптивная модель',last:'Последний замер',average:'Среднее за обучение',weekly_profile:'Типовой профиль',seasonal_naive:'Сезонное правило'};
  let source,report,issued,points,comparison,plot,step=2,day=11,horizon=4,threshold,ready,compare='average';
  let display,selectedTime;
  const choose=(id,list,val)=>{
    $(id).replaceChildren(...list.map(([a,b])=>new Option(b,String(a))));
    $(id).value=String(val);
  };
  const ctrl=()=>source.days.filter(d=>d.day>=10);
  const history=d=>d.slots.map(([slot,n,total,sample,nums])=>({
    slot,n,truth:total==null?null:total/n,sample:sample==null?null:sample/source.offsets.length,
    y:nums[report.default]/source.offsets.length,detected:nums[threshold]/source.offsets.length
  }));
  const summary=(name,t,lead,verdict,limit,how)=>{
    put('title',name);put('lead',lead);put('table-name',t);
    put('result',verdict);put('limit',limit);put('how',how);
  };
  function grid(id,rows,highlight=-1){
    const table=document.createElement('table');
    for(const [i,row] of rows.entries()){
      const tr=table.insertRow();
      if(i===highlight)tr.className='ed-active';
      for(const cell of row){
        const item=document.createElement(i?'td':'th');
        item.textContent=typeof cell==='number'?fmt(cell,Number.isInteger(cell)?0:3):cell??'—';
        tr.append(item);
      }
    }
    $(id).replaceChildren(table);
  }
  function save(data,name,type){
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([data],{type}));a.download=name;
    document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),2500);
  }
  function csv(rows,name){
    const quote=v=>'"'+(typeof v==='number'?String(v).replace('.',','):String(v??'').replaceAll('"','""'))+'"';
    const values=rows.map((r,i)=>[...r,...(i?['University of Edinburgh',source.source,source.license]:['Источник','Архив','Лицензия'])]);
    save('\ufeff'+values.map(r=>r.map(quote).join(';')).join('\r\n'),'office-'+name+'.csv','text/csv;charset=utf-8');
  }
  function draw(title,series,selected,band=null){
    const names=points.slice(1).map(row=>row[0]);
    const max=Math.max(2,Math.ceil(Math.max(...series.flatMap(r=>r.values),...(band?.high||[]))*2)/2);
    const X=i=>57+i*921/Math.max(1,names.length-1),Y=n=>296-193*n/max;
    let out='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1030 368" width="1030" height="368" font-family="Segoe UI, Arial, sans-serif" role="img" aria-label="График проверки офиса"><rect width="1030" height="368" fill="white"/>';
    const text=(x,y,t,size=16,c=ink,weight=400,align='start')=>{
      out+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" text-anchor="'+align+'" font-weight="'+weight+'" fill="'+c+'">'+String(t).replaceAll('&','&amp;').replaceAll('<','&lt;')+'</text>';
    };
    const path=(p,c,w=1.25,fill='none')=>{out+='<path d="'+p+'" fill="'+fill+'" stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round"/>';};
    text(15,27,title,22,ink,700);
    text(1009,26,'Офис 1, Эдинбург',16,muted,500,'end');
    let x=17;
    for(const item of series.concat(band?[{name:'Диапазон, цель 80 %',color:'#d5d2ff'}]:[])){
      path('M'+x+' 61h26',item.color,6); text(x+36,66,item.name,17);
      x+=item.name.length*9.5+75;
    }
    for(let i=0;i<=4;i++){
      const v=max*i/4;
      path('M57 '+Y(v)+'H978','#e2e6f1');
      text(46,Y(v)+5,fmt(v,Number.isInteger(v)?0:2),15,muted,400,'end');
    }
    const stride=Math.max(1,Math.ceil(names.length/10));
    for(let i=0;i<names.length;i++)if((i%stride===0&&i<=names.length-1-Math.max(1,stride-1))||i===names.length-1)
      text(X(i),321,names[i],16,muted,400,'middle');
    if(band){
      const hi=band.high.map((v,i)=>[X(i),Y(v)]).filter((_,i)=>band.high[i]!=null);
      const lo=band.low.map((v,i)=>[X(i),Y(v)]).filter((_,i)=>band.low[i]!=null);
      if(hi.length)path('M'+hi.concat(lo.reverse()).map(z=>z.join(',')).join('L')+'Z','none',0,'#e7e5ff');
    }
    for(const row of series){
      let s='',pen=false;
      row.values.forEach((v,i)=>{
        if(v==null){pen=false;return;}
        s+=(pen?'L':'M')+X(i)+','+Y(v);pen=true;
        out+='<circle cx="'+X(i)+'" cy="'+Y(v)+'" r="3" fill="'+row.color+'"/>';
      });
      if(s)path(s,row.color,2.7);
    }
    text(15,355,(step===3?'Пик за час':'Среднее за 15 мин')+', чел. Время местное, Europe/London',15,muted);
    text(1012,355,'University of Edinburgh / CC BY-NC-SA 3.0',15,muted,400,'end');
    $('figure').innerHTML=out+'<path id="ed-marker" d="M0 90V296" stroke="#625b9c" stroke-dasharray="5 4" stroke-width="1.5"/></svg>';
    $('point').max=String(names.length-1);
    const svg=$('figure').firstElementChild;
    plot=i=>{
      const k=Math.max(0,Math.min(names.length-1,i));
      $('point').value=String(k);$('marker').setAttribute('transform','translate('+X(k)+',0)');
      showPoint(k);
      display?.update();
      $('point').setAttribute('aria-valuetext',$('at').textContent+' '+$('values').textContent);
    };
    svg.onclick=e=>{
      const box=svg.getBoundingClientRect();
      plot(Math.round(((e.clientX-box.left)*1030/box.width-57)*(names.length-1)/921));
    };
    if(selectedTime!=null&&names.includes(selectedTime))selected=names.indexOf(selectedTime);
    selectedTime=null;
    plot(selected);
    const track=$('figure');
    track.scrollLeft=Math.max(0,svg.getBoundingClientRect().width*X(selected)/1030-track.clientWidth/2);
  }
  function showPoint(k){
    const p=points[k+1];
    if(step===3){
      put('at','Визит '+interval(48+k,4));
      put('values','Фактический пик '+fmt(p[1],2)+' / прогноз '+fmt(p[2],2)+' / верхняя граница '+fmt(p[3],2)+' чел.');
      const v=issued.visits.find(r=>r.day===day);
      put('meaning',(k===v.choice?'Это выбор системы. ':'Система выбрала '+interval(48+v.choice,4)+'. ')+
        'Минимальный пик по факту '+fmt(v.best,2)+' чел. Разница с минимумом '+fmt(p[1]-v.best,2)+' чел.');
    }else{
      put('at',date(day)+'  '+interval(p[5]));
      put('values','По разметке '+fmt(p[1],2)+' / '+(step===2?'прогноз ':step===0?'детектор ':'счётчик ')+fmt(p[2],2)+' чел.');
      put('meaning',step===2?(p[2]==null?'Этот интервал не входит в проверку. Для выпуска нужен замер из того же контрольного периода.':
        'Прогноз выпущен в '+p[6]+'. Ошибка '+fmt(Math.abs(p[1]-p[2]),2)+' чел.'+
        (p[7]==null?'':' '+methods[compare]+' даёт '+fmt(p[7],2)+' чел. Ошибка '+fmt(Math.abs(p[1]-p[7]),2)+' чел.')+
        (p[3]==null?'':' Диапазон '+fmt(p[3],2)+'–'+fmt(p[4],2)+' чел. '+(p[1]>=p[3]&&p[1]<=p[4]?'Факт внутри диапазона.':'Факт вне диапазона.'))):
        'По пяти выбранным разметкам в среднем '+fmt(p[3],2)+' чел. Эталон интервала рассчитан по '+p[4]+' кадрам.');
    }
  }
  function measurement(){
    const frame=step===0,sel=frame?threshold:report.default;
    const m=report.frames.control[sel],r=report.measurement;
    const data=history(source.days[day-1]);
    if(frame){
      const train=report.frames.train[report.chosen];
      summary('Подсчёт по выбранным кадрам','Пороги на одних и тех же кадрах',
        'На графике по пять кадров за 15 минут. Выбранный порог меняет только этот экран.',
        'При пороге '+fmt(m.threshold,2)+' число людей совпало с разметкой на '+Math.round(m.exact*m.n)+' из '+m.n+' контрольных кадров. Порог по обучению '+fmt(train.threshold,2)+'.',
        'Совпадение количества людей не проверяет координаты рамок. Среди кадров встречаются пустые. Показатель описывает только совпадение числа людей.',
        'По дням обучения сравнили 14 порогов. Порог с минимальной ошибкой совпал со штатным. Веса YOLOv8n оставили без изменений.');
      comparison=[['Порог','MAE обучения','MAE контроля','Совпадений, %'],...report.frames.control.map((c,i)=>[c.threshold,report.frames.train[i].mae,c.mae,c.exact*100])];
      grid('table',comparison,sel+1);
      put('table-note','MAE измерена в людях на кадр. Выбор порога делался по 585 ранним кадрам. Таблица охватывает все три контрольных дня.');
    }else{
      summary('От пяти кадров к четверти часа','Ошибка среднего за 15 минут',
        'Для контроля доступны 84 интервала, в них '+fmt(report.slots.control_labels,0)+' размеченных кадров.',
        'При замене детекций на разметку тех же пяти кадров MAE снижается с '+fmt(r.default.mae)+' до '+fmt(r.sample.mae)+' чел. Остаточная ошибка связана с редкой выборкой.',
        'Эти ошибки нельзя складывать. Краткие перемещения между снимками могут остаться незамеченными.',
        'Для эталона берётся среднее число людей по всей доступной разметке интервала. Поведение и личность людей не анализируются.');
      comparison=[['Пять кадров','Интервалов','MAE','RMSE','Смещение'],...['default','sample'].map((key,i)=>[i?'Разметка':'YOLOv8n',r[key].n,r[key].mae,r[key].rmse,r[key].bias])];
      grid('table',comparison,1);
      put('table-note','Все ошибки выражены в людях. Отрицательное смещение означает систематический недосчёт.');
    }
    const key=frame?'detected':'y';
    points=[['Начало','Эталон за 15 мин','Среднее YOLO при '+fmt(report.frames.control[sel].threshold,2),'Разметка пяти кадров','Кадров эталона','Номер интервала с 00:00'],
      ...data.map(x=>[time(x.slot),x.truth,x[key],x.sample,x.n,x.slot])];
    const error=data.map(x=>Math.abs(x[key]-x.truth));
    draw(date(day)+' / Проверка подсчёта при пороге '+fmt(m.threshold,2),[
      {name:'Вся разметка',values:data.map(x=>x.truth),color:green},
      {name:'Пять разметок',values:data.map(x=>x.sample),color:orange},
      {name:'YOLO по пяти кадрам',values:data.map(x=>x[key]),color:violet}
    ],error.indexOf(Math.max(...error)));
  }
  function forecast(){
    const data=history(source.days[day-1]),score=issued.models.adaptive[horizon],q=score.radius;
    const v=report.channels.sample.models.adaptive[horizon],full=report.channels.truth.models.adaptive[horizon];
    const numerical=Object.keys(methods).map(key=>[key,issued.models[key][horizon]]);
    numerical.sort((a,b)=>a[1].mae-b[1].mae);
    const best=numerical[0];
    summary('Прогноз и фактическое число людей','Прогноз на '+hrs[horizon],
      'На оси указано начало интервала. Срок отсчитываем от выпуска до конца интервала.',
      'MAE адаптивной модели '+fmt(score.mae)+' чел. На этих датах меньше всего ошибается вариант «'+methods[best[0]]+'» с MAE '+fmt(best[1].mae)+' чел.',
      'С разметкой тех же пяти кадров на входе MAE равна '+fmt(v.mae)+', со всей предыдущей разметкой — '+fmt(full.mae)+' чел. Замена подсчётов разметкой не гарантирует улучшения.',
      'Прогноз использует историю из кадров до выпуска. Для настройки диапазона использовано '+score.calibration_n+' пар. На контроле внутри оказалось '+Math.round(score.coverage*score.n)+' из '+score.n+' фактических значений ('+pc(score.coverage)+') при цели 80 %.');
    comparison=[['Метод','MAE','RMSE','Смещение','Покрытие, %'],...numerical.map(([key,z])=>[methods[key],z.mae,z.rmse,z.bias,z.coverage==null?null:z.coverage*100])];
    grid('table',comparison,numerical.findIndex(x=>x[0]==='adaptive')+1);
    put('table-note','Всего пар за контрольный период — '+score.n+'. Ошибки выражены в людях. Для адаптивной модели средняя ширина диапазона '+fmt(score.width)+' чел. Полоса на графике относится только к ней.');
    const vals=new Map(score.points.filter(p=>p[0]===day).map(p=>[p[1],p[2]]));
    const baseline=compare==='off'?null:issued.models[compare][horizon];
    const ref=new Map((baseline?.points??[]).filter(p=>p[0]===day).map(p=>[p[1],p[2]]));
    points=[['Начало','Эталон','Адаптивная модель','Низ','Верх','Номер интервала с 00:00','Время выпуска',...(baseline?[methods[compare]]:[])],...data.map(z=>{
      const y=vals.get(z.slot)??null,prev=z.slot-horizon+1;
      const issue=prev<0?date(day-1)+' '+time(prev+96):time(prev);
      return [time(z.slot),z.truth,y,y==null||q==null?null:Math.max(0,y-q),y==null||q==null?null:y+q,z.slot,y==null?'':issue,...(baseline?[ref.get(z.slot)??null]:[])];
    })];
    const pv=points.slice(1),errors=pv.map(x=>x[2]==null?-1:Math.abs(x[1]-x[2]));
    const paired=pv.filter(r=>r[2]!=null);
    const mae=k=>paired.reduce((s,r)=>s+Math.abs(r[1]-r[k]),0)/paired.length;
    put('daily',date(day)+'. Проверено пар — '+paired.length+'. MAE за день, чел.  Адаптивная модель '+fmt(mae(2))+
      (baseline?' / '+methods[compare].toLowerCase()+' '+fmt(mae(7)):'')+'.');
    draw(date(day)+' / Прогноз на '+hrs[horizon],[
      {name:'По разметке',color:green,values:pv.map(x=>x[1])},
      {name:'Адаптивная модель',color:violet,values:pv.map(x=>x[2])},
      ...(baseline?[{name:methods[compare],color:orange,values:pv.map(x=>x[7])}]:[])
    ],errors.indexOf(Math.max(...errors)),{low:pv.map(x=>x[3]),high:pv.map(x=>x[4])});
  }
  function visits(){
    const list=issued.visits,chosen=list.find(r=>r.day===day);
    const avg=k=>list.reduce((a,d)=>a+d[k],0)/list.length;
    summary('В какой час прийти','Фактический пик за выбранный час',
      'Решение принято в 12:00. Проверьте любой из 13 вариантов начала часового визита.',
      'У рекомендации средний пик '+fmt(avg('actual'))+' чел. При приходе всегда в 12:00 получилось '+fmt(avg('first'))+', всегда в 15:00 — '+fmt(avg('last'))+' чел.',
      'Три дня не позволяют доказать преимущество. Загрузка не равна гарантии места. Вместимость офиса неизвестна.',
      'Выбираем час с наименьшим максимумом верхней границы. После выбора сверяем максимальное из четырёх фактических средних за 15 минут.');
    comparison=[['Дата','Выбор','Пик','В 12:00','В 15:00','Минимум'],...list.map(v=>[date(v.day).slice(0,5),time(48+v.choice),v.actual,v.first,v.last,v.best])];
    grid('table',comparison,list.findIndex(d=>d.day===day)+1);
    put('table-note','Все пики указаны в людях. Минимум доступен только с учётом будущих фактов. В выбранный день самый ранний оптимальный час по факту '+interval(48+chosen.oracle,4)+'.');
    const peak=(a,k)=>Math.max(...a.slice(k,k+4));
    points=[['Начало визита','Фактический пик','Прогноз пика','Максимум верхней границы','Выбор системы'],
      ...chosen.peaks.map((v,k)=>[time(k+48),v,peak(chosen.expected,k),peak(chosen.upper,k),k===chosen.choice?'Да':''])];
    draw(date(day)+' / Пик загрузки в зависимости от начала визита',[
      {name:'Фактический пик',color:green,values:chosen.peaks},
      {name:'Прогноз пика',color:violet,values:points.slice(1).map(a=>a[2])},
      {name:'Верхняя граница',color:orange,values:points.slice(1).map(a=>a[3])}
    ],chosen.choice);
  }
  const role=d=>d.skip?'Исключён':d.day<=7?'Обучение':d.day<=9?'Калибровка':'Контроль';
  const key=()=>['frames','slots','forecast','visit'][step];
  const scope=()=>step===0?'Порог '+fmt(source.thresholds[threshold],2):
    step===1?'Шаг 15 минут':step===2?'Горизонт '+hrs[horizon]:'Визит на час';
  const slug=()=>key()+'-'+source.days[day-1].date+(step===2?'-'+(horizon*15)+'min-'+compare:step===0?'-'+source.thresholds[threshold]:'');
  function render(keepTime=false){
    selectedTime=keepTime&&points?points[Number($('point').value)+1][0]:null;
    const days=ctrl().filter(d=>step!==2||issued.models.adaptive[horizon].points.some(p=>p[0]===d.day));
    if(!days.some(d=>d.day===day))day=days[0].day;
    choose('day',days.map(d=>[d.day,date(d.day)]),day);
    $('daily').hidden=step!==2;
    $('compare-wrap').hidden=step!==2;
    $('horizon-wrap').hidden=step!==2;
    $('threshold-wrap').hidden=step!==0;
    const frame=report.frames.control[threshold],score=issued.models.adaptive[horizon];
    const avg=issued.visits.reduce((a,v)=>a+v.actual,0)/issued.visits.length;
    const cards=[
      ['01  Подсчёт',pc(frame.exact),'Совпадений при пороге '+fmt(frame.threshold,2)],
      ['02  Интервал',fmt(report.measurement.default.mae),'Ошибка за 15 минут, чел.'],
      ['03  Прогноз',fmt(score.mae),'Ошибка прогноза на '+hrs[horizon]+', чел.'],
      ['04  Визит',fmt(avg),'Средний пик за визит, чел.']
    ];
    const steps=root.querySelector('.ed-steps');
    cards.forEach(([name,value,info],i)=>{
      let b=steps.children[i];
      if(!b){
        b=document.createElement('button');
        b.type='button';b.dataset.edStep=i;
        b.append(document.createTextNode(name),document.createElement('strong'),document.createElement('span'));
        b.onclick=()=>{step=i;render();};steps.append(b);
      }
      b.children[0].textContent=value;b.children[1].textContent=info;
      b.setAttribute('aria-pressed',String(i===step));
    });
    if(step===2)forecast();
    else if(step===3)visits();
    else measurement();
    $('table').scrollTop=0;
    if(step===0){
      const table=$('table'),line=table.querySelector('.ed-active');
      if(line)table.scrollTop=line.getBoundingClientRect().top-table.getBoundingClientRect().top-table.clientHeight/2;
    }
  }
  function graph(png){
    const node=$('figure').firstElementChild.cloneNode(true);
    node.querySelector('#ed-marker')?.remove();
    const meta=document.createElementNS(node.namespaceURI,'desc');
    meta.textContent=source.credit+' '+source.source+' '+source.license+' / Простор, обработка и анализ.';
    node.prepend(meta);
    const raw=new XMLSerializer().serializeToString(node),file='office-'+slug();
    if(!png){save(raw,file+'.svg','image/svg+xml');return;}
    const image=new Image(),url=URL.createObjectURL(new Blob([raw],{type:'image/svg+xml;charset=utf-8'}));
    image.onload=()=>{
      const canvas=document.createElement('canvas');canvas.width=2575;canvas.height=920;
      const ctx=canvas.getContext('2d');
      ctx.drawImage(image,0,0,canvas.width,canvas.height);
      URL.revokeObjectURL(url);
      canvas.toBlob(blob=>{
        if(blob)save(blob,file+'.png','image/png');
        else put('status','Не удалось записать PNG. Выберите SVG.');
      },'image/png');
    };
    image.onerror=()=>{URL.revokeObjectURL(url);put('status','Не удалось открыть график. Выберите SVG.');};
    image.src=url;
  }
  async function repeat(){
    $('repeat').disabled=true;
    put('status','Повторяю обучение и проверку на сохранённых числах. Загрузки видео нет.');
    try{
      const result=await api('/api/admin/experiment/office',{method:'POST'});
      put('status',(result.match?'Все расчёты совпали. ':'Есть расхождение с сохранённым отчётом. ')+
        'Пар для прогноза на час — '+result.pairs+'. MAE '+fmt(result.mae)+' чел., покрытие '+pc(result.coverage)+
        '. Время пересчёта '+fmt(result.seconds,1)+' с. Исходные результаты сохранены.');
    }catch(error){put('status','Не удалось повторить проверку. '+error.message);}
    finally{$('repeat').disabled=false;}
  }
  function bindScreen(data){
    if(!window.officeScreen)return;
    const params=new URLSearchParams(location.search);
    const selected=['frames','slots','forecast','visit'].indexOf(params.get('step'));
    if(selected>=0)step=selected;
    const d=ctrl().find(d=>d.date===params.get('day'));
    if(d)day=d.day;
    const h=Number(params.get('minutes'))/15;
    if(Object.hasOwn(hrs,h))horizon=h;
    const th=source.thresholds.indexOf(Number(params.get('threshold')));
    if(th>=0)threshold=th;
    const b=params.get('baseline');
    if(b==='off'||(b!=='adaptive'&&Object.hasOwn(methods,b)))compare=b;
    $('threshold').value=String(threshold);
    $('compare').value=compare;
    $('horizon').value=String(horizon);
    display=window.officeScreen({
      $,fmt,pc,time,interval,date,hrs,methods,save,data,slug,
      state:()=>({step,key:key(),day,threshold,horizon,compare,points,idx:Number($('point').value)}),
      select:i=>plot(i),go:i=>{step=i;render();},
      example:(kind,d,slot)=>{
        step=kind;day=d;threshold=report.default;horizon=4;compare='average';
        $('threshold').value=String(threshold);$('compare').value=compare;$('horizon').value=String(horizon);
        render();plot(points.slice(1).findIndex(p=>p[0]===time(slot)));
      }
    });
    return params;
  }
  function init(data){
    source=data.source;report=data.report;issued=report.channels.default;threshold=report.default;
    choose('threshold',source.thresholds.map((a,i)=>[i,fmt(a,2)]),threshold);
    choose('horizon',Object.entries(hrs),horizon);
    choose('compare',[...Object.entries(methods).filter(([k])=>k!=='adaptive'),['off','Без сравнения']],compare);
    $('compare').onchange=()=>{compare=$('compare').value;render(true);};
    $('threshold').onchange=()=>{threshold=+$('threshold').value;render(true);};
    $('horizon').onchange=()=>{horizon=+$('horizon').value;render();};
    $('day').onchange=()=>{day=+$('day').value;render();};
    $('point').oninput=()=>plot(+$('point').value);
    $('png').onclick=()=>graph(true);
    $('svg').onclick=()=>graph(false);
    $('csv').onclick=()=>csv(points.map((p,i)=>[i?date(day):'Дата',i?scope():'Условия',...p]),slug());
    $('export').onclick=()=>csv(comparison.map((p,i)=>[i?$('table-name').textContent:'Сравнение',...p]),key()+'-table'+(step===2?'-'+(horizon*15)+'min':''));
    const active=source.days.filter(d=>!d.skip);
    $('series').onclick=()=>csv([['Дата','Начало, Europe/London','Этап','Число разметок','Эталон интервала','Разметка пяти кадров','YOLO при '+fmt(source.thresholds[report.default],2)],
      ...active.flatMap(d=>history(d).map(z=>[date(d.day),time(z.slot),role(d),z.n,z.truth,z.sample,z.y]))],'series');
    grid('days',[['Дата','Этап','Интервалы','Кадры YOLO','Разметки в интервалах'],
      ...source.days.map(d=>[date(d.day),role(d),d.slots?.length,d.sampled,d.slots?.reduce((a,z)=>a+z[1],0)])]);
    put('version','YOLOv8n на CPU, Ultralytics '+source.ultralytics+'. '+
      Object.entries(data.software).map(([k,v])=>k+' '+v).join(', ')+'. SHA-256 входных данных '+data.input_sha256+'.');
    if(!document.getElementById('office-data')&&document.querySelector('form[action="/admin/logout"]')){
      $('repeat').hidden=false;$('repeat').onclick=repeat;
    }
    const params=bindScreen(data);
    render();
    if(display){
      const idx=points.slice(1).findIndex(p=>p[0]===params.get('at'));
      if(idx>=0)plot(idx);
      display.start(params);
    }
  }
  const inline=document.getElementById('office-data');
  if(inline)init(JSON.parse(inline.textContent));
  else window.loadOfficeStudy=async()=>{
    if(!ready)ready=api('/api/experiment/office').then(init).catch(e=>{ready=null;throw e;});
    await ready;
  };
})();
