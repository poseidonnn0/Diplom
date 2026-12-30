'use strict';
// Для каждого интервала выводим только фактические суммы и уже полученные прогнозы.
window.officeProof=function({$,fmt,time,interval,date,data,state,example}){
  const {source,report}=data,issued=report.channels.default,n=source.offsets.length;
  const admin=!!document.querySelector('form[action="/admin/logout"]');
  const fields=(d,k)=>source.days[d-1].slots.find(r=>r[0]===k);
  const row=(a,b,c)=>[a,b,c];
  const ref=r=>r[2]/r[1],y=r=>r[4][report.default]/n,unit=v=>fmt(v,2)+' чел.';
  const put=(id,t)=>$(id).textContent=t;
  const cases={
    count:[0,12,59],sparse:[1,12,53],hit:[2,10,55],miss:[2,11,69],quiet:[3,11,60]
  };
  let chosen,sample=null,serial=0,inFlight=false,currentFrame=0;
  $('case').onchange=()=>{
    const preset=cases[$('case').value];
    if(!preset)return;
    $('case').value='';
    example(...preset);
    $('figure').scrollIntoView({block:'center'});
  };
  function describe(s,p){
    const {day,step,threshold,horizon}=s;
    const a=step===3?48+s.idx:p[5],r=fields(day,a);
    if(step<2){
      const at=step===0?threshold:report.default;
      const count=r[4][at],sparse=r[3]/n,truth=ref(r);
      return {
        title:'Из чего складывается среднее за 15 минут',at:a,
        items:[
          row('Детекции за '+n+' кадров',count,'Порог YOLO '+fmt(source.thresholds[at],2)),
          row('Среднее YOLO',unit(count/n),count+' ÷ '+n+' кадров'),
          row('Те же кадры в разметке',unit(sparse),'Сумма по разметке '+r[3]),
          row('Все размеченные кадры',unit(truth),'Всего кадров '+fmt(r[1],0))],
        note:'На пяти кадрах средние по YOLO и разметке различаются на '+unit(Math.abs(count/n-sparse))+
          ' Разница между разметкой пяти кадров и всей четверти часа составляет '+unit(Math.abs(sparse-truth))+
          ' При усреднении ошибки в разные стороны могут компенсировать друг друга.'
      };
    }
    if(step===3){
      const visit=issued.visits.find(v=>v.day===day);
      return {
        title:'Как проверяем выбранный час',at:a,
        items:visit.facts.slice(s.idx,s.idx+4).map((fact,i)=>
          row(interval(a+i),unit(fact),'Прогноз '+unit(visit.expected[s.idx+i]))),
        note:'К 12:00 система выбрала '+interval(48+visit.choice,4)+'. В варианте '+interval(a,4)+
          ' наибольшее из четырёх средних по разметке равно '+unit(p[1])+
          ' Минимальный пик за день '+unit(visit.best)+' Первый такой час '+interval(48+visit.oracle,4)+'.'
      };
    }
    if(p[2]==null)return {
      title:'Почему нет прогноза',at:a,items:[],
      note:'В пределах контрольного периода у этого интервала нет предшествующего измерения на заданном расстоянии. Пропуск не заменяется нулём и не входит в MAE.'
    };
    const before=a-horizon,prevDay=day-(before<0?1:0),slot=(before+96)%96;
    const prev=fields(prevDay,slot);
    const clean=report.channels.truth.models.adaptive[horizon].points.find(t=>t[0]===day&&t[1]===a)?.[2];
    return {
      title:'Что было известно к моменту прогноза',at:a,
      items:[
        row('Последний замер YOLO',unit(y(prev)),date(prevDay).slice(0,5)+'  '+interval(slot)),
        row('Выпуск в '+p[6],unit(p[2]),'Прогноз на '+interval(a)),
        row('Будущий факт',unit(p[1]),fmt(r[1],0)+' кадров с разметкой'),
        row('Ошибка прогноза',unit(Math.abs(p[2]-p[1])),'По модулю за интервал')],
      note:'В исходном интервале разметка даёт '+unit(ref(prev))+
        ' В целевом интервале YOLO показывает '+unit(y(r))+' Ошибка измерения там '+unit(Math.abs(y(r)-p[1]))+
        (clean==null?'':' При замене всей доступной до выпуска истории подсчётов разметкой прогноз составил бы '+unit(clean))
    };
  }
  function reset(){
    serial++;sample=null;
    $('sample').hidden=true;$('forget').hidden=true;
    $('pic').removeAttribute('src');$('boxes').replaceChildren();$('picks').replaceChildren();
    $('download').hidden=false;put('loading','');
  }
  function drawFrame(i){
    if(!sample)return;
    const s=state(),ti=s.step===0?s.threshold:report.default;
    currentFrame=i;
    const frame=sample.frames[i];
    const limit=source.thresholds[ti];
    put('caption',date(s.day)+'  '+frame.time+' / YOLO '+frame.counts[ti]+' / разметка '+frame.reference);
    $('pic').src='data:image/jpeg;base64,'+frame.jpeg;
    $('boxes').replaceChildren();
    for(const [x1,y1,x2,y2,conf] of frame.boxes){
      if(conf<limit)continue;
      const rect=document.createElement('div');
      Object.assign(rect.style,{left:x1/12.8+'%',top:y1/7.2+'%',width:(x2-x1)/12.8+'%',height:(y2-y1)/7.2+'%'});
      const score=document.createElement('span');score.textContent=fmt(conf,2);
      rect.append(score);$('boxes').append(rect);
    }
    $('picks').replaceChildren(...sample.frames.map((f,j)=>{
      const b=document.createElement('button');
      b.type='button';b.setAttribute('aria-pressed',String(i===j));
      const txt=document.createElement('strong');txt.textContent=f.time;
      b.append(txt,document.createTextNode('YOLO '+f.counts[ti]+' / разметка '+f.reference));
      b.onclick=()=>drawFrame(j);
      return b;
    }));
    const measured=sample.frames.reduce((a,f)=>a+f.counts[ti],0)/n;
    put('proof-note','Порог '+fmt(limit,2)+'. При повторном подсчёте среднее '+unit(measured)+
      ' В сохранённом опыте '+unit(fields(s.day,sample.slot)[4][ti]/n)+
      (sample.match?' Суммы совпадают по всем порогам.':' Есть отличие от опубликованного расчёта. Сохранённые результаты не меняются.'));
  }
  $('download').onclick=async()=>{
    if(inFlight||!chosen)return;
    const target=chosen,request=++serial;
    inFlight=true;$('download').disabled=true;
    put('loading','Запрашиваю выбранные кадры. Выполняю подсчёт на CPU…');
    try{
      const result=await api('/api/admin/experiment/office/frames',{method:'POST',body:target,cache:'no-store'});
      if(request!==serial)return;
      sample=result;
      if(result.day!==target.day||result.slot!==target.slot||result.frames.length!==n)throw Error('Выборка изменилась');
      $('sample').hidden=false;$('forget').hidden=false;$('download').hidden=true;
      put('loading','Получено '+fmt(result.received/1e6,2)+' МБ. Можно менять кадр и порог на этапе «Подсчёт» без новой загрузки.');
      drawFrame(0);
    }catch(error){
      if(request===serial){reset();put('loading','Не удалось показать кадры. '+error.message);}
    }finally{
      inFlight=false;$('download').disabled=false;
    }
  };
  $('forget').onclick=reset;
  $('overlay').onchange=()=>{$('boxes').hidden=!$('overlay').checked;};
  window.addEventListener('pagehide',reset);
  function update(){
    const s=state(),p=s.points[s.idx+1],info=describe(s,p);
    $('proof').hidden=false;
    put('proof-title',info.title);
    put('proof-date',date(s.day)+'  '+interval(info.at,s.step===3?4:1)+' / время в Эдинбурге');
    $('chain').replaceChildren(...info.items.map(values=>{
      const item=document.createElement('div');
      values.forEach((t,i)=>{const v=document.createElement(i===1?'strong':'span');v.textContent=t;item.append(v);});
      return item;
    }));
    put('reading',info.note);
    $('sample-action').hidden=!admin||s.step===3;
    if(chosen?.day!==s.day||chosen?.slot!==info.at||s.step===3)reset();
    chosen={day:s.day,slot:info.at};
    if(sample)drawFrame(currentFrame);
    put('download-note','Кадры за '+interval(info.at)+' из архива Эдинбурга. Нужны интернет и локальные веса YOLO. До 8 МиБ за запрос. Без записи на диск.');
  }
  return {update,clear:reset};
};
