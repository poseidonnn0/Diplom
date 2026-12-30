'use strict';
// Режим показа работает с текущим состоянием исследования и тем же SVG, что на экране.
window.officeScreen = function({$,fmt,pc,time,interval,date,hrs,methods,save,data,slug,state,select,go,example}){
  const {source,report}=data,issued=report.channels.default,dlg=$('stage'),screen=$('screen');
  const proof=window.officeProof({$,fmt,time,interval,date,data,state,example});
  const tip='Клик по графику или стрелки меняют момент. Клавиши 1–4 выбирают этап. Esc закрывает показ.';
  const colors={ink:'#182646',muted:'#52637d',violet:'#5043c5',green:'#03766a'};
  const f=x=>x==null?'—':fmt(x,2);
  const card=(label,value,note)=>({label,value,note});
  const count=v=>fmt(v,0);
  const shortTime=t=>t?.includes(' ')?t.slice(0,5)+' '+t.slice(-5):t;
  function contents(){
    const {step,day,threshold,horizon,compare,points,idx}=state(),p=points[idx+1];
    const focus=step===3?interval(48+idx,4):interval(p[5]);
    const facts=['Вся разметка',f(p[1])+' чел.'];
    const m=report.frames.control[threshold],measure=report.measurement;
    if(step===0){
      const exact=Math.round(m.exact*m.n);
      return {
        title:'Сколько людей видно в кадре',focus,
        cards:[
          card('Совпадение числа людей',pc(m.exact),count(exact)+' из '+count(m.n)+' кадров'),
          card('MAE на кадр',fmt(m.mae),'человек на кадр'),
          card('Порог YOLOv8n',fmt(m.threshold,2),'на обучении выбран '+fmt(source.thresholds[report.chosen],2)),
          card('Контрольная выборка',count(m.n),'кадров за три дня')
        ],
        detail:[['YOLO, пять кадров',f(p[2])+' чел.'],['Разметка пяти кадров',f(p[3])+' чел.'],facts],
        note:'При пороге '+fmt(m.threshold,2)+' в '+count(exact)+' из '+count(m.n)+' кадров число людей совпало с разметкой.',
        caution:'График показывает средние за 15 минут. Совпадение числа людей не оценивает точность координат рамок.'
      };
    }
    if(step===1){
      const a=measure.default,b=measure.sample;
      return {
        title:'Как пять кадров описывают четверть часа',focus,
        cards:[
          card('MAE по пяти кадрам',fmt(a.mae),'подсчёт YOLO, чел.'),
          card('MAE по пяти разметкам',fmt(b.mae),'редкая выборка, чел.'),
          card('Проверено интервалов',count(a.n),'шаг 15 минут'),
          card('Кадры с разметкой',count(report.slots.control_labels),'эталон по всем интервалам')
        ],
        detail:[['YOLO, пять кадров',f(p[2])+' чел.'],facts,['Кадров в эталоне',count(p[4])]],
        note:'Если заменить подсчёт YOLO разметкой тех же пяти кадров, MAE снижается до '+fmt(b.mae)+' чел.',
        caution:'Пять наблюдений могут пропустить короткое изменение загрузки. Ошибки детектора и выборки нельзя складывать.'
      };
    }
    if(step===2){
      const a=issued.models.adaptive[horizon],method=compare==='off'?'average':compare;
      const b=issued.models[method][horizon],name=methods[method];
      const hit=p[2]!=null&&p[1]>=p[3]&&p[1]<=p[4],hits=Math.round(a.n*a.coverage);
      const range=p[3]==null?'—':f(p[3])+'–'+f(p[4]);
      const note='На контроле MAE модели '+fmt(a.mae)+' чел., у метода «'+name+'» '+fmt(b.mae)+' чел.';
      const detail=p[2]==null?[['Разметка',f(p[1])+' чел.'],['Прогноз','Нет пары'],['Оценка','Пропуск']]:
        [['Прогноз в '+shortTime(p[6]),f(p[2])+' чел.'],['По разметке',f(p[1])+' чел.'],[hit?'Факт внутри диапазона':'Факт вне диапазона',range]];
      return {
        title:'Прогноз загрузки на '+hrs[horizon],focus,
        cards:[
          card('MAE модели',fmt(a.mae),'адаптивная модель, чел.'),
          card('MAE для сравнения',fmt(b.mae),name+', чел.'),
          card('Покрытие диапазона',pc(a.coverage),count(hits)+' из '+count(a.n)+' при цели 80 %'),
          card('Проверено пар',count(a.n),'выпуск и будущий факт')
        ],detail,note,
        caution:'Прогноз использует прошлые подсчёты YOLO. Срок отсчитывается от выпуска до конца 15-минутного интервала.'
      };
    }
    const list=issued.visits,v=list.find(x=>x.day===day);
    const mean=k=>fmt(list.reduce((s,x)=>s+x[k],0)/list.length);
    return {
      title:'Выбор времени для часового визита',focus,
      cards:[
        card('Средний пик по совету',mean('actual'),'чел. за три дня контроля'),
        card('Приход всегда в 12:00',mean('first'),'средний пик, чел.'),
        card('Приход всегда в 15:00',mean('last'),'средний пик, чел.'),
        card('Минимум постфактум',mean('best'),'если бы знали будущее, чел.')
      ],
      detail:[['Рекомендован старт',time(48+v.choice)],['Пик выбранного часа',f(p[1])+' чел.'],['Минимум за день',f(v.best)+' чел.']],
      note:'На трёх днях средний пик по рекомендации совпал с результатом постоянного прихода в 15:00.',
      caution:'Совет рассчитан в полдень среди 13 вариантов. Пик равен максимуму четырёх средних за 15 минут. Вместимость неизвестна.'
    };
  }
  const NS='http://www.w3.org/2000/svg';
  function drawing(){
    const {step,day,points}=state(),d=contents();
    const paper=$('format').value==='print',h=paper?1080:810;
    const {ink,muted,violet,green}=colors;
    const svg=document.createElementNS(NS,'svg');
    svg.setAttribute('viewBox','0 0 1440 '+h);
    svg.setAttribute('width','1440');svg.setAttribute('height',h);
    svg.setAttribute('font-family','Segoe UI, Arial, sans-serif');
    svg.setAttribute('aria-label',d.title+' / '+date(day)+' / '+d.focus);
    svg.setAttribute('role','img');
    function node(type,attrs={},text){
      const item=document.createElementNS(NS,type);
      for(const [k,v] of Object.entries(attrs))item.setAttribute(k,v);
      if(text!==undefined)item.textContent=text;
      svg.append(item);return item;
    }
    node('desc',{},source.credit+' '+source.source+' '+source.license+' / Простор, анализ и прогноз. '+d.note);
    const rect=(x,y,w,height,fill,r=16,stroke='none')=>node('rect',{x,y,width:w,height,rx:r,fill,stroke});
    const label=(x,y,value,size,fill=ink,weight=400,anchor='start')=>
      node('text',{x,y,'font-size':size,fill,'font-weight':weight,'text-anchor':anchor},value);
    rect(0,0,1440,h,'#f3f5fb',0);
    rect(40,28,42,42,violet,12);
    node('path',{d:'M50 60V40L72 37V60M57 60V47L65 46V60',stroke:'white','stroke-width':3.8,fill:'none','stroke-linejoin':'round'});
    label(96,58,'Простор',28,ink,700);
    label(239,57,'Офис 1, Эдинбург',21,muted,500);
    label(1400,57,'Этап '+(step+1)+' из 4     /     '+['Подсчёт','Интервал','Прогноз','Визит'][step],21,violet,650,'end');
    label(40,120,d.title,40,ink,700);
    label(1400,116,'Контроль за 2–4 марта 2016 года',21,muted,500,'end');
    d.cards.forEach(({label:title,value,note},i)=>{
      const x=40+i*344,c=[violet,ink,green,ink][i];
      rect(x,146,328,118,i?'#fff':'#eae8ff',16,i?'#dce2ef':'#d6d1ff');
      label(x+20,175,title,19,i?muted:violet,600);
      label(x+19,219,value,39,c,700);
      label(x+20,246,note,18,muted);
    });
    const w=paper?1360:1008,blockH=paper?502:378;
    rect(40,282,w,blockH,'#fff',18,'#dce2ef');
    const chart=$('figure').firstElementChild.cloneNode(true);
    chart.setAttribute('x',52);chart.setAttribute('y',291);
    chart.setAttribute('width',w-24);chart.setAttribute('height',blockH-18);
    chart.setAttribute('data-graph','');
    const marker=chart.querySelector('#ed-marker');
    marker.removeAttribute('id');marker.setAttribute('stroke-width','2.3');marker.setAttribute('stroke',violet);
    chart.addEventListener('click',e=>{
      const x=new DOMPoint(e.clientX,e.clientY).matrixTransform(chart.getScreenCTM().inverse()).x;
      select(Math.round((x-57)*(points.length-2)/921));
    });
    svg.append(chart);
    const light='#c4cce5',tint='#93efe0';
    if(paper){
      rect(40,801,1360,110,ink);
      const details=[[(step===3?'Визит ':'Интервал ')+date(day),d.focus],...d.detail];
      details.forEach(([name,value],i)=>{
        const x=65+335*i;
        if(i)rect(x-24,824,1,62,'#495877',0);
        label(x,840,name,19,light,500);
        label(x,882,value,29,i?'white':tint,650);
      });
    }else{
      rect(1064,282,336,378,ink,18);
      label(1088,320,(step===3?'Визит ':'Интервал ')+date(day),20,tint,600);
      label(1088,364,d.focus,34,'white',700);
      rect(1088,384,287,1,'#445378',0);
      d.detail.forEach(([name,value],i)=>{
        label(1088,420+i*81,name,19,light,500);
        label(1088,454+i*81,value,27,'white',650);
      });
    }
    const footer=paper?930:677;
    rect(40,footer,1360,h-footer-47,'#e2f3f1',15,'#cbe6e2');
    label(61,footer+(paper?39:34),d.note,paper?23:22,'#055f56',650);
    label(61,footer+(paper?76:64),d.caution,19,'#355968');
    label(40,h-17,'Edinburgh Office Monitoring Video Dataset  /  CC BY-NC-SA 3.0',16,muted,500);
    label(1400,h-17,'Одна камера, 11 дней с данными. Разметка авторов архива.',16,muted,400,'end');
    return svg;
  }
  let active=false,lastMessage;
  const ids=['day','threshold','horizon','compare'];
  const nav=[...$('nav').children];
  function getLink(){
    const s=state(),url=new URL('/office',location.origin);
    const params={step:s.key,day:source.days[s.day-1].date,at:s.points[s.idx+1][0]};
    if(s.step===0)params.threshold=source.thresholds[s.threshold];
    if(s.step===2){params.minutes=s.horizon*15;params.baseline=s.compare;}
    if(dlg.open)params.show=$('format').value;
    url.search=new URLSearchParams(params);
    return url;
  }
  function notify(message){
    const box=dlg.open?$('tip'):$('notify');
    box.textContent=message;
    clearTimeout(lastMessage);
    lastMessage=setTimeout(()=>{box.textContent=box===$('tip')?tip:'';},4500);
  }
  async function copyLink(){
    const url=getLink().href;
    try{
      await navigator.clipboard.writeText(url);
      notify('Ссылка скопирована. Она откроет выбранный экран при запущенном приложении.');
    }catch{
      const box=dlg.open?$('tip'):$('notify');
      clearTimeout(lastMessage);
      const input=document.createElement('input');
      input.readOnly=true;input.value=url;input.setAttribute('aria-label','Ссылка на экран');
      box.replaceChildren('Скопируйте ссылку клавишами Ctrl+C  ',input);input.focus();input.select();
    }
  }
  function capture(vector=false){
    const s=state(),file='prostor-'+slug()+'-'+s.points[s.idx+1][0].replace(':','')+'-'+$('format').value;
    const frame=dlg.open?screen.firstElementChild:drawing();
    const raw=new XMLSerializer().serializeToString(frame);
    if(vector){save(raw,file+'.svg','image/svg+xml');return;}
    const image=new Image(),url=URL.createObjectURL(new Blob([raw],{type:'image/svg+xml;charset=utf-8'}));
    image.onload=()=>{
      const canvas=document.createElement('canvas');
      canvas.width=frame.viewBox.baseVal.width*2;
      canvas.height=frame.viewBox.baseVal.height*2;
      canvas.getContext('2d').drawImage(image,0,0,canvas.width,canvas.height);
      URL.revokeObjectURL(url);
      canvas.toBlob(blob=>{
        if(blob){
          save(blob,file+'.png','image/png');
          notify('Снимок PNG готов, '+canvas.width+' × '+canvas.height+' пикселей.');
        }else notify('PNG не удалось создать. Используйте SVG.');
      },'image/png');
    };
    image.onerror=()=>{URL.revokeObjectURL(url);notify('Ошибка создания PNG. Доступно сохранение в SVG.');};
    image.src=url;
  }
  function update(){
    if(!active)return;
    proof.update();
    const s=state();
    if(location.pathname==='/office'){
      const url=getLink();
      if(url.href!==location.href)window.history.replaceState(null,'',url);
    }
    if(!dlg.open)return;
    for(const [i,b] of nav.entries())b.setAttribute('aria-pressed',String(i===s.step));
    for(const id of ids){
      const original=$(id),copy=$('focus-'+id);
      copy.hidden=$(id+'-wrap').hidden;
      if(copy.innerHTML!==original.innerHTML)copy.innerHTML=original.innerHTML;
      copy.value=original.value;
    }
    $('prev').disabled=s.idx===0;$('next').disabled=s.idx>=s.points.length-2;
    screen.replaceChildren(drawing());
  }
  function open(){
    $('tip').textContent=tip;
    if(!dlg.open)dlg.showModal();
    update();nav[state().step].focus({preventScroll:true});
  }
  function close(){
    if(document.fullscreenElement===dlg)document.exitFullscreen().catch(()=>{});
    if(dlg.open)dlg.close();
    update();
  }
  async function fullscreen(){
    try{
      if(document.fullscreenElement===dlg)await document.exitFullscreen();
      else await dlg.requestFullscreen();
    }catch{notify('Браузер не разрешил полноэкранный режим. На компьютере можно нажать F11.');}
  }
  function rootCleanup(){
    const room=document.getElementById('room');
    if(room)new MutationObserver(()=>{if(room.hidden)proof.clear();}).observe(room,{attributes:true,attributeFilter:['hidden']});
  }
  function start(params){
    active=true;
    rootCleanup();
    $('actions').hidden=false;$('full').hidden=!document.fullscreenEnabled;
    $('present').onclick=open;$('stop').onclick=close;
    $('link').onclick=copyLink;$('url').onclick=copyLink;
    $('shot').onclick=()=>capture();$('photo').onclick=()=>capture();$('vector').onclick=()=>capture(true);
    $('prev').onclick=()=>select(state().idx-1);$('next').onclick=()=>select(state().idx+1);
    $('format').onchange=update;$('full').onclick=fullscreen;
    document.addEventListener('fullscreenchange',()=>{
      const name=document.fullscreenElement===dlg?'Свернуть':'Развернуть';
      $('full').textContent=name;$('full').setAttribute('aria-label',name);
    });
    nav.forEach((b,i)=>b.onclick=()=>go(i));
    for(const id of ids)$('focus-'+id).onchange=()=>{
      $(id).value=$('focus-'+id).value;
      $(id).dispatchEvent(new Event('change'));
    };
    dlg.addEventListener('close',update);
    dlg.addEventListener('keydown',e=>{
      if(e.ctrlKey||e.metaKey||e.altKey||e.target.matches('select,input'))return;
      if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
        select(state().idx+(e.key==='ArrowLeft'?-1:1));e.preventDefault();
      }else if(/^[1-4]$/.test(e.key)){go(Number(e.key)-1);e.preventDefault();}
    });
    const layout=params.get('show');
    if(['wide','print'].includes(layout)){$('format').value=layout;open();}
    else update();
  }
  return {start,update};
};
