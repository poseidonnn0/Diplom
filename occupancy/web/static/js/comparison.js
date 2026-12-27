'use strict';
(()=>{
  const cx = name => $('cx-'+name);
  const btn = (label, onclick, cls='btn sm') => el('button',{type:'button',class:cls,onclick},label);
  const div = (cls,...items) => el('div',{class:cls},...items);
  const p = (text, cls='note') => el('p',{text,class:cls});
  const strong = text => el('strong',{text});
  const label = (text, cls='') => el('span',{text,class:cls});
  const dec = (v,n=3) => v==null?'—':Number(v).toLocaleString('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n});
  const percent = x => x==null?'—':dec(100*x,1)+' %';
  const pad = x => String(x).padStart(2,'0');
  const clock = n => pad(Math.floor(n/4)%24)+':'+pad(n%4*15);
  const date = s => s.split('-').reverse().join('.');
  const names = {
    average:'Среднее обучения', median:'Медиана обучения', last:'Последнее измерение',
    adaptive:'V1. Комбинация моделей', observed:'V1 без пропусков в выдаче',
    v2:'V2. Уровень и отклонение', v3:'V3. Выбор по ошибкам',
    raw:'V2 по исходному YOLO', labels:'V2 по прошлой разметке',
    scaled:'Профиль с поправкой', local:'Медиана четырёх шагов'
  };
  const short = {average:'Среднее',median:'Медиана',last:'Последнее',adaptive:'V1',v2:'V2',v3:'V3',
    observed:'V1 с фильтром',raw:'V2 без настройки',labels:'V2 по разметке'};
  const rooms = {office:'Офис',library:'Библиотека',room1:'Аудитория 1',room2:'Аудитория 2',station:'Вокзал',summary:'Сводка'};
  const refs = {
    office:['University of Edinburgh, Office 1','https://homepages.inf.ed.ac.uk/rbf/OFFICEDATA/'],
    robod:['ROBOD, Национальный университет Сингапура','https://github.com/ideas-lab-nus/robod/tree/6577c3b0fe734b6d6977cf23ef3ef8d79850d0c1/Data'],
    station:['MOTChallenge, серия MOT20-02','https://motchallenge.net/data/MOT20/']
  };
  const href = ([text,url]) => el('a',{href:url,target:'_blank',rel:'noopener noreferrer',text});
  const colors={fact:'#112d49',v3:'#5046cf',baseline:'#be641c',new:'#057f70',raw:'#a24f58'};
  const params = new URLSearchParams(location.search);
  let room = Object.hasOwn(rooms,params.get('room')) ? params.get('room') : 'office';
  let view = params.get('view') || 'scores';
  let h = params.get('h')||'4', method = params.get('method')||'v3';
  let compare = params.get('base')||'average', day=params.get('day')||'', iPoint=Number(params.get('i')||0);
  let report, data, row, station, singapore, summary, filename, rows;
  const horizon = k => station ? `${k} с` : +k===1 ? '15 мин' : `${+k/4} ч`;
  const time = x => station ? `${x} с` : clock(x);
  const range = x => station ? `${x}–${x+1} с` : `${clock(x)}–${clock(x+1)}`;
  const daylight = () => cx('span').value==='day';
  const chooseReport = r => singapore && !daylight() && r.all_hours ? r.all_hours : r.horizons;
  const pick = (node,options,selected) => {
    node.replaceChildren(...options.map(([value,text])=>el('option',{value,text})));
    if(options.some(([k])=>k===selected))node.value=selected;
  };
  const mainKeys = () => ['adaptive','average','median','last','v2','v3'].filter(k=>row.scores[k]);
  const scores = k => row.scores[k];
  const place = () => station ? 'Крытый вокзал, MOT20-02' : room==='office' ? 'Офис в Эдинбурге' : rooms[room]+' в Сингапуре';
  const join = (...parts) => parts.filter(Boolean).join('  /  ');
  const context = () => join(
    station ? `YOLO ${cx('size').value} пикс.` : `${data.dates[2].length} дн. контроля`,
    singapore ? (daylight()?'09:00–21:00':'Все часы') : station ? '33 с контроля':'Камера офиса',
    `${row.n} пар`, `непустых интервалов — ${row.active} из ${row.n}`);
  function heading(title,note,badge){
    cx('title').textContent=title;cx('subtitle').textContent=note;cx('badge').textContent=badge;
  }
  function table(headers,body,cls=''){
    const line=(cells,tag)=>el('tr',{},...cells.map((value,i)=>el(tag,
      tag==='td'?{'data-label':headers[i]}:{scope:'col'},value)));
    return div('table-wrap cx-table '+cls,el('table',{},el('thead',{},line(headers,'th')),
      el('tbody',{},...body.map(cells=>line(cells,'td')))));
  }
  function contrast(v,base){
    if(Math.abs(v-base)<1e-7)return 'Та же ошибка';
    if(!base)return 'Больше на '+dec(v-base)+' чел.';
    return (v<base?'Ниже':'Выше')+' на '+percent(Math.abs(v-base)/base);
  }
  function ribbon(text,type=''){
    return div('cx-ribbon '+type,icon(type==='warn'?'info':'spark'),el('span',{text}));
  }
  function metricBox(title,value,sub,cls=''){
    return div('cx-metric '+cls,label(title),strong(value),p(sub));
  }
  function bar(key,value,max,sub,click,selected,best=false){
    const band=div('cx-fill');
    band.style.width=(max>0?value/max*100:0)+'%';
    const tag=click?'button':'div',focus=click?{type:'button',onclick:click,'aria-pressed':String(selected)}:{};
    return el(tag,{class:'cx-bar'+(selected?' picked':'')+(best?' winner':''),...focus},
      label(key,'cx-caption'),div('cx-track',band),strong(dec(value)),label(sub,'cx-tail'));
  }
  function drill(target, key=method){
    method=key;view=target;day='';iPoint=0;draw();
  }
  function lineChart(series,labels,marked,onMove){
    const w=900,height=248,left=43,right=22,top=14,bottom=36;
    const n=labels.length;
    const highest=Math.max(.1,...series.flatMap(s=>s.values));
    const step=highest<=2?.5:highest<=4?1:highest<=10?2.5:Math.ceil(highest/4);
    const ceiling=Math.ceil(highest/step)*step;
    const x=i=>left+i*(w-left-right)/Math.max(1,n-1);
    const y=v=>height-bottom-(height-bottom-top)*v/ceiling;
    const ns='http://www.w3.org/2000/svg';
    const svg=(tag,attrs={},content='')=>{
      const s=document.createElementNS(ns,tag);
      for(const [k,v] of Object.entries(attrs))s.setAttribute(k,v);
      if(content)s.textContent=content;return s;
    };
    const plot=svg('svg',{viewBox:`0 0 ${w} ${height}`,role:'img',
      'aria-label':series.map(s=>s.name).join(', ')+'. Изменение числа людей по времени'});
    for(let v=0;v<=ceiling;v+=step){
      plot.append(svg('path',{d:`M${left},${y(v)} H${w-right}`,stroke:'#dde3ef'}),
        svg('text',{x:left-9,y:y(v)+5,'text-anchor':'end'},String(v).replace('.',',')));
    }
    for(let i=0;i<n;i+=Math.max(1,Math.ceil(n/8))){
      plot.append(svg('text',{x:x(i),y:height-10,'text-anchor':'middle'},labels[i]));
    }
    for(const s of series){
      const d=s.values.map((v,i)=>`${i?'L':'M'}${x(i).toFixed(2)},${y(v).toFixed(2)}`).join(' ');
      plot.append(svg('path',{d,fill:'none',stroke:s.color,'stroke-width':s.width||2.9,
        'stroke-dasharray':s.dash||'none','stroke-linejoin':'round','stroke-linecap':'round'}));
    }
    if(marked!=null){
      plot.append(svg('path',{d:`M${x(marked)},${top} V${height-bottom}`,stroke:'#758299','stroke-dasharray':'4 3'}));
      for(const s of series)plot.append(svg('circle',{cx:x(marked),cy:y(s.values[marked]),r:5,fill:s.color,stroke:'#fff','stroke-width':2}));
      plot.addEventListener('click',event=>{
        const bounds=plot.getBoundingClientRect();
        const px=(event.clientX-bounds.left)/bounds.width*w;
        onMove(Math.max(0,Math.min(n-1,Math.round((px-left)*(n-1)/(w-left-right)))));
      });
      plot.style.cursor='crosshair';
    }
    const legend=div('cx-legend',...series.map(s=>{
      const mark=label('');mark.style.borderTop=`3px ${s.dash?'dashed':'solid'} ${s.color}`;
      return div('',mark,s.name);
    }));
    return div('cx-plot',legend,plot);
  }


  function comment(k){
    if(k==='adaptive')return 'V1 объединяет пять прогнозов. Она меняет веса по уже известным ошибкам на горизонтах до часа, до шести часов и до суток.';
    if(k==='average')return 'Для каждого момента берётся одно среднее по всем измеренным интервалам обучения. Пропуски исключены.';
    if(k==='median')return 'Постоянное число из середины упорядоченного ряда обучения. Медиана минимизирует сумму абсолютных ошибок на обучении.';
    if(k==='last')return 'Сохраняем последнее измерение до целевого интервала. Этот ориентир особенно полезен, когда загрузка меняется медленно.';
    if(k==='v2'){
      const w=data.model.weight[h];
      return `Типичный уровень — ${data.model.calendar?'медиана для времени суток':'общая медиана'}. V2 переносит ${percent(w)} последнего отклонения. Коэффициент оценён по ${data.model.support[h]} парам обучения.`;
    }
    const order=Object.entries(row.choice_count).filter(([,v])=>v).sort((a,b)=>b[1]-a[1]);
    return `V3 выбирает способ прогноза по недавним ошибкам. Чаще всего выбран метод «${names[order[0][0]]}» (${order[0][1]} из ${row.n}).`;
  }
  function takeaway(){
    const best=mainKeys().sort((a,b)=>scores(a).mae-scores(b).mae)[0];
    const same=mainKeys().filter(k=>Math.abs(scores(k).mae-scores(best).mae)<1e-7);
    const result=same.length>1
      ? `Минимум разделили ${same.map(k=>short[k]).join(', ')}.`
      : `Самая низкая ошибка у метода «${names[best]}».`;
    let note='';
    if(room==='office' && h==='4')note='Во всех 72 случаях V3 предсказала одного человека, как и медиана. При выборе времени визита V1 оказалась полезнее.';
    else if(room==='room1')note='В контроле много пустых интервалов. Низкая средняя ошибка сама по себе не говорит о точности на занятиях.';
    else if(room==='room2')note='При резких изменениях между занятиями последнее измерение быстро устаревает.';
    else if(room==='library')note='В декабре посещаемость снизилась. Профиль, рассчитанный на более загруженных днях, стал завышать прогноз.';
    else if(station)note='Ролик длится меньше двух минут. Здесь проверяем реакцию на изменение потока, прогноз на час по нему оценить нельзя.';
    else note='Доступны три дня контроля. Результат на них нельзя автоматически переносить на любой офис.';
    return result+' '+note;
  }
  function rankView(){
    heading(place(),context(),'Прогноз на '+horizon(h));
    const keys=mainKeys().sort((a,b)=>scores(a).mae-scores(b).mae);
    if(!keys.includes(method))method='v3';
    const min=scores(keys[0]).mae,max=scores(keys.at(-1)).mae;
    const metric=scores(method);
    const list=div('cx-bars',div('cx-bar-title',strong('Средняя абсолютная ошибка, чел.'),label('Меньше — лучше')));
    for(const key of keys){
      const stat=scores(key),best=stat.mae===min;
      const pickRow=()=>{
        method=key;draw();
        cx('body').querySelector('.cx-bar.picked')?.focus({preventScroll:true});
      };
      const button=bar(names[key],stat.mae,max,best?'минимум':'',pickRow,method===key,best);
      button.dataset.method=key;
      list.append(button);
    }
    const baseline=method==='average'?'last':'average';
    const side=div('cx-focus',label(names[method],'cx-kicker'),div('cx-number',strong(dec(metric.mae)),label('чел.')),
      label(contrast(metric.mae,scores(baseline).mae)+(baseline==='last'?' по сравнению с последним замером':' по сравнению со средним'),'cx-change'),
      p(comment(method)),btn('Разобрать по времени',()=>drill('trace')));
    cx('body').append(div('cx-pair',list,side),ribbon(takeaway(),room==='room1'?'warn':''));
    const controls=div('cx-detail-body',
      p(`В калибровке ${row.calibration} пар, в контроле ${row.n}. «Есть люди» и «Пусто» показывают MAE отдельно для ненулевого и нулевого факта. Смещение выше нуля означает завышение. RMSE сильнее учитывает крупные ошибки. Покрытие показывает долю фактов внутри интервала с целью 80 %. Ширина приведена в людях.`));
    const detailed=row.columns.map(k=>{
      const s=scores(k);
      return [names[k],dec(s.mae),dec(s.occupied),dec(s.empty),dec(s.rmse),dec(s.bias),percent(s.coverage),dec(s.width)];
    });
    controls.append(table(['Метод','MAE','Есть люди','Пусто','RMSE','Смещение','Покрытие','Ширина'],detailed));
    if(station)controls.append(p('Последние две диагностические версии V2 применены к другим входам. Прошлая разметка нужна для оценки потерь в детекторе и при обычной работе недоступна.'));
    const choices=Object.entries(row.choice_count).filter(([,v])=>v).map(([k,v])=>`${names[k]} — ${v}`);
    controls.append(p(`Выбор V3 на ${row.n} парах. ${choices.join(', ')}.`));
    if(row.by_day.length>1)controls.append(table(['Дата','Пар',...mainKeys().map(k=>short[k])],
      row.by_day.map(d=>[date(d.date),String(d.n),...mainKeys().map(k=>dec(d.mae[k]))])));
    cx('extra').append(el('details',{class:'panel cx-detail'},el('summary',{text:'Все метрики, методы и разбор по дням'}),controls));
    rows=[['Объект','Горизонт','Вход или время','Пар','Непустых','Метод','MAE','MAE при наличии людей','MAE пустых интервалов','RMSE','Смещение','Покрытие','Ширина интервала'],
      ...row.columns.map(k=>{
        const s=scores(k);
        return [place(),horizon(h),station?cx('size').value:singapore?(daylight()?'09:00–21:00':'Все часы'):'Измеренные интервалы',row.n,row.active,names[k],s.mae,s.occupied,s.empty,s.rmse,s.bias,s.coverage,s.width];
      }),[],['Дата','Пар',...mainKeys().map(k=>names[k])],
      ...row.by_day.map(d=>[d.date,d.n,...mainKeys().map(k=>d.mae[k])])];
  }

  function summaryView(){
    const keys=['average','median','last','adaptive','v2','v3'];
    const reports=['office','library','room1','room2'].map(k=>[k,chooseReport(report[k])[h]]);
    const subset=cx('truth').value;
    const scope={mae:'Все целевые интервалы',occupied:'Только непустые интервалы',empty:'Только пустые интервалы'}[subset];
    const count=r=>subset==='mae'?r.n:subset==='empty'?r.n-r.active:r.active;
    heading('Точность прогноза в четырёх помещениях',
      `${scope}. MAE в людях. Офис по доступным измерениям, Сингапур ${daylight()?'с 09:00 до 21:00':'за все часы'}.`,
      'Прогноз на '+horizon(h));
    const legend=['Помещение','Всего пар',subset==='mae'?'Факт > 0':'В выборке',...keys.map(k=>short[k])];
    const amount=r=>subset==='mae'?r.active:count(r);
    const lines=reports.map(([k,r])=>{
      const min=Math.min(...keys.map(a=>r.scores[a][subset]));
      return [btn(rooms[k],()=>setRoom(k),'cx-inline'),String(r.n),String(amount(r)),...keys.map(a=>{
        const value=r.scores[a][subset];
        return label(dec(value),value!=null&&value===min?'cx-win':'');
      })];
    });
    const info=subset==='mae'?'Выбор метода зависит от помещения. В аудитории 1 преобладают пустые интервалы. Выберите «Есть люди», чтобы проверить результат на занятых интервалах.':
      'Группы выделены по факту после расчёта. При выдаче прогноза система ещё не знает, будет ли помещение пустым. Прочерк означает, что в этой группе нет пар.';
    cx('body').append(table(legend,lines,'cx-matrix'),p('Зелёным отмечена минимальная ошибка в строке. Нажмите на помещение, чтобы открыть все пары по нему.'),
      ribbon(info),div('cx-short',div('',strong('Вокзал проверяется отдельно'),p('На 110 секундах записи доступны горизонты от 1 до 16 секунд.')),
        btn('Посмотреть вокзал',()=>setRoom('station'))));
    rows=[['Условия',horizon(h),daylight()?'Сингапур 09:00–21:00':'Все часы',scope],legend,
      ...reports.map(([k,r])=>[rooms[k],r.n,amount(r),...keys.map(a=>r.scores[a][subset])])];
  }

  function whyOffice(){
    const d=data.diagnosis,groups=d.groups;
    const share=groups[1].excess/d.excess;
    const tags=['Пусто','Ровно 1 человек','Остальные'];
    const n=d.support[0]+d.support[1];
    heading('Где V1 уступила среднему','Офис в Эдинбурге. Группы выделены по разметке после выдачи прогнозов.','1 час / 72 пары');
    const left=div('cx-bars',div('cx-bar-title',strong('Вклад в суммарное отставание'),label('чел. за все пары')));
    for(const [i,g] of groups.entries()){
      const width=Math.abs(g.excess)/Math.max(...groups.map(z=>z.excess))*78;
      const mark=div('cx-loss-mark');mark.style.width=width+'%';
      if(g.excess<0)mark.style.left=(16-width)+'%';
      left.append(div('cx-loss'+(g.excess<0?' gain':''),div('',strong(tags[i]),p(g.n+' пар')),
        div('cx-loss-track',mark),strong((g.excess>0?'+':'')+dec(g.excess,2))));
    }
    left.append(p('Складываем разности абсолютных ошибок V1 и среднего. Отрицательное значение означает преимущество V1.'));
    const right=div('cx-focus',label('ДОЛЯ ОТСТАВАНИЯ','cx-kicker'),div('cx-number',strong(percent(share))),
      p('В 20 интервалах с одним человеком постоянный прогноз 1,065 был близок к факту. Ошибка V1 составила 0,608 против 0,065 у среднего.'),
      btn('Сравнить прогнозы',()=>{compare='average';drill('trace','adaptive');}));
    cx('body').append(div('cx-pair',left,right),
      div('cx-facts',metricBox('Доступно измерений',`117 из ${d.train_grid}`,'в сетке обучения с ночами'),
        metricBox('Слабая история недели',`${n} из 72`,'нет примера или только один'),
        metricBox('Связь со временем',`${dec(d.lags[0].r,2)} → ${dec(d.lags[3].r,2)}`,'корреляция через 15 и 60 минут')),
      ribbon('Через час повтор последнего измерения на обучении уже уступал среднему. V2 снизила его вес до нуля. Все часовые прогнозы V3 на контроле совпали с медианой.'));
    const all=data.horizons['4'].scores;
    cx('extra').append(el('details',{class:'panel cx-detail'},el('summary',{text:'Что ещё могло повлиять на ошибку'}),
      div('cx-detail-body',p(`С обычным счётчиком MAE V1 равна ${dec(all.adaptive.mae)}. При замене входа прошлой разметкой получилось ${dec(data.reference_input)}. Фильтр выдач без измерения дал ${dec(all.observed.mae)}. Оба изменения по отдельности не устранили отставание.`),
        table(['Лаг','Пар обучения','Корреляция','MAE последнего','MAE среднего'],d.lags.map(r=>[r.h*15+' мин',String(r.n),dec(r.r),dec(r.last),dec(r.average)])),
        p('Разбиение ошибок объясняет, где возникло отставание. Оно не доказывает причинную связь. Три дня контроля уже использованы для анализа и не являются независимой проверкой новой гипотезы.'),
        el('a',{href:'/office?step=forecast&day=2016-03-03&at=17:15&minutes=60&baseline=average',text:'Открыть исходный эксперимент →'}))));
    rows=[['Факт по разметке','Пар','MAE V1','MAE среднего','Сумма разностей ошибок'],
      ...groups.map((g,i)=>[tags[i],g.n,g.adaptive,g.average,g.excess]),[],['Лаг в минутах','Пар обучения','Корреляция','MAE последнего','MAE среднего'],
      ...d.lags.map(r=>[r.h*15,r.n,r.r,r.last,r.average])];
  }
  function detectorView(){
    const d=data.detector,z=data.measurement;
    heading('Сколько людей видит YOLO','Вокзал, 33 секунды контроля. По 5 кадров YOLO и 25 кадров разметки в секунду.',`Вход ${cx('size').value} пикс.`);
    const samples=data.series.slice(77);
    const series=[['Разметка',colors.fact,0],['Штатный порог',colors.raw,1],['Порог '+dec(d.threshold,2),colors.new,2],['С поправкой',colors.v3,3]]
      .map(([name,color,index])=>({name,color,values:samples.map(p=>p[index]),dash:index===2?'6 4':''}));
    const figures=div('cx-facts',metricBox('Порог 0,50',dec(z.raw.mae,2),'ошибка подсчёта, чел.'),
      metricBox(`Порог ${dec(d.threshold,2)}`,dec(z.tuned.mae,2),'выбран по первым 55 с',z.tuned.mae<z.adjusted.mae?'better':''),
      metricBox('Порог и поправка',dec(z.adjusted.mae,2),'основной вход прогноза',z.tuned.mae>=z.adjusted.mae?'better':''));
    const improved=z.adjusted.mae<z.tuned.mae;
    cx('body').append(figures,lineChart(series,samples.map((_,i)=>`${i+77} с`),null),
      ribbon(`При ${cx('size').value} пикс. поправка ${improved?'уменьшила':'увеличила'} ошибку. На контроле в среднем ${dec(data.mean,1)} пешехода по разметке. Даже после настройки счётчик пропускает людей.`,improved?'':'warn'));
    const list=[['Штатный порог','raw'],['Настроенный порог','tuned'],['Порог и поправка','adjusted'],['Среднее обучения по разметке','constant']];
    const s=data.horizons['4'].scores;
    cx('extra').append(el('details',{class:'panel cx-detail'},el('summary',{text:'Два размера входа и вклад подсчёта в прогноз'}),
      div('cx-detail-body',p('Кадры одни и те же, исходное разрешение 960 × 540. Размер входа определяет масштаб обработки, без изменения исходного видео.'),
        table(['Метод','MAE при 640','MAE при 1280'],list.map(([name,k])=>[name,dec(report.station.measurement[k].mae),dec(report.station1280.measurement[k].mae)])),
        p(`Прогноз V2 на 4 с дал MAE ${dec(s.raw.mae)} со штатным входом, ${dec(s.v2.mae)} с поправкой, ${dec(s.labels.mae)} при подаче прошлой разметки. Это три раздельных обучения. Последняя проверка показывает, что меняется при более точных измерениях.`),
        p(`Применяем к сумме детекций, делённой на 5, множитель ${dec(d.slope)} и добавляем ${dec(d.intercept)}. Параметры подобраны только на первых 55 с. Ошибки на 33 с контроля считались относительно разметки активных пешеходов. Такую поправку нельзя переносить на другую камеру без новой проверки.`))));
    rows=[['Начало секунды','Разметка','Штатный порог','Настроенный порог','С поправкой','Вход YOLO','Этап'],
      ...data.series.map((r,i)=>[i,...r,cx('size').value,i<55?'Обучение':i<77?'Калибровка':'Контроль'])];
  }


  function traceView(){
    const options=mainKeys();
    if(!options.includes(method))method='v3';
    if(!options.includes(compare)||compare===method)compare=method==='average'?'last':'average';
    const dates=Array.from(new Set(row.points.map(pt=>pt[0])));
    const initial=!dates.includes(day);
    if(initial)day=singapore?row.peak_day:dates[0];
    const points=row.points.filter(pt=>pt[0]===day);
    const peak=pts=>pts.reduce((a,b)=>a[2]>=b[2]?a:b);
    if(singapore&&initial)iPoint=points.indexOf(peak(points));
    iPoint=Number.isInteger(iPoint)?Math.min(Math.max(0,iPoint),points.length-1):0;
    const ref=points[iPoint];
    const val=(k,pt)=>pt[3+row.columns.indexOf(k)];
    const render=(k,color,dash)=>({name:short[k],values:points.map(pt=>val(k,pt)),color,dash});
    const lines=[{name:'Факт',values:points.map(pt=>pt[2]),color:colors.fact,width:3},
      render(compare,colors.baseline,'6 5'),render(method,colors.v3,'')];
    const change=i=>{
      iPoint=i;draw();
      cx('point').focus({preventScroll:true});
    };
    const select=(title,values,selected,fn)=>{
      const node=el('select',{'aria-label':title,onchange:e=>{fn(e.target.value);draw();}});
      pick(node,values,selected);
      return el('label',{},title,node);
    };
    const dropdown=options.map(k=>[k,names[k]]);
    const choices=div('cx-picks cx-series-choices',
      dates.length>1?select('Дата',dates.map(t=>[t,date(t)+(singapore?' / пик '+dec(peak(row.points.filter(pt=>pt[0]===t))[2],1):'')]),day,v=>{day=v;iPoint=0;}):null,
      select('Модель',dropdown,method,v=>{method=v;}),
      select('Сравнение',dropdown.filter(([k])=>k!==method),compare,v=>{compare=v;}));
    const when=station?'Контрольный отрезок':date(day);
    const note=singapore?join(day===row.peak_day?'Дата с наибольшим фактом выбрана для иллюстрации':'Пример выбранного дня',
      row.example_only?'Архивные примеры':dates.length+' дн. с парами',`В общей MAE учтено ${row.n} пар`):
      'На оси — начало целевого интервала. Для каждой точки использован свой момент выдачи.';
    heading(place()+' / '+when,note,horizon(h)+' вперёд');
    const plot=lineChart(lines,points.map(pt=>time(pt[1])),iPoint,change);
    const point=el('input',{type:'range',min:'0',max:points.length-1,step:'1',id:'cx-point',
      'aria-label':'Целевой интервал','aria-valuetext':range(ref[1]),value:iPoint});
    point.oninput=()=>{
      iPoint=Number(point.value);
      const preview=lineChart(lines,points.map(pt=>time(pt[1])),iPoint,change);
      cx('body').querySelector('.cx-plot').replaceWith(preview);
      cx('current').textContent=range(points[iPoint][1]);
      point.setAttribute('aria-valuetext',range(points[iPoint][1]));
      cx('reading').replaceChildren(...reading(points[iPoint]));
      sync();
    };
    function reading(r){
      const a=r[1]-Number(h)+1;
      const t=station?time(a):`${a<0?'накануне ':''}${clock((a+96)%96)}`;
      const note=key=>`${dec(val(key,r))} чел.`;
      const k=row.choices[row.points.indexOf(r)];
      const selection=(method==='v3'||compare==='v3')?' V3 выбрала «'+names[k]+'».':'';
      const zero=Math.abs(val(method,r)-val(compare,r))<1e-7;
      return [div('cx-facts',metricBox('Факт',dec(r[2]),'чел. в среднем'),
        metricBox(short[method],note(method),'ошибка '+dec(Math.abs(val(method,r)-r[2])),'accent'),
        metricBox(short[compare],note(compare),'ошибка '+dec(Math.abs(val(compare,r)-r[2])))),
        p(`Прогноз выдан в ${t} на ${range(r[1])}.${selection}${zero?' Прогнозы совпали.':''}`)];
    }
    const track=div('cx-slider',label('Цель'),point,el('strong',{id:'cx-current',text:range(ref[1])}));
    const facts=div('cx-reading',...reading(ref));facts.id='cx-reading';
    cx('body').append(choices,plot,track,facts);
    if(row.example_only)cx('extra').append(ribbon('Без местной детализации доступны первый день и день с самым высоким фактом. Общая оценка включает все даты. Как открыть остальные дни, описано в docs/ROBUST.md.','warn'));
    rows=[['Объект','Дата','Начало цели','Горизонт','Факт',...row.columns.map(k=>names[k]),'Способ V3'],
      ...row.points.map((pt,i)=>[place(),pt[0],time(pt[1]),horizon(h),...pt.slice(2),names[row.choices[i]]])];
  }
  function visitsView(){
    const v=data.visits,m=v.means;
    const keys=['adaptive','v2','v3','first','last_slot','best'].filter(k=>k in m);
    const title={...short,first:station?'Сразу':'Всегда в 12:00',last_slot:station?'Через 12 с':'Всегда в 15:00',best:'Минимум по факту'};
    heading(station?'Выбор отрезка на вокзале':place()+' / Время визита',
      station?'Два отдельных окна по 16 с. Проверка механики выбора.':
        `Каждый раз в 12:00 выбираем один час до 16:00. Дней с полным окном — ${v.cases.length}.`,
      station?'Длина 4 с':'Длина 1 ч');
    const valid=keys.filter(k=>k!=='best');
    const min=Math.min(...valid.map(k=>m[k])),max=Math.max(...keys.map(k=>m[k]));
    const list=div('cx-bars',div('cx-bar-title',strong('Средний фактический пик, чел.'),label('Меньше — лучше')));
    for(const k of keys)list.append(bar(title[k],m[k],max,k==='best'?'ориентир':m[k]===min?'минимум':'',null,false,k!=='best'&&m[k]===min));
    const best=valid.filter(k=>Math.abs(m[k]-min)<1e-7).map(k=>title[k]);
    const explanation=div('cx-focus',label('НИЗКИЙ ПИК','cx-kicker'),div('cx-number',strong(dec(min,2)),label('чел.')),
      strong(best.join(' и ')),p('Сравниваем максимум из четырёх средних за выбранный отрезок. «Минимум по факту» использует будущее и служит только ориентиром.'));
    const visitTitle=station?'Секунда выдачи':'Дата';
    const location=(r,k)=>time(r.start+r.choices[k]);
    cx('body').append(div('cx-pair',list,explanation),
      ribbon(station?'Этот опыт не моделирует реальный визит на вокзал. На 110 секундах нельзя оценить визит длиной в час.':
        'Решение учитывает верхнюю границу интервала прогноза, затем ожидаемый пик. При равенстве берём более раннее время. Точность отдельных прогнозов и качество такого выбора могут различаться.'));
    const headers=[visitTitle,...keys.map(k=>title[k])];
    const tag=r=>station?time(r.start):date(r.date);
    cx('extra').append(el('details',{class:'panel cx-detail'},el('summary',{text:'Время начала и фактический пик каждого варианта'}),
      div('cx-detail-body',p('В каждой ячейке указаны начало отрезка и максимальная загрузка, чел.'),
        table(headers,v.cases.map(r=>[tag(r),...keys.map(k=>location(r,k)+' / '+dec(r.peaks[k],2))])))));
    rows=[[visitTitle,'Вариант','Начало','Фактический пик'],
      ...v.cases.flatMap(r=>keys.map(k=>[tag(r),title[k],location(r,k),r.peaks[k]]))];
  }



  let sampleRequest=null;
  function clearFrames(){
    if(sampleRequest)sampleRequest.abort();
    sampleRequest=null;
    cx('sample')?.remove();
  }
  window.addEventListener('pagehide',clearFrames);
  window.addEventListener('pageshow',e=>{if(e.persisted&&report&&view==='sample')draw();});

  function sampleView(){
    const size=Number(cx('size').value),threshold=data.detector.threshold;
    heading('Кадры вокзала / MOT20-02','Пять кадров за одну секунду. Счётчик работает на исходном кадре, показана уменьшенная копия.',`Вход ${size} пикс.`);
    const output=div('cx-proof');output.id='cx-sample';
    const second=el('select',{id:'cx-second'});
    const options=['77','92','109'].map(s=>[s,`${s}–${Number(s)+1} с`]);
    pick(second,options,params.get('second')||'77');
    const message=p('Для загрузки нужны интернет и локальные веса YOLOv8n. До 2,67 МБ данных из архива, без записи видео.');
    message.setAttribute('role','status');
    const fetchButton=btn('Загрузить 5 кадров и проверить',load,'btn primary');
    fetchButton.id='cx-fetch';
    const discard=btn('Убрать кадры',reset,'btn');discard.hidden=true;discard.id='cx-discard';
    cx('body').append(div('cx-picks',el('label',{},'Фрагмент',second),fetchButton,discard),message,output);
    message.classList.add('cx-proof-message');
    cx('csv').disabled=true;
    second.onchange=()=>{params.set('second',second.value);reset();sync();};
    function reset(){
      if(sampleRequest)sampleRequest.abort();
      sampleRequest=null;output.replaceChildren();discard.hidden=true;
      cx('csv').disabled=true;rows=[];message.textContent='Кадры в окне очищены. Новый запрос к архиву выполняется только по кнопке.';
    }
    async function load(){
      reset();
      const controller=new AbortController();sampleRequest=controller;
      const sec=Number(second.value);
      fetchButton.disabled=true;second.disabled=true;message.textContent='Получаю фрагмент и сверяю подсчёты…';
      try{
        const result=await api('/api/admin/experiment/station/frames',{method:'POST',body:{second:sec,size},signal:controller.signal});
        if(controller.signal.aborted)return;
        const pictures=await Promise.all(result.frames.map(async f=>{
          const img=new Image();img.src='data:image/jpeg;base64,'+f.image;await img.decode();return img;
        }));
        if(controller.signal.aborted)return;
        message.textContent=(result.match?'Суммы по всем порогам совпали.':'Есть расхождение с опубликованными суммами. Проверьте версии библиотек.')+
          ` Получено ${dec(result.bytes/1e6,2)} МБ. Видео не записывается.`;
        const canvas=el('canvas',{width:960,height:540,'aria-label':'Уменьшенный кадр с рамками обнаруженных людей'});
        const thresh=el('select',{id:'cx-proof-threshold'});
        const marks=[threshold,.5].filter((v,i,arr)=>arr.indexOf(v)===i);
        pick(thresh,marks.map(x=>[String(x),dec(x,2)]),String(threshold));
        const frames=div('tabs');frames.id='cx-frames';
        let frame=0;
        const counts=div('cx-proof-values');
        for(let i=0;i<5;i++)frames.append(el('button',{'data-value':String(i),text:String(i+1),type:'button'}));
        output.append(div('cx-proof-layout',canvas,div('cx-proof-readout',strong('Кадр внутри секунды'),frames,
          el('label',{},'Порог уверенности',thresh),counts)),
          p('Рамки показывают срабатывания YOLO. Поправка к числу людей здесь отключена. В разметке учтены активные пешеходы, включая частично закрытых. Источник MOT20-02, Dendorfer и соавторы, CC BY-NC-SA 3.0.'));
        function paint(){
          const chosen=result.thresholds.indexOf(Number(thresh.value)),f=result.frames[frame];
          const seen=f.boxes.filter(b=>b[4]>chosen);
          const ctx=canvas.getContext('2d');
          ctx.drawImage(pictures[frame],0,0,960,540);ctx.strokeStyle='#51ffd0';ctx.lineWidth=2;
          for(const [x,y,x2,y2] of seen)ctx.strokeRect(x,y,x2-x,y2-y);
          counts.replaceChildren(p(`Кадр № ${f.frame}`),
            strong('YOLO в кадре — '+seen.length),
            p('Среднее по 5 кадрам'),strong(dec(result.counts[chosen]/5,2)+' чел.'),
            p('Разметка по 25 кадрам'),strong(dec(result.truth,2)+' чел.'));
        }
        bindGroup('cx-frames','0',k=>{frame=Number(k);paint();});thresh.onchange=paint;paint();
        discard.hidden=false;cx('csv').disabled=false;
        rows=[['Кадр','Секунда','Размер входа',...result.thresholds.map(v=>'Порог '+dec(v,2))],
          ...result.frames.map(f=>[f.frame,sec,size,...result.thresholds.map((_,i)=>f.boxes.filter(b=>b[4]>i).length)])];
      }catch(e){if(!controller.signal.aborted)message.textContent=e.message;}
      finally{if(!controller.signal.aborted){fetchButton.disabled=false;second.disabled=false;sampleRequest=null;}}
    }
  }

  function protocol(){
    const source=cx('source');
    const list=summary?Object.values(refs):[refs[station?'station':singapore?'robod':'office']];
    source.replaceChildren(...list.map(entry=>div('cx-reference',href(entry))));
    if(summary){
      source.append(p('Горизонты здесь календарные. Два опыта на аудиториях зафиксированы до расчёта V3. Офис и библиотека уже анализировались. Вокзал доступен на отдельной вкладке в секундах.'));
    }else{
      if(station){
        source.append(p('Dendorfer и соавторы, 2020. Видеозапись MOT20-02 без нанесённых рамок, 960 × 540, 25 кадров в секунду. Взяты первые 110 полных секунд, всего 550 кадров для YOLOv8n на процессоре. Число пешеходов по разметке класса 1 с флагом 1 усреднено по 25 кадрам каждой секунды. Это число активных пешеходов в кадре, оно не равно числу всех посетителей вокзала.'),
          p('Обучение на первых 55 с, калибровка на следующих 22 с, проверка на последних 33 с. Основной вход прогноза — YOLO с выбранным порогом и линейной поправкой. Версия с входом 1280 добавлена после оценки 640. Календарная V1 здесь неприменима.'),
          href(['Протокол MOT20','https://arxiv.org/abs/2003.09003']),' / ',href(['CC BY-NC-SA 3.0','https://creativecommons.org/licenses/by-nc-sa/3.0/']));
      }else{
        if(singapore){
          source.append(p('Tekler и соавторы, 2022. Использованы время и ручные подсчёты по камерам, опубликованные авторами. Три замера по пять минут усреднены за четверть часа. Наша модель YOLO на этом объекте не проверялась. Часовой пояс Сингапура.'),
            p('В дневном срезе оба интервала попадают в 09:00–21:00. Для библиотеки это часы работы, для аудиторий — общее окно сравнения. Даты съёмок идут с перерывами. Пропущенные дни не считаются пустыми.'),
            href(['Статья об измерениях ROBOD','https://doi.org/10.1007/s12273-022-0925-9']));
        }else source.append(p('Камера одного офиса, 2016 год. YOLOv8n, порог 0,50. Вход — среднее пяти измерений за 15 минут, факт — среднее по разметке университета. Даты проверки уже использованы для разбора ошибок V1.'),
          p('We thank the University of Edinburgh for the use of the low resolution video and ground truth data.'),
          href(['CC BY-NC-SA 3.0','https://creativecommons.org/licenses/by-nc-sa/3.0/']),' / ',el('a',{href:'/office',text:'Эксперимент одной камеры'}));
        source.append(table(['Блок','Первый день','Последний день','Дней','Интервалов'],
          data.dates.map((a,i)=>[['Обучение','Калибровка','Контроль'][i],date(a[0]),date(a.at(-1)),String(a.length),String(data.split[i])])));
      }
    }
    source.append(p('V1 объединяет пять моделей. V2 оценивает типичный уровень и коэффициент, с которым сохраняется текущее отклонение. V3 выбирает прогноз с наименьшей ошибкой по последним завершённым парам на той же дальности. Оценка смотрит максимум на 48 пар и три дня назад. Если пар меньше пяти, используется V2.'),
      p('Одна пара — последний доступный замер и целевой интервал. MAE измеряется в людях и допускает дробные значения. Перекрывающиеся пары зависимы.'),
      station?p('При выдаче прогноза в конце секунды 77–78 с горизонт 4 с соответствует среднему за 81–82 с.'):p('При выдаче в 12:00 горизонт 1 ч соответствует среднему с 12:45 до 13:00. В Сингапуре при выборе части дня ограничиваются пары калибровки и контроля. Все методы обучены на тех же полных датах.'),
      p('Повторный расчёт работает без камеры и загрузки видео. Для Сингапура нужны локальные суммы ROBOD. При их отсутствии приложение покажет, какие проверки пропущены.'),
      el('a',{href:'/api/experiment/comparison',download:'prostor-comparison.json',text:'Скачать расчёты JSON'}));
  }
  function sync(){
    const q=new URLSearchParams({room,view});
    if(['scores','trace'].includes(view))q.set('h',h);
    if(singapore&&view!=='visits')q.set('span',cx('span').value);
    if(station)q.set('size',cx('size').value);
    if(summary)q.set('truth',cx('truth').value);
    if(view==='sample')q.set('second',cx('second').value);
    if(!summary&&['trace','scores'].includes(view))q.set('method',method);
    if(view==='trace'){
      q.set('base',compare);q.set('day',day);q.set('i',String(iPoint));
    }
    history.replaceState(null,'','/comparison?'+q.toString());
    filename='prostor-'+[room,view,q.get('h'),q.get('size'),q.get('span'),q.get('truth')].filter(Boolean).join('-');
  }
  function setRoom(r){
    room=r;view='scores';method='v3';compare='average';day='';iPoint=0;
    draw();
  }
  function draw(){
    clearFrames();cx('csv').disabled=false;
    station=room==='station'; summary=room==='summary';singapore=summary||['library','room1','room2'].includes(room);
    data=report[summary?'office':station&&cx('size').value==='1280'?'station1280':room];
    const allowed=['scores'];
    if(!summary)allowed.push('trace','visits');
    if(room==='office')allowed.push('diagnosis');
    if(station)allowed.push('detector');
    if(station&&cx('check'))allowed.push('sample');
    if(!allowed.includes(view))view='scores';
    for(const b of cx('view').querySelectorAll('button'))b.hidden=!allowed.includes(b.dataset.value);
    cx('view').hidden=summary;
    cx('truth-label').hidden=!summary;
    cx('span-label').hidden=!singapore||view==='visits';
    cx('size-label').hidden=!station;
    cx('h-label').hidden=!['scores','trace'].includes(view);
    const slots=Object.keys(data.horizons);
    if(!slots.includes(h))h='4';
    pick(cx('h'),slots.map(k=>[k,horizon(k)]),h);
    toggleGroup(cx('rooms'),room);toggleGroup(cx('view'),view);
    row=(summary?data.horizons:chooseReport(data))[h];
    cx('body').replaceChildren();cx('extra').replaceChildren();
    if(summary)summaryView();
    else ({scores:rankView,trace:traceView,diagnosis:whyOffice,detector:detectorView,sample:sampleView,visits:visitsView})[view]();
    protocol();sync();
  }
  async function replay(){
    const output=cx('verified'),button=cx('check');
    output.className='cx-ribbon';output.hidden=false;
    output.textContent='Обучаю модели заново в памяти и сверяю числовой отчёт. Можно продолжить просмотр.';
    button.disabled=true;
    try{
      const result=await api('/api/admin/experiment/comparison',{method:'POST'});
      const checks=Object.entries(result.rooms);
      const format=value=>checks.filter(([,v])=>v===value).map(([k])=>k==='station'?'Вокзал 640':k==='station1280'?'Вокзал 1280':rooms[k]).join(', ');
      const failed=format(false),missing=format(null);
      output.textContent=`За ${dec(result.seconds,1)} с совпало расчётов ${checks.filter(([,v])=>v===true).length} из ${checks.length}.`+
        (missing?` Нет локальных сумм для повторения. Пропущены ${missing}.`:'')+
        (failed?` Расхождения обнаружены для ${failed}.`:'');
      if(failed||missing)output.classList.add('warn');
    }catch(e){output.classList.add('warn');output.textContent=e.message;}
    finally{button.disabled=false;}
  }
  function init(){
    cx('truth').value=['occupied','empty'].includes(params.get('truth'))?params.get('truth'):'mae';
    cx('truth').onchange=draw;
    cx('span').value=params.get('span')==='all'?'all':'day';
    cx('size').value=params.get('size')==='1280'?'1280':'640';
    bindGroup('cx-rooms',room,setRoom);
    bindGroup('cx-view',view,v=>drill(v));
    cx('h').onchange=()=>{h=cx('h').value;iPoint=0;draw();};
    cx('span').onchange=()=>{iPoint=0;draw();};
    cx('size').onchange=draw;
    cx('link').onclick=async()=>{
      try{await navigator.clipboard.writeText(location.href);toast('Ссылка на текущий экран скопирована');}
      catch{window.prompt('Скопируйте адрес при запущенном приложении',location.href);}
    };
    cx('csv').onclick=()=>csv(rows,filename+'.csv');
    if(cx('check'))cx('check').onclick=replay;
    if(cx('stop')){
      cx('stop').onclick=()=>cx('confirm').showModal();
      cx('cancel').onclick=()=>cx('confirm').close();
      cx('end').onclick=async()=>{
        cx('end').disabled=true;
        try{
          await api('/api/admin/experiment/office/finish',{method:'POST',headers:{'X-Prostor-Action':'finish-office'}});
          cx('confirm').close();$('cx').hidden=true;
          setMessage(cx('message'),'Показ завершён. Для повторного запуска откройте start-compare.cmd.','success');
          document.querySelector('.cx-head .row').hidden=true;
        }catch(e){cx('confirm').close();cx('end').disabled=false;toast(e.message);}
      };
    }
    draw();
    cx('message').textContent='';$('cx').hidden=false;
  }
  loginReady.then(()=>api('/api/experiment/comparison')).then(value=>{
    report=value;init();
  }).catch(error=>{setMessage(cx('message'),'Ошибка сравнения. '+error.message,'error');});
})();
