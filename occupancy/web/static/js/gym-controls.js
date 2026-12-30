'use strict';
// Независимый расчёт на фиксированных неделях. Не меняет выбор из 13 исходных моделей.
const gymControls=(()=>{
  const names={
    adaptive:'V1. Комбинация прогнозов',average:'Среднее за обучение',median:'Медиана за обучение',
    last:'Последнее измерение',robust_level:'V2. Уровень и отклонение',recent_choice:'V3. Выбор по ошибкам'
  };
  let report,loading,selected;
  const at=(m,h)=>h?m.at[h]:m;
  function check(extra){
    if(G.csv_sha256!==extra.csv_sha256 || G.windows.length!==extra.windows.length)
      throw Error('Разные данные Campus Gym.');
    extra.windows.forEach((w,i)=>{
      const original=G.windows[i],base=original.models.adaptive;
      if(w.test_start!==original.test_start || w.end!==original.end)
        throw Error('В сводках различаются даты теста.');
      for(const method of Object.keys(names).slice(1)){
        const m=w.models[method];
        if(!m||['',...Object.keys(base.at)].some(h=>at(base,h).pairs!==at(m,h)?.pairs))
          throw Error('В сводках различается количество сравниваемых пар.');
      }
    });
    return extra;
  }
  function draw(){
    const h=$('horizon').value,ws=effectiveWindows();
    const rows=Object.entries(names).map(([id,name])=>{
      const records=ws.map(w=>at(id==='adaptive'?w.models.adaptive:
        report.windows[G.windows.indexOf(w)].models[id],h));
      return {id,name,records,...multi(records,['mae','rmse','bias','coverage','interval_width']),
        pairs:sum(records.map(m=>m.pairs))};
    }).sort((a,b)=>a.mae-b.mae);
    const [best]=rows,v1=rows.find(r=>r.id==='adaptive'),mean=rows.find(r=>r.id==='average');
    const won=ws.filter((_,i)=>v1.records[i].mae<mean.records[i].mae).length;
    const delta=mean.mae-v1.mae;
    const week=ws.length===1?weekLabel(ws[0]):'Все 8 недель';
    const scale=h?lead(h):'Все 96 сроков';
    const period=h?'За '+lead(h)+' до конца интервала':'Все сроки от 15 минут до суток';
    const gap=delta===0?'V1 и среднее равны по MAE.':'Ошибка V1 на '+num(Math.abs(delta),3)+' чел. '+
      (delta>0?'меньше':'больше')+', чем у среднего.';
    $('gc-when').textContent=week+'  /  '+scale+'  /  Пар на метод — '+num(best.pairs,0);
    $('gc-result').textContent='Наименьшая MAE у метода «'+best.name+'»';
    $('gc-summary').textContent=gap+(ws.length===1?'':won===ws.length?' V1 точнее во все восемь недель.':
      'Недель, в которых V1 точнее среднего, — '+won+' из '+ws.length+'.');
    $('gc-width').hidden=!!h;
    $('gc-rows').replaceChildren(...rows.map((r,i)=>{
      const bar=el('span',{class:'bar'},el('i',{style:'--w:'+100*r.mae/(rows.at(-1).mae||1)+'%'}),el('b',{},num(r.mae,3)));
      const tds=cells(r.name,bar,num(r.rmse,3),(r.bias>0?'+':'')+num(r.bias,3),pct(r.coverage,1));
      if(!h)tds.push(el('td',{},num(r.interval_width,2)));
      tds.forEach((cell,j)=>cell.dataset.title=['Метод','MAE, чел.','RMSE, чел.','Смещение','Покрытие','Ширина, чел.'][j]);
      return el('tr',{class:i===0?'selected':''},...tds);
    }));
    $('gc-caption').textContent=period+'. '+(ws.length>1?'У недель равный вес. ':'')+
      'Меньше MAE — точнее прогноз. Покрытие оценивается при ориентире 80 %.';
    const url=new URL(location.href);
    if(h)url.searchParams.set('lead',h);else url.searchParams.delete('lead');
    if(ws.length===1)url.searchParams.set('week',ws[0].test_start);else url.searchParams.delete('week');
    url.hash='controls';
    window.history.replaceState(null,'',url);
    selected={h,ws,rows};
    $('metrics-csv').disabled=false;
    $('cx-png').disabled=false;
    $('gc-screen').toggleAttribute('data-snapshot-panel',true);
    $('gc-screen').hidden=false;
    setMessage($('gc-error'),'');
  }
  async function show(){
    try{
      if(!report){
        loading=loading||api('/static/gym-controls.json').then(check);
        report=await loading;
      }
      if(view==='controls'&&set==='gym')draw();
    }catch(e){
      loading=null;
      setMessage($('gc-error'),'Сравнение недоступно. '+e.message,'error');
    }
  }
  function toggle(enabled){
    $('gc-screen').hidden=true;
    $('gc-screen').removeAttribute('data-snapshot-panel');
    $('metrics-csv').disabled=enabled;
    $('cx-png').disabled=true;
    $('cx-png').hidden=!enabled;
    $('gym-json').hidden=enabled;
    $('candidate').parentElement.hidden=enabled;
    $('data-note').textContent=enabled?'Дополнительная проверка на тех же датах. Не влияет на исходный выбор модели.':
      num(G.rows,0)+' исходных строк, 8 тестовых недель, '+labels().length+' методов, реальные измерения';
    if(enabled)show();
  }
  function save(){
    if(!selected)return;
    const {h,ws,rows}=selected;
    const out=[['Неделя с','Неделя по','Метод','Горизонт','MAE','RMSE','Смещение','Покрытие, доля','Ширина, чел.','Пар','Источник']];
    ws.forEach((w,i)=>rows.forEach(r=>{
      const q=r.records[i];
      out.push([w.test_start,w.end,r.name,h?lead(h):'Все',q.mae,q.rmse,q.bias,q.coverage,
        q.interval_width??'',q.pairs,'Campus Gym, nsrose7224, Kaggle, ODbL']);
    }));
    csv(out,'campus-controls-'+(h||'all')+'.csv');
  }
  return {toggle,save};
})();
