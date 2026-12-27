'use strict';
const $ = id => document.getElementById(id);
const WORK = document.documentElement.dataset.workspace;
const STEP = Number(document.documentElement.dataset.step);
const TZ = document.documentElement.dataset.tz;
const ink = '#26375f', accent = '#594de0', jade = '#098777', gray = '#7b859e';
const paths = {
  link:'M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7 M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7',
  grid:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  history:'M3 12a9 9 0 1 1 3 6.7M3 5v7h6M12 7v5l3 2',
  chart:'M3 3v18h18M7 16v-4m5 4V7m5 9v-6',
  camera:'M3 5h12a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1M16 10l6-4v12l-6-4',
  signal:'M3 13h4l3-9 4 16 3-11 2 4h3',
  book:'M12 6C8 3 6 3 2 4v15c4-1 6-1 10 2 4-3 6-3 10-2V4c-4-1-6-1-10 2v15',
  logout:'M10 4H4v16h6 M10 12h11m-4-4 4 4-4 4',
  menu:'M3 6h18 M3 12h18 M3 18h18',
  box:'M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5 M12 12v10',
  lock:'M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3',
  close:'M6 6l12 12M18 6 6 18',
  arrow:'M4 12h16m-6-6 6 6-6 6',
  down:'M6 9l6 6 6-6',
  plus:'M4 12h16M12 4v16',
  minus:'M4 12h16',
  people:'M15 20v-1a5 5 0 0 0-5-5H7a5 5 0 0 0-5 5v1 M12 7.5a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0 M16 4a3.5 3.5 0 0 1 0 7 M17 14a5 5 0 0 1 5 5v1',
  clock:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l3 2',
  calendar:'M4 5h16v16H4z M8 3v4m8-4v4M4 10h16M8 15h3',
  spark:'M3 17l6-7 4 4 8-10M15 4h6v6',
  refresh:'M3 10a9 9 0 0 1 16-4l2 3M21 3v6h-6M21 14a9 9 0 0 1-16 4l-2-3M3 21v-6h6',
  save:'M5 3h12l4 4v14H3V3z M8 3v6h8V3M7 21v-7h10v7',
  download:'M4 15v5h16v-5M12 3v12m-5-5 5 5 5-5',
  undo:'M3 10h12a6 6 0 0 1 0 12h-2M9 4l-6 6 6 6',
  trash:'M3 6h18 M5 6l1 15h12l1-15 M9 6V3h6v3m-5 4v7m4-7v7',
  play:'M6 4v16l14-8z',
  pause:'M7 4v16M17 4v16',
  stop:'M5 5h14v14H5z',
  scan:'M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5M7 12h10',
  move:'M2 12h20M12 2v20M5 9l-3 3 3 3M9 5l3-3 3 3m4 4 3 3-3 3M9 19l3 3 3-3',
  info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 11v5m0-9v.1',
  check:'M4 12l5 5L20 6',
  pin:'M19 10c0 5-7 12-7 12S5 15 5 10a7 7 0 1 1 14 0M14 10a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
  eye:'M2 12Q12 -3 22 12Q12 27 2 12M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
  edit:'M3 21l5-1L21 7l-4-4L4 16z M14 6l4 4',
  expand:'M3 9V3h6 M15 3h6v6M3 15v6h6M15 21h6v-6',
};
function icon(name) {
  const ns='http://www.w3.org/2000/svg', svg=document.createElementNS(ns,'svg');
  const spec={viewBox:'0 0 24 24',fill:'none',stroke:'currentColor','stroke-width':'1.8','stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true',class:'icon'};
  Object.entries(spec).forEach(([k,v])=>svg.setAttribute(k,v));
  const path=document.createElementNS(ns,'path');path.setAttribute('d',paths[name]||paths.info);svg.append(path);return svg;
}
document.querySelectorAll('[data-ico]').forEach(n=>n.prepend(icon(n.dataset.ico)));
const STATUS = { free: 'Свободно', moderate: 'Умеренная загрузка', busy: 'Занято', unknown: 'Нет данных' };

async function api(url, options = {}) {
  if (options.body && typeof options.body !== 'string') {
    options.body = JSON.stringify(options.body);
    options.headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
  }
  const response = await fetch(url, options);
  if (!response.ok) {
    let detail = `Ошибка ${response.status}`;
    try {
      const data = await response.json();
      if (typeof data.detail === 'string') detail = data.detail;
      else if (Array.isArray(data.detail)) detail = 'Проверьте заполнение полей';
    } catch (_) { /* тело не JSON */ }
    throw new Error(detail);
  }
  return response.json();
}

function num(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return Number(value).toLocaleString('ru-RU', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function pct(value, digits = 0) {
  if (value === null || value === undefined) return '—';
  return `${num(value * 100, digits)} %`;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'icon') node.append(icon(value));
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children) if (child !== null && child !== undefined && child !== false) node.append(child);
  return node;
}

function setMessage(node, text, kind = '') {
  node.textContent = text || '';
  node.className = `msg ${kind}`.trim();
}


function explain(title, description) {
  const root=$('explain');
  root.querySelector('h2').textContent=title;
  root.querySelector('p').textContent=description;
  root.showModal();
}
document.querySelectorAll('#explain button').forEach(n=>n.addEventListener('click',()=>$('explain').close()));
document.querySelector('.menu').onclick=e=>e.currentTarget.setAttribute('aria-expanded',$('rail').classList.toggle('open'));
document.addEventListener('click',e=>{
  let t=e.target.closest('[data-help]');
  if(t) explain(t.dataset.heading||t.getAttribute('aria-label')||'Подсказка', t.dataset.help);
});
function tip(title, text) {
  return el('button',{class:'tip',type:'button','aria-label':title,'data-help':text,text:'?'});
}
function sub(message) {return el('p',{class:'note',text:message});}
function empty(text) {return el('div',{class:'empty',text});}
function metric(label,value,caption,info,lit=false) {
  return el('div',{class:'kpi'+(lit?' lit':'')},
    el('div',{class:'label'},label,info&&tip(label,info)),el('strong',{text:value}),el('p',{text:caption}));
}
function options(node, list, selected) {
  node.replaceChildren(...list.map(([val,title])=>new Option(title,String(val))));
  if (selected!=null) node.value=String(selected);
}
function pad(n){return String(n).padStart(2,'0');}
function isoDay(date) {return date.split('-').reverse().join('.');}
function today(offset=0) {
  return new Intl.DateTimeFormat('sv-SE',{timeZone:TZ}).format(new Date(Date.now()+offset*86400000));
}
function toggleGroup(parent, value) {
  parent.querySelectorAll('[data-value]').forEach(b=>b.setAttribute('aria-pressed',String(value)===b.dataset.value));
}
function bindGroup(id, initial, fn) {
  let parent=$(id);
  toggleGroup(parent,initial);
  parent.addEventListener('click',e=>{
    let b=e.target.closest('[data-value]');
    if(!b)return;
    toggleGroup(parent,b.dataset.value);fn(b.dataset.value);
  });
}
let toastTimer;
function toast(message){
  clearTimeout(toastTimer);
  $('toast').textContent=message;
  $('toast').hidden=false;
  toastTimer=setTimeout(()=>$('toast').hidden=true,4400);
}
function download(data, file, type) {
  const url=URL.createObjectURL(new Blob([data],{type}));
  const a=el('a',{href:url,download:file});a.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
}
function csv(rows,file) {
  const field=v=>{
    let raw=v==null?'':typeof v==='number'?String(v).replace('.',','):String(v);
    if(typeof v==='string' && /^[\s]*[=+@-]/.test(raw)) raw="'"+raw;
    return '"'+raw.replaceAll('"','""')+'"';
  };
  download('\ufeff'+rows.map(line=>line.map(field).join(';')).join('\r\n'), file, 'text/csv;charset=utf-8');
}
const loginReady=(async()=>{
  if (!location.hash.startsWith('#local=')) return;
  const token=location.hash.slice(7);
  history.replaceState(null,'',location.pathname+location.search);
  try{
    await api('/admin/local',{method:'POST',body:{token}});
    if(!document.querySelector('.rail-foot form'))location.reload();
  }catch(e){toast(e.message);}
})();
