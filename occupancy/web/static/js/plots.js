'use strict';
Chart.defaults.font.family="'Sofia Sans','Segoe UI',sans-serif";
Chart.defaults.font.size=13;
Chart.defaults.color='#63718a';
Chart.defaults.animation=false;
Chart.defaults.maintainAspectRatio=false;
Chart.defaults.responsive=true;
Chart.defaults.plugins.legend.display=false;
Chart.defaults.plugins.tooltip.backgroundColor='#192443';
Chart.defaults.plugins.tooltip.bodySpacing=5;
Chart.defaults.plugins.tooltip.padding=12;

function line(name, values, color, extra={}) {
  return {label:name,data:values,borderColor:color,backgroundColor:color,borderWidth:2.5,
    tension:.2,cubicInterpolationMode:'monotone',pointRadius:0,pointHoverRadius:4,spanGaps:false,...extra};
}
function forecastSeries(obs,pred,lo,hi,base) {
  const datasets=[
    line('Нижняя граница',lo,'transparent',{showLine:true,borderWidth:0,pointHoverRadius:0,order:4}),
    line('Диапазон',hi,'transparent',{backgroundColor:'#6962eb25',fill:'-1',borderWidth:0,pointHoverRadius:0,order:4}),
    line('Факт',obs,jade,{order:1}),
    line('Прогноз',pred,accent,{order:2}),
  ];
  if(base)datasets.push(line(base.label,base.data,base.color||'#dd9543',{borderDash:[5,4],borderWidth:2,order:3}));
  return datasets;
}
function makePlot(id, labels, datasets, conf={}) {
  Chart.getChart(id)?.destroy();
  const marker={id:'marks',afterDatasetsDraw(chart) {
    const {ctx,chartArea:a,scales:{x}}=chart;
    for(const mark of conf.marks||[]) {
      if(mark.index==null||mark.index<0||mark.index>=labels.length)continue;
      let pos=x.getPixelForValue(mark.index);
      ctx.save();
      ctx.strokeStyle=mark.color||'#919ab2';ctx.lineWidth=1.2;
      if(!mark.solid)ctx.setLineDash([4,4]);
      ctx.beginPath();ctx.moveTo(pos,a.top);ctx.lineTo(pos,a.bottom);ctx.stroke();
      if(mark.text){
        ctx.fillStyle=mark.color||'#52607a';ctx.font='600 12px "Sofia Sans"';
        ctx.textAlign=pos>a.right-56?'right':'left';
        ctx.fillText(mark.text,pos+(ctx.textAlign==='right'?-5:5),a.top+8);
      }
      ctx.restore();
    }
  }};
  return new Chart($(id),{type:'line',data:{labels,datasets},plugins:[marker],options:{
    interaction:{mode:'index',axis:'x',intersect:false},
    onClick:(e,a,c)=>{
      if(!conf.pick)return;
      const i=c.scales.x.getValueForPixel(e.x);
      if(i>=0&&i<labels.length)conf.pick(i);
    },
    layout:{padding:{right:8,top:4}},
    plugins:{tooltip:{filter:i=>i.dataset.label!=='Нижняя граница',callbacks:{
      title:items=>items.length?(conf.labels||labels)[items[0].dataIndex]:'',
      label:item=>{
        let val=num(item.raw,1);
        if(item.dataset.label==='Диапазон')val=num(datasets[0].data[item.dataIndex],1)+'–'+val;
        return ' '+item.dataset.label+'  '+val+' чел.';
      },
    }}},
    scales:{
      x:{grid:{display:false},ticks:{maxRotation:0,autoSkip:true,maxTicksLimit:innerWidth<600?5:9,padding:7}},
      y:{beginAtZero:true,suggestedMax:conf.max,grace:'8%',border:{display:false},grid:{color:'#e9edf6'},
         ticks:{precision:0,maxTicksLimit:6,padding:8}},
    },
  }});
}
function chartKey(node, plot) {
  const on=node.querySelectorAll('button[data-lines]');
  for(const key of on){
    key.onclick=()=>{
      let yes=key.getAttribute('aria-pressed')!=='true';
      for(const i of key.dataset.lines.split(','))plot.setDatasetVisibility(+i,yes);
      key.setAttribute('aria-pressed',String(yes));plot.update();
    };
    if(key.getAttribute('aria-pressed')==='false')for(const i of key.dataset.lines.split(','))plot.setDatasetVisibility(+i,false);
  }
  plot.update();
}
function savePlot(id, title, caption, file) {
  const chart=$(id), out=document.createElement('canvas'), ctx=out.getContext('2d');
  out.width=Math.max(1100,chart.width);out.height=Math.round(out.width*chart.height/chart.width)+195;
  ctx.fillStyle='white';ctx.fillRect(0,0,out.width,out.height);
  ctx.fillStyle=ink;ctx.font='700 28px "Sofia Sans"';ctx.fillText(title,30,44,out.width-60);
  ctx.fillStyle='#56647c';ctx.font='19px "Sofia Sans"';ctx.fillText(caption,30,80,out.width-60);
  ctx.drawImage(chart,24,100,out.width-48,out.height-190);
  let x=30,y=out.height-44;
  const plot=Chart.getChart(id);
  for(const [idx,d] of plot.data.datasets.entries()){
    if(!plot.isDatasetVisible(idx)||d.label==='Нижняя граница')continue;
    ctx.fillStyle=d.label==='Диапазон'?'#d8d5ff':d.borderColor;ctx.fillRect(x,y-10,23,6);
    ctx.fillStyle=ink;ctx.font='18px "Sofia Sans"';ctx.fillText(d.label,x+31,y);
    x+=ctx.measureText(d.label).width+61;
  }
  out.toBlob(b=>download(b,file,'image/png'));
}
