'use strict';
// Снимок состоит только из уже показанных элементов приложения.
// Перед сохранением пользователь проверяет картинку в локальном предпросмотре.
(() => {
  const item=id=>document.getElementById('snapshot-'+id);
  const dialog=document.getElementById('snapshot');
  const image=item('image'),status=item('status'),save=item('save');
  let original,mode='visible',result,objectUrl,turn=0,cssPromise;
  const tick=()=>new Promise(resolve=>requestAnimationFrame(resolve));

  function asData(blob){
    return new Promise((resolve,reject)=>{
      const reader=new FileReader();
      reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(reader.error);
      reader.readAsDataURL(blob);
    });
  }
  async function inlineStyles(){
    const rules=[];
    for(const sheet of document.styleSheets){
      if(sheet.href&&new URL(sheet.href).origin!==location.origin)continue;
      for(const rule of sheet.cssRules){
        if(rule.type!==CSSRule.FONT_FACE_RULE){
          if(rule.type!==CSSRule.IMPORT_RULE&&!/url\s*\(/i.test(rule.cssText))rules.push(rule.cssText);
          continue;
        }
        const match=/url\(["']?([^"')]+)["']?\)/.exec(rule.cssText);
        if(!match)continue;
        const url=new URL(match[1],sheet.href||location.href);
        if(url.origin!==location.origin||!url.pathname.startsWith('/static/fonts/'))continue;
        const response=await fetch(url,{mode:'same-origin',redirect:'error'});
        if(response.ok){
          const font=await asData(await response.blob());
          rules.push(rule.cssText.replace(match[0],'url("'+font+'")'));
        }
      }
    }
    return rules.join('\n')+'\n*{animation:none!important;transition:none!important;scroll-behavior:auto!important;scrollbar-width:none!important}';
  }
  function raster(node){
    const {width,height}=node.getBoundingClientRect();
    if(!width||!height)return null;
    let picture=node;
    if(node.localName!=='canvas'){
      const w=node.naturalWidth||node.videoWidth,h=node.naturalHeight||node.videoHeight;
      if(!w||!h)return null;
      picture=document.createElement('canvas');
      picture.width=w;picture.height=h;
      picture.getContext('2d').drawImage(node,0,0);
    }
    const copy=document.createElement('img');
    copy.id=node.id;copy.className=node.className;copy.style.cssText=node.style.cssText;
    copy.src=picture.toDataURL('image/png');
    copy.style.width=width+'px';copy.style.height=height+'px';
    return copy;
  }
  function clone(node){
    if(node.nodeType===Node.TEXT_NODE)return document.createTextNode(node.data);
    if(node.nodeType!==Node.ELEMENT_NODE||node.matches('script,style,dialog,template,iframe,object,embed,source,link,[hidden],input[type=hidden],input[type=password]'))return null;
    if(getComputedStyle(node).display==='none')return null;
    if(node.matches('canvas,img,video'))return raster(node);
    const copy=node.cloneNode(false);
    for(const a of [...copy.attributes]){
      if(/^on|^(href|src|srcset|action|formaction|data-url|poster|xlink:href)$/i.test(a.name))copy.removeAttribute(a.name);
    }
    if(node.localName==='input'){
      copy.setAttribute('value',['url','file'].includes(node.type)?'':node.value);
      copy.toggleAttribute('checked',node.checked);
    }else if(node.localName==='select'){
      copy.style.width=node.getBoundingClientRect().width+'px';
      const option=document.createElement('option');
      option.textContent=node.selectedOptions[0]?.textContent||'';
      option.setAttribute('selected','');copy.append(option);
    }else if(node.localName==='textarea'){
      copy.textContent=node.value;
    }else{
      for(const child of node.childNodes){
        const part=clone(child);
        if(part)copy.append(part);
      }
    }
    if(node.scrollLeft||node.scrollTop){
      for(const child of copy.children){
        if(child.style)child.style.translate=(-node.scrollLeft)+'px '+(-node.scrollTop)+'px';
      }
    }
    return copy;
  }
  function take(){
    const width=document.documentElement.clientWidth,height=innerHeight;
    const rail=document.getElementById('rail');
    const fixed=getComputedStyle(rail).position==='fixed';
    const bounds=rail.getBoundingClientRect();
    const body=document.createElement('body');
    body.append(clone(rail),clone(document.getElementById('main')));
    const area=Math.max(document.documentElement.scrollHeight,height);
    const target=document.querySelector('[data-snapshot-panel]')?.getBoundingClientRect();
    const panel=target?.width&&target.height ? {
      x:Math.floor(target.left),y:Math.floor(target.top+scrollY),
      w:Math.ceil(target.right)-Math.floor(target.left),h:Math.ceil(target.bottom+scrollY)-Math.floor(target.top+scrollY)
    }:null;
    return {body,width,height,area,fixed,scroll:window.scrollY,side:bounds.width,top:bounds.height,panel};
  }
  function clearImage(){
    if(objectUrl)URL.revokeObjectURL(objectUrl);
    image.removeAttribute('src');image.hidden=true;
    result=objectUrl=null;save.disabled=true;
  }
  async function paint(){
    if(!original)return;
    const thisTurn=++turn;
    clearImage();
    status.textContent='Готовлю снимок…';
    try{
      const s=original,cut=mode==='panel'?s.panel:null;
      const full=mode==='full'||!!cut,withMenu=!cut&&item('menu').checked;
      item('menu').closest('label').hidden=!!cut;
      const body=s.body.cloneNode(true);
      const dx=cut?cut.x:withMenu||!s.fixed?0:Math.round(s.side);
      const dy=cut?cut.y:withMenu||s.fixed?0:Math.max(0,Math.round(s.top-(full?0:s.scroll)));
      const height=full?s.area:s.height,w=cut?cut.w:s.width-dx,h=cut?cut.h:height-dy;
      const zoom=Math.min(2,Math.sqrt(15000000/(w*h)),9950/h,8000/w);
      if(zoom<.5)throw new Error('too long');
      const rail=body.querySelector('#rail'),main=body.querySelector('main');
      if(s.fixed){
        rail.style.height=height+'px';
        if(!full)main.style.transform='translateY(-'+s.scroll+'px)';
      }else if(!full)body.style.transform='translateY(-'+s.scroll+'px)';
      if(!withMenu)rail.style.visibility='hidden';
      const styles=document.createElement('style');
      styles.textContent=await (cssPromise??=inlineStyles());
      if(thisTurn!==turn)return;
      body.prepend(styles);
      const markup=new XMLSerializer().serializeToString(body);
      const size='width="'+s.width+'" height="'+height+'"';
      const svg='<svg xmlns="http://www.w3.org/2000/svg" '+size+'><foreignObject '+size+'>'+markup+'</foreignObject></svg>';
      const source=new Image();
      source.src=await asData(new Blob([svg],{type:'image/svg+xml;charset=utf-8'}));
      await source.decode();
      if(thisTurn!==turn)return;
      const canvas=document.createElement('canvas');
      canvas.width=Math.floor(w*zoom);canvas.height=Math.floor(h*zoom);
      const context=canvas.getContext('2d');
      context.fillStyle='#f4f6fb';context.fillRect(0,0,canvas.width,canvas.height);
      context.drawImage(source,dx,dy,w,h,0,0,canvas.width,canvas.height);
      const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
      if(thisTurn!==turn)return;
      if(!blob)throw new Error('PNG');
      result=blob;objectUrl=URL.createObjectURL(blob);image.src=objectUrl;
      image.hidden=false;image.parentElement.scrollTop=0;save.disabled=false;
      status.textContent=canvas.width+' × '+canvas.height+' пикселей. До сохранения файл остаётся в памяти.';
    }catch(error){
      if(thisTurn!==turn)return;
      console.warn('Снимок приложения',error.name);
      status.textContent=error.message==='too long'?'Страница слишком длинная. Выберите текущий экран.':
        'Браузер не смог создать снимок. В Windows можно выбрать область клавишами Win+Shift+S.';
    }
  }
  async function open(panel=false){
    if(document.querySelector('dialog[open]'))return;
    const menu=document.getElementById('rail');
    if(menu.classList.contains('open'))menu.querySelector('.menu')?.click();
    await document.fonts.ready;
    await tick();
    try{original=take();}
    catch{toast('Не удалось считать изображение из текущей вкладки. Попробуйте Win+Shift+S.');return;}
    const select=item('view').querySelector('[data-value="panel"]');
    if(select)select.hidden=!original.panel;
    mode=panel===true&&original.panel?'panel':'visible';
    toggleGroup(item('view'),mode);dialog.showModal();paint();
  }
  item('open').onclick=()=>open();
  const panelButton=document.getElementById('cx-png');
  if(panelButton)panelButton.onclick=()=>open(true);
  item('exit').onclick=()=>dialog.close();
  item('menu').onchange=paint;
  bindGroup('snapshot-view',mode,value=>{mode=value;paint();});
  dialog.addEventListener('close',()=>{turn++;original=null;clearImage();});
  save.onclick=()=>{
    if(!result)return;
    const url=new URL(location.href);
    const page=url.pathname.split('/').filter(Boolean).join('-')||'overview';
    const section=url.pathname==='/comparison'?
      ['room','view','h','span','size','truth','second'].map(k=>url.searchParams.get(k)).filter(Boolean).join('-'):
      url.pathname==='/office'?url.searchParams.get('step'):url.pathname==='/models'?url.hash.slice(1):'';
    const part=section&&/^[a-z0-9-]{1,60}$/.test(section)?'-'+section:'';
    download(result,'prostor-'+page+part+'-'+mode+'.png','image/png');dialog.close();
  };
  document.addEventListener('keydown',e=>{
    if(e.altKey&&e.shiftKey&&e.code==='KeyS'&&!e.ctrlKey&&!e.metaKey&&!e.repeat){
      e.preventDefault();open();
    }
  });
})();
