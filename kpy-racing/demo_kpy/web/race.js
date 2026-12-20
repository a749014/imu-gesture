'use strict';
const race=(()=>{
  const by=id=>document.getElementById(id);
  const names=['巡航','加速','刹车','顺时针漂移 360°','逆时针漂移 360°','氮气加速','鸣笛','左换道','右换道','绕桩'];
  const cues=['','向上滑','向下滑','顺时针画圈','逆时针画圈','双击','单击','向左滑','向右滑','连续左右滑'];
  const icons=['','↑','↓','↻','↺','⇈','◎','←','→','↔'];
  const animate=by('animateCar'),status=by('raceStatus'),stage=by('stage');
  let canvas=by('track'),engine,webgl=false,raf=0,started=0,lastRender=-1,origin=0,spin=0;
  let action=0,lane=0,lastGesture=0,path=[],trailTime=0,lastD=0,still=null,completed=0,audio;
  let quality=Math.min(devicePixelRatio||1,1.45),slow=0,prevTick=0,hiddenAt=null;
  const sky=NeonArt.sky();
  const duration=Circuit.duration;
  const buttons=[];
  const text=(node,value)=>{if(node.textContent!==String(value))node.textContent=value;};
  animate.checked=!matchMedia('(prefers-reduced-motion: reduce)').matches;
  function mode(){
    text(by('driveMode'),(webgl?'WebGL 3D':I18N.t('2D 兼容'))+'  /  '+(animate.checked?I18N.t('动态'):I18N.t('静态箭头')));
    text(by('viewLabel'),webgl?'3D  /  CHASE':'2D  /  LITE');
  }
  function size(){
    if(!engine)return;
    const r=stage.getBoundingClientRect();
    const k=Math.min(quality,1550/Math.max(1,r.width),930/Math.max(1,r.height));
    engine.size(Math.max(2,Math.round(r.width*k)),Math.max(2,Math.round(r.height*k)));
    if(!document.hidden)draw(performance.now(),true);
  }
  function fallback(){
    const fresh=canvas.cloneNode(false);canvas.replaceWith(fresh);canvas=fresh;
    engine=neon2D(canvas,sky);webgl=false;mode();size();
  }
  try{
    if(new URLSearchParams(location.search).has('lite'))throw Error('lite');
    engine=neon3D(canvas,window.THREE,sky);webgl=true;
    canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();fallback()},{once:true});
  }catch(err){console.info('2D 兼容模式',err.message);fallback();}
  function unlock(){
    try{
      if(!audio&&window.AudioContext)audio=new AudioContext();
      if(audio?.state==='suspended')audio.resume().catch(()=>{});
    }catch{}
  }
  document.addEventListener('pointerdown',unlock,{once:true});
  function horn(){
    if(audio?.state!=='running')return;
    for(const f of [392,494]){
      const o=audio.createOscillator(),g=audio.createGain(),t=audio.currentTime;
      o.type='triangle';o.frequency.value=f;
      g.gain.setValueAtTime(.001,t);g.gain.linearRampToValueAtTime(.10,t+.03);g.gain.exponentialRampToValueAtTime(.001,t+.37);
      o.connect(g);g.connect(audio.destination);o.start(t);o.stop(t+.4);
    }
  }
  function hud(q){
    const km=Math.round(q.speed*3.6);
    text(by('speed'),km);text(by('gear'),km<26?1:km<55?2:km<87?3:km<122?4:km<157?5:6);
    text(by('nitroText'),I18N.t(q.boost>.01?'喷射中':'就绪'));
    stage.style.setProperty('--charge',String(1-.9*q.boost));
    stage.style.setProperty('--surge',String(Math.min(1,q.boost*1.3+(q.id===1?.47*Math.sin(q.p*Math.PI):0))));
    const bar=by('coneMeter');bar.hidden=q.id!==9&&q.time>=completed;
    if(!bar.hidden){
      const n=q.id===9?q.pass:4;
      text(bar,n===4?I18N.t('完美绕桩  4/4'):I18N.t('绕桩  {n}/4',{n}));
    }
    if(q.id===9)text(status,I18N.t('S 形绕桩'));
    if(!action&&!still&&q.time>=completed)text(status,I18N.t('持续巡航'));
    text(by('viewLabel'),webgl?(q.lift>.45?'3D  /  AERIAL':'3D  /  CHASE'):'2D  /  LITE');
  }
  function mark(i){buttons.forEach((b,j)=>b.classList.toggle('running',i===j+1));}
  function tick(ms){
    raf=0;
    if(!animate.checked||document.hidden)return;
    if(ms-lastRender>=15){
      const dt=ms-prevTick;
      if(prevTick&&dt>32&&dt<500)slow++;else slow=Math.max(0,slow-1);
      if(slow>=24&&quality>.68){quality=Math.max(.68,quality*.75);slow=0;size();}
      prevTick=ms;draw(ms);
    }
    schedule();
  }
  function schedule(){if(!raf&&animate.checked&&!document.hidden)raf=requestAnimationFrame(tick);}
  function draw(ms,force=false){
    const time=ms/1000, elapsed=Math.max(0,time-started);
    let q=still||Circuit.pose(action,lane,elapsed);
    q.time=time;q.dist=origin+q.s;
    if(q.turn&&q.drift>.01){
      if(!path.length||Math.abs(q.yaw-path.at(-1).yaw)>.044){
        path.push({x:q.x,dist:q.dist,yaw:q.yaw,drift:q.drift});
        if(path.length>126)path.shift();
      }
      trailTime=time;
    }
    q.fade=Circuit.clamp(1-(time-trailTime)/1.25);
    if(!q.fade)path=[];
    q.trail=path;
    if(lastRender>=0&&!force)spin+=Math.min(.067,Math.max(0,(ms-lastRender)/1000))*q.speed;
    q.spin=spin;lastD=q.dist;lastRender=ms;
    try{engine.draw(q)}catch(err){
      if(!webgl)throw err;
      console.warn('3D 绘制未完成，切换 2D',err);fallback();engine.draw(q);
    }
    if(action&&!still&&elapsed>=duration[action]){
      if(action===7)lane--;if(action===8)lane++;
      if(action===9)completed=time+.92;
      action=0;origin=q.dist;started=time;mark(0);
    }
    hud(q);
  }
  function play(id,virtual=false){
    // A gesture can arrive between frames. Commit an expired stunt before
    // checking the busy flag and lane bounds, even when rendering stalls.
    const now=performance.now();
    if(action&&now/1000-started>=duration[action])draw(now,true);
    if(action)return '动画忙';
    if(!names[id])return '无映射';
    if((id===7&&lane<=-1)||(id===8&&lane>=1)){
      text(status,I18N.t('已在最外侧车道'));completed=performance.now()/1000+1.15;return '车道边界';
    }
    origin=lastD;started=now/1000;completed=0;path=[];still=null;
    text(status,(virtual?I18N.t('试驾 · '):'')+I18N.t(names[id]));mark(id);
    if(!animate.checked){
      still=Circuit.pose(id,lane,duration[id]*(id===9?.12:(id===7||id===8)?1:.48));
      if(id===7)lane--;if(id===8)lane++;
      text(by('stillSign'),icons[id]+'  '+I18N.t(names[id]));
      draw(now,true);return '静态箭头';
    }
    action=id;
    if(id===6)horn();
    draw(now);schedule();return '动画已启动';
  }
  function detect(d){
    const id=Number(d.predicted_MovementId);
    if(id===10)return '无动作';
    if(!d.is_gesture)return '低于阈值';
    if(!id||!names[id])return '无映射';
    if(!d.gate_passed&&window.motionGate&&!window.motionGate.take(d))return '等待完整动作';
    if(d.gesture_index){
      if(Number(d.gesture_index)<=lastGesture)return '已处理';
      lastGesture=Number(d.gesture_index);
    }
    if(document.hidden)return '页面隐藏';
    return play(id);
  }
  function reset(){
    cancelAnimationFrame(raf);raf=0;action=0;lane=0;lastGesture=0;lastRender=-1;prevTick=0;
    origin=lastD=spin=completed=0;path=[];still=null;mark(0);hiddenAt=null;
    window.motionGate?.reset();started=performance.now()/1000;
    by('stillSign').textContent='';mode();draw(started*1000,true);schedule();
  }
  animate.onchange=reset;
  by('checkRace').onclick=()=>play(3,true);
  function refreshButtons(){
    buttons.forEach((b,i)=>{
      const id=i+1,name=names[id];
      b.innerHTML='<i>'+icons[id]+'</i><span>'+I18N.t(cues[id])+'</span><b>'+I18N.t(name.replace(/^[顺逆]时针漂移 360°$/,'漂移 360°'))+'</b>';
      b.title=I18N.t(cues[id])+' · '+I18N.t(name);
    });
  }
  names.slice(1).forEach((name,i)=>{
    const b=document.createElement('button');
    b.type='button';
    b.onclick=()=>play(i+1,true);
    by('driveButtons').append(b);buttons.push(b);
  });
  refreshButtons();
  const screen=by('screen'),full=by('fullRace');
  function syncFull(){
    const active=!!document.fullscreenElement||screen.classList.contains('expanded');
    full.textContent=active?I18N.t('退出全屏  ↙'):I18N.t('全屏展示  ⛶');
    document.body.classList.toggle('projecting',active);
    size();
  }
  full.onclick=async()=>{
    if(document.fullscreenElement){await document.exitFullscreen();return;}
    if(!screen.classList.contains('expanded')&&screen.requestFullscreen){
      try{await screen.requestFullscreen();return;}catch{}
    }
    screen.classList.toggle('expanded');syncFull();
  };
  document.addEventListener('fullscreenchange',syncFull);
  document.addEventListener('keydown',e=>{if(e.key==='Escape'){screen.classList.remove('expanded');syncFull();}});
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden){hiddenAt=performance.now();cancelAnimationFrame(raf);raf=0;}
    else{if(hiddenAt!==null)started+=(performance.now()-hiddenAt)/1000;hiddenAt=null;prevTick=0;schedule();}
  });
  new ResizeObserver(size).observe(stage);
  I18N.onChange(()=>{refreshButtons();mode();syncFull();});
  size();reset();return {detect,reset};
})();
