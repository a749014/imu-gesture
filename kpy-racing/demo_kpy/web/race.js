const race = (() => {
  const names=['','向上滑 · 加速','向下滑 · 刹车','顺时针漂移 360°','逆时针漂移 360°','双击 · 氮气加速','单击 · 鸣笛','向左滑 · 左换道','向右滑 · 右换道','连续左右滑 · 绕桩'];
  const canvas=document.getElementById('track'), ctx=canvas.getContext('2d');
  const status=document.getElementById('raceStatus');
  let frame=0, lane=0;
  function box(x,y,w,h,color){ctx.fillStyle=color;ctx.fillRect(x,y,w,h);}
  function draw(id=0,p=0,path=[]){
    const a=p*2*Math.PI, pulse=Math.sin(Math.PI*p), dir=id===4?-1:1;
    const x=425+lane*85+([3,4].includes(id)?dir*59*(1-Math.cos(a)):id===7?-85*p:id===8?85*p:id===9?78*Math.sin(2*a):0);
    const y=177+([3,4].includes(id)?-59*Math.sin(a):id===1?-64*pulse:id===5?-90*pulse:id===2?32*pulse:0);
    box(0,0,850,330,'#172022');box(145,0,560,330,'#303336');
    for(let k=0;k<12;k++){box(141,k*30,9,30,k%2?'#e3e7dc':'#da6160');box(700,k*30,9,30,k%2?'#e3e7dc':'#da6160');}
    for(let k=0;k<7;k++)for(const xx of [298,552])box(xx,(k*64+(id===1||id===5?p*180:0))%395-40,3,27,'#7b8588');
    for(let col=0;col<28;col++)for(let row=0;row<2;row++)box(150+col*19.5,235+row*6,19.5,6,(row+col)%2?'#202426':'#d4d6cd');
    for(let k=0;k<3;k++){const left=425+(k-1)*85-22;box(left,139,44,2,'#c9c9ba');box(left,139,2,10,'#c9c9ba');box(left+42,139,2,10,'#c9c9ba');}
    if(id===9)for(let i=0;i<4;i++)box(417,50+i*63,12,13,'#ff963d');
    const rot=[3,4].includes(id)?dir*(a+.32*pulse):id===9?.4*Math.cos(2*a)*pulse:id===7?-.45*pulse:id===8?.45*pulse:0;
    path.push([x,y,rot,p]);for(const [tx,ty,tr,tp] of path){ctx.save();ctx.translate(tx,ty);ctx.rotate(tr);ctx.globalAlpha=Math.max(0,.48-(p-tp))*(1-p);box(-13,16,4,4,'#060c12');box(9,16,4,4,'#060c12');ctx.restore();}
    ctx.save();ctx.translate(x,y);ctx.rotate(rot);
    if(id===5){box(-9,23,18,34*pulse,'#35eaff');box(-4,23,8,49*pulse,'#87fcff');}
    box(-16,-17,32,36,'#101217');box(-12,-28,24,53,'#ff7147');box(-9,-12,18,12,'#164052');box(-7,7,14,8,'#203442');box(-2,-27,4,14,'#fff4ca');box(-16,19,32,5,'#161b20');
    for(const lx of [-11,6]){box(lx,-26,5,4,'#fff2ac');box(lx,16,5,4,id===2?'#ff2929':'#943f37');}
    ctx.restore();
    if(id===6){ctx.strokeStyle='#ffe39a';ctx.lineWidth=3;ctx.beginPath();ctx.arc(x,y-20,22+32*p,-2.6,-.55);ctx.stroke();ctx.fillStyle='#ffe39a';ctx.font='bold 18px sans-serif';ctx.fillText('嘀！',x+25,y-37);}
  }
  function play(id,virtual=false){
    if(frame||!names[id])return;
    if((id===7&&lane<=-1)||(id===8&&lane>=1)){status.textContent='已在最外侧车道';return;}
    status.textContent=(virtual?'虚拟试驾 · ':'')+names[id];
    if(matchMedia('(prefers-reduced-motion: reduce)').matches){
      const trail=[];for(let k=0;k<=24;k++)draw(id,k/25,trail);
      if(id===7)lane--;if(id===8)lane++;
      ctx.fillStyle='#f6f3df';ctx.font='bold 32px sans-serif';
      ctx.fillText(['','↑','↓','↻','↺','↑↑','♪','←','→','↔'][id],65,165);
      return;
    }
    const start=performance.now(),path=[];
    function tick(t){const p=Math.min(1,(t-start)/1600);draw(id,p,path);
      if(p<1)frame=requestAnimationFrame(tick);else{frame=0;if(id===7)lane--;if(id===8)lane++;draw();}
    }frame=requestAnimationFrame(tick);
  }
  function reset(){cancelAnimationFrame(frame);frame=0;lane=0;if(window.motionGate)window.motionGate.reset();draw();status.textContent='赛车待机';}
  function detect(d){const id=Number(d.predicted_MovementId);
    if(!d.is_gesture||!names[id])return;
    // The client-side motion gate (web/motion.js) lets exactly one window per
    // action through and drops windows from the landing / lifting phase, so
    // commands never fire during the start / end of a gesture.
    if(window.motionGate&&!window.motionGate.take(d))return;
    play(id);
  }
  names.slice(1).forEach((name,i)=>{const b=document.createElement('button');b.textContent=name;b.onclick=()=>play(i+1,true);document.getElementById('driveButtons').append(b);});
  reset();return {detect,reset};
})();

