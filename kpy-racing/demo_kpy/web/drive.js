'use strict';
// Coordinates are metres. s increases down the straight, +x is driver's right.
// All views use this absolute-time model. Rendering speed never changes the path.
const Circuit = (() => {
  const tau=2*Math.PI, laneWidth=4.3, cruise=60/3.5, edge=10.4;
  const cones=[12,24,36,48];
  const duration=[0,1.9,1.55,3.2,3.2,2.2,1.18,1.18,1.18,3.5];
  const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
  function smooth(a){a=clamp(a);return a*a*(3-2*a)}
  function slalom(d){
    if(d<=0||d>=60)return 0;
    if(d<12)return -2.26*smooth(d/12);
    if(d>48)return 2.26*smooth((60-d)/12);
    return -2.26*Math.cos((d-12)*Math.PI/12);
  }
  function pose(id,lane,t){
    const p=id?clamp(t/duration[id]):0, x0=lane*laneWidth;
    const pulse=Math.sin(Math.PI*p)**2;
    const dv=id===5?34:id===1?15:id===2?-13:0;
    const run=id?duration[id]*p:t;
    const state={id,lane,p,x:x0,s:cruise*run+dv*duration[id]*(p/2-Math.sin(tau*p)/(2*tau)),
      yaw:0,bank:0,nose:0,camX:x0,camS:0,lift:0,turn:0,drift:0,pass:0,base:x0,
      speed:cruise+dv*pulse,boost:id===5?pulse:0,brake:id===2?pulse:0,flash:id===6?Math.sin(p*3*Math.PI)**4:0};
    const q=state;
    if(id===9){
      const d=p*60;
      q.s=d;q.x=x0+slalom(d);
      q.yaw=Math.atan2(slalom(d+.02)-slalom(d-.02),.04);
      q.bank=-.075*slalom(d)/2.26;
      q.camX=x0+.16*slalom(d);
      q.lift=smooth(p/.155)*smooth((1-p)/.16);
      q.pass=cones.filter(c=>d+1e-9>=c).length;
    }else if(id===3||id===4){
      const dir=id===3?1:-1,R=4.2;
      const center=clamp(x0+dir*R,-3.42,3.42), entry=center-dir*R;
      const h=.68, loop=duration[id]-2*h;
      const u=clamp((run-h)/loop),a=tau*u;
      const inRun=run<h,d=inRun?run:duration[id]-run;
      const mix=smooth(d/h);
      q.turn=dir;q.drift=Math.sin(Math.PI*u)**.65;
      q.lift=smooth(d/h);
      q.x=x0+(entry-x0)*mix+dir*R*(1-Math.cos(a));
      q.s=cruise*clamp(run,0,h)+R*Math.sin(a)+cruise*Math.max(0,run-h-loop);
      q.yaw=dir*(a+.54*Math.sin(Math.PI*u));
      if(d<h) q.yaw+=(inRun?1:-1)*Math.atan2((entry-x0)*6*d/h*(1-d/h),cruise*h);
      q.bank=-dir*.08*q.drift;
      q.camX=x0+(center-x0)*q.lift;
      q.camS=(cruise*h-q.s)*q.lift;
      q.speed=cruise+(tau*R/loop-cruise)*mix;
    }else if(id===7||id===8){
      const dir=id===7?-1:1;
      q.x=x0+dir*laneWidth*smooth(p);
      q.camX=x0+dir*laneWidth*smooth(smooth(p));
      q.yaw=dir*Math.atan2(laneWidth*6*p*(1-p),duration[id]*cruise);
      q.bank=-dir*.055*Math.sin(tau*p);
    }else q.nose=pulse*(id===2?-.09:dv>0?.045:0);
    return q;
  }
  return {cones,duration,pose,smooth,slalom,laneWidth,cruise,edge,clamp};
})();
if(typeof module!=='undefined')module.exports=Circuit;

