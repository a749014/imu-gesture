'use strict';
// Software renderer. Shares the vehicle path and camera timing with WebGL.
function neon2D(canvas,sky){
  const c=canvas.getContext('2d');
  const poly=(fill,points)=>{
    c.beginPath();for(const p of points)c.lineTo(...p);c.closePath();c.fillStyle=fill;c.fill();
  };
  return {size(w,h){canvas.width=w;canvas.height=h;},draw(q){
    const W=canvas.width,H=canvas.height,scale=H/500,w=W/scale;
    c.setTransform(scale,0,0,scale,0,0);
    const lift=q.lift,hy=152-lift*(q.turn?580:250);
    const depth=6.6+(q.turn?40:14)*lift, f=Math.min(w/1.42,550)+lift*200;
    const X=q.camX,back=q.camS;
    const proj=(x,s)=>[w/2+(x-X)*f/Math.max(1,s-back+depth),hy+(354-hy)*depth/Math.max(1,s-back+depth)];
    if(hy>0)c.drawImage(sky,0,hy-w*.30,w,w*.30);
    const grad=c.createLinearGradient(0,hy,0,500);
    grad.addColorStop(0,'#643176');grad.addColorStop(.4,'#232242');grad.addColorStop(1,'#111325');c.fillStyle=grad;c.fillRect(0,hy,w,510-hy);
    const objects=[];
    for(let i=54;i>=-10;i--){
      let z=i*3-((q.dist%3)+3)%3;
      if(z+3-back+depth<1)continue;
      const strip=(a,b,color)=>poly(color,[proj(a,z),proj(a,z+3),proj(b,z+3),proj(b,z)]);
      for(let s of [1,-1]){
        const neon=s<0?'#31f5ff':'#f644ff';
        if((i+Math.floor(q.dist/3))%2===0)strip(s*2.1,s*2.23,'#bec4d9');
        strip(s*10.25,s*11,(i+Math.floor(q.dist/3))%2?'#e74559':'#ffffff');
        strip(s*11,s*800,'#111027');
        const [a,b]=proj(s*11,z), [u,v]=proj(s*11,z+3);
        const h=600/Math.max(1,z-back+depth),hh=600/Math.max(1,z+3-back+depth);
        poly('#151329',[[a,b],[a,b-h],[u,v-hh],[u,v]]);
        c.save();c.strokeStyle=neon;c.lineWidth=3;c.shadowBlur=z<38?10:0;c.shadowColor=neon;
        c.beginPath();c.moveTo(a,b-h);c.lineTo(u,v-hh);c.stroke();
        if((i+Math.floor(q.dist/3))%4===0){
          c.beginPath();c.moveTo(a,b-h);c.lineTo(a,b-h*5);c.lineTo(a-s*h*2,b-h*5);c.stroke();
        }
        c.restore();
      }
    }
    if(q.trail.length){
      c.save();c.globalAlpha=q.fade;c.strokeStyle='#060711';c.lineWidth=5;
      for(const side of [-1,1]){
        c.beginPath();for(const v of q.trail)c.lineTo(...proj(v.x+side*Math.cos(v.yaw),v.dist-q.dist-side*Math.sin(v.yaw)));c.stroke();
      }c.restore();
    }
    if(q.id===9){
      c.save();c.strokeStyle='#86fcff';c.lineWidth=2;c.setLineDash([8,7]);c.beginPath();
      for(let d=Math.max(0,q.s-6);d<=60;d+=.2)c.lineTo(...proj(q.base+Circuit.slalom(d),d-q.s));
      c.stroke();c.restore();
    }
    if(q.id===9)for(let i=0;i<4;i++){
      const z=Circuit.cones[i]-q.s;
      if(q.p<.015*i||z+depth<1)continue;
      const [x,y]=proj(q.base,z),r=f/(z+depth);
      objects.push({z,draw(){
        c.save();c.translate(x,y);c.scale(r,r);c.fillStyle='#10121e';c.fillRect(-.5,-.1,1,.2);
        poly('#ff5e16',[[-.36,0],[-.06,-1.25],[.06,-1.25],[.36,0]]);
        poly('#fff',[[.25,-.4],[.19,-.65],[-.19,-.65],[-.25,-.4]]);c.restore();
      }});
    }
    objects.push({z:0,draw(){
      const [x,y]=proj(q.x,0);
      c.save();c.translate(x,y);c.rotate(q.yaw);
      const k=Math.min(1.2,w/680)*(1-.68*lift);c.scale(k,k);
      c.fillStyle='#050617';c.fillRect(-83,-52,166,73);
      if(q.boost>0)for(const s of [-1,1])poly('#38eaff',[[s*52-13,8],[s*52+13,8],[s*52,12+100*q.boost]]);
      const red=c.createLinearGradient(0,-112,0,16);red.addColorStop(0,'#ff934f');red.addColorStop(.56,'#ff4715');red.addColorStop(1,'#89142a');
      poly(red,[[-83,0],[-93,-48],[-51,-102],[51,-102],[93,-48],[83,0]]);
      poly('#101735',[[-62,-58],[-45,-94],[45,-94],[62,-58]]);
      c.fillStyle='#181321';c.fillRect(-91,-75,182,9);c.fillRect(-72,-74,7,29);c.fillRect(65,-74,7,29);
      c.fillRect(-79,-42,158,22);c.fillRect(-78,-6,156,16);
      c.fillStyle='#ff3055';c.shadowColor='#ff0037';c.shadowBlur=16+28*q.brake;
      for(const s of [-1,1])c.fillRect(s*49-24,-38,48,7+q.brake*6);
      c.restore();
    }});
    objects.sort((a,b)=>b.z-a.z).forEach(obj=>obj.draw());
    if(q.id===6){c.beginPath();c.strokeStyle='#ffde76';c.lineWidth=3;c.arc(w/2,303,110+q.p*96,0,7);c.stroke();}
  }};
}
