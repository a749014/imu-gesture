'use strict';
function makeCoupe(T,add,glow){
  const car=new T.Group(),shell=new T.Group(),wheels=[];
  car.add(shell);
  const paint=new T.MeshPhongMaterial({color:0xff4118,specular:0xffbc8c,shininess:34,flatShading:true,side:T.DoubleSide});
  const carbon=new T.MeshPhongMaterial({color:0x121420,specular:0x756ca4,shininess:16,flatShading:true,side:T.DoubleSide});
  const glass=new T.MeshPhongMaterial({color:0x0a2236,specular:0x00dbff,shininess:12,flatShading:true,side:T.DoubleSide});
  const rim=new T.MeshPhongMaterial({color:0x758196,shininess:60});
  const lit=c=>new T.MeshBasicMaterial({color:c,side:T.DoubleSide});
  const red=lit(0xff123f),white=lit(0xe2ffff),gold=lit(0xff9751);
  const box=(m,x,y,z,w,h,d,g=shell)=>add(g,new T.BoxGeometry(w,h,d),m,x,y,z);
  function faces(m,points){
    const geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.Float32BufferAttribute(points.flat(),3));geo.computeVertexNormals();
    return add(shell,geo,m,0,0,0);
  }
  function skin(profiles,m){
    // Cross sections from front bumper to tail. The belt line and shoulder
    // have separate facets to catch light from the two sides of the circuit.
    const pts=[];
    for(let j=1;j<profiles.length;j++){
      const a=profiles[j-1],b=profiles[j];
      for(let i=0;i<a.length;i++){
        const k=(i+1)%a.length;pts.push(a[i],b[k],b[i],a[i],a[k],b[k]);
      }
    }
    for(const a of [profiles[0],profiles.at(-1)])for(let k=1;k<a.length-1;k++)pts.push(a[0],a[k],a[k+1]);
    skin.last=faces(m,pts);
  }
  skin([[-2.24,.91,.48],[-1.92,1.01,.66],[-1.38,1.04,.8],[-.8,.98,.71],[.54,.975,.76],[1.27,1.07,.9],[1.83,1.04,.86],[2.09,.986,.8]].map(([z,x,h])=>
    [[-x*.9,.18,z],[-x,.35,z],[-x,h-.115,z],[-x*.78,h,z],[x*.78,h,z],[x,h-.115,z],[x,.35,z],[x*.9,.18,z]]),paint);
  skin([[-1.13,.9,.725],[-.31,.79,1.18],[.08,.79,1.21],[.58,.825,1.165],[1.52,.91,.85]].map(([z,x,h])=>
    [[-x,.64,z],[-x*.78,h-.018,z],[0,h+.02,z],[x*.78,h-.018,z],[x,.64,z]]),glass);
  box(paint,0,1.202,.108,1.237,.05,.835).rotation.x=.023;
  for(const s of [-1,1]){
    box(paint,s*.648,1.182,.138,.083,.075,.94);
    const pillar=box(paint,s*.698,1.008,.99,.12,.08,1.04);pillar.rotation.x=.335;pillar.rotation.y=s*.094;
    const front=box(paint,s*.686,.952,-.73,.078,.077,.97);front.rotation.x=-.52;front.rotation.y=-s*.128;
    box(carbon,s*.98,.19,.02,.16,.13,3.78);
    box(carbon,s*1.001,.48,.42,.077,.248,.60).rotation.x=.255;
    box(paint,s*1.038,.856,-.638,.27,.105,.172).rotation.y=-s*.2;
    box(carbon,s*.616,.956,1.754,.064,.387,.141).rotation.x=-.4;
    box(paint,s*1.018,1.145,1.85,.044,.203,.47).rotation.x=.082;
    box(white,s*.665,.514,-2.235,.385,.044,.04).rotation.z=.127*s;
    box(carbon,s*.624,.617,2.08,.703,.19,.077).rotation.z=.055*s;
    for(let j=0;j<3;j++){
      box(red,s*(.4+.216*j),.636+j*.012,2.128,.19,.088,.035).rotation.z=.077*s;
      box(white,s*(.4+.216*j),.644+j*.012,2.15,.176,.016,.021).rotation.z=.077*s;
    }
    box(gold,s*.911,.795,1.81,.04,.034,.38).rotation.x=.124;
    box(carbon,s*.742,.346,2.066,.395,.142,.13);
    for(let z of [-1.372,1.37]){
      const wheel=new T.Group();car.add(wheel);wheel.position.set(s*.964,.37,z);
      wheels.push(wheel);
      function ring(r,h,m,off){
        const a=add(wheel,new T.CylinderGeometry(r,r,h,24),m,off*s,0,0);
        a.rotation.z=Math.PI*.5;
      }
      ring(.372,.29,carbon,0);ring(.257,.043,rim,.145);ring(.213,.045,carbon,.151);
      for(let i=0;i<5;i++)box(rim,s*.18,0,0,.025,.487,.028,wheel).rotation.x=Math.PI*i/5;
      ring(.073,.052,gold,.176);
    }
  }
  box(carbon,0,1.158,1.849,2.11,.069,.296).rotation.x=-.15;
  box(paint,0,1.145,1.995,2.02,.036,.028);
  for(let k=0;k<5;k++)box(carbon,0,.873+k*.028,1.592-k*.082,1.22,.02,.039).rotation.x=.32;
  box(carbon,0,.3,2.055,1.81,.276,.19);
  box(carbon,0,.199,2.123,2.025,.097,.17);
  for(let j=-2;j<=2;j++)box(carbon,j*.17,.248,2.135,.036,.2,.16);
  box(carbon,0,.598,2.105,.595,.202,.081);
  box(red,0,.691,2.157,.55,.028,.04);
  const plate=NeonArt.sheet(256,64,(c,w,h)=>{
    c.fillStyle='#070a13';c.fillRect(0,0,w,h);c.fillStyle='#daeaff';
    c.textAlign='center';c.font='italic bold 49px Arial';c.fillText('IMU  01',128,50);
  });
  const map=new T.CanvasTexture(plate);map.colorSpace=T.SRGBColorSpace;
  add(shell,new T.PlaneGeometry(.49,.13),new T.MeshBasicMaterial({map}),0,.59,2.161);
  const lights=[],flames=[],heads=[];
  for(let s of [-1,1]){
    lights.push(glow(shell,0xff0033,1.36,.53,s*.654,.659,2.176,.83));
    heads.push(glow(shell,0x78f6ff,1.6,.54,s*.718,.54,-2.26,.6));
    const pipe=add(shell,new T.CylinderGeometry(.134,.134,.24,16),rim,s*.69,.324,2.139);pipe.rotation.x=Math.PI/2;
    const inside=add(shell,new T.CylinderGeometry(.103,.103,.25,16),carbon,s*.69,.324,2.143);inside.rotation.x=Math.PI/2;
    const flame=new T.Group();shell.add(flame);flame.position.set(s*.69,.324,2.28);
    for(const [size,length,color] of [[.125,1.64,0x7133ff],[.098,1.25,0x00eeff],[.061,.89,0xf1ffff]]){
      const fire=add(flame,new T.ConeGeometry(size,length,10),new T.MeshBasicMaterial({color,transparent:true,opacity:.78,blending:T.AdditiveBlending,depthWrite:false}),0,0,length/2);
      fire.rotation.x=Math.PI/2;
    }
    glow(flame,0x007aff,1.37,.91,0,0,.37,1);flames.push(flame);
  }
  return {car,update(q,spin,time){
    car.rotation.y=-q.yaw;
    shell.rotation.set(q.nose,0,q.bank);
    for(let i=0;i<4;i++){wheels[i].rotation.order='YXZ'; wheels[i].rotation.x=-spin/.372;
      wheels[i].rotation.y=i%2===0?-.16*Math.sin(q.yaw):0;}
    for(const v of flames){v.visible=q.boost>.02;v.scale.z=q.boost*(1.22+.23*Math.sin(time*67));}
    for(const v of lights){v.scale.set(1.4+q.brake*1.55,.55+q.brake*.81,1);v.material.opacity=.7+.3*q.brake;}
    red.color.set(q.brake>.3?0xff525a:0xff042c);
    for(const v of heads)v.scale.set(1.54+q.flash*4,.52+q.flash*2,1);
  }};
}

