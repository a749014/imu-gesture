'use strict';
function neon3D(canvas,T,sky){
  if(!T)throw Error('Three.js unavailable');
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:true,powerPreference:'high-performance'});
  if(!gl)throw Error('WebGL 2 unavailable');
  const renderer=new T.WebGLRenderer({canvas,context:gl,antialias:true,alpha:false});
  const scene=new T.Scene(),cam=new T.PerspectiveCamera(49,2,.12,420);
  scene.background=new T.Color(0x100f30);
  scene.fog=new T.FogExp2(0x49366d,.0084);
  const add=(root,geo,mat,x,y,z)=>{
    const m=new T.Mesh(geo,mat);m.position.set(x,y,z);root.add(m);return m;
  };
  function texture(img){
    const t=new T.CanvasTexture(img);t.colorSpace=T.SRGBColorSpace;return t;
  }
  const flat=color=>new T.MeshBasicMaterial({color});
  const panel=img=>new T.MeshBasicMaterial({map:texture(img),side:T.DoubleSide});
  const horizon=add(scene,new T.PlaneGeometry(300,150),new T.MeshBasicMaterial({map:texture(sky),fog:false}),0,74,-260);
  const gradient=texture(NeonArt.sheet(128,128,c=>NeonArt.halo(c,64,64,64,'#fff')));
  function glow(parent,color,w,h,x,y,z,opacity=1){
    const m=new T.Sprite(new T.SpriteMaterial({map:gradient,color,opacity,transparent:true,depthWrite:false,blending:T.AdditiveBlending}));
    m.position.set(x,y,z);m.scale.set(w,h,1);parent.add(m);return m;
  }
  scene.add(new T.HemisphereLight(0xfff0fe,0x6963ac,1.36));
  function light(c,b,x,y,z){
    const l=new T.DirectionalLight(c,b);l.position.set(x,y,z);scene.add(l);return l;
  }
  light(0xffe4ca,2.15,3,8,3);light(0x17cfff,2.8,-6,3,-3);light(0xff36a1,2.1,7,2,-2);
  const fleck=new T.CanvasTexture(NeonArt.asphalt());
  fleck.wrapS=fleck.wrapT=T.RepeatWrapping;fleck.anisotropy=Math.min(4,renderer.capabilities.getMaxAnisotropy());
  const U={grit:{value:fleck},offset:{value:0},brake:{value:0},boost:{value:0},flash:{value:0},heading:{value:0},origin:{value:0}};
  // Wet asphalt: break up reflections from the kerbs, billboards, headlights and tail lamps with two octaves of road grain.
  const roadMaterial=new T.ShaderMaterial({uniforms:U,
    vertexShader:`varying vec3 world;
    void main(){vec4 P=modelMatrix*vec4(position,1.);world=P.xyz;gl_Position=projectionMatrix*viewMatrix*P;}`,
    fragmentShader:`varying vec3 world;uniform sampler2D grit;
    uniform float offset,brake,boost,heading,flash,origin;
    float streak(float x,float w){return w*w/(w*w+x*x);}
    void main(){
      float x=world.x, z=offset-world.z;
      vec3 a=texture2D(grit,vec2(.5+x/11.,z/23.)).rgb;
      vec3 b=texture2D(grit,vec2(x*.42,z*.65)).rgb;
      float noise=(a.g-.5)*1.6+(b.r-.5)*.13;
      float wet=.6+a.b*.64+noise;
      vec3 col=vec3(.069,.075,.129)+(.033*a.r+.045*b.r+.052*a.b);
      float edge=abs(x);
      float u=edge+noise*2.;
      float strip=.55+.45*cos(z*.524+noise*3.);
      vec3 neon=mix(vec3(.0,.60,.98),vec3(.69,.11,.96),smoothstep(-1.,1.,x));
      col+=neon*wet*(.29*streak(u-8.2,1.45)+strip*.38*streak(u-6.1,1.1)+.48*streak(u-9.82,.24));
      col+=vec3(.55,.13,.32)*wet*(.21+.23*strip)*streak(x+noise*4.,2.2);
      float dash=step(mod(z,7.),3.);
      float line=abs(edge-2.15);
      col=mix(col,vec3(.66,.76,.9),.86*dash*(1.-smoothstep(.046,.062+fwidth(line),line)));
      col=mix(col,vec3(.93,.95,1.),1.-smoothstep(.07,.085+fwidth(x),abs(edge-10.14)));
      vec2 r=vec2(x-origin,world.z);
      vec2 v=mat2(cos(heading),sin(heading),-sin(heading),cos(heading))*r;
      float tail=streak(v.y-2.55,1.25)*smoothstep(1.4,2.3,v.y);
      col+=vec3(1.,.016,.048)*tail*streak(abs(v.x+noise)-.65,.32)*wet*(.66+brake);
      col+=vec3(.1,.59,1.)*tail*boost*wet;
      col+=vec3(.22,.51,.71)*wet*(.58+flash)*streak(v.y+5.,3.)*streak(abs(v.x)-1.,1.4);
      col*=1.-.86*(1.-smoothstep(.69,1.32,length(v/vec2(1.26,2.42))));
      float dist=length(cameraPosition-world);
      gl_FragColor=vec4(mix(col,vec3(.34,.19,.43),smoothstep(52.,195.,dist)),1.);
    }`});
  const road=add(scene,new T.PlaneGeometry(23,255),roadMaterial,0,0,-80);road.rotation.x=-Math.PI/2;
  const city=panel(NeonArt.windows());
  const cyan=flat(0x4cffff),blue=flat(0x4366ff),violet=flat(0xbc51ff),pink=flat(0xff3bc6);
  const ice=flat(0xe5ffff),dark=flat(0x11142b),wall=flat(0x212447),red=flat(0xf13853);
  const poster=[panel(NeonArt.sign('NIGHT RUN','#00faff','#ff3197')),panel(NeonArt.sign('IMU   //   GT','#aa67ff','#13eeff')),panel(NeonArt.sign('APEX   01','#ff592c','#e924ff'))];
  const haze=NeonArt.sheet(16,128,c=>{
    const g=c.createLinearGradient(0,0,0,128);
    g.addColorStop(0,'#ffffff00');g.addColorStop(.5,'#ffffffab');g.addColorStop(1,'#ffffff00');c.fillStyle=g;c.fillRect(0,0,16,128);
  });
  const hazeMat=[0x02dfff,0xc321ff].map(color=>new T.MeshBasicMaterial({color,map:texture(haze),transparent:true,blending:T.AdditiveBlending,depthWrite:false,side:T.DoubleSide}));
  const rnd=NeonArt.rand(2026);
  // Instance all fixed scenery along a repeating 240 m section. Each material is drawn once.
  const fixed=new Map(),roof=new Map(),tmp=new T.Object3D(),loop=240;
  function block(m,x,y,z,w,h,d,rz=0,ry=0){
    const batches=y>=7&&Math.abs(x)<11.5?roof:fixed;
    if(!batches.has(m))batches.set(m,[]);
    tmp.position.set(x,y,z);tmp.scale.set(w,h,d);tmp.rotation.set(0,ry,rz);tmp.updateMatrix();
    batches.get(m).push(tmp.matrix.clone());
  }
  const route=new T.Group();scene.add(route);
  for(let side of [-1,1]){
    const ink=side<0?cyan:violet, rim=side<0?blue:pink;
    const bx=(m,x,y,z,w,h,d,r=0,a=0)=>block(m,x*side,y,z,w,h,d,r*side,a*side);
    bx(dark,28,-.45,-65,34,.61,loop);
    bx(wall,14,-.03,-65,4.5,.15,loop);
    for(let i=0;i<60;i++)bx(ink,13.3,.06,53-i*4,.92,.03,.18,0,.46);
    bx(dark,11.55,.56,-65,1.18,1.2,loop);
    bx(wall,10.98,.51,-65,.08,.66,loop);
    bx(ink,10.91,.91,-65,.08,.12,loop);
    bx(rim,10.91,.23,-65,.08,.048,loop);
    bx(ice,10.91,.945,-65,.097,.035,loop);
    const rail=add(scene,new T.PlaneGeometry(loop,1.86),hazeMat[side<0?0:1],10.82,.93,-65);rail.rotation.y=Math.PI/2;
    for(let i=0;i<120;i++)bx(i%2?red:ice,10.68,.041,54-i*2,.65,.084,1.99);
    for(let i=0;i<40;i++){
      const z=52-i*6;
      bx(wall,11.46,1.86,z,.14,2.2,.16,-.12);
      bx(ink,11.34,2.85,z,.12,.36,.15);
      if(i%2===0){
        bx(dark,12.1,4.2,z,.29,8.6,.35,-.13);
        bx(ink,11.98,4.2,z+.19,.076,8.58,.064,-.13);
        bx(wall,11.12,8.18,z,3.48,.19,.4);
        bx(ice,10.49,8.07,z,2.2,.11,.38);
        bx(ink,10.54,8.07,z+.1,2.47,.18,.17);
      }
      if(i%5===0&&!(z<-90&&z>-135)){
        bx(poster[(i/5+(side>0?1:0))%3],12.8,4.88,z,8.6,1.54,.145,0,-.96);
      }
    }
    for(let row=0;row<2;row++)for(let i=0;i<15;i++){
      const x=23+row*17+rnd()*10, z=50-i*16+row*6;
      const h=8+rnd()**1.7*45+row*9;
      bx(city,x,h/2-1,z,10+rnd()*6,h,10+rnd()*4);
      bx(ink,x,h-1,z,12,.26,11);
      if(i%3===0)bx(rim,x,h+1.8,z,.163,5.7,.163);
    }
    // Tunnel ribs flare out above the safety barrier.
    bx(dark,11.77,5,-110,1.4,10,44);
    for(let i=0;i<=11;i++){
      const z=-88-i*4;
      bx(wall,9.62,7.27,z,.48,5.74,.62,.56);
      bx(i%3?ink:ice,9.44,7.28,z+.22,.14,5.85,.24,.56);
      bx(i%3?ink:ice,4.1,9.58,z,8.3,.19,.31);
      bx(ink,10.94,2.5,z,.23,4.74,.24);
    }
  }
  block(dark,0,10.08,-110,23,.61,44);
  for(let i=0;i<3;i++){
    const z=-42-i*80;
    block(dark,0,8.4,z,24,2.51,.8);
    block(poster[i],0,8.4,z+.433,14,2.32,.06);
    for(let s of [-1,1]){
      block(s<0?cyan:pink,9.55*s,8.39,z+.5,4.92,.15,.03);
      block(wall,11.32*s,4.26,z,.6,8,.72);
    }
  }
  // Hide the ceiling and gantries when they would obstruct a high camera.
  const overhead=new T.Group();route.add(overhead);
  for(const [group,batches] of [[route,fixed],[overhead,roof]])for(const [m,matrices] of batches){
    const mesh=new T.InstancedMesh(new T.BoxGeometry(),m,matrices.length);
    matrices.forEach((mat,i)=>mesh.setMatrixAt(i,mat));
    mesh.frustumCulled=false;group.add(mesh);
  }
  const far=route.clone();scene.add(far);
  const lamps=[];
  for(let i=0;i<12;i++)for(let side of [-1,1])lamps.push(glow(scene,side<0?0x33dcff:0xff6ce8,6.4,1.75,side*10.4,8.06,0,.78));
  const coupe=makeCoupe(T,add,glow);scene.add(coupe.car);
  const orange=flat(0xff5b0b);
  const cones=Circuit.cones.map(()=>{
    const obj=new T.Group();scene.add(obj);
    add(obj,new T.BoxGeometry(.88,.12,.88),dark,0,.06,0);
    add(obj,new T.BoxGeometry(.79,.058,.79),orange,0,.146,0);
    for(let k=0;k<5;k++){
      add(obj,new T.CylinderGeometry(.33-(k+1)*.056,.33-k*.056,.236,12),k%2?ice:orange,0,.29+k*.235,0);
    }
    glow(obj,0xff5b13,1,1.1,0,1.26,0,.55);
    const base=add(obj,new T.RingGeometry(.66,.72,28),orange,0,.025,0);base.rotation.x=-Math.PI/2;
    return obj;
  });
  // A fixed line on the ground shows the approaching side of each cone.
  const guide=new T.InstancedMesh(new T.BoxGeometry(.14,.02,.68),
    new T.MeshBasicMaterial({color:0x86fcff,transparent:true,opacity:.84}),48);
  for(let i=0;i<48;i++){
    const s=(i+.5)*1.25;
    tmp.position.set(Circuit.slalom(s),.037,-s);
    tmp.scale.set(1,1,1);
    tmp.rotation.set(0,-Math.atan((Circuit.slalom(s+.05)-Circuit.slalom(s-.05))/.1),0);
    tmp.updateMatrix();guide.setMatrixAt(i,tmp.matrix);
  }
  scene.add(guide);
  const shadow=new T.MeshBasicMaterial({color:0x040814,transparent:true,opacity:.89,depthWrite:false,side:T.DoubleSide});
  const trails=[];
  for(let side of [-1,1]){
    const arr=new Float32Array(128*6*3),geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.BufferAttribute(arr,3).setUsage(T.DynamicDrawUsage));
    const m=add(scene,geo,shadow,0,0,0);m.frustumCulled=false;trails.push({side,arr,geo});
  }
  const smoke=Array.from({length:32},()=>{
    const p=new T.Sprite(new T.SpriteMaterial({map:gradient,color:0xbecbff,transparent:true,depthWrite:false,opacity:.43}));
    scene.add(p);return p;
  });
  const rings=Array.from({length:3},()=>{
    const m=add(scene,new T.RingGeometry(.98,1,64),new T.MeshBasicMaterial({color:0xffd778,transparent:true,side:T.DoubleSide}),0,.09,0);m.rotation.x=-Math.PI/2;return m;
  });
  function updateSkids(q){
    const path=q.trail, tail=path.length-1;
    shadow.opacity=.89*q.fade;
    for(const {side,arr,geo} of trails){
      let ptr=0;
      for(let i=0;i<tail;i++){
        for(const c of [0,1,2,2,1,3]){
          const v=path[i+(c>>1)],w=side*.896+(c%2?1:-1)*.117;
          arr[ptr++]=v.x+Math.cos(v.yaw)*w-Math.sin(v.yaw)*1.4;
          arr[ptr++]=.035;
          arr[ptr++]=q.dist-v.dist+Math.sin(v.yaw)*w+Math.cos(v.yaw)*1.4;
        }
      }
      geo.setDrawRange(0,ptr/3);geo.attributes.position.needsUpdate=true;
    }
    smoke.forEach((m,i)=>{
      const v=path[tail-1-(i>>1)];m.visible=!!v&&v.drift>.02&&q.fade>.1;
      if(!m.visible)return;
      const side=i%2===0?1:-1;
      m.position.set(v.x+side*Math.cos(v.yaw)*.93-Math.sin(v.yaw)*1.55,.35+i*.04,q.dist-v.dist+Math.cos(v.yaw)*1.55+Math.sin(v.yaw)*side*.9);
      m.scale.setScalar(1.22+i*.108);m.material.opacity=(.53-i*.014)*v.drift*q.fade;
    });
  }
  let asp=2;
  return {
    size(w,h){renderer.setSize(w,h,false);asp=w/h;cam.aspect=asp;},
    draw(q){
      const d=q.dist,x=q.x,up=q.lift,high=q.turn?1:0;
      
      // Track-relative pursuit. Never spin the viewer through a donut.
      const back=7.18+q.boost*1.2+(q.id===1?.78*Math.sin(q.p*Math.PI)**2:0)+up*(high?-.6:3.2)+Math.max(0,1.7-asp)*1.8;
      const height=2.45+up*(high?16.7:8.4);
      const pitch=.185+up*(high?1.055:.40);
      cam.fov=49+Math.max(0,q.speed-17)*.34+5*up+Math.max(0,1.7-asp)*14;
      cam.position.set(q.camX,height,back-q.camS);
      cam.rotation.set(-pitch,0,0);cam.updateProjectionMatrix();
      cam.updateMatrixWorld();
      horizon.position.x=q.camX; horizon.scale.x=Math.max(1.7,asp*.95);
      horizon.scale.y=1.0;
      horizon.position.y=75*horizon.scale.y-1;
      route.position.z=((d+26)%loop+loop)%loop-26;far.position.z=route.position.z-loop;
      overhead.visible=far.children[0].visible=height<6.2;
      for(let i=0;i<lamps.length;i++){
        lamps[i].visible=overhead.visible;lamps[i].position.z=(d+10)%12-(i>>1)*12-6;
      }
      guide.visible=q.id===9;guide.position.set(q.base,0,q.s);
      for(let i=0;i<cones.length;i++){
        const cone=cones[i];cone.visible=q.id===9 && q.p>=.015*i;
        cone.position.set(q.base,0,q.s-Circuit.cones[i]);
      }
      rings.forEach((m,i)=>{
        const p=q.p*1.52-.23*i;
        m.visible=q.id===6&&p>0&&p<1;
        if(m.visible){m.position.x=x;m.scale.setScalar(1.3+p*6);m.material.opacity=1-p;}
      });
      U.offset.value=d%966;U.origin.value=x;U.heading.value=q.yaw;
      U.brake.value=q.brake;U.flash.value=q.flash;U.boost.value=q.boost;
      coupe.car.position.x=x;coupe.update(q,q.spin,q.time);
      updateSkids(q);
      renderer.render(scene,cam);
    },
    dispose(){renderer.dispose();}
  };
}

