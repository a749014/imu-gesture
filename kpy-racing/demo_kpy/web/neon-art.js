'use strict';
const NeonArt=(()=>{
  function rand(seed){return ()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296)}
  function sheet(w,h,fn){
    const c=document.createElement('canvas');c.width=w;c.height=h;
    fn(c.getContext('2d'),w,h);return c;
  }
  function halo(c,x,y,r,color){
    const g=c.createRadialGradient(x,y,0,x,y,r);
    g.addColorStop(0,color);g.addColorStop(1,'rgba(0,0,0,0)');
    c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2);
  }
  function sky(){
    return sheet(2048,1024,(c,w,h)=>{
      const rnd=rand(615);
      const g=c.createLinearGradient(0,0,0,h);
      for(const [a,b] of [[0,'#030619'],[.34,'#0b1233'],[.58,'#282554'],[.74,'#87357f'],[.83,'#ff697f'],[.91,'#602898'],[1,'#170c38']])g.addColorStop(a,b);
      c.fillStyle=g;c.fillRect(0,0,w,h);
      for(let i=0;i<1350;i++){
        const x=rnd()*w,y=rnd()*745;
        c.fillStyle='rgba(201,234,255,'+(.18+rnd()*.7)+')';c.fillRect(x,y,1+rnd()*2,1.6);
      }
      c.globalCompositeOperation='lighter';
      halo(c,1030,764,440,'#d32b695e');halo(c,590,788,390,'#0453dd77');halo(c,1520,700,430,'#9019ec65');
      for(let i=0;i<55;i++){
        c.save();c.translate(rnd()*w,360+rnd()*450);c.scale(1,.036+rnd()*.13);
        halo(c,0,0,rnd()*290+110,'#70498119');c.restore();
      }
      c.globalCompositeOperation='source-over';
      const sy=710,r=132;
      c.save();c.translate(1024,0);c.scale(.56,1);c.translate(-1024,0);c.beginPath();c.arc(1024,sy,r,0,Math.PI*2);c.clip();
      const sun=c.createLinearGradient(0,sy-r,0,sy+r);
      sun.addColorStop(0,'#ffe7a9');sun.addColorStop(.45,'#ff855d');sun.addColorStop(1,'#ff226e');
      c.fillStyle=sun;c.fillRect(875,sy-r,300,89);
      for(let j=0;j<10;j++)c.fillRect(875,sy-r+91+j*18,300,16-j*1.35);
      c.restore();
      for(let l=0;l<3;l++){
        for(let x=0;x<w;){
          const bw=10+Math.floor(rnd()*50),dist=Math.abs(x-1024)/900;
          const y=Math.round(850+38*l-(.13+dist)*rnd()*445-rnd()*85);
          c.fillStyle=['#5b3372','#28234c','#10162f'][l];c.fillRect(x,y,bw,h-y);
          if(rnd()>.6){c.fillRect(x+bw*.25,y-18,bw*.55,18);c.fillRect(x+bw/2,y-60,2,60);
            c.fillStyle='#fc5289';c.fillRect(x+bw/2,y-61,3,4);}
          const col=rnd()>.55?'#4ce8ff':'#fa77ff';
          if(rnd()>.55){c.fillStyle=col;c.fillRect(x+1,y+1,bw-2,2);c.fillRect(x+2,y,2,30+rnd()*100);}
          for(let j=4;j<bw-5;j+=7)for(let k=y+9;k<h;k+=10){
            if(rnd()<.55)continue;
            c.fillStyle=rnd()>.8?'#ffd68a99':col+'7c';c.fillRect(x+j,k,4,3);
          }
          x+=bw+Math.floor(rnd()*6);
        }
      }
      halo(c,1024,1014,285,'#fb4591b0');
    });
  }
  function windows(){
    return sheet(256,512,(c,w,h)=>{
      const r=rand(71);c.fillStyle='#070f25';c.fillRect(0,0,w,h);
      for(let y=4;y<h;y+=13){
        for(let x=4;x<w;x+=12){
          c.fillStyle=r()>.62?(r()>.8?'#ff9ba4':'#8dcbff'):'#162746';
          c.globalAlpha=.18+r()*.75;c.fillRect(x,y,8,6);
        }
      }
      c.globalAlpha=1;c.fillStyle='#58cfff';c.fillRect(1,0,2,h);c.fillRect(253,0,2,h);
      c.fillRect(0,5,w,3);c.fillRect(0,15,w,2);
    });
  }
  function sign(text,c1,c2){
    return sheet(768,128,(c,w,h)=>{
      c.fillStyle='#090f22';c.fillRect(0,0,w,h);
      const g=c.createLinearGradient(0,0,w,0);
      g.addColorStop(0,c1);g.addColorStop(.49,'white');g.addColorStop(1,c2);
      c.fillStyle=g;c.fillRect(0,0,w,5);c.fillRect(0,123,w,5);
      c.font='italic 1000 76px Arial';c.textBaseline='middle';c.textAlign='center';
      c.fillText(text,384,68,505);
      for(let j=0;j<3;j++)for(const dir of [1,-1]){
        c.save();c.translate(384+dir*(282+28*j),64);c.scale(-dir,1);
        c.fillStyle=dir===1?c2:c1;c.beginPath();
        for(const [x,y] of [[0,-35],[21,-35],[40,0],[21,35],[0,35],[19,0]])c.lineTo(x,y);
        c.fill();c.restore();
      }
    });
  }
  function asphalt(){
    return sheet(512,1024,(c,w,h)=>{
      const r=rand(419),data=c.createImageData(w,h);
      for(let y=0;y<h;y++){
        let line=.5;
        for(let x=0;x<w;x++){
          const i=(y*w+x)*4;
          line=line*.86+.14*r();
          data.data[i]=r()*255;data.data[i+1]=Math.min(255,line*264);
          data.data[i+2]=Math.max(0,Math.min(255,122+62*Math.sin(x*.063+Math.sin(y*.037)*1.5)+40*Math.sin(y*.025+x*.16)+30*r()));
          data.data[i+3]=255;
        }
      }
      c.putImageData(data,0,0);
    });
  }
  return {rand,sheet,sky,windows,sign,asphalt,halo};
})();

