'use strict';
// The cue is an instruction, not a measured start or end. Keep all rest frames.
const recorder = (() => {
  const el = id => document.getElementById(id);
  const actions = ['准备','向上滑','向下滑','顺时针画圈','逆时针画圈','双击','单击','向左滑','向右滑','连续左右滑'];
  let state, job=null, timer, previous=null;
  function plan(kind) {
    if(kind==='quick')return [5,3,8].map((id,i)=>({id,label:actions[id],from:i*5000,to:(i+1)*5000}));
    if(kind==='idle') return ['自然静止','正常打字','移动鼠标'].map((label,i)=>({id:10,label,from:i*40000,to:(i+1)*40000}));
    const result=[];
    for(let block=0;block<5;block++){
      const ids=[1,2,3,4,5,6,7,8,9];
      for(let i=8;i>0;i--){
        const j=Math.floor(Math.random()*(i+1));
        [ids[i],ids[j]]=[ids[j],ids[i]];
      }
      for(const id of ids){
        const from=result.length*5000;
        result.push({id,label:actions[id],from,to:from+5000});
      }
    }
    return result;
  }
  function summary(){
    if(!job)return;
    const elStat=el('recStats');
    const warnRaw=job.warning || (performance.now()-job.begin>11500 && job.kind!=='idle' && !job.events.length
        ? (job.acks?'有采样但还没识别出完整动作，请尝试落桌再抬指':'未收到识别服务回复，请检查连接和其他标签页'):'');
    const warn=warnRaw?I18N.t(warnRaw):'';
    elStat.classList.toggle('warn',!!warn);
    elStat.textContent=I18N.t('回复 {acks}　预测 {events}　通过 {accepted}　动画 {played}{warn}',{acks:job.acks,events:job.events.length,accepted:job.accepted,played:job.played,warn:warn?'　'+warn:''});
  }
  function reply(kind){
    if(!job)return;
    if(kind==='正常'){job.acks++;job.warning='';}
    else {job.warning=kind;job.errors++;}
    if(job.rows.length)job.rows.at(-1).reply=kind;
  }
  function render(){
    if(!job)return;
    const s=state(), now=performance.now();
    if(!s.running || s.paused || s.session!==job.session || s.mode==='srv'&&!s.server?.connected)return stop('连接中断');
    if(now-job.last>2500)return stop('未收到新数据，已停止');
    summary();
    const ms=now-job.begin-3000;
    const i=job.steps.findIndex(v=>ms<v.to);
    if(i<0)return stop('录制完成');
    const c=job.steps[i],rest=job.kind!=='idle'&&ms-c.from>=2400;
    let cue=ms<0?I18N.t('准备 · {n}',{n:Math.ceil(-ms/1000)}):rest?I18N.t('抬指放松 · 等待下一次'):I18N.t(c.label);
    if(ms>=0)cue=(i+1)+' / '+job.steps.length+'　'+cue;
    el('recCue').textContent=cue;
    if(ms>=0&&i!==job.index){
      job.index=i;
      job.markers.push({at:now,trial:i+1,id:c.id,label:c.label});
    }
    el('recInfo').textContent=I18N.t('{rows} 点　剩余 {sec} 秒 · 请保持本页可见',{rows:job.rows.length,sec:Math.ceil((job.steps.at(-1).to-ms)/1000)});
  }
  function start(){
    const s=state();
    if(job)return;
    if(!s.running||s.paused||!['srv','ble'].includes(s.mode)||s.mode==='srv'&&!s.server?.connected){
      el('recCue').textContent=I18N.t('请先连接蓝牙设备并开始接收数据');return;
    }
    if(previous&&!previous.saved&&!confirm(I18N.t('上次录制尚未下载。覆盖它并开始新录制？')))return;
    const kind=el('recKind').value, now=performance.now();
    job={session:s.session,model:el('raceModel').value,kind,steps:plan(kind),begin:now,last:now,rows:[],markers:[],events:[],index:-1,acks:0,accepted:0,played:0,warning:"",errors:0};
    el('recording').classList.add('is-live');
    el('recording').scrollIntoView({block:'start'});
    el('recSave').disabled=el('recStart').disabled=el('recKind').disabled=true;
    el('recStop').disabled=false;
    timer=setInterval(render,80);render();
  }
  function sample(v){
    if(!job || !Number.isFinite(v.t))return;
    const now=performance.now();
    if(job.rows.length&&v.t<=job.rows.at(-1).t)return;
    job.last=now;
    job.rows.push({t:v.t,arrival:now,values:[...v.a,...v.g,...(v.ang||['','',''])]});
  }
  function detection(v){
    if(!job || !job.rows.length)return null;
    const ev={idx:job.rows.length-1,id:v.predicted_MovementId,p:v.confidence,ok:v.is_gesture?1:0,
      threshold:v.threshold,seq:v.gesture_index??v.seq??'',action:I18N.t('待处理'),returnedAt:((performance.now()-job.begin)/1000).toFixed(4)};
    job.events.push(ev);
    if(ev.ok)job.accepted++;
    return ev;
  }
  function feedback(ev,reason){
    if(!ev)return;
    ev.action=reason;
    if(job&&reason==='动画已启动')job.played++;
    summary();
  }
  function stop(why){
    if(!job)return;
    clearInterval(timer);summary();
    el('recording').classList.remove('is-live');
    el('recCue').textContent=I18N.t(why);
    if(job.rows.length){
      previous=job;
      if(!job.events.length&&job.kind!=='idle'){
        el('recStats').textContent+='　'+I18N.t('没有收到预测，已保留采样和连接记录');
        el('recStats').classList.add('warn');
      }
      el('recInfo').textContent=I18N.t('{rows} 点 · 点击「下载 CSV」保存后再关闭页面。',{rows:job.rows.length});
    }else el('recInfo').textContent=I18N.t('本轮没有可保存的数据。');
    job=null;el('recStart').disabled=el('recKind').disabled=false;
    el('recSave').disabled=!previous;el('recStop').disabled=true;
  }
  function save(){
    const r=previous;if(!r||job)return;
    const lines=['ProgramRuntime(s),Arrival(s),Trial,CueId,Cue,AccX(g),AccY(g),AccZ(g),GyroX(deg/s),GyroY(deg/s),GyroZ(deg/s),AngleX(deg),AngleY(deg),AngleZ(deg),Model,PredictedId,Confidence,Accepted,RaceAction,Threshold,EventId,ResultArrival(s),ServiceReply'];
    let m=-1;
    const byRow=new Map();
    for(const v of r.events){
      const list=byRow.get(v.idx)||[];list.push(v);byRow.set(v.idx,list);
    }
    for(const [i,v] of r.rows.entries()){
      while(r.markers[m+1]&&v.arrival>=r.markers[m+1].at)m++;
      const c=r.markers[m], ev=byRow.get(i)||[];
      lines.push([(v.t-r.rows[0].t).toFixed(3)/1000,((v.arrival-r.begin)/1000).toFixed(4),c?.trial||0,c?.id||0,(c?I18N.t(c.label):I18N.t('准备')),...v.values,r.model,...['id','p','ok','action','threshold','seq','returnedAt'].map(k=>ev.map(e=>e[k]).join('|')),v.reply||''].join(','));
    }
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob(['\uFEFF'+lines.join('\r\n')],{type:'text/csv;charset=utf-8'}));
    a.download='IMU-'+r.kind+'-'+Date.now()+'.csv';a.click();r.saved=true;
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  }
  function bind(get){
    state=get;
    el('recStart').onclick=start;el('recSave').onclick=save;
    el('recStop').onclick=()=>stop('已提前结束');
    document.addEventListener('visibilitychange',()=>{if(document.hidden&&job?.kind!=='idle')stop('页面已隐藏，录制结束');});
  }
  return {bind,sample,detection,feedback,reply,stop};
})();
