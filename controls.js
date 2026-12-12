import {FilesetResolver,HandLandmarker} from '@mediapipe/tasks-vision';

export function startHand(video,dispatch,status){
  let stream,model,cancelled=false,frame=-1,anchor=null,fistStart=null,armed=false,latched=false;
  const stop=()=>{
    cancelled=true;
    stream?.getTracks().forEach(track=>track.stop());
    video.srcObject=null;
    model?.close();
    model=null;
  };
  function gesture(h,now){
    if(!h){
      anchor=null;fistStart=null;armed=false;latched=false;
      status('Show an open hand');return;
    }
    const distance=(a,b)=>Math.hypot((h[a].x-h[b].x)*video.videoWidth,(h[a].y-h[b].y)*video.videoHeight);
    if([8,12,16,20].every(t=>distance(t,0)<distance(t-2,0))){
      anchor=null;armed=false;fistStart??=now;
      if(!latched && now-fistStart>1000){dispatch('toggle');latched=true;}
      status(latched?'Open hand to resume':'Hold fist to toggle freeze');return;
    }
    fistStart=null;latched=false;
    const ratio=distance(4,8)/Math.max(distance(5,17),1),p=h[8];
    if(ratio>.5){armed=true;anchor=null;}
    if(armed&&ratio<.3&&!anchor)anchor={x:p.x,y:p.y};
    if(!anchor){status('Hand detected · pinch to move');return;}
    const dx=anchor.x-p.x,dy=anchor.y-p.y;
    if(!anchor.axis&&Math.max(Math.abs(dx),Math.abs(dy))>.035)anchor.axis=Math.abs(dx)>Math.abs(dy)?'slice':'zoom';
    if(anchor.axis==='slice'&&Math.abs(dx)>.015){dispatch('step',Math.round(dx*75));anchor.x=p.x;}
    if(anchor.axis==='zoom'&&Math.abs(dy)>.02){dispatch('zoom',Math.round(dy*240));anchor.y=p.y;}
    status('Pinching · '+(anchor.axis||'choose direction'));
  }
  function tick(){
    if(cancelled)return;
    try{
      if(video.readyState>=2&&video.currentTime!==frame){
        frame=video.currentTime;
        const now=performance.now();
        gesture(model.detectForVideo(video,now).landmarks[0],now);
      }
      requestAnimationFrame(tick);
    }catch{stop();status('Tracking stopped. Switch camera off and retry.');}
  }
  async function open(){
    try{
      status('Waiting for camera permission…');
      stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
      if(cancelled){stop();return;}
      stream.getVideoTracks()[0].onended=()=>{stop();status('Camera disconnected');};
      video.srcObject=stream;
      await video.play();
      if(cancelled)return;
      status('Preview active · loading hand model…');
      const files=await FilesetResolver.forVisionTasks('/wasm');
      if(cancelled)return;
      model=await HandLandmarker.createFromOptions(files,{runningMode:'VIDEO',numHands:1,baseOptions:{modelAssetPath:'/hand.task'}});
      if(cancelled){stop();return;}
      tick();
    }catch(error){if(!cancelled){stop();status('Camera or tracking error · '+error.message);}}
  }
  open();return stop;
}

export function voiceCommand(text){
  const phrase=text.toLowerCase().trim().replace(/[.!?]$/,'');
  const commands={'next slice':['step',1],'previous slice':['step',-1],'zoom in':['zoom',15],'zoom out':['zoom',-15],
   freeze:['freeze',true],unfreeze:['freeze',false],unlock:['freeze',false],reset:['reset'],
   axial:['plane',2],coronal:['plane',1],sagittal:['plane',0]};
  return Object.hasOwn(commands,phrase)?commands[phrase]:null;
}
