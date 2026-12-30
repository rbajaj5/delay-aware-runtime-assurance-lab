// Offline Three.js plates. A replayed choice sets each axis and layer.
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const {chromium} = require("playwright");
const root = path.join(__dirname, ".film");
const three = path.join(root, "three.min.js");
const digest = crypto.createHash("sha256").update(fs.readFileSync(three)).digest("hex");
if (digest !== "170c6789f43217c96b3170f4b42fafe135de7f7cd48497a4218f9757ee1d49fa")
  throw Error("Use Three.js r160 as specified in QUEUE_SWITCH.md");
const moves = require("./cube_replay.json").flip_seed_71001.switch;
const steps = 24;

function setup({moves, steps, size}) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf5f8fa);
  const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
  renderer.setSize(size,size);
  document.body.style.margin = 0;
  document.body.appendChild(renderer.domElement);
  const camera = new THREE.OrthographicCamera(-4.8,4.8,4.8,-4.8,1,60);
  camera.position.set(-9,8,13);
  camera.lookAt(0,0,0);
  scene.add(new THREE.HemisphereLight(0xffffff,0xb5c3ed,1.95));
  for (const [x,y,z,intensity] of [[-6,10,3,2.15],[4,3,8,1.25]]) {
    const light = new THREE.DirectionalLight(0xfffaf3,intensity);
    light.position.set(x,y,z);
    scene.add(light);
  }
  // Round the bevels on one instanced mesh to keep each plate inexpensive.
  const geo = new THREE.BoxGeometry(.945,.945,.945,8,8,8);
  const p = geo.attributes.position;
  const n = geo.attributes.normal;
  for(let i=0;i<p.count;i++){
    const v = new THREE.Vector3().fromBufferAttribute(p,i);
    const core = v.clone().clampScalar(-.373,.373);
    const normal = v.sub(core).normalize();
    core.addScaledVector(normal,.0995);
    p.setXYZ(i,...core.toArray());
    n.setXYZ(i,...normal.toArray());
  }
  const blocks = new THREE.InstancedMesh(geo,new THREE.MeshStandardMaterial({
    metalness:.11,roughness:.38
  }),125);
  blocks.frustumCulled=false;
  scene.add(blocks);
  const palette = [0x1659ba,0x108c83,0x7b57b2,0xe66750,0x234061];
  const start = Array.from({length:125},(_,i)=>[Math.floor(i/25),Math.floor(i/5)%5,i%5]);
  const layouts=[start];
  for(const {axis,layer,slots} of moves){
    const a="xyz".indexOf(axis);
    const next=layouts.at(-1).map(xyz=>{
      const d=xyz.slice();
      if(d[a]===layer){
        const u=(a+1)%3, v=(a+2)%3;
        d[u]=4-xyz[v]; d[v]=xyz[u];
      }
      return d;
    });
    if(slots.some((s,i)=>next[i][0]*25+next[i][1]*5+next[i][2]!==s))
      throw Error("Visual and coefficient turns disagree");
    layouts.push(next);
  }
  window.draw = (frame,check=false)=>{
    const j=Math.min(moves.length-1,Math.floor(frame/steps));
    const t=(frame%steps)/(steps-1);
    const {axis,layer}=moves[j];
    const q="xyz".indexOf(axis);
    const u=Math.min(1,t/.82);
    const turn=new THREE.Matrix4()["makeRotation"+axis.toUpperCase()](
      Math.PI*.5*u*u*(3-2*u));
    const change=j && moves[j-1].axis!==axis;
    const squish=(change?.23:.045)*Math.sin(Math.PI*t)**2*Math.sin(2*Math.PI*t+.25);
    blocks.scale.set(1/Math.sqrt(1-squish),1-squish,1/Math.sqrt(1-squish));
    for(let i=0;i<125;i++){
      const [x,y,z]=layouts[j][i];
      const mat=new THREE.Matrix4().makeTranslation(x-2,y-2,z-2);
      const active=layouts[j][i][q]===layer;
      if(active) mat.premultiply(turn);
      const c=new THREE.Color(i<5?0xffbc29:palette[(start[i][0]+2*start[i][1]+start[i][2])%5]);
      if(active) c.multiplyScalar(1+.32*Math.sin(Math.PI*t));
      blocks.setMatrixAt(i,mat);
      blocks.setColorAt(i,c);
    }
    blocks.instanceMatrix.needsUpdate=blocks.instanceColor.needsUpdate=true;
    renderer.render(scene,camera);
    if(check){
      const gl=renderer.getContext();
      const rgb=new Uint8Array(4*size*size);
      gl.readPixels(0,0,size,size,gl.RGBA,gl.UNSIGNED_BYTE,rgb);
      let ink=0,edge=0,hash=0;
      for(let i=0;i<size*size;i++){
        if(rgb[4*i]<222||rgb[4*i+1]<210||rgb[4*i+2]<205){
          ink++;
          if(i%size<3||i%size>=size-3||i<3*size||i>=(size-3)*size)edge++;
        }
        hash=Math.imul(hash,31)+rgb[4*i];
      }
      if(ink<size*size*.14||edge) throw Error("Bad framing: "+[ink,edge]);
      return hash;
    }
    return renderer.domElement.toDataURL().split(",")[1];
  };
}

(async()=>{
  const browser=await chromium.launch({headless:true,
    channel:process.env.CUBE_BROWSER || "msedge", args:["--enable-unsafe-swiftshader"]});
  try {
    for(const size of [360,640]){
      const page=await browser.newPage({viewport:{width:size,height:size},isMobile:size===360});
      await page.setContent('<meta name="viewport" content="width=device-width, initial-scale=1">');
      await page.addScriptTag({path:three});
      await page.evaluate(setup,{moves,steps,size});
      const hashes=await page.evaluate(()=>[0,113,149,157,359].map(i=>window.draw(i,true)));
      if(new Set(hashes).size<4) throw Error("Static cube");
      console.log(size,"pixel check",hashes);
      await page.screenshot({path:path.join(root,"view"+size+".png")});
      if(size===640){
        for(let i=0;i<moves.length*steps;i++){
          const data=await page.evaluate(i=>window.draw(i),i);
          fs.writeFileSync(path.join(root,"turn"+i+".png"),Buffer.from(data,"base64"));
        }
      }
      await page.close();
    }
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
