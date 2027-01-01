/* Independent compact-carbon-v1.3 renderer. No source image, molecule or scene input. */
(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const COLORS = {Red:'#e32124',Orange:'#f28b16',Pink:'#e87ab0',Yellow:'#e8cd12',
    Green:'#149329',Blue:'#1648d8',Purple:'#8c37b3',Grey:'#828282',Black:'#181818'};
  const ELEMENTS = new Set(('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split(' '));
  const REVERSED = {MeO:'O',EtO:'O',MeS:'S',MeO2C:'C',EtO2C:'C',HO2C:'C',
    O2N:'N',OHC:'C',iPrO:'O','i-PrO':'O',PivO:'O',TBDPSO:'O',H3CO:'O',CH3O:'O',Me2N:'N',NaOOC:'C',NaO2C:'C',NaO3S:'S',NaO:'O'};
  const median = xs => {xs=[...xs].sort((a,b)=>a-b);return xs.length?xs[Math.floor(xs.length/2)]:60};
  const dist = (p,q) => Math.hypot(q[0]-p[0],q[1]-p[1]);
  const mean = ps => [ps.reduce((s,p)=>s+p[0],0)/ps.length,ps.reduce((s,p)=>s+p[1],0)/ps.length];
  const point = (p,q,f,off=0) => {let dx=q[0]-p[0],dy=q[1]-p[1],l=Math.hypot(dx,dy)||1;return [p[0]+dx*f-dy/l*off,p[1]+dy*f+dx/l*off]};
  function element(tag,attrs={},text) {
    const e=document.createElementNS(NS,tag);
    for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));
    if(text!==undefined)e.textContent=text;
    return e;
  }
  function validate(g) {
    const fail=s=>{throw Error('CARBON-1.3：'+s)};
    if(!g||typeof g!=='object'||Array.isArray(g))fail('需要图对象');
    const keys=Object.keys(g);
    if(['symbols','coords','bonds'].some(k=>!keys.includes(k))||keys.some(k=>!['symbols','coords','bonds','brackets'].includes(k)))fail('字段应为 symbols / coords / bonds，可选 brackets');
    if(!Array.isArray(g.symbols)||!g.symbols.length||g.symbols.length>2000)fail('节点数量需为 1–2000');
    const n=g.symbols.length;
    if(!g.symbols.every(s=>typeof s==='string'&&s.length>0&&s.length<=128))fail('节点符号无效');
    if(!Array.isArray(g.coords)||g.coords.length!==n)fail('symbols 与 coords 长度不同');
    g.coords.forEach((p,i)=>{if(!Array.isArray(p)||p.length!==2||p.some(v=>typeof v!=='number'||!Number.isFinite(v)||v<0||v>1000||Math.abs(v*10-Math.round(v*10))>1e-7))fail('节点 '+i+' 坐标须在 0–1000 内且最多一位小数')});
    const pairs=new Set();
    if(!Array.isArray(g.bonds))fail('bonds 需要数组');
    for(const e of g.bonds) {
      if(!Array.isArray(e)||e.length!==3||!e.every(Number.isInteger))fail('键需为三个整数 [start,end,type]');
      const [a,b,t]=e,key=[Math.min(a,b),Math.max(a,b)].join(':');
      if(a<0||b<0||a>=n||b>=n||a===b||t<1||t>14)fail('键的索引或类型无效');
      if(pairs.has(key))fail('同一节点对存在重复键');pairs.add(key);
      if(dist(g.coords[a],g.coords[b])<.01)fail('相连节点坐标重合');
    }
    if(g.brackets!==undefined) {
      if(!Array.isArray(g.brackets)||!g.brackets.length)fail('没有括号时请省略 brackets');
      for(const b of g.brackets) {
        if(!b||Object.keys(b).sort().join(',')!=='atoms,repeat'||typeof b.repeat!=='string'||!b.repeat||b.repeat.length>64||!Array.isArray(b.atoms)||!b.atoms.length||new Set(b.atoms).size!==b.atoms.length||b.atoms.some(i=>!Number.isInteger(i)||i<0||i>=n))fail('重复括号的成员或次数无效');
      }
    }
    return g;
  }
  function cycles(g,allowed,limit=12) {
    // Shortest alternate path per edge, with query alternatives excluded from ring topology.
    const adj=g.symbols.map(()=>[]),result=new Map();
    for(const [a,b,t] of g.bonds)if(t!==9&&(!allowed||allowed.has(t))){adj[a].push(b);adj[b].push(a)}
    for(const [a,b,t] of g.bonds) {
      if(t===9||(allowed&&!allowed.has(t)))continue;
      const queue=[[a]],seen=new Set([a]);let found=null;
      for(let k=0;k<queue.length;k++) {
        const path=queue[k],u=path[path.length-1];if(path.length>limit)continue;
        for(const v of adj[u]) {
          if((u===a&&v===b)||(u===b&&v===a))continue;
          if(v===b){found=[...path,v];break}
          if(!seen.has(v)){seen.add(v);queue.push([...path,v])}
        }
        if(found)break;
      }
      if(found)result.set([...found].sort((x,y)=>x-y).join(','),found);
    }
    return [...result.values()];
  }
  function genericAtom(symbol) {
    const tagged=symbol.match(/^\[((Ar|Het)(?:\d+|[a-z]|['′″]+)?)-((?:\d+)?([A-Z][a-z]?)(?:•{0,2})(?:\d*[+-])?)\]$/);
    if(!tagged||(!ELEMENTS.has(tagged[4])&&tagged[4]!=='X'))return null;
    const body=tagged[3];
    return {family:tagged[1],baseFamily:tagged[2],index:tagged[1].slice(tagged[2].length),
      atom:ELEMENTS.has(body)||body==='X'?body:'['+body+']'};
  }
  let drawingId=0;
  function nodeInfo(symbol) {
    // The molecular label is retained verbatim in data-symbol and the export graph.
    const isotope=symbol.replace(/[\s()[\]]/g,'');
    if(['D','T','2H','3H'].includes(isotope)){
      const label=isotope==='2H'?'D':isotope==='3H'?'T':isotope;
      return {text:label,anchor:label,color:'#191919'};
    }
    if(COLORS[symbol.slice(1,-1)]&&symbol[0]==='[')return {ball:symbol.slice(1,-1)};
    if(symbol==='[*]')return {port:true};
    if(symbol==='[?]')return {text:'?',anchor:'?',color:'#191919'};
    const bracket=symbol[0]==='['&&symbol.endsWith(']'),body=bracket?symbol.slice(1,-1):symbol;
    const atom=body.match(/^(\d*)([A-Z][a-z]?)(•*)(\d*[+-])?$/);
    if(atom&&ELEMENTS.has(atom[2])&&(!bracket||atom[1]||atom[3]||atom[4])) {
      return {text:atom[2],anchor:atom[2],atom:atom[2],mass:atom[1],radical:atom[3],charge:atom[4]||'',
        hidden:symbol==='C',color:({O:'#df3039',N:'#2958b5',S:'#a88a13',P:'#c87522',F:'#249344',Cl:'#249344',Br:'#923d30',I:'#7740a0'})[atom[2]]||'#191919'};
    }
    return {text:bracket?'['+body+']':body,anchor:REVERSED[body]||((body.match(/[A-Z]/)||body.match(/[a-z?]/)||[body[0]])[0]),
      reversed:Object.hasOwn(REVERSED,body),variable:/^(R|Ar)(\d+|[a-z]|')?$/.test(body),color:'#191919'};
  }
  function render(graph,options={}) {
    const g=validate(graph),width=options.width||1000,height=options.height||700;
    if(!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0)throw Error('画布尺寸无效');
    const coords=g.coords.map(([x,y])=>[x*width/1000,y*height/1000]);
    const bondLength=median(g.bonds.filter(e=>e[2]!==9).map(([a,b])=>dist(coords[a],coords[b])));
    // ACS-style dimensions in points relative to the observed median bond, without relayout.
    const sw=bondLength*.6/14.4,fs=bondLength*10/14.4,sep=bondLength*.18,black='#000';
    const svg=element('svg',{xmlns:NS,viewBox:`0 0 ${width} ${height}`,width,height,role:'img','aria-label':'CARBON-1.3 标注重绘','data-renderer':'compact-carbon-v1.3'});
    svg.append(element('rect',{width,height,fill:'white'}));
    const annotations=element('g',{'data-layer':'annotations'}),bonds=element('g',{'data-layer':'bonds'}),labels=element('g',{'data-layer':'nodes'});
    const ctx=document.createElement('canvas').getContext('2d');
    const measure=(text,size)=>{ctx.font=`${size}px Arial, Helvetica, sans-serif`;return ctx.measureText(text)};
    const marked=g.symbols.map(genericAtom);
    // Only the prediction graph supplies ring membership. Never use the image,
    // reference annotations, or proximity to invent missing vertices/edges.
    const genericBonds=g.bonds.filter(([a,b,t])=>t!==9&&marked[a]&&marked[b]&&marked[a].baseFamily===marked[b].baseFamily);
    const genericCycles=genericBonds.length?cycles({...g,bonds:genericBonds},null,g.symbols.length).filter(c=>c.length>=3):[];
    const genericMembers=new Set(genericCycles.flat());
    const boxes=coords.map(()=>null),infos=g.symbols.map((symbol,i)=>genericMembers.has(i)?{...nodeInfo(marked[i].atom),generic:marked[i]}:nodeInfo(symbol));
    // Only shorten known display labels. Keep data-symbol and input Mol-JSON intact.
    const displayAlias = /^\[(?:Me|Et|Ph|Ts|Bn|OMe|iPr|OAc|CF3|CO2Et|R[0-9]*)\]$/;
    for (const info of infos) {
      info.color = black;
      if (displayAlias.test(info.text)) info.text = info.text.slice(1,-1);
    }
    if(marked.some(Boolean))svg.setAttribute('data-generic-ring-version','generic-ring-vertices-v2');
    // Allene/cumulene centers need an explicit dot even in skeletal notation.
    // Topology, rather than the predicted angle, identifies the central carbon.
    const alleneCenters=new Set();
    g.symbols.forEach((symbol,i)=>{
      if(symbol!=='C')return;
      const incident=g.bonds.filter(([a,b])=>a===i||b===i);
      if(incident.length===2&&incident.every(([a,b,t])=>t===2&&infos[a===i?b:a].atom==='C'))alleneCenters.add(i);
    });
    // Explicit bonded H nodes count normally. Infer only ordinary B/N/O valence where
    // every incident bond has a definite order; do not infer aromatic/query valence.
    if(options.inferHydrogens!==false)infos.forEach((info,i)=>{
      if(!['B','N','O'].includes(info.atom)||info.radical||info.generic)return;
      const incident=g.bonds.filter(e=>e[0]===i||e[1]===i),orders={1:1,2:2,3:3,5:1,6:1,8:1,10:1,11:2,12:0,13:1};
      if(incident.some(e=>!Object.hasOwn(orders,e[2])||(e[2]===12&&e[0]!==i)))return;
      const charge=info.charge?(info.charge.endsWith('+')?1:-1)*(Number(info.charge.slice(0,-1))||1):0;
      const ammonium=info.atom==='N'&&charge===1;
      if(Math.abs(charge)>1||(!incident.length&&!ammonium))return;
      const valence=info.atom==='B'?3-charge:(info.atom==='N'?3:2)+charge,sum=incident.reduce((s,e)=>s+orders[e[2]],0),hydrogens=valence-sum;
      if(hydrogens<1||hydrogens>(ammonium?4:3))return;
      const right=incident.reduce((s,e)=>s+coords[e[0]===i?e[1]:e[0]][0]-coords[i][0],0)>bondLength*.1;
      const h='H'+(hydrogens>1?hydrogens:'');info.text=right?h+info.atom:info.atom+h;info.inferredH=hydrogens;
    });
    function line(parent,p,q,attrs={}) {parent.append(element('line',{x1:p[0],y1:p[1],x2:q[0],y2:q[1],stroke:black,'stroke-width':sw,'stroke-linecap':'round',...attrs}))}
    function path(parent,d,attrs={}) {parent.append(element('path',{d,stroke:black,'stroke-width':sw,fill:'none','stroke-linecap':'round','stroke-linejoin':'round',...attrs}))}
    function text(parent,value,x,y,size,color,attrs={}) {parent.append(element('text',{x,y,'font-family':'Arial, Helvetica, sans-serif','font-size':size,fill:color,...attrs},value))}
    // Compute text runs and glyph anchors independently of the source label geometry.
    infos.forEach((info,i)=>{
      const [x,y]=coords[i],layer=element('g',{'data-node':i,'data-symbol':g.symbols[i]});labels.append(layer);
      if(info.generic){layer.setAttribute('data-generic-family',info.generic.family);layer.setAttribute('data-generic-atom',info.generic.atom)}
      if(info.inferredH)layer.setAttribute('data-inferred-hydrogens',info.inferredH);
      if(alleneCenters.has(i)){
        const r=bondLength*.06;
        layer.append(element('circle',{cx:x,cy:y,r,fill:black,'data-allene-center':i}));
        boxes[i]=[x-r,y-r,x+r,y+r];return;
      }
      if(info.hidden||info.port)return;
      if(info.ball){const r=bondLength*.27;layer.append(element('circle',{cx:x,cy:y,r,fill:COLORS[info.ball]}));boxes[i]=[x-r,y-r,x+r,y+r];return}
      const content=info.text,runs=[];let cursor=0;
      const parts=content.match(/\d+|[^\d]+/g)||[];
      for(const p of parts){const digit=/^\d+$/.test(p)&&!/^\d+-/.test(content),size=fs*(digit?.68:1),dy=digit?(info.variable?-.32:.21)*fs:0,m=measure(p,size);runs.push({text:p,start:cursor,size,dy,m});cursor+=m.width}
      let anchorIndex=info.reversed?content.lastIndexOf(info.anchor):content.indexOf(info.anchor),anchor=info.anchor;
      // Terminal nicknames expand away from their sole physical neighbor. Keep
      // the literal spelling and graph coordinates; explicit MeO/EtO2C anchors
      // and multi-port groups retain their existing attachment semantics.
      const incident=g.bonds.filter(([a,b,t])=>t!==9&&(a===i||b===i));
      let centered=false;
      if(!info.atom&&!info.reversed&&!info.inferredH&&content.length>1&&incident.length===1) {
        const [a,b]=incident[0],neighbor=coords[a===i?b:a],nx=neighbor[0]-x,ny=neighbor[1]-y;
        if(nx>Math.abs(ny)*.35) {
          anchorIndex=content.length-1;anchor=content[anchorIndex];
        } else if(nx< -Math.abs(ny)*.35) {
          anchorIndex=0;anchor=content[0];
        } else centered=true;
      }
      let at=0,ax=0,ay=0;
      for(const r of runs){if(anchorIndex>=at&&anchorIndex<at+r.text.length){const pre=measure(r.text.slice(0,anchorIndex-at),r.size).width,m=measure(anchor,r.size);ax=r.start+pre+(m.actualBoundingBoxRight-m.actualBoundingBoxLeft)/2;ay=r.dy-((m.actualBoundingBoxAscent||r.size*.72)-(m.actualBoundingBoxDescent||0))/2;break}at+=r.text.length}
      if(centered)ax=cursor/2;
      const dx=x-ax,dy=y-ay,b=[];
      for(const r of runs){text(layer,r.text,dx+r.start,dy+r.dy,r.size,info.color);b.push([dx+r.start-r.m.actualBoundingBoxLeft,dy+r.dy-r.m.actualBoundingBoxAscent,dx+r.start+r.m.actualBoundingBoxRight,dy+r.dy+r.m.actualBoundingBoxDescent])}
      const bb=[Math.min(...b.map(b=>b[0])),Math.min(...b.map(b=>b[1])),Math.max(...b.map(b=>b[2])),Math.max(...b.map(b=>b[3]))];
      if(info.mass){const size=fs*.64,m=measure(info.mass,size),tx=bb[0]-m.width-fs*.05,ty=bb[1]+fs*.18;text(layer,info.mass,tx,ty,size,info.color);bb[0]=tx;bb[1]=Math.min(bb[1],ty-size*.75)}
      if(info.radical){text(layer,info.radical,bb[2]+fs*.07,bb[1]+fs*.19,fs*.8,info.color);bb[2]+=measure(info.radical,fs*.8).width+fs*.07}
      if(info.charge){const sign=info.charge.slice(-1)==='-'?'−':'+',magnitude=info.charge.slice(0,-1),r=fs*.24,cx=bb[2]+r+fs*.07,cy=bb[1]+fs*.04;layer.append(element('circle',{cx,cy,r,fill:'white',stroke:info.color,'stroke-width':sw*.7}));text(layer,sign,cx,cy,fs*.40,info.color,{'text-anchor':'middle','dominant-baseline':'central'});if(magnitude)text(layer,magnitude,cx+r*1.25,cy+fs*.12,fs*.58,info.color);bb[2]=cx+r+(magnitude?measure(magnitude,fs*.58).width+fs*.1:0);bb[1]=Math.min(bb[1],cy-r)}
      boxes[i]=bb;layer.setAttribute('data-anchor',info.anchor);
    });
    function trim(p,q,box){if(!box)return p;const dx=q[0]-p[0],dy=q[1]-p[1],pad=bondLength*1.6/14.4,ts=[];if(dx>1e-7)ts.push((box[2]+pad-p[0])/dx);if(dx< -1e-7)ts.push((box[0]-pad-p[0])/dx);if(dy>1e-7)ts.push((box[3]+pad-p[1])/dy);if(dy< -1e-7)ts.push((box[1]-pad-p[1])/dy);const f=Math.max(0,Math.min(.48,...ts));return point(p,q,f)}
    // Choose schematic geometry using only this graph. An alternate non-arc
    // path identifies the local interior; disconnected fragments cannot steer it.
    const arcAdj=coords.map(()=>[]);
    for(const [a,b,t] of g.bonds)if(t!==14&&t!==9){arcAdj[a].push(b);arcAdj[b].push(a)}
    function arcGeometry(a,b){
      if(coords[a][0]>coords[b][0]||(coords[a][0]===coords[b][0]&&coords[a][1]>coords[b][1]))[a,b]=[b,a];
      const p=coords[a],q=coords[b],length=dist(p,q),mid=point(p,q,.5);
      const queue=[a],prev=new Map([[a,null]]);
      for(let k=0;k<queue.length&&!prev.has(b);k++)for(const v of arcAdj[queue[k]])if(!prev.has(v)){prev.set(v,queue[k]);queue.push(v)}
      const interior=[];
      if(prev.has(b)){for(let v=prev.get(b);v!==null&&v!==a;v=prev.get(v))interior.push(v)}
      else interior.push(...new Set([...arcAdj[a],...arcAdj[b]].filter(v=>v!==a&&v!==b)));
      const center=interior.length?mean(interior.map(i=>coords[i])):null;
      const cross=center?(q[0]-p[0])*(center[1]-mid[1])-(q[1]-p[1])*(center[0]-mid[0]):0;
      const preferred=cross>0?-1:1,hasInterior=Math.abs(cross)>length*length*.03;
      const segmentDistance=(x,u,v)=>{const dx=v[0]-u[0],dy=v[1]-u[1],d=dx*dx+dy*dy;
        return dist(x,point(u,v,d?Math.max(0,Math.min(1,((x[0]-u[0])*dx+(x[1]-u[1])*dy)/d)):0))};
      const strengths=Number.isFinite(options.arcCurvature)?[Math.max(.15,Math.min(1.5,options.arcCurvature))]:[.8,.5,1.1];
      let best=null;
      for(const sign of [preferred,-preferred])for(const strength of strengths){
        const c=point(p,q,.5,sign*length*strength),u=trim(p,c,boxes[a]),v=trim(q,c,boxes[b]);
        let score=Math.abs(strength-.8)*.3+(hasInterior&&sign!==preferred?6:0);
        for(let k=1;k<20;k++){
          const f=k/20,h=1-f,x=[h*h*u[0]+2*h*f*c[0]+f*f*v[0],h*h*u[1]+2*h*f*c[1]+f*f*v[1]];
          if(x[0]<sw||x[0]>width-sw||x[1]<sw||x[1]>height-sw)score+=30;
          coords.forEach((pt,i)=>{
            if(i===a||i===b)return;
            const box=boxes[i],distance=box?Math.hypot(Math.max(box[0]-x[0],0,x[0]-box[2]),Math.max(box[1]-x[1],0,x[1]-box[3])):dist(x,pt);
            score+=Math.max(0,1-distance/(bondLength*.15))*8;
          });
          for(const [i,j,t] of g.bonds)if(t!==9&&t!==14)score+=Math.max(0,1-segmentDistance(x,coords[i],coords[j])/(sw*3));
        }
        if(!best||score<best.score)best={u,v,c,bend:sign*strength,score};
      }
      if(options.arcDirection==='reverse'){
        const c=point(p,q,.5,-best.bend*length);
        return {u:trim(p,c,boxes[a]),v:trim(q,c,boxes[b]),c,bend:-best.bend};
      }
      return best;
    }
    // Clip just the lower stroke at true interior crossings. Compound bonds
    // share one clip so both rails break together, even at multiple crossings.
    const segments=[],prefix='carbon-cross-'+(++drawingId)+'-';
    const ringCycles=cycles(g),aromatic=cycles(g,new Set([4])),queryGroups=new Map();
    for(const [a,b,t] of g.bonds) {
      if(t===9){if(!queryGroups.has(a))queryGroups.set(a,[]);queryGroups.get(a).push(b);continue}
      const layer=element('g',{'data-type':t,'data-start':a,'data-end':b});bonds.append(layer);
      const p=trim(coords[a],coords[b],boxes[a]),q=trim(coords[b],coords[a],boxes[b]),l=dist(p,q),n=Math.max(2,Math.round(l/(bondLength*2.5/14.4)));
      if(t!==14&&l>sw)segments.push({a,b,p,q,l,layer,t,gaps:[]});
      if(t===1||t===4||t===8||t===12)line(layer,p,q,t===8?{stroke:'#000000','stroke-width':bondLength*2/14.4,'stroke-linecap':'butt'}:{});
      if(t===2) {
        const ring=ringCycles.filter(c=>c.some((u,i)=>u===a&&(c[(i+1)%c.length]===b||c[(i+c.length-1)%c.length]===b))).sort((a,b)=>a.length-b.length)[0];
        if(ring){const center=mean(ring.map(i=>coords[i])),cross=(q[0]-p[0])*(center[1]-p[1])-(q[1]-p[1])*(center[0]-p[0]),off=sep*(cross>=0?1:-1);line(layer,p,q);line(layer,point(p,q,.15,off),point(p,q,.85,off))}
        else for(const off of [-sep/2,sep/2])line(layer,point(p,q,0,off),point(p,q,1,off));
      }
      if(t===3)for(const off of [-sep,0,sep])line(layer,point(p,q,0,off),point(p,q,1,off));
      if(t===5){const pts=[p,point(p,q,1,bondLength*.1),point(p,q,1,-bondLength*.1)];layer.append(element('polygon',{points:pts.map(p=>p.join(',')).join(' '),fill:black}))}
      if(t===6)for(let k=1;k<=n;k++){const f=k/n,off=bondLength*.1*f;line(layer,point(p,q,f,off),point(p,q,f,-off),{'stroke-width':sw,'stroke-linecap':'butt'})}
      if(t===13)for(let k=1;k<=n;k++){const f=(k-.5)/n,off=bondLength*.09;line(layer,point(p,q,f,off),point(p,q,f,-off),{'stroke-width':sw,'stroke-linecap':'butt'})}
      if(t===14){
        const arc=arcGeometry(a,b);
        path(layer,`M ${arc.u.join(' ')} Q ${arc.c.join(' ')} ${arc.v.join(' ')}`,{
          'stroke-dasharray':`${bondLength*.09} ${bondLength*.07}`,'data-arc':'schematic',
          'data-arc-layout':'adaptive-v1','data-arc-bend':arc.bend});
      }
      if(t===7)line(layer,p,q,{'stroke-dasharray':`${bondLength*.09} ${bondLength*.07}`});
      if(t===10){const steps=Math.max(4,Math.round(l/(bondLength*.18)))*2;let d=`M ${p.join(' ')}`;for(let k=1;k<=steps;k++){const end=point(p,q,k/steps),ctrl=point(p,q,(k-.5)/steps,(k%2?1:-1)*bondLength*.09);d+=` Q ${ctrl.join(' ')} ${end.join(' ')}`}path(layer,d)}
      if(t===11){line(layer,point(p,q,0,sep/2),point(p,q,1,-sep/2));line(layer,point(p,q,0,-sep/2),point(p,q,1,sep/2))}
      if(t===12){const u=point(p,q,1),v=point(p,q,Math.max(0,1-bondLength*.18/l),bondLength*.07),w=point(p,q,Math.max(0,1-bondLength*.18/l),-bondLength*.07);path(layer,`M ${v.join(' ')} L ${u.join(' ')} L ${w.join(' ')}`)}
    }
    const cross=(x,y,u,v)=>x*v-y*u;
    const thickness=t=>[3,5,6,13].includes(t)?4:[2,8,10,11].includes(t)?2:0.5;
    // Keep stereochemical marks continuous, then favor the later bond.
    segments.sort((a,b)=>Number([5,6,8].includes(a.t))-Number([5,6,8].includes(b.t)));
    const defs=element('defs');
    segments.forEach(({a,b,p,q,l,layer,t,gaps},i)=>{
      const x=q[0]-p[0],y=q[1]-p[1];
      for(let j=i+1;j<segments.length;j++){
        const other=segments[j];
        if(a===other.a||b===other.a||a===other.b||b===other.b)continue;
        const [u,v]=other.p,dx=other.q[0]-u,dy=other.q[1]-v;
        const det=cross(x,y,dx,dy);
        if(Math.abs(det)<1e-8*l*other.l)continue;
        const f=cross(u-p[0],v-p[1],dx,dy)/det,h=cross(u-p[0],v-p[1],x,y)/det;
        if(f<=0||f>=1||h<=0||h>=1)continue;
        const sine=Math.abs(det)/(l*other.l);
        const radius=sw*(1.5+thickness(other.t)+thickness(t)*Math.sqrt(Math.max(0,1-sine*sine)))/sine;
        const gap=Math.min(radius,l*.18,f*l*.8,(1-f)*l*.8);
        gaps.push([f*l-gap,f*l+gap]);
      }
      if(!gaps.length)return;
      const id=prefix+i,clip=element('clipPath',{id,clipPathUnits:'userSpaceOnUse'});
      const band=sw*7;
      let start=-band;
      function keep(end){
        if(end>start)clip.append(element('rect',{x:start,y:-band,width:end-start,height:2*band,
          transform:'matrix('+[x/l,y/l,-y/l,x/l,...p].join(' ')+')'}));
      }
      for(const [lo,hi] of gaps.sort((a,b)=>a[0]-b[0])){keep(lo);start=Math.max(start,hi)}
      keep(l+band);
      defs.append(clip);
      layer.setAttribute('clip-path','url(#'+id+')');
    });
    if(defs.childNodes.length)svg.append(defs);

    aromatic.forEach(c=>{const center=mean(c.map(i=>coords[i])),r=Math.min(...c.map(i=>dist(center,coords[i])))*.61;bonds.append(element('circle',{cx:center[0],cy:center[1],r,fill:'none',stroke:black,'stroke-width':sw,'data-aromatic-ring':c.join(',')}))});
    // The tags stay attached to their original vertices in the graph/DOM. Draw
    // the atomic suffix at each vertex and the family name once per closed ring.
    // Incomplete/mixed Ar-vs-Het rings retain literal labels. Distinct indices
    // within one base family remain visible together rather than guessing one.
    for(const members of genericCycles) {
      const families=[...new Set(members.map(i=>marked[i].family))].sort(),family=families.join('/'),center=mean(members.map(i=>coords[i]));
      const inside=Math.min(...members.map((a,j)=>{const p=coords[a],q=coords[members[(j+1)%members.length]];return Math.abs((q[0]-p[0])*(center[1]-p[1])-(q[1]-p[1])*(center[0]-p[0]))/(dist(p,q)||1)}));
      const tokens=[];
      families.forEach((name,i)=>{
        if(i)tokens.push({text:'/',scale:1,raised:false});
        const parts=name.match(/^(Ar|Het)(.*)$/);
        tokens.push({text:parts[1],scale:1,raised:false});
        if(parts[2])tokens.push({text:parts[2],scale:.68,raised:true});
      });
      const base=fs*.9,measureTokens=size=>tokens.reduce((w,t)=>w+measure(t.text,size*t.scale).width,0);
      const size=base*Math.min(1,inside*1.35/(measureTokens(base)||1),inside*1.1/base);
      const layer=element('g',{'data-generic-ring':family,'data-members':members.join(',')});
      const style={'dominant-baseline':'central','paint-order':'stroke',stroke:'white','stroke-width':sw*1.5};
      if(families.length===1&&tokens.length===1){
        text(layer,family,center[0],center[1],size,black,{'data-generic-label':family,'text-anchor':'middle',...style});
      }else{
        const label=element('g',{'data-generic-label':family});
        if(families.length>1){layer.setAttribute('data-generic-ambiguous','true');layer.append(element('title',{},'环节点标签编号不一致：'+families.join(' / ')))}
        let x=center[0]-measureTokens(size)/2;
        for(const token of tokens){
          text(label,token.text,x,center[1]-(token.raised?size*.36:0),size*token.scale,black,{...style,...(token.raised?{'data-generic-superscript':token.text}:{})});
          x+=measure(token.text,size*token.scale).width;
        }
        layer.append(label);
      }
      annotations.append(layer);
    }
    for(const [a,candidates] of queryGroups) {
      const layer=element('g',{'data-unlocalized':a,'data-candidates':candidates.join(',')});
      layer.append(element('title',{},'备选连接：'+candidates.join(', ')+'；仅代表一次连接'));
      for(const b of candidates){
        const e=element('g',{'data-type':9,'data-start':a,'data-end':b});
        line(e,trim(coords[a],coords[b],boxes[a]),trim(coords[b],coords[a],boxes[b]),
          {'stroke-width':sw*.85,'stroke-dasharray':`${bondLength*.09} ${bondLength*.07}`});
        layer.append(e);
      }
      bonds.append(layer);
    }
    // Port is the existing endpoint at the center of a perpendicular wavy boundary.
    infos.forEach((info,i)=>{if(!info.port)return;const edge=g.bonds.find(e=>e[0]===i||e[1]===i),p=coords[i],neighbor=edge?coords[edge[0]===i?edge[1]:edge[0]]:[p[0]-bondLength,p[1]],l=dist(neighbor,p)||1,nx=-(p[1]-neighbor[1])/l,ny=(p[0]-neighbor[0])/l,ux=ny,uy=-nx,span=bondLength*.55,steps=8;let d='';for(let k=0;k<=steps*4;k++){const s=(k/(steps*4)-.5)*span,amp=Math.sin(s/span*4*Math.PI)*bondLength*.035,pt=[p[0]+nx*s+ux*amp,p[1]+ny*s+uy*amp];d+=(k?' L ':'M ')+pt.join(' ')}path(annotations,d,{'data-port':i})});
    // CARBON stores membership, not bracket geometry: reconstruct orientation from crossing bonds.
    const repeatBoxes=[];
    for(const [index,bracket] of (g.brackets||[]).entries()) {
      const inside=new Set(bracket.atoms),crossings=g.bonds.filter(([a,b,t])=>t!==9&&(inside.has(a)!==inside.has(b))),center=mean(bracket.atoms.map(i=>coords[i]));
      const mid=crossings.map(([a,b])=>point(coords[a],coords[b],.5));let axis;
      if(mid.length>=2)axis=[mid[1][0]-mid[0][0],mid[1][1]-mid[0][1]];
      else if(mid.length)axis=[mid[0][0]-center[0],mid[0][1]-center[1]];
      else axis=[1,0];
      let al=Math.hypot(...axis)||1;axis=axis.map(v=>v/al);if(axis[0]<0)axis=axis.map(v=>-v);
      const normal=[-axis[1],axis[0]],project=p=>[(p[0]-center[0])*axis[0]+(p[1]-center[1])*axis[1],(p[0]-center[0])*normal[0]+(p[1]-center[1])*normal[1]],world=(u,v)=>[center[0]+u*axis[0]+v*normal[0],center[1]+u*axis[1]+v*normal[1]];
      const projected=bracket.atoms.flatMap(i=>boxes[i]?[[boxes[i][0],boxes[i][1]],[boxes[i][2],boxes[i][1]],[boxes[i][2],boxes[i][3]],[boxes[i][0],boxes[i][3]]].map(project):[project(coords[i])]);
      let lo=Math.min(...projected.map(p=>p[0]))-bondLength*.23,hi=Math.max(...projected.map(p=>p[0]))+bondLength*.23;
      const along=mid.map(project).map(p=>p[0]);if(along.length>=2){lo=Math.min(lo,Math.min(...along));hi=Math.max(hi,Math.max(...along))}
      const top=Math.min(...projected.map(p=>p[1]))-bondLength*.32,bottom=Math.max(...projected.map(p=>p[1]))+bondLength*.32,layer=element('g',{'data-bracket':index,'data-members':bracket.atoms.join(',')});
      for(const [u,sign] of [[lo,1],[hi,-1]]){const p=world(u+sign*bondLength*.055,top),c=world(u-sign*bondLength*.08,(top+bottom)/2),q=world(u+sign*bondLength*.055,bottom);path(layer,`M ${p.join(' ')} Q ${c.join(' ')} ${q.join(' ')}`)}
      const size=fs*.78,metrics=measure(bracket.repeat,size),padding=bondLength*.055;
      let tp,repeatBox,score=Infinity;
      for(const extraV of [0,.14,.28,.42,.56])for(const extraU of [0,.14,-.14,.28,-.28]) {
        const p=world(hi+bondLength*(.09+extraU),bottom+fs*.45+extraV*bondLength),box=[p[0],p[1]-metrics.actualBoundingBoxAscent,p[0]+metrics.width,p[1]+metrics.actualBoundingBoxDescent];
        let penalty=extraV+Math.abs(extraU);
        for(const b of [...boxes.filter(Boolean),...repeatBoxes])if(box[0]-padding<b[2]&&box[2]+padding>b[0]&&box[1]-padding<b[3]&&box[3]+padding>b[1])penalty+=100;
        for(const [a,b,t]of g.bonds)if(t!==9)for(const f of [.2,.4,.6,.8]){const q=point(coords[a],coords[b],f);if(q[0]>box[0]-padding&&q[0]<box[2]+padding&&q[1]>box[1]-padding&&q[1]<box[3]+padding)penalty+=10}
        if(box[0]<0||box[2]>width||box[1]<0||box[3]>height)penalty+=1000;
        if(penalty<score){score=penalty;tp=p;repeatBox=box}
      }
      repeatBoxes.push(repeatBox);text(layer,bracket.repeat,tp[0],tp[1],size,black,{'data-repeat':bracket.repeat});annotations.append(layer);
    }
    svg.append(bonds,annotations,labels);
    if(options.showIndices){const ids=element('g',{'data-layer':'indices'});coords.forEach(([x,y],i)=>{ids.append(element('circle',{cx:x,cy:y,r:sw*1.3,fill:'#1774b9'}));text(ids,String(i),x+sw*3,y-sw*3,fs*.53,'#1774b9',{'paint-order':'stroke',stroke:'white','stroke-width':sw*1.5})});svg.append(ids)}
    // A source node can sit near a crop edge; outward text still needs room.
    const extents=[...boxes.filter(Boolean),...repeatBoxes],pad=fs*.2;
    const left=Math.min(0,...extents.map(b=>b[0]-pad)),top=Math.min(0,...extents.map(b=>b[1]-pad));
    const right=Math.max(width,...extents.map(b=>b[2]+pad)),bottom=Math.max(height,...extents.map(b=>b[3]+pad));
    svg.setAttribute('viewBox',`${left} ${top} ${right-left} ${bottom-top}`);
    const background=svg.firstChild;
    if(background){background.setAttribute('x',left);background.setAttribute('y',top);background.setAttribute('width',right-left);background.setAttribute('height',bottom-top)}
    return svg;
  }
  function renderBundle(bundle,options={}) {
    if(!bundle||bundle.format!=='carbon13-render-bundle-v1'||bundle.coordinate_system!=='original_image_independent_xy_0_1000')throw Error('需要原图独立归一化坐标的重绘包');
    const size=bundle.image_size;
    if(!Array.isArray(size)||size.length!==2||size.some(v=>!Number.isFinite(v)||v<=0))throw Error('重绘包缺少有效的原图宽高');
    return render(bundle.graph,{...options,width:size[0],height:size[1]});
  }
  window.Carbon13=Object.freeze({render,renderBundle,validate,version:'compact-carbon-v1.3',revision:'acs-20270101',arcLayoutVersion:'adaptive-v1',genericRingVersion:'generic-ring-vertices-v2'});
})();
