/* Independent compact-carbon-v1.3 renderer. No source image, molecule or scene input. */
(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const COLORS = {Red:'#e32124',Orange:'#f28b16',Pink:'#e87ab0',Yellow:'#e8cd12',
    Green:'#149329',Blue:'#1648d8',Purple:'#8c37b3',Grey:'#828282',Black:'#181818'};
  const ELEMENTS = new Set(('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split(' '));
  const REVERSED = {MeO:'O',EtO:'O',MeS:'S',MeO2C:'C',EtO2C:'C',HO2C:'C',
    O2N:'N',OHC:'C',iPrO:'O','i-PrO':'O',PivO:'O',TBDPSO:'O',H3CO:'O',CH3O:'O',Me2N:'N',NaOOC:'C',NaO2C:'C',NaO3S:'S',NaO:'O'};
  // Pairs are written from the point of attachment outward. Never reverse
  // arbitrary strings: CN and NC, for example, can be different groups.
  const orientations = new Map();
  function pair(right,left) {
    orientations.set(right,[right,left]);
    orientations.set(left,[right,left]);
  }
  for(const [right,left] of [
    ['CF3','F3C'],['CCl3','Cl3C'],['CBr3','Br3C'],['CH3','H3C'],
    ['CHO','OHC'],['COOH','HOOC'],['NO2','O2N'],['NH2','H2N'],
    ['OH','HO'],['SH','HS'],['NMe2','Me2N'],['NEt2','Et2N'],
    ['PPh2','Ph2P'],['PPh3','Ph3P'],['SiMe3','Me3Si'],['SO3Na','NaO3S'],
    ['OCH3','H3CO'],['OCF3','F3CO'],['COONa','NaOOC'],['COOMe','MeOOC']
  ]) pair(right,left);
  for(const tail of ['Me','Et','Bn','Ph','Ac','Boc','Cbz','Fmoc','Ts','Ms','Tf','TMS','TBS','TIPS',
      'TBDMS','TBDPS','Piv','THP','Bz','Tr','PMB','iPr','i-Pr','tBu','t-Bu','nPr','nBu','R','Ar','H','Na']) {
    pair('O'+tail,tail+'O');
    pair('S'+tail,tail+'S');
    pair('CO2'+tail,tail+'O2C');
    pair('SO2'+tail,tail+'O2S');
    if(tail!=='H'&&tail!=='Na') {
      pair('NH'+tail,tail+'HN');
      pair('N'+tail,tail+'N');
    }
  }
  orientations.set('CH3O',['OCH3','CH3O']);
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
      reversed:Object.hasOwn(REVERSED,body),color:'#191919'};
  }
  function render(graph,options={}) {
    const g=validate(graph),width=options.width||1000,height=options.height||700;
    if(!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0)throw Error('画布尺寸无效');
    const coords=g.coords.map(([x,y])=>[x*width/1000,y*height/1000]);
    const bondLength=median(g.bonds.filter(e=>e[2]!==9).map(([a,b])=>dist(coords[a],coords[b])));
    // ACS-style dimensions relative to the median bond before label placement.
    const sw=bondLength*.75/14.4,fs=bondLength*9/14.4,sep=bondLength*.18,black='#000';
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
    for(const info of infos) {
      info.color=black;
      if(!info.text || info.atom || info.generic)continue;
      // Strip one encoding wrapper only. Preserve bracketed complexes, explicit
      // coefficients, nested brackets and all parentheses inside the label.
      const match=info.text.match(/^\[([^\[\]]+)\]$/);
      if(match && !/^(?:Fe|Co|Ni|Cr|Pt|Pd|Cu|Ru|Rh|Ir|Mn|Zn|Ag|Au)\(/.test(match[1]))
        info.text=match[1];
      const charged=info.text.match(/^([A-Z][a-z]?H[0-9]*)([+-])$/);
      if(charged){info.text=charged[1];info.charge=charged[2];continue}
      info.alias=!!info.text && !/^\d*\[/.test(info.text);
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
    const neighbors=coords.map(()=>[]);
    for(const [a,b,t] of g.bonds)if(t!==9&&t!==14){neighbors[a].push(b);neighbors[b].push(a)}
    // Keep a visible stem between a labelled atom and a close terminal group.
    // Only the display projection moves, never graph coordinates or ring vertices.
    const terminal=infos.map((info,i)=>!!info.alias && neighbors[i].length===1 &&
      !g.bonds.some(([a,b,t])=>(t===9||t===14)&&(a===i||b===i)));
    for(let i=0;i<coords.length;i++)if(terminal[i]) {
      const j=neighbors[i][0], d=dist(coords[i],coords[j]);
      if(!terminal[j] && !infos[j].hidden && !infos[j].port && d>0 && d<bondLength*.98)
        coords[i]=point(coords[j],coords[i],bondLength/d);
    }
    function layoutLabel(value,anchorIndex,center,x,y) {
      const size=fs;
      const runs=[];let cursor=0,at=0,ax=0,ay=0;
      // Split only alkyl prefixes, never the second letter of Sn, Si, Li, etc.
      // Keep punctuation and the original spelling for SVG text and export.
      const prefixes=new Set();
      for(const m of value.matchAll(/[in](?=-?(?:Pr|Bu|Pent|Hex|Hept|Oct|Non|Dec|Amyl))|[st](?=-?(?:Bu|Pent|Amyl))/g)){
        const left=value.slice(0,m.index);
        if(!left || /[0-9(OHNP]$|Si$/.test(left) || (left.endsWith("S") && m[0]==="t"))
          prefixes.add(m.index);
      }
      const parts=value.split(/(\d+)/);
      for(const part of parts){
        if(!part)continue;
        const end=at+part.length;
        while(at<end){
          const prefix=prefixes.has(at);
          let stop=at+1;
          if(!prefix)while(stop<end && !prefixes.has(stop))stop++;
          const token=value.slice(at,stop), digit=/^\d+$/.test(token);
          const raised=prefix || (at===0 && /^\d+[A-Z]/.test(value));
          const script=prefix || (digit && !/^\d+-/.test(value) && !(at===0 && /^\d+\[/.test(value)));
          const font=script?size*.68:size, offset=script?(raised?-.36:.21)*size:0;
          const metric=measure(token,font);
          if(at<=anchorIndex && anchorIndex<at+token.length){
            const pre=measure(token.slice(0,anchorIndex-at),font).width;
            const glyph=measure(value[anchorIndex],font);
            ax=cursor+pre+(glyph.actualBoundingBoxRight-glyph.actualBoundingBoxLeft)/2;
            // A leading raised prefix must not lower the whole label.
            const ref=prefix?measure('B',size):glyph;
            ay=prefix?-(ref.actualBoundingBoxAscent||size*.72)/2:offset-((glyph.actualBoundingBoxAscent||font*.72)-(glyph.actualBoundingBoxDescent||0))/2;
          }
          runs.push({token,font,offset,cursor,metric});
          cursor+=metric.width;at+=token.length;
        }
      }
      if(center)ax=cursor/2;
      const bb=[Infinity,Infinity,-Infinity,-Infinity];
      for(const r of runs) {
        r.x=x-ax+r.cursor;r.y=y-ay+r.offset;
        const m=r.metric;
        bb[0]=Math.min(bb[0],r.x-m.actualBoundingBoxLeft);
        bb[1]=Math.min(bb[1],r.y-m.actualBoundingBoxAscent);
        bb[2]=Math.max(bb[2],r.x+m.actualBoundingBoxRight);
        bb[3]=Math.max(bb[3],r.y+m.actualBoundingBoxDescent);
      }
      return {runs,bb,anchor:value[anchorIndex]};
    }
    // Reserve room for internal abbreviations before placing the terminal groups.
    // Stretch only the interval between the two anchors in display coordinates.
    // Outside that interval the drawing on each side translates rigidly.
    const bridge=infos.map((info,i)=>info.alias && neighbors[i].length>1);
    function extent(i) {
      const info=infos[i];
      if(info.hidden||info.port||!info.text)return [0,0];
      const {bb}=layoutLabel(info.text,0,true,0,0);
      return [(bb[2]-bb[0])/2,(bb[3]-bb[1])/2];
    }
    for(const [i,j,type] of g.bonds){
      if(type===9||type===14||(!bridge[i]&&!bridge[j]))continue;
      const a=extent(i),b=extent(j);
      const delta=coords[j].map((v,k)=>v-coords[i][k]);
      const gap=delta.map((v,k)=>Math.abs(v)-a[k]-b[k]);
      if(Math.max(...gap)>=bondLength*.4)continue;
      // Keep near-vertical bonds vertical even with a very wide label.
      const axis=Math.abs(delta[0])<Math.abs(delta[1])*.35?1:
        Math.abs(delta[1])<Math.abs(delta[0])*.35?0:gap[0]>gap[1]?0:1;
      const span=Math.abs(delta[axis]);
      if(!span)continue;
      const start=Math.min(coords[i][axis],coords[j][axis]);
      const add=bondLength*.4-gap[axis];
      for(const p of coords)p[axis]+=add*(Math.max(0,Math.min(1,(p[axis]-start)/span))-.5);
    }
    function place(info,i,x,y) {
      const value=info.text;
      const idx=info.reversed?value.lastIndexOf(info.anchor):value.indexOf(info.anchor);
      // For an NH at the tip of a ring, put H in the open vertical sector.
      if(info.inferredH===1 && !info.charge && neighbors[i].length===2 && info.atom==='N'){
        const offsets=neighbors[i].map(k=>coords[k][1]-y);
        const dir=offsets.every(d=>d<-bondLength*.24)?1:offsets.every(d=>d>bondLength*.24)?-1:0;
        if(dir){
          const base=layoutLabel('N',0,false,x,y);
          const h=layoutLabel('H',0,false,x,y+dir*fs*.84);
          if(!coords.some(([u,v],k)=>i!==k&&Math.abs(u-x)<fs*.76&&Math.abs(v-y-dir*fs*.84)<fs*.76)){
            base.runs.push(...h.runs);
            base.bb[1]=Math.min(base.bb[1],h.bb[1]);
            base.bb[3]=Math.max(base.bb[3],h.bb[3]);
            return base;
          }
        }
      }
      if(!terminal[i] || value.length===1)
        return layoutLabel(value,Math.max(0,idx),info.alias&&neighbors[i].length!==1,x,y);
      const j=neighbors[i][0], dx=x-coords[j][0], dy=y-coords[j][1];
      const vertical=Math.abs(dx)<Math.abs(dy)*.35;
      const forms=orientations.get(value);
      const preferred=forms && forms[1]===value?-1:1;
      const sides=vertical?[preferred,-preferred]:[dx>0?1:-1];
      let best=null,score=Infinity;
      // Compare actual text bounds with nearby labels and the molecular skeleton.
      const length=Math.hypot(dx,dy);
      const trials=[[0],[.12],[.18],[.38],[.52],[.75],[1],[1.3]];
      // A small sideways correction is reserved for crowded vertical single bonds.
      if(vertical && g.bonds.some(([a,b,t])=>t===1 && (a===i||b===i)))
        trials.push([0,.18],[0,.24],[.18,.28],[0,.4],[0,.46]);
      for(const [extend,lateral=0] of trials) {
        if(extend && (terminal[j]||length>bondLength*1.5))continue;
        const shift=extend*bondLength/(length||1);
        for(const side of sides) {
          const label=forms?forms[side===1?0:1]:value;
          const center=vertical&&!forms;
          const index=center || side===1 ? 0 : label.length-1;
          const px=x+shift*dx+side*lateral*bondLength,py=y+shift*dy;
          const candidate=layoutLabel(label,index,center,px,py);
          candidate.position=[px,py];
          // Align a trailing numeric script as part of its group, not as the
          // vertical reference for the bond.
          if(index>0 && /[0-9]/.test(label[index]) && !forms){
            const offset=candidate.runs.at(-1).offset;
            for(const run of candidate.runs)run.y+=offset;
            candidate.bb[1]+=offset;candidate.bb[3]+=offset;
          }
          const [l,t,r,b]=candidate.bb, gap=sw*2.1;
          let cost=extend+2*lateral+(vertical&&side!==preferred?.08:0);
          // Keep a visible bond between two labels, including diagonal bonds
          // against descending letters (e.g. P–Cy). Use the same trim as drawing.
          if(bondLength>0 && boxes[j] && !terminal[j]){
            const p=trim(coords[j],candidate.position,boxes[j],bridge[j] ? .96 : .48);
            const q=trim(candidate.position,coords[j],candidate.bb);
            cost+=4*Math.max(0,.24-dist(p,q)/bondLength);
          }
          for(let k=0;k<coords.length;k++)if(k!==i) {
            const [u,v]=coords[k], box=boxes[k]||[u,v,u,v];
            const ox=Math.min(r-box[0],box[2]-l)+gap,oy=Math.min(b-box[1],box[3]-t)+gap;
            if(ox>0&&oy>0)cost+=1+Math.min(ox,oy)/sw;
          }
          for(const [a,z,type] of g.bonds) {
            if(a===i||z===i||type===9||type===14)continue;
            const p=coords[a],q=coords[z];
            if(Math.min(p[0],q[0])>r+gap||Math.max(p[0],q[0])<l-gap||
               Math.min(p[1],q[1])>b+gap||Math.max(p[1],q[1])<t-gap)continue;
            for(const f of [.25,.5,.75]){
              const [u,v]=point(p,q,f);
              if(u>l-gap&&u<r+gap&&v>t-gap&&v<b+gap)cost+=2;
            }
          }
          if(cost<score){best=candidate;score=cost}
        }
        if(score<.1)break;
      }
      coords[i]=best.position;
      return best;
    }
    // Lay out fixed atoms before their terminal labels, retaining node identities.
    const order=infos.map((_,i)=>i).sort((a,b)=>Number(terminal[a])-Number(terminal[b]));
    const nodeLayers=infos.map((_,i)=>element('g',{'data-node':i,'data-symbol':g.symbols[i]}));
    labels.append(...nodeLayers);
    order.forEach(i=>{
      const info=infos[i];
      const [x,y]=coords[i],layer=nodeLayers[i];
      if(!terminal[i]){layer.setAttribute('data-x',x);layer.setAttribute('data-y',y)}
      if(info.generic){layer.setAttribute('data-generic-family',info.generic.family);layer.setAttribute('data-generic-atom',info.generic.atom)}
      if(info.inferredH)layer.setAttribute('data-inferred-hydrogens',info.inferredH);
      if(alleneCenters.has(i)){
        const r=bondLength*.06;
        layer.append(element('circle',{cx:x,cy:y,r,fill:black,'data-allene-center':i}));
        boxes[i]=[x-r,y-r,x+r,y+r];return;
      }
      if(info.hidden||info.port)return;
      if(info.ball){const r=bondLength*.27;layer.append(element('circle',{cx:x,cy:y,r,fill:COLORS[info.ball]}));boxes[i]=[x-r,y-r,x+r,y+r];return}
      const {runs,bb,anchor}=place(info,i,x,y);
      for(const r of runs)text(layer,r.token,r.x,r.y,r.font,info.color);
      if(terminal[i]){
        layer.setAttribute('data-x',coords[i][0]);layer.setAttribute('data-y',coords[i][1]);
      }
      if(info.mass){const size=fs*.64,m=measure(info.mass,size),tx=bb[0]-m.width-fs*.05,ty=bb[1]+fs*.18;text(layer,info.mass,tx,ty,size,info.color);bb[0]=tx;bb[1]=Math.min(bb[1],ty-size*.75)}
      if(info.radical){text(layer,info.radical,bb[2]+fs*.07,bb[1]+fs*.19,fs*.8,info.color);bb[2]+=measure(info.radical,fs*.8).width+fs*.07}
      if(info.charge){const sign=info.charge.slice(-1)==='-'?'−':'+',magnitude=info.charge.slice(0,-1),r=fs*.24,cx=bb[2]+r+fs*.07,cy=bb[1]+fs*.04;layer.append(element('circle',{cx,cy,r,fill:'white',stroke:info.color,'stroke-width':sw*.7}));text(layer,sign,cx,cy,fs*.40,info.color,{'text-anchor':'middle','dominant-baseline':'central'});if(magnitude)text(layer,magnitude,cx+r*1.25,cy+fs*.12,fs*.58,info.color);bb[2]=cx+r+(magnitude?measure(magnitude,fs*.58).width+fs*.1:0);bb[1]=Math.min(bb[1],cy-r)}
      boxes[i]=bb;layer.setAttribute('data-anchor',anchor);
    });
    function trim(p,q,box,limit=.48){if(!box)return p;const dx=q[0]-p[0],dy=q[1]-p[1],pad=bondLength*1.6/14.4,ts=[];if(dx>1e-7)ts.push((box[2]+pad-p[0])/dx);if(dx< -1e-7)ts.push((box[0]-pad-p[0])/dx);if(dy>1e-7)ts.push((box[3]+pad-p[1])/dy);if(dy< -1e-7)ts.push((box[1]-pad-p[1])/dy);const f=Math.max(0,Math.min(limit,...ts));return point(p,q,f)}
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
      const p=trim(coords[a],coords[b],boxes[a],bridge[a] ? .96 : .48),q=trim(coords[b],coords[a],boxes[b],bridge[b] ? .96 : .48),l=dist(p,q),n=Math.max(2,Math.round(l/(bondLength*2.5/14.4)));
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
        if(i)tokens.push({text:'/',scale:1});
        const parts=name.match(/^(Ar|Het)(.*)$/);
        tokens.push({text:parts[1],scale:1});
        if(parts[2]){
          const numeric=/^\d+$/.test(parts[2]);
          tokens.push({text:parts[2],scale:.68,offset:numeric ? .21 : -.36,
            attrs:numeric?{'data-generic-subscript':parts[2]}:{'data-generic-superscript':parts[2]}});
        }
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
          text(label,token.text,x,center[1]+(token.offset||0)*size,size*token.scale,black,{...style,...token.attrs});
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
    // Keep the attachment wave centered on the endpoint, perpendicular to its bond.
    infos.forEach((info,i)=>{
      if(!info.port)return;
      const edge=g.bonds.find(e=>e[0]===i||e[1]===i),p=coords[i];
      const neighbor=edge?coords[edge[0]===i?edge[1]:edge[0]]:[p[0]-bondLength,p[1]];
      const length=dist(neighbor,p)||1,ux=(p[0]-neighbor[0])/length,uy=(p[1]-neighbor[1])/length;
      const cycles=2.5,steps=cycles*16;
      let d='';
      for(let k=0;k<=steps;k++){
        const t=k/steps-.5,s=t*bondLength*.55,amp=Math.sin(t*cycles*2*Math.PI)*bondLength*.035;
        const pt=[p[0]-uy*s+ux*amp,p[1]+ux*s+uy*amp];
        d+=(k?' L ':'M ')+pt.join(' ');
      }
      path(annotations,d,{'data-port':i});
    });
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
    const extents=[...boxes.filter(Boolean),...repeatBoxes,...coords.map(([x,y])=>[x,y,x,y])],pad=fs*.2;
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
  window.Carbon13=Object.freeze({render,renderBundle,validate,version:'compact-carbon-v1.3',revision:'acs-prefix-20270102',arcLayoutVersion:'adaptive-v1',genericRingVersion:'generic-ring-vertices-v2'});
})();
