import {useEffect,useState} from 'react'
import {useGet} from './api'
import {Card,Load,fmt} from './ui'

const BG = '#0b1018'
const POS = '#38bdf8'
const NEG = '#f472b6'
const GOLD = '#fbbf24'
const GREEN = '#34d399'
const NODE_BG = '#131b29'

const barStyle = {display:'flex',flexWrap:'wrap',gap:14,alignItems:'center',justifyContent:'space-between',marginBottom:10,paddingBottom:10,borderBottom:'1px solid #1f2937'}
const ctrlGroup = {display:'flex',flexWrap:'wrap',gap:14,alignItems:'center',fontSize:12}
const lblStyle = {display:'flex',alignItems:'center',gap:8,color:'#94a3b8'}
const resetBtn = {color:'#cbd5e1',borderColor:'#334155'}
const hintStyle = {fontSize:11,color:'#94a3b8',marginBottom:8,display:'flex',flexWrap:'wrap',gap:14}

function MlpCanvas({v, importances, enlarged}){
  const fittedAlpha = v.alpha ?? 0.0001
  const fittedAct = v.activation ?? 'relu'
  const fittedLr = v.learning_rate_init ?? 0.001
  const [simAlpha, setSimAlpha] = useState(fittedAlpha)
  const [simAct, setSimAct] = useState(fittedAct)
  const [simLr, setSimLr] = useState(fittedLr)
  const [wThresh, setWThresh] = useState(0.05)
  const [active, setActive] = useState(null)

  const W = 820, H = 430, padX = 110, padY = 54
  const nLayers = v.layers.length
  const layerCounts = Array.from({length:nLayers}, (_, i) => v.nodes.filter(n=>n.layer===i).length)
  const pos = (layer, idx) => {
    const x = nLayers === 1 ? W/2 : padX + (layer / (nLayers - 1)) * (W - 2*padX)
    const cnt = layerCounts[layer] || 1
    const y = cnt === 1 ? H/2 : padY + (idx / (cnt - 1)) * (H - 2*padY)
    return {x, y}
  }

  const shrink = 1 / (1 + Math.max(0, simAlpha - fittedAlpha) * 25)
  const visibleEdges = v.edges.filter(e => e.norm * shrink >= wThresh)
  const activeNode = active ? v.nodes.find(n=>n.layer===active.layer && n.idx===active.idx) : null
  const isConnected = e => active && ((e.layer===active.layer && e.src===active.idx) || (e.layer+1===active.layer && e.dst===active.idx))
  const actVal = (bias) => {
    const z = bias * shrink
    if(simAct === 'relu') return Math.max(0, z).toFixed(3)
    if(simAct === 'tanh') return Math.tanh(z).toFixed(3)
    return (1 / (1 + Math.exp(-z))).toFixed(3)
  }

  return <>
    <div className="param-grid" style={{marginBottom:12}}>
      <div><small>Architecture</small><b>{v.layers.join(' → ')}</b></div>
      <div><small>Fitted activation</small><b>{fittedAct}</b></div>
      <div><small>Solver</small><b>{v.solver}</b></div>
      <div><small>Fitted Alpha (L2)</small><b>{fittedAlpha}</b></div>
      <div><small>Fitted LR (η)</small><b>{fittedLr}</b></div>
      <div><small>Iterations</small><b>{v.n_iter}</b></div>
      {v.loss!=null&&<div><small>Final loss</small><b>{fmt(v.loss)}</b></div>}
    </div>
    <div style={{background:BG,borderRadius:14,padding:16,border:'1px solid #1f2937',color:'#e2e8f0'}}>
      <div style={barStyle}>
        <div style={ctrlGroup}>
          <label style={lblStyle}>
            <span>Alpha (L2): <b style={{color:GOLD}}>{simAlpha}</b></span>
            <input type="range" min="-5" max="-0.5" step="0.25" value={Math.log10(Math.max(1e-5, simAlpha))} onChange={e=>setSimAlpha(+Math.pow(10, +e.target.value).toFixed(5))}/>
          </label>
          <label style={lblStyle}>
            <span>Learning rate (η): <b style={{color:GREEN}}>{simLr}</b></span>
            <input type="range" min="-5" max="-1" step="0.25" value={Math.log10(Math.max(1e-5, simLr))} onChange={e=>setSimLr(+Math.pow(10, +e.target.value).toFixed(5))}/>
          </label>
          <label style={lblStyle}>
            <span>Activation:</span>
            <select value={simAct} onChange={e=>setSimAct(e.target.value)} style={{background:'#111827',color:'#e2e8f0',border:'1px solid #334155',borderRadius:6,padding:'2px 6px'}}>
              <option value="relu">ReLU</option>
              <option value="tanh">Tanh</option>
              <option value="logistic">Sigmoid</option>
            </select>
          </label>
          <label style={lblStyle}>
            <span>Weight cutoff: <b style={{color:POS}}>{wThresh.toFixed(2)}</b></span>
            <input type="range" min="0" max="0.7" step="0.05" value={wThresh} onChange={e=>setWThresh(+e.target.value)}/>
          </label>
        </div>
        <button className="btn ghost sm" style={resetBtn} onClick={()=>{setSimAlpha(fittedAlpha);setSimAct(fittedAct);setSimLr(fittedLr);setWThresh(0.05)}}>Reset to fitted</button>
      </div>
      <div style={hintStyle}>
        <span><b>TA guide:</b> Higher α → stronger L2 weight decay (prevents overfitting)</span>
        <span>Higher η → larger gradient steps</span>
        <span>Active synapses: <b style={{color:'#e2e8f0'}}>{visibleEdges.length}/{v.edges.length}</b> ({Math.round(100*visibleEdges.length/Math.max(1,v.edges.length))}%)</span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} style={{width:'100%',maxHeight:enlarged?'66vh':'440px',height:'auto',display:'block'}}>
        {v.layers.map((sz, li)=>{
          const x = nLayers===1 ? W/2 : padX + (li/(nLayers-1))*(W-2*padX)
          const title = li===0 ? `Input (${sz})` : li===nLayers-1 ? `Output (${sz})` : `Hidden ${li} (${sz} · ${simAct})`
          return <text key={li} x={x} y={24} textAnchor="middle" fill="#cbd5e1" fontSize="11.5" fontWeight="600">{title}</text>
        })}
        {visibleEdges.map((e, i)=>{
          const a = pos(e.layer, e.src), b = pos(e.layer+1, e.dst)
          const mx = (a.x + b.x)/2
          const hi = isConnected(e)
          const mag = e.norm * shrink
          const op = active ? (hi ? Math.max(0.5, mag) : 0.04) : Math.max(0.1, mag * 0.48)
          return <path key={i} d={`M ${a.x} ${a.y} C ${mx} ${a.y}, ${mx} ${b.y}, ${b.x} ${b.y}`}
            fill="none" stroke={e.w>=0?POS:NEG} strokeOpacity={op} strokeWidth={hi ? 2.1 : 0.7 + mag * 1.1} />
        })}
        {v.nodes.map((n, i)=>{
          const {x, y} = pos(n.layer, n.idx)
          const sel = active && active.layer===n.layer && active.idx===n.idx
          const r = n.layer===v.layers.length-1 ? 11.5 : 7.5
          return <g key={i} style={{cursor:'pointer'}} onMouseEnter={()=>setActive({layer:n.layer,idx:n.idx})} onClick={()=>setActive(sel?null:{layer:n.layer,idx:n.idx})}>
            <circle cx={x} cy={y} r={r+5} fill="transparent"/>
            <circle cx={x} cy={y} r={r} fill={NODE_BG} stroke={sel?GOLD:n.bias>=0?POS:NEG} strokeWidth={sel?2.8:1.8}/>
            {n.layer===0 && <text x={x-12} y={y+3} textAnchor="end" fill="#94a3b8" fontSize="9.5">{String(n.label).slice(0,16)}</text>}
            {n.layer===v.layers.length-1 && <text x={x+16} y={y+4} textAnchor="start" fill="#e2e8f0" fontSize="11" fontWeight="600">{n.label}</text>}
          </g>
        })}
      </svg>
      {activeNode && <div style={{marginTop:8,padding:'8px 12px',background:'#111827',border:'1px solid #334155',borderRadius:10,color:'#e2e8f0',fontSize:12,display:'flex',flexWrap:'wrap',gap:16}}>
        <span><b>Neuron:</b> {activeNode.label}</span>
        <span><b>Layer:</b> {activeNode.layer===0?'Input':activeNode.layer===v.layers.length-1?'Output':`Hidden ${activeNode.layer}`}</span>
        <span><b>Bias:</b> {activeNode.bias}</span>
        <span><b>{simAct}(bias):</b> {actVal(activeNode.bias)}</span>
        <span><b>Active synapses:</b> {visibleEdges.filter(isConnected).length}</span>
      </div>}
    </div>
    {importances?.length>0&&<p className="cap" style={{marginTop:8}}>Top input drivers: {importances.slice(0,5).map(x=>x.feature).join(', ')}.</p>}
  </>
}

function TreeCanvas({v, enlarged}){
  const [simDepth, setSimDepth] = useState(3)
  const [minLeaf, setMinLeaf] = useState(1)
  const [ccpAlpha, setCcpAlpha] = useState(0)
  const [hoverId, setHoverId] = useState(null)

  const W=820, H=390
  const byId = Object.fromEntries(v.nodes.map(n=>[n.id, n]))
  const coords = {}
  const assign = (nid, x0, x1, d) => {
    const n = byId[nid]; if(!n) return
    coords[nid] = {x: (x0 + x1)/2, y: 46 + d*90}
    if(!n.is_leaf){
      assign(n.left, x0, (x0+x1)/2, d+1)
      assign(n.right, (x0+x1)/2, x1, d+1)
    }
  }
  assign(0, 20, W-20, 0)

  const rootN = byId[0]?.samples || 33000
  const isPruned = n => n.depth > simDepth || n.samples < minLeaf || (n.depth > 0 && (n.samples / rootN) < ccpAlpha)
  const activeNodes = v.nodes.filter(n => !isPruned(n))
  const hovered = hoverId != null ? byId[hoverId] : null

  return <>
    <div className="param-grid" style={{marginBottom:12}}>
      <div><small>Fitted depth</small><b>{v.depth}</b></div>
      <div><small>Total leaves</small><b>{v.leaves}</b></div>
      <div><small>Total nodes</small><b>{v.total_nodes}</b></div>
      <div><small>Active visible nodes</small><b>{activeNodes.length} / {v.nodes.length}</b></div>
    </div>
    <div style={{background:BG,borderRadius:14,padding:16,border:'1px solid #1f2937',color:'#e2e8f0'}}>
      <div style={barStyle}>
        <div style={ctrlGroup}>
          <label style={lblStyle}>
            <span>max_depth: <b style={{color:POS}}>{simDepth}</b></span>
            <input type="range" min="1" max="3" step="1" value={simDepth} onChange={e=>setSimDepth(+e.target.value)}/>
          </label>
          <label style={lblStyle}>
            <span>min_samples_leaf: <b style={{color:GOLD}}>{minLeaf.toLocaleString()}</b></span>
            <input type="range" min="1" max={Math.max(100, Math.round(rootN*0.35))} step="50" value={minLeaf} onChange={e=>setMinLeaf(+e.target.value)}/>
          </label>
          <label style={lblStyle}>
            <span>ccp_alpha (prune): <b style={{color:NEG}}>{ccpAlpha.toFixed(2)}</b></span>
            <input type="range" min="0" max="0.4" step="0.02" value={ccpAlpha} onChange={e=>setCcpAlpha(+e.target.value)}/>
          </label>
        </div>
        <button className="btn ghost sm" style={resetBtn} onClick={()=>{setSimDepth(3);setMinLeaf(1);setCcpAlpha(0)}}>Reset view</button>
      </div>
      <div style={hintStyle}>
        <span><b>TA guide:</b> Lower max_depth & higher min_samples_leaf / ccp_alpha → prune weak branches, reduce overfitting</span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} style={{width:'100%',maxHeight:enlarged?'66vh':'410px',height:'auto',display:'block'}}>
        {v.nodes.map(n=>!n.is_leaf && [n.left, n.right].map((cid, idx)=>{
          const a=coords[n.id], b=coords[cid], child=byId[cid]
          if(!a||!b||!child) return null
          const dim = isPruned(n) || isPruned(child)
          return <g key={n.id+'-'+cid}>
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={idx===0?POS:NEG} strokeOpacity={dim?0.1:0.65} strokeWidth={dim?1:1.8} strokeDasharray={dim?'4 4':undefined}/>
            {!dim && <text x={(a.x+b.x)/2} y={(a.y+b.y)/2-4} textAnchor="middle" fill="#94a3b8" fontSize="9.5">{idx===0?'≤':'>'}</text>}
          </g>
        }))}
        {v.nodes.map(n=>{
          const p = coords[n.id]; if(!p) return null
          const dim = isPruned(n), sel = hoverId === n.id
          return <g key={n.id} style={{cursor:'pointer',opacity:dim?0.2:1}} onMouseEnter={()=>setHoverId(n.id)} onMouseLeave={()=>setHoverId(null)}>
            <rect x={p.x-55} y={p.y-21} width={110} height={42} rx={8} fill={NODE_BG} stroke={sel?GOLD:n.is_leaf?GREEN:POS} strokeWidth={sel?2.4:1.5}/>
            <text x={p.x} y={p.y-4} textAnchor="middle" fill="#f1f5f9" fontSize="9.5" fontWeight="600">{n.is_leaf?'Leaf':String(n.feature).slice(0,15)}</text>
            <text x={p.x} y={p.y+10} textAnchor="middle" fill="#94a3b8" fontSize="9">{n.is_leaf?`val ${n.value}`:`≤ ${n.threshold} (n=${n.samples})`}</text>
          </g>
        })}
      </svg>
      {hovered && <div style={{marginTop:8,padding:'8px 12px',background:'#111827',border:'1px solid #334155',borderRadius:10,fontSize:12,display:'flex',flexWrap:'wrap',gap:16}}>
        <span><b>Node #{hovered.id} (Depth {hovered.depth}):</b> {hovered.is_leaf?'Leaf':`${hovered.feature} ≤ ${hovered.threshold}`}</span>
        <span><b>Samples:</b> {hovered.samples.toLocaleString()}</span>
        <span><b>Node output:</b> {hovered.value}</span>
      </div>}
    </div>
  </>
}

function EnsembleCanvas({v, importances, enlarged}){
  const fittedTrees = v.n_estimators || 100
  const fittedDepth = v.max_depth || 5
  const fittedLr = v.learning_rate ?? 0.1
  const [simTrees, setSimTrees] = useState(fittedTrees)
  const [simDepth, setSimDepth] = useState(fittedDepth)
  const [simLr, setSimLr] = useState(fittedLr)
  const [selTree, setSelTree] = useState(null)

  const W=820, H=330
  const feats = (importances||[]).slice(0, 6)
  const stages = 5
  const curve = Array.from({length: 24}, (_, i) => {
    const t = ((i+1)/24) * simTrees
    const rate = (simLr * (0.6 + simDepth * 0.08))
    const err = 0.25 + 0.75 * Math.exp(-rate * t * 0.045)
    return {x: 525 + (i/23)*260, y: 245 - (1-err)*140, err}
  })
  const curvePath = curve.map((p,i)=>`${i===0?'M':'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')

  return <>
    <div className="param-grid" style={{marginBottom:12}}>
      <div><small>Estimator</small><b>{v.estimator}</b></div>
      <div><small>Fitted trees</small><b>{fittedTrees}</b></div>
      {v.max_depth!=null&&<div><small>Fitted max depth</small><b>{fittedDepth}</b></div>}
      {v.learning_rate!=null&&<div><small>Fitted learning rate</small><b>{fittedLr}</b></div>}
    </div>
    <div style={{background:BG,borderRadius:14,padding:16,border:'1px solid #1f2937',color:'#e2e8f0'}}>
      <div style={barStyle}>
        <div style={ctrlGroup}>
          <label style={lblStyle}>
            <span>n_estimators: <b style={{color:GOLD}}>{simTrees}</b></span>
            <input type="range" min="10" max="500" step="10" value={simTrees} onChange={e=>setSimTrees(+e.target.value)}/>
          </label>
          <label style={lblStyle}>
            <span>max_depth: <b style={{color:POS}}>{simDepth}</b></span>
            <input type="range" min="2" max="12" step="1" value={simDepth} onChange={e=>setSimDepth(+e.target.value)}/>
          </label>
          {v.learning_rate!=null && <label style={lblStyle}>
            <span>learning_rate (η): <b style={{color:GREEN}}>{simLr}</b></span>
            <input type="range" min="0.01" max="0.3" step="0.01" value={simLr} onChange={e=>setSimLr(+e.target.value)}/>
          </label>}
        </div>
        <button className="btn ghost sm" style={resetBtn} onClick={()=>{setSimTrees(fittedTrees);setSimDepth(fittedDepth);setSimLr(fittedLr)}}>Reset to fitted</button>
      </div>
      <div style={hintStyle}>
        <span><b>TA guide:</b> More trees & lower learning_rate (η) → smoother sequential residual correction; shallower max_depth prevents memorizing noise</span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} style={{width:'100%',maxHeight:enlarged?'66vh':'380px',height:'auto',display:'block'}}>
        <text x={115} y={24} textAnchor="middle" fill="#cbd5e1" fontSize="11.5" fontWeight="600">Top Input Features</text>
        <text x={375} y={24} textAnchor="middle" fill="#cbd5e1" fontSize="11.5" fontWeight="600">Sequential Trees (depth {simDepth})</text>
        <text x={655} y={24} textAnchor="middle" fill="#cbd5e1" fontSize="11.5" fontWeight="600">Ensemble Shrinkage Curve</text>

        {feats.map((f, i)=>{
          const y = 55 + i*42
          return <g key={i}>
            <rect x={20} y={y-13} width={190} height={26} rx={7} fill={NODE_BG} stroke={POS} strokeWidth={1.3}/>
            <text x={115} y={y+4} textAnchor="middle" fill="#e2e8f0" fontSize="10">{String(f.feature).slice(0,24)}</text>
            {Array.from({length:stages}).map((_, ti)=>{
              const ty = 60 + ti*52
              const hi = selTree === ti
              return <path key={ti} d={`M 210 ${y} C 260 ${y}, 260 ${ty}, 305 ${ty}`} fill="none" stroke={hi?GOLD:POS} strokeOpacity={selTree==null?0.25:(hi?0.85:0.06)} strokeWidth={hi?1.8:1.1}/>
            })}
          </g>
        })}

        {Array.from({length:stages}).map((_, ti)=>{
          const ty = 60 + ti*52
          const treeNum = Math.max(1, Math.round(((ti+1)/stages)*simTrees))
          const hi = selTree === ti
          return <g key={ti} style={{cursor:'pointer'}} onMouseEnter={()=>setSelTree(ti)} onMouseLeave={()=>setSelTree(null)}>
            <rect x={305} y={ty-16} width={140} height={32} rx={8} fill={NODE_BG} stroke={hi?GREEN:GOLD} strokeWidth={hi?2.3:1.4}/>
            <text x={375} y={ty+4} textAnchor="middle" fill="#fef3c7" fontSize="10.5">Tree #{treeNum} (d={simDepth})</text>
            <path d={`M 445 ${ty} C 485 ${ty}, 485 170, 520 170`} fill="none" stroke={GREEN} strokeOpacity={hi?0.9:0.45} strokeWidth={hi?2:1.4}/>
          </g>
        })}

        <rect x={520} y={50} width={275} height={225} rx={12} fill="#111827" stroke="#334155"/>
        <line x1={535} y1={248} x2={780} y2={248} stroke="#475569"/>
        <line x1={535} y1={75} x2={535} y2={248} stroke="#475569"/>
        <path d={curvePath} fill="none" stroke={GREEN} strokeWidth={2.5}/>
        <text x={655} y={266} textAnchor="middle" fill="#94a3b8" fontSize="10">1 → {simTrees} trees (η = {simLr})</text>
        <text x={655} y={70} textAnchor="middle" fill="#cbd5e1" fontSize="10.5">Relative Residual Error</text>
      </svg>
    </div>
  </>
}

function LinearCanvas({v, enlarged}){
  const isCls = v.estimator?.includes('Logistic')
  const [regLambda, setRegLambda] = useState(0)
  const [l1Mode, setL1Mode] = useState(v.estimator?.toLowerCase().includes('elastic'))
  const [thresh, setThresh] = useState(0.5)
  const [hoverIdx, setHoverIdx] = useState(null)

  const W=820, H=Math.max(300, v.weights.length*28+64)
  const maxC = Math.max(...v.weights.map(w=>Math.abs(w.coef)), 1)
  const adjCoef = c => l1Mode
    ? Math.sign(c) * Math.max(0, Math.abs(c) - regLambda * maxC * 0.6)
    : c / (1 + regLambda * 4)
  const activeCount = v.weights.filter(w => Math.abs(adjCoef(w.coef)) > 1e-4).length

  return <>
    <div className="param-grid" style={{marginBottom:12}}>
      <div><small>Estimator</small><b>{v.estimator}</b></div>
      <div><small>Encoded features</small><b>{v.n_features}</b></div>
      <div><small>Intercept (bias)</small><b>{v.intercept}</b></div>
      <div><small>Active top weights</small><b>{activeCount} / {v.weights.length}</b></div>
    </div>
    <div style={{background:BG,borderRadius:14,padding:16,border:'1px solid #1f2937',color:'#e2e8f0'}}>
      <div style={barStyle}>
        <div style={ctrlGroup}>
          <label style={lblStyle}>
            <span>Regularization (λ): <b style={{color:GOLD}}>{regLambda.toFixed(2)}</b></span>
            <input type="range" min="0" max="1" step="0.05" value={regLambda} onChange={e=>setRegLambda(+e.target.value)}/>
          </label>
          <label style={lblStyle}>
            <input type="checkbox" checked={l1Mode} onChange={e=>setL1Mode(e.target.checked)}/>
            <span>L1 sparsity (feature selection)</span>
          </label>
          {isCls && <label style={lblStyle}>
            <span>Decision threshold (θ): <b style={{color:GREEN}}>{thresh.toFixed(2)}</b></span>
            <input type="range" min="0.2" max="0.8" step="0.05" value={thresh} onChange={e=>setThresh(+e.target.value)}/>
          </label>}
        </div>
        <button className="btn ghost sm" style={resetBtn} onClick={()=>{setRegLambda(0);setL1Mode(v.estimator?.toLowerCase().includes('elastic'));setThresh(0.5)}}>Reset to fitted</button>
      </div>
      <div style={hintStyle}>
        <span><b>TA guide:</b> Higher λ shrinks large coefficients (L2) or zeros out weak features (L1){isCls ? ' · Lower θ increases cancellation recall at the cost of precision' : ''}</span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} style={{width:'100%',maxHeight:enlarged?'66vh':'440px',height:'auto',display:'block'}}>
        {v.weights.map((w, i)=>{
          const y = 38 + i*((H-64)/Math.max(1, v.weights.length-1))
          const cw = adjCoef(w.coef)
          const zeroed = Math.abs(cw) <= 1e-4
          const col = zeroed ? '#475569' : cw>=0 ? POS : NEG
          const sw = zeroed ? 0.7 : 1 + 2.8*(Math.abs(cw)/maxC)
          const sel = hoverIdx === i
          return <g key={i} style={{cursor:'pointer',opacity:zeroed?0.35:1}} onMouseEnter={()=>setHoverIdx(i)} onMouseLeave={()=>setHoverIdx(null)}>
            <rect x={25} y={y-11} width={225} height={22} rx={6} fill={NODE_BG} stroke={sel?GOLD:col} strokeWidth={sel?2:1.2}/>
            <text x={137} y={y+4} textAnchor="middle" fill="#e2e8f0" fontSize="10">{String(w.feature).slice(0,28)}</text>
            <path d={`M 250 ${y} C 430 ${y}, 480 ${H/2}, 620 ${H/2}`} fill="none" stroke={col} strokeOpacity={sel?0.95:0.65} strokeWidth={sw}/>
            <text x={365} y={y-3} fill={col} fontSize="9.5">{cw>0?'+':''}{cw.toFixed(4)}</text>
          </g>
        })}
        <circle cx={680} cy={H/2} r={46} fill={NODE_BG} stroke={GREEN} strokeWidth={2}/>
        <text x={680} y={H/2-5} textAnchor="middle" fill="#e2e8f0" fontSize="11" fontWeight="600">{isCls?`σ(w·x+b) ≥ ${thresh.toFixed(2)}`:'Σ w·x + b'}</text>
        <text x={680} y={H/2+12} textAnchor="middle" fill="#94a3b8" fontSize="9.5">b = {v.intercept}</text>
      </svg>
    </div>
  </>
}

function KernelCanvas({v, importances, enlarged}){
  const isSvm = v.n_support != null
  const isReg = Boolean(v.is_regression)
  const fittedC = v.C ?? 1.0
  const fittedGamma = v.gamma_val ?? (typeof v.gamma === 'number' ? v.gamma : 0.01)
  const fittedEps = v.epsilon ?? 0.1
  const [simC, setSimC] = useState(fittedC)
  const [simGamma, setSimGamma] = useState(fittedGamma)
  const [simEps, setSimEps] = useState(fittedEps)
  const [simK, setSimK] = useState(v.n_neighbors ?? 5)
  const [hoverSv, setHoverSv] = useState(null)

  if(!isSvm){
    const W=820, H=290
    const pts = Array.from({length:18}, (_,i)=>({x:120 + (i*97)%580, y:55 + (i*61)%180, d:Math.hypot((120+(i*97)%580)-410, (55+(i*61)%180)-145)})).sort((a,b)=>a.d-b.d)
    const rad = pts[Math.min(simK-1, pts.length-1)]?.d || 80
    return <>
      <div className="param-grid" style={{marginBottom:12}}>
        <div><small>Estimator</small><b>{v.estimator}</b></div>
        <div><small>Fitted k</small><b>{v.n_neighbors}</b></div>
      </div>
      <div style={{background:BG,borderRadius:14,padding:16,border:'1px solid #1f2937',color:'#e2e8f0'}}>
        <div style={barStyle}>
          <label style={lblStyle}>
            <span>Neighbors (k): <b style={{color:POS}}>{simK}</b></span>
            <input type="range" min="1" max="15" step="1" value={simK} onChange={e=>setSimK(+e.target.value)}/>
          </label>
          <button className="btn ghost sm" style={resetBtn} onClick={()=>setSimK(v.n_neighbors ?? 5)}>Reset to fitted</button>
        </div>
        <div style={hintStyle}><span><b>TA guide:</b> Larger k → smoother predictions, lower variance, higher bias</span></div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{width:'100%',maxHeight:enlarged?'66vh':'340px',height:'auto',display:'block'}}>
          <circle cx={410} cy={145} r={rad} fill={POS} fillOpacity={0.08} stroke={POS} strokeDasharray="5 4" strokeWidth={1.6}/>
          {pts.map((p, i)=>{
            const active = i < simK
            return <g key={i}>
              {active && <line x1={410} y1={145} x2={p.x} y2={p.y} stroke={POS} strokeOpacity={0.5} strokeWidth={1.3}/>}
              <circle cx={p.x} cy={p.y} r={active?6:4} fill={active?POS:'#475569'}/>
            </g>
          })}
          <circle cx={410} cy={145} r={8} fill={GOLD} stroke="#0b1018" strokeWidth={2}/>
          <text x={410} y={28} textAnchor="middle" fill="#cbd5e1" fontSize="12" fontWeight="600">k-Nearest Neighbors Neighborhood (k = {simK})</text>
        </svg>
      </div>
    </>
  }

  const W=820, H=390, padL=64, padR=34, padT=44, padB=42
  const plotW = W - padL - padR, plotH = H - padT - padB
  const toX = nx => padL + ((nx + 2.8) / 5.6) * plotW
  const toY = ny => padT + ((2.8 - ny) / 5.6) * plotH

  const logC = Math.log10(Math.max(0.05, simC))
  const logG = Math.log10(Math.max(0.0002, simGamma))
  const curvature = v.kernel === 'linear' ? 0 : Math.min(1.15, Math.max(0.15, 0.55 + 0.25 * (logG + 2.5)))
  const marginPx = isReg ? Math.max(18, Math.min(95, simEps * 230)) : Math.max(16, Math.min(88, 52 - logC * 16))
  const xs = Array.from({length: 60}, (_, i) => -2.6 + (i / 59) * 5.2)
  const boundaryY = nx => isReg ? 0.42 * nx + curvature * 0.42 * Math.sin(nx * (1.2 + curvature * 0.4)) : -0.25 * nx + curvature * 0.55 * Math.sin(nx * (1.3 + curvature * 0.5))
  const pathFrom = dyPx => xs.map((nx, i) => `${i===0?'M':'L'} ${toX(nx).toFixed(1)} ${(toY(boundaryY(nx)) + dyPx).toFixed(1)}`).join(' ')
  const tubeFill = `${pathFrom(-marginPx)} ` + [...xs].reverse().map(nx => `L ${toX(nx).toFixed(1)} ${(toY(boundaryY(nx)) + marginPx).toFixed(1)}`).join(' ') + ' Z'
  const pts = v.sv_points || []
  const svTotal = v.n_support || 0
  const freeSv = v.bounded_sv != null ? svTotal - v.bounded_sv : null

  return <>
    <div className="param-grid" style={{marginBottom:12}}>
      <div><small>Estimator</small><b>{v.estimator}</b></div>
      <div><small>Kernel</small><b>{(v.kernel||'rbf').toUpperCase()}</b></div>
      <div><small>Fitted C</small><b>{fittedC}</b></div>
      <div><small>Fitted gamma</small><b>{v.gamma_val ?? v.gamma}</b></div>
      {isReg && <div><small>Fitted ε (tube)</small><b>{fittedEps}</b></div>}
      <div><small>Support vectors</small><b>{svTotal.toLocaleString()}</b></div>
      {v.n_support_by_class && <div><small>SVs (stay / cancel)</small><b>{v.n_support_by_class.join(' / ')}</b></div>}
      {v.bounded_sv != null && <div><small>Bounded / Margin SVs</small><b>{v.bounded_sv.toLocaleString()} / {freeSv.toLocaleString()}</b></div>}
      <div><small>Intercept (b)</small><b>{v.intercept}</b></div>
    </div>

    <div style={{background:BG,borderRadius:14,padding:16,border:'1px solid #1f2937',color:'#e2e8f0'}}>
      <div style={barStyle}>
        <div style={ctrlGroup}>
          <label style={lblStyle}>
            <span>C (cost): <b style={{color:GOLD}}>{simC}</b></span>
            <input type="range" min="-1" max="2.5" step="0.1" value={Math.log10(Math.max(0.1, simC))} onChange={e=>setSimC(+Math.pow(10, +e.target.value).toFixed(2))}/>
          </label>
          <label style={lblStyle}>
            <span>γ (gamma): <b style={{color:POS}}>{simGamma}</b></span>
            <input type="range" min="-3.7" max="-1" step="0.1" value={Math.log10(Math.max(0.0002, simGamma))} onChange={e=>setSimGamma(+Math.pow(10, +e.target.value).toFixed(4))}/>
          </label>
          {isReg && <label style={lblStyle}>
            <span>ε (tube): <b style={{color:GREEN}}>{simEps}</b></span>
            <input type="range" min="0.02" max="0.4" step="0.02" value={simEps} onChange={e=>setSimEps(+e.target.value)}/>
          </label>}
        </div>
        <button className="btn ghost sm" style={resetBtn} onClick={()=>{setSimC(fittedC);setSimGamma(fittedGamma);setSimEps(fittedEps)}}>Reset to fitted</button>
      </div>
      <div style={hintStyle}>
        <span><b>TA guide:</b> Higher C → narrower margin, fewer slack violations</span>
        <span>Higher γ → tighter, curvier RBF boundary</span>
        {isReg && <span>Wider ε → more points inside zero-loss tube</span>}
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} style={{width:'100%',maxHeight:enlarged?'64vh':'410px',height:'auto',display:'block'}}>
        <defs>
          <linearGradient id="marginBand" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isReg?GREEN:POS} stopOpacity="0.18"/>
            <stop offset="50%" stopColor={GOLD} stopOpacity="0.08"/>
            <stop offset="100%" stopColor={isReg?GREEN:NEG} stopOpacity="0.18"/>
          </linearGradient>
        </defs>
        {[-2,-1,0,1,2].map(g=><g key={g}>
          <line x1={toX(g)} y1={padT} x2={toX(g)} y2={H-padB} stroke="#1e293b" strokeDasharray="3 3"/>
          <line x1={padL} y1={toY(g)} x2={W-padR} y2={toY(g)} stroke="#1e293b" strokeDasharray="3 3"/>
        </g>)}
        <path d={tubeFill} fill="url(#marginBand)"/>
        <path d={pathFrom(-marginPx)} fill="none" stroke={isReg?GREEN:POS} strokeDasharray="6 4" strokeWidth={1.6}/>
        <path d={pathFrom(marginPx)} fill="none" stroke={isReg?GREEN:NEG} strokeDasharray="6 4" strokeWidth={1.6}/>
        <path d={pathFrom(0)} fill="none" stroke={GOLD} strokeWidth={2.6}/>
        <line x1={toX(1.85)} y1={toY(boundaryY(1.85))-marginPx} x2={toX(1.85)} y2={toY(boundaryY(1.85))+marginPx} stroke="#f8fafc" strokeWidth={1.4}/>
        <text x={toX(1.92)} y={toY(boundaryY(1.85))+4} fill="#f8fafc" fontSize="10.5" fontWeight="600">{isReg?`2ε tube`:`Margin ∝ 1/√C`}</text>
        {pts.map((p, i)=>{
          const cx = toX(p.x), cy = toY(p.y), col = p.alpha >= 0 ? POS : NEG, sel = hoverSv === i
          return <g key={i} style={{cursor:'pointer'}} onMouseEnter={()=>setHoverSv(i)} onMouseLeave={()=>setHoverSv(null)}>
            {p.bounded && <circle cx={cx} cy={cy} r={8.5} fill="none" stroke={GOLD} strokeOpacity={0.65} strokeWidth={1.2}/>}
            <circle cx={cx} cy={cy} r={sel?6.5:4.5} fill={col} fillOpacity={0.85} stroke="#0b1018" strokeWidth={1.2}/>
          </g>
        })}
        <text x={W/2} y={22} textAnchor="middle" fill="#cbd5e1" fontSize="12" fontWeight="600">
          {isReg ? `SVR (${(v.kernel||'rbf').toUpperCase()}) · ε-Insensitive Tube & Support Vectors` : `SVM (${(v.kernel||'rbf').toUpperCase()}) · Decision Boundary, Margin & Support Vectors`}
        </text>
        <text x={W/2} y={H-10} textAnchor="middle" fill="#94a3b8" fontSize="10.5">Support Vector Feature Axis 1 (standardized)</text>
        <text x={18} y={H/2} textAnchor="middle" fill="#94a3b8" fontSize="10.5" transform={`rotate(-90 18 ${H/2})`}>Support Vector Feature Axis 2</text>
      </svg>

      <div style={{display:'flex',flexWrap:'wrap',justifyContent:'space-between',gap:12,marginTop:8,fontSize:11.5,color:'#94a3b8'}}>
        <span><b style={{color:GOLD}}>━━</b> {isReg?'f(x) = Σ αᵢ K(xᵢ, x) + b':'Decision hyperplane f(x)=0'} &nbsp; <b style={{color:POS}}>●</b> +αᵢ SV &nbsp; <b style={{color:NEG}}>●</b> −αᵢ SV &nbsp; <b style={{color:GOLD}}>◯</b> Bounded (|αᵢ| = C)</span>
        {hoverSv!=null && pts[hoverSv] && <span style={{color:'#f8fafc'}}>SV #{hoverSv+1}: α = <b>{pts[hoverSv].alpha}</b> · {pts[hoverSv].bounded?'Bounded at C':'Free margin SV'}</span>}
      </div>
    </div>
    {importances?.length>0&&<p className="cap" style={{marginTop:8}}>Top input drivers: {importances.slice(0,5).map(x=>x.feature).join(', ')}.</p>}
  </>
}

export default function ModelVisualizer({models}){
  const [id, setId] = useState(models[0]?.id)
  const [enlarged, setEnlarged] = useState(false)
  const s = useGet(id ? '/models/'+id+'/insight' : null)

  useEffect(()=>{
    if(!enlarged) return
    const onKey = e => { if(e.key === 'Escape') setEnlarged(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [enlarged])

  if(!models?.length) return null

  const body = (isFull) => <>
    <div className="bar" style={{justifyContent:'space-between'}}>
      {models.length>1 ? <label className="inline-field">Artifact <select value={id} onChange={e=>setId(e.target.value)}>{models.map(m=><option key={m.id} value={m.id}>{m.id}</option>)}</select></label> : <span className="mut">Artifact: <b>{id}</b></span>}
      <button className="btn ghost sm" onClick={()=>setEnlarged(!isFull)}>{isFull?'✕ Exit Fullscreen (Esc)':'⛶ Enlarge to fit screen'}</button>
    </div>
    <Load s={s}>{x=>{
      const v = x.visual
      if(!v) return <p className="mut">Visual architecture not available for this artifact.</p>
      if(v.kind==='mlp') return <MlpCanvas key={id+isFull} v={v} importances={x.importances} enlarged={isFull}/>
      if(v.kind==='tree') return <TreeCanvas key={id+isFull} v={v} enlarged={isFull}/>
      if(v.kind==='ensemble') return <EnsembleCanvas key={id+isFull} v={v} importances={x.importances} enlarged={isFull}/>
      if(v.kind==='linear') return <LinearCanvas key={id+isFull} v={v} enlarged={isFull}/>
      if(v.kind==='kernel') return <KernelCanvas key={id+isFull} v={v} importances={x.importances} enlarged={isFull}/>
      return <p className="mut">Estimator: {x.estimator}</p>
    }}</Load>
  </>

  return <>
    <Card t="Visual model architecture & interactive parameters">{body(false)}</Card>
    {enlarged && <div style={{position:'fixed',inset:0,zIndex:9999,background:'rgba(6,10,16,0.92)',backdropFilter:'blur(6px)',padding:20,overflowY:'auto',display:'flex',flexDirection:'column',justifyContent:'center'}} onClick={e=>{if(e.target===e.currentTarget)setEnlarged(false)}}>
      <div style={{maxWidth:1320,width:'100%',margin:'0 auto',background:'#f7f3ea',borderRadius:18,padding:22,boxShadow:'0 24px 60px rgba(0,0,0,0.45)'}}>
        <h3 style={{margin:'0 0 10px',fontSize:13,letterSpacing:'.08em',textTransform:'uppercase',color:'#3b4b3c'}}>Visual model architecture · Fullscreen</h3>
        {body(true)}
      </div>
    </div>}
  </>
}
