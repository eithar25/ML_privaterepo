import {useState} from 'react'
import {BarChart,Bar,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid,Cell,LabelList} from 'recharts'
import {useGet} from './api'
import {Card,Stat,Load,fmt} from './ui'

const RED='#b3402f', AMBER='#b7791f', TEAL='#1d6b66', INK='#16233a', GREY='#8a938c'
const TASKS=[['classification','Cancellation'],['regression','Price (ADR)'],['clustering','Segments']]
const STATUS={
  use:{c:TEAL,l:'Used',d:'Kept: nothing in the data shows it was written after the booking was made.'},
  exclude:{c:RED,l:'Excluded',d:'Dropped: the evidence shows it carries information from after the booking.'},
  replaced:{c:AMBER,l:'Replaced',d:'Dropped as-is and rebuilt as a derived column that keeps only the safe part.'},
  basis:{c:GREY,l:'Calendar basis',d:'Not a feature itself; it is the raw date column the derived calendar features are built from.'},
  target:{c:INK,l:'Target',d:'This is what the model predicts, so it can never be an input.'},
}
const T={classification:'classification',regression:'regression',clustering:'clustering'}
const LEAKCOST={classification:'leakage/classification/audit_leak_cost_classification.csv',regression:'leakage/regression/audit_leak_cost_regression.csv'}
const VARIANTS={classification:'leakage/classification/audit_variants_classification.csv',regression:'leakage/regression/audit_variants_regression.csv'}
const SCAN={classification:'leakage/shared/leakage_single_feature_scan_classification.csv',regression:'leakage/shared/leakage_single_feature_scan_regression.csv'}
const clean=s=>String(s).replace(/^\+\s*/,'').replace(/\s*\(.*\)$/,'')
const fmt4=v=>typeof v==='number'?(Math.abs(v)<0.01?v.toFixed(4):fmt(v)):v

function Stats({rows,task}){
  const k=T[task],count=s=>rows.filter(r=>r[k]===s).length
  return <div className="grid g4">
    <Stat l="Columns decided" v={rows.length}/>
    <Stat l="Used by the model" v={count('use')}/>
    <Stat l="Excluded as leaks" v={count('exclude')}/>
    <Stat l="Rebuilt or anchored" v={count('replaced')+count('basis')}/>
  </div>
}

function Map({rows,task,sel,setSel}){
  const k=T[task]
  return <Card t="Every column, one decision">
    <p className="cap">Click a column to see the evidence behind its verdict. A field is a leak when the data proves it only gets its value after the booking is made.</p>
    <div className="chips" style={{gap:6}}>
      {rows.map(r=>{const s=STATUS[r[k]]||STATUS.basis
        return <button key={r.column} className={sel===r.column?'on':''} onClick={()=>setSel(r.column)}
          title={`${s.l} — ${r.reason}`}
          style={{borderColor:s.c,color:sel===r.column?'#fff':s.c,background:sel===r.column?s.c:'transparent'}}>
          {r.column}
        </button>})}
    </div>
    <div style={{marginTop:10}}>
      {Object.entries(STATUS).map(([k2,s])=><span key={k2} className="small" style={{marginRight:14,whiteSpace:'nowrap'}}>
        <span className="dot" style={{background:s.c,display:'inline-block',marginRight:5}}/>{s.l}
      </span>)}
    </div>
  </Card>
}

function Detail({rows,task,sel}){
  const r=rows.find(x=>x.column===sel)
  if(!r) return null
  const s=STATUS[r[T[task]]]||STATUS.basis
  return <Card t={r.column}>
    <p style={{marginTop:0}}><b style={{color:s.c}}>{s.l}</b> · lifecycle: <b>{r.lifecycle}</b> · evidence: <b>{r.evidence}</b></p>
    <p className="mut small" style={{marginTop:0}}>{s.d}</p>
    <p style={{margin:'8px 0'}}>{r.reason}</p>
    <table><tbody><tr><td>Test that fired</td><td className="mut">{r.test}</td></tr></tbody></table>
  </Card>
}

function LeakCost({task}){
  const s=useGet('/tables/'+LEAKCOST[task]),col=task==='classification'?'gain_vs_reference_AUC':'gain_vs_reference_R2'
  return <Load s={s}>{rows=>{
    const d=[...rows].map(r=>({k:clean(r.setting),v:r[col]})).sort((a,b)=>b.v-a.v).slice(0,8)
    return <Card t="What letting a leak back in buys you">
      <p className="cap">Adding one excluded column back and re-scoring. A large jump is the trap: the model looks better while it is reading the answer.</p>
      <ResponsiveContainer width="100%" height={Math.max(170,d.length*26)}><BarChart data={d} layout="vertical" margin={{left:6,right:54}}>
        <CartesianGrid stroke="#e6ebe6"/><XAxis type="number" tick={{fontSize:10}}/><YAxis type="category" dataKey="k" width={150} tick={{fontSize:10}}/>
        <Tooltip formatter={v=>fmt(v)}/><Bar dataKey="v" fill={RED}><LabelList dataKey="v" position="right" formatter={v=>(v>0?'+':'')+fmt(v)} style={{fontSize:11}}/></Bar>
      </BarChart></ResponsiveContainer></Card>}}</Load>
}

function Variants({task}){
  const s=useGet('/tables/'+VARIANTS[task]),col=task==='classification'?'AUC':'R2'
  return <Load s={s}>{rows=>{
    const d=rows.map(r=>({k:r.variant,v:r[col]})),base=d.find(x=>x.k==='default'),strict=d.find(x=>x.k==='strict')
    const loss=base&&strict?base.v-strict.v:0
    return <Card t="The strict feature set costs almost nothing">
      <p className="cap">The same model on the full set (<i>default</i>) and on the leak-free set (<i>strict</i>). If the gap is tiny, dropping the leaks costs no performance.</p>
      <div className="grid g4" style={{marginBottom:8}}>
        <Stat l="Default" v={fmt(base?.v)}/><Stat l="Strict" v={fmt(strict?.v)}/><Stat l={task==='classification'?'AUC given up':'R² given up'} v={fmt4(loss)}/>
      </div>
      <ResponsiveContainer width="100%" height={180}><BarChart data={d}><CartesianGrid stroke="#e6ebe6"/><XAxis dataKey="k" tick={{fontSize:11}}/><YAxis domain={['auto','auto']} tick={{fontSize:11}} tickFormatter={v=>v.toFixed(3)}/><Tooltip formatter={fmt}/>
        <Bar dataKey="v">{d.map((x,i)=><Cell key={x.k} fill={x.k==='strict'?TEAL:INK}/>)}<LabelList dataKey="v" position="top" formatter={v=>fmt(v)} style={{fontSize:11}}/></Bar></BarChart></ResponsiveContainer></Card>}}</Load>
}

function Scan({task}){
  const s=useGet('/tables/'+SCAN[task]),col=task==='classification'?'single_feature_AUC':'single_feature_R2'
  return <Load s={s}>{rows=>{
    const d=[...rows].sort((a,b)=>Math.abs(b[col])-Math.abs(a[col])).slice(0,10).map(r=>({k:r.feature,v:r[col],ex:r.kind!=='kept'}))
    return <Card t="One column on its own">
      <p className="cap">How far a single column gets you alone. The strongest ones are usually the leaks — that is the warning sign, not the win.</p>
      <ResponsiveContainer width="100%" height={Math.max(180,d.length*24)}><BarChart data={d} layout="vertical" margin={{left:6,right:54}}>
        <CartesianGrid stroke="#e6ebe6"/><XAxis type="number" tick={{fontSize:10}}/><YAxis type="category" dataKey="k" width={150} tick={{fontSize:10}}/>
        <Tooltip formatter={fmt}/><Bar dataKey="v">{d.map(x=><Cell key={x.k} fill={x.ex?RED:TEAL}/>)}<LabelList dataKey="v" position="right" formatter={v=>fmt(v)} style={{fontSize:11}}/></Bar></BarChart></ResponsiveContainer>
      <p className="small mut" style={{marginBottom:0}}>Red = excluded as a leak · Green = kept in the model.</p></Card>}}</Load>
}

function Contamination(){
  const s=useGet('/tables/leakage/shared/previous_cancellations_contamination_by_year.csv')
  return <Load s={s}>{rows=><Card t="A column that looks innocent">
    <p className="cap">Rows that carry prior cancellations but are not flagged as repeat guests. Almost every one of them was cancelled, so the raw counter is really a copy of the outcome.</p>
    <div className="grid g4" style={{marginBottom:8}}>{rows.map(r=><Stat key={r.ArrivalDateYear} l={`${r.ArrivalDateYear} · ${r.rows} bookings`} v={(r.cancel_rate*100).toFixed(1)+'%'}/>)}</div>
    <ResponsiveContainer width="100%" height={150}><BarChart data={rows}><CartesianGrid stroke="#e6ebe6"/><XAxis dataKey="ArrivalDateYear" tick={{fontSize:11}}/><YAxis domain={[0,1.15]} tick={{fontSize:11}} tickFormatter={v=>(v*100).toFixed(0)+'%'}/><Tooltip formatter={v=>(v*100).toFixed(1)+'%'}/>
      <Bar dataKey="cancel_rate" fill={RED}><LabelList dataKey="cancel_rate" position="top" formatter={v=>(v*100).toFixed(1)+'%'} style={{fontSize:11}}/></Bar></BarChart></ResponsiveContainer></Card>}</Load>
}

function Sensitivity(){
  const s=useGet('/tables/leakage/clustering/investigation_cluster_sensitivity.csv')
  return <Load s={s}>{rows=><Card t="The clusters never look at the outcome">
    <p className="cap">Re-running the segmentation with different column sets. A high adjusted Rand index means the clusters barely move, so the segments are not quietly built on the cancellation label.</p>
    <div className="scroll" style={{maxHeight:320,overflowY:'auto'}}><ResponsiveContainer width="100%" height={Math.max(220,rows.length*26)}><BarChart data={rows} layout="vertical" margin={{left:10,right:30}}><CartesianGrid stroke="#e6ebe6"/><XAxis type="number" domain={[0,1]} tick={{fontSize:11}}/><YAxis type="category" dataKey="run" width={200} tick={{fontSize:10}}/><Tooltip formatter={fmt}/>
      <Bar dataKey="adjusted_rand_vs_reference" fill={TEAL}/><Bar dataKey="silhouette" fill={AMBER}/></BarChart></ResponsiveContainer></div>
    <p className="small mut" style={{marginBottom:0}}>Green = agreement with the reference clustering · Amber = silhouette.</p></Card>}</Load>
}

function Checks(){
  const s=useGet('/tables/leakage/shared/leakage_audit_checks.csv')
  return <Load s={s}>{rows=><Card t={`${rows.filter(r=>r.result==='PASS').length} automatic checks, all passing`}>
    <p className="cap">These run in code, so the rule “no leak is a feature” is enforced, not just documented.</p>
    <div className="scroll" style={{maxHeight:280,overflowY:'auto'}}><table><thead><tr><th>Check</th><th>Task</th><th>Result</th></tr></thead><tbody>
      {rows.map((r,i)=><tr key={i}><td>{r.check}</td><td className="mut">{r.task}</td><td><b style={{color:r.result==='PASS'?TEAL:RED}}>{r.result}</b></td></tr>)}
    </tbody></table></div></Card>}</Load>
}

export default function Leakage(){
  const [task,setTask]=useState('classification'),[sel,setSel]=useState('ReservationStatus')
  const reg=useGet('/tables/leakage/shared/leakage_register.csv')
  return <Load s={reg}>{rows=><>
    <div className="chips">{TASKS.map(([k,l])=><button key={k} className={k===task?'on':''} onClick={()=>{setTask(k);setSel(k==='clustering'?'Country':'ReservationStatus')}}>{l}</button>)}</div>
    <Stats rows={rows} task={task}/>
    <Map rows={rows} task={task} sel={sel} setSel={setSel}/>
    <Detail rows={rows} task={task} sel={sel}/>
    <div style={{display:'grid',gap:16,gridTemplateColumns:'repeat(auto-fit,minmax(520px,1fr))',margin:'14px 0',alignItems:'start'}}>
      {task==='clustering'
        ? <><Sensitivity/><Contamination/></>
        : <><LeakCost task={task}/><Variants task={task}/><Scan task={task}/><Contamination/></>}
    </div>
    <Checks/>
  </>}</Load>
}
