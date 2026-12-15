import {useState} from 'react'
import {BarChart,Bar,LineChart,Line,XAxis,YAxis,Tooltip,Legend,ResponsiveContainer,CartesianGrid,Cell} from 'recharts'
import {useGet} from './api'
import {C,Card,Chips,Load,fmt,AutoChart} from './ui'
const col=v=>{v=String(v??'').toLowerCase();return /excl|outcome|leak|proven/.test(v)?'#b5452f':/target|label/.test(v)?'#5b82b0':/unverif/.test(v)?'#b8860b':/quality|defect/.test(v)?'#8a6d1f':v?'#2f7d4f':'#d9d2c0'}
const Note=({n})=>n?<p className="cap">{n}</p>:null
function Chart({f,c,x,y,title,note,by,where,sort,top,lab,h=260}){
  const s=useGet('/tables/'+f)
  return <Card t={title}><Note n={note}/><Load s={s}>{rows=>{
    if(!rows.length)return <p className="mut">Empty table.</p>
    const wh=where?(Array.isArray(where[0])?where:[where]):[];let r=rows.filter(q=>wh.every(([k,v])=>q[k]==v))
    const xk=x??Object.keys(r[0])[0],ys=y||[Object.keys(r[0]).find(k=>typeof r[0][k]==='number')]
    r=r.map(q=>({...q,_l:lab?lab.map(k=>q[k]).join(' · '):String(q[xk])}))
    if(sort)r=[...r].sort((a,b)=>b[ys[0]]-a[ys[0]]);if(top)r=r.slice(0,top)
    const hb=c==='hbar',Ch=c==='line'?LineChart:BarChart
    return <ResponsiveContainer width="100%" height={hb?Math.max(h,r.length*26+40):h}><Ch data={r} layout={hb?'vertical':'horizontal'}><CartesianGrid stroke="#d9dfd9"/>
      {hb?<><XAxis type="number" tick={{fontSize:11}}/><YAxis type="category" dataKey="_l" width={160} tick={{fontSize:11}}/></>:<><XAxis dataKey="_l" tick={{fontSize:11}} interval="preserveStartEnd"/><YAxis tick={{fontSize:11}}/></>}
      <Tooltip formatter={fmt}/>{ys.length>1&&<Legend/>}
      {ys.map((k,i)=>c==='line'?<Line key={k} dataKey={k} stroke={C[i%6]} strokeWidth={3} dot={r.length<30}/>:<Bar key={k} dataKey={k} fill={C[i%6]}>{by&&i===0&&r.map((q,j)=><Cell key={j} fill={col(q[by])}/>)}</Bar>)}</Ch></ResponsiveContainer>}}</Load></Card>
}
function Tbl({f,title,note,cols,sort,max=12}){
  const s=useGet('/tables/'+f)
  return <Card t={title}><Note n={note}/><Load s={s}>{rows=>{let r=rows;if(sort)r=[...r].sort((a,b)=>b[sort]-a[sort]);const ks=cols||Object.keys(r[0]||{})
    return <div className="scroll"><table><thead><tr>{ks.map(k=><th key={k}>{k||'#'}</th>)}</tr></thead><tbody>{r.slice(0,max).map((q,i)=><tr key={i}>{ks.map(k=><td key={k}>{fmt(q[k])??'—'}</td>)}</tr>)}</tbody></table></div>}}</Load></Card>
}
function Fig({f,title,note}){return <Card t={title}><Note n={note}/><a href={'/figures/'+f} target="_blank" rel="noreferrer"><img className="fig figc" src={'/figures/'+f} alt={title||f} loading="lazy" onError={e=>{e.target.replaceWith(Object.assign(document.createElement('p'),{textContent:'Figure not found: '+f,className:'mut'}))}}/></a></Card>}
function Verdicts(){
  const s=useGet('/tables/leakage/shared/evidence_verdict_summary.csv'),[all,setAll]=useState(false),T=['classification','regression','clustering']
  return <Card t="Verdict per column"><Load s={s}>{rows=>{const flag=r=>T.some(t=>/outcome|leak|unverif|quality|defect|proven/i.test(r[t]||'')),l=all?rows:rows.filter(flag),vals=[...new Set(rows.flatMap(r=>T.map(t=>r[t])).filter(Boolean))]
    return <><Chips v={all?'a':'f'} set={v=>setAll(v==='a')} items={[['f','Flagged columns'],['a','All columns']]}/><div className="legend">{vals.map(v=><span key={v} className="dot" style={{background:col(v)}}>{v}</span>)}</div>
      <div className="vgrid"><b>Column</b>{T.map(t=><b key={t}>{t}</b>)}{l.map(r=><span key={r.column} style={{display:'contents'}}><span>{r.column}</span>{T.map(t=><span key={t} title={r[t+'_tier']||''} style={{background:col(r[t]),color:r[t]?'#fff':'inherit'}}>{r[t]||'—'}</span>)}</span>)}</div></>}}</Load></Card>
}
const one=(it,i)=><div key={i} className={it.w?'wide':''}>{it.c==='fig'?<Fig {...it}/>:it.c==='tbl'?<Tbl {...it}/>:it.c==='ver'?<Verdicts/>:<Chart {...it}/>}</div>
export function Items({items}){
  const [all,setAll]=useState(false),shown=all?items:items.slice(0,3)
  return <><div className="grid">{shown.map(one)}</div>{items.length>3&&<p><button className="btn ghost" onClick={()=>setAll(!all)}>{all?'Show less':`Show ${items.length-3} more`}</button></p>}</>
}
const CMat=({f})=>{const s=useGet('/tables/'+f);return <Card t={'Confusion matrix · '+f.split('/').pop().replace('confusion_matrix_val_','').replace('.csv','')}><Load s={s}>{r=>{const p=(v,x)=><>{v} <small className="mut">{(v/(x.pred_0+x.pred_1)*100).toFixed(0)}%</small></>
  return <div className="cm"><span/><b>Pred stays</b><b>Pred cancels</b><b>True stays</b><div className="ok">{p(r[0].pred_0,r[0])}</div><div>{p(r[0].pred_1,r[0])}</div><b>True cancels</b><div>{p(r[1].pred_0,r[1])}</div><div className="ok">{p(r[1].pred_1,r[1])}</div></div>}}</Load></Card>}
export function ModelViz({task,token}){
  const t=useGet('/tables'),b=useGet(`/tables/models/${task}/baseline_${task}_results.csv`)
  return <div className="grid"><Card t="Cross-validation vs validation"><p className="cap">Bars of similar height mean the model generalises. A big gap means it overfits the training period.</p>
    <Load s={b}>{rows=>{const row=rows.find(r=>String(r.model).toLowerCase().includes(token));if(!row)return <p className="mut">No baseline row for this model.</p>
      const d=Object.keys(row).map(k=>k.match(/^cv_(.+)_mean$/)?.[1]).filter(m=>m&&('val_'+m) in row&&(task==='classification'||m==='R2')).map(m=>({m,CV:row[`cv_${m}_mean`],Validation:row['val_'+m]}))
      return <ResponsiveContainer width="100%" height={260}><BarChart data={d}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="m" tick={{fontSize:11}}/><YAxis tick={{fontSize:11}}/><Tooltip formatter={fmt}/><Legend/><Bar dataKey="CV" fill={C[0]}/><Bar dataKey="Validation" fill={C[1]}/></BarChart></ResponsiveContainer>}}</Load></Card>
    <Load s={t}>{ts=>{const cm=ts.filter(n=>n.includes('confusion_matrix_val_'+token)),tr=ts.filter(n=>n.includes('trials')&&n.toLowerCase().includes(token))
      return <>{cm.map(n=><CMat key={n} f={n}/>)}{tr.map(n=><Card key={n} t={'Tuning trials · '+n.split('/').pop()}><AutoChart name={n}/></Card>)}</>}}</Load></div>
}
