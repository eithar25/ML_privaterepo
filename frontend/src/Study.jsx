import {useState} from 'react'
import {BarChart,Bar,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid,Cell,LabelList,ReferenceLine} from 'recharts'
import {useGet} from './api'
import {Card,Chips,Load,fmt} from './ui'
const ORDER=['baseline','tuned_original','tune_then_reduce','reduce_then_tune','tune_reduce_tune']
const NAME={baseline:'Baseline',tuned_original:'Tuned, no reduction',tune_then_reduce:'Tune → reduce',reduce_then_tune:'Reduce → tune',tune_reduce_tune:'Tune → reduce → tune'}
const COL={baseline:'#5d6b7e',tuned_original:'#a97c25',tune_then_reduce:'#1d6b66',reduce_then_tune:'#2b9aa0',tune_reduce_tune:'#16233a'}
const M={classification:[['val_ROC_AUC','ROC-AUC',1],['val_PR_AUC','PR-AUC',1],['val_F1','F1',1]],regression:[['val_MAE','MAE (€)',0],['val_R2','R²',1]]}
const RED=['tune_then_reduce','reduce_then_tune','tune_reduce_tune']
const RECIPE=[['1 · Baseline',['Default settings'],'The reference: original features, no tuning.'],
['2 · Tune → reduce',['Tune','PCA / LDA','Reuse tuned settings'],'Take the settings tuned on the original features and add the reduction, without searching again.'],
['3 · Reduce → tune',['PCA / LDA','Tune on reduced data'],'Reduce first, then run the full search on the reduced features.'],
['4 · Tune → reduce → tune',['Tune','PCA / LDA','Tune again, nearby'],'Start from the tuned settings, reduce, then search again around them, since reducing moves the best settings.']]
const Recipe=()=><Card t="The four strategies"><table><tbody>{RECIPE.map(([n,st,d])=><tr key={n}><td><b>{n}</b></td><td><div className="flow" style={{margin:0}}>{st.map((x,i)=><span key={i} style={{display:'contents'}}><div className="step">{x}</div>{i<st.length-1&&<span>→</span>}</span>)}</div></td><td className="mut">{d}</td></tr>)}</tbody></table></Card>

function ComparisonFallback({f}){
  const s=useGet('/tables/'+f),[mi,setMi]=useState(0)
  return <Load s={s}>{raw=>{
    const rows=raw.filter(r=>r.model!=='hist_gradient_boosting')
    if(!rows.length)return <Card><p className="mut">No dimensionality reduction comparison rows found.</p></Card>
    const [mk,ml]=M.classification[mi],base=rows.find(r=>r.variant==='original')?.[mk]??rows[0][mk]
    const data=rows.map(r=>({k:r.config||r.variant,name:r.variant==='original'?'Original (154)':`${r.variant.toUpperCase()} (${r.n_components})`,v:r[mk],gain:r[mk]-base,r}))
    const lo=Math.min(...data.map(d=>d.v)),hi=Math.max(...data.map(d=>d.v)),pad=(hi-lo)*.3||.01
    return <>
      <div className="chips"><Chips v={String(mi)} set={v=>setMi(+v)} items={M.classification.map((x,i)=>[String(i),x[1]])}/></div>
      <Card t="Dimensionality reduction comparison (Logistic Regression)"><p style={{margin:0}}>Comparing original 154 one-hot features against PCA (38 components at 95% variance, 75 at 99% variance) and LDA (1 discriminant axis) on the chronological validation split.</p></Card>
      <div className="grid">
        <Card t={`${ml} on the validation set`}><ResponsiveContainer width="100%" height={280}><BarChart data={data}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="name" tick={{fontSize:11}}/><YAxis domain={[lo-pad,hi+pad]} tickFormatter={v=>v.toFixed(3)} tick={{fontSize:11}}/><Tooltip formatter={fmt}/><Bar dataKey="v" fill="#1d6b66"><LabelList dataKey="v" position="top" formatter={fmt} style={{fontSize:11}}/></Bar></BarChart></ResponsiveContainer></Card>
        <Card t="Change vs original 154 features (above 0 = better)"><ResponsiveContainer width="100%" height={280}><BarChart data={data.slice(1)}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="name" tick={{fontSize:11}}/><YAxis tickFormatter={v=>v.toFixed(3)} tick={{fontSize:11}}/><Tooltip formatter={fmt}/><ReferenceLine y={0} stroke="#16233a"/><Bar dataKey="gain">{data.slice(1).map(d=><Cell key={d.k} fill={d.gain>=0?'#1d6b66':'#b3402f'}/>)}</Bar></BarChart></ResponsiveContainer></Card>
      </div>
      <Card t="Details"><div className="scroll"><table><thead><tr><th>Representation</th><th>Components</th><th>Variance</th><th>{ml}</th><th>CV</th><th>Fit (s)</th></tr></thead><tbody>{rows.map((r,i)=><tr key={i}><td><b>{r.config}</b></td><td>{r.columns_into_model}</td><td>{r.variance_explained?fmt(r.variance_explained):'—'}</td><td><b>{fmt(r[mk])}</b></td><td>{fmt(r[`cv_${mk.slice(4)}_mean`])}</td><td>{fmt(r.fit_time_s)}</td></tr>)}</tbody></table></div></Card>
    </>
  }}</Load>
}

function Result({f,task}){
  const s=useGet('/tables/'+f),[model,setModel]=useState(),[red,setRed]=useState(),[mi,setMi]=useState(0)
  return <Load s={s}>{raw=>{
    const rows=raw.filter(r=>r.model!=='hist_gradient_boosting')
    const models=[...new Set(rows.map(r=>r.model))],reds=[...new Set(rows.map(r=>r.reducer).filter(x=>x!=='-'))],m=model||models[0],rd=red||reds[0],[mk,ml,up]=M[task][mi],ck=`cv_${mk.slice(4)}_mean`
    const pick=(mm,r,st)=>rows.find(x=>x.model===mm&&x.strategy===st&&(x.reducer===r||x.reducer==='-'))
    const sel=ORDER.map(st=>pick(m,rd,st)).filter(Boolean),base=sel[0][mk],g=v=>(up?v-base:base-v)
    const data=sel.map(r=>({k:r.strategy,name:NAME[r.strategy],v:r[mk],gain:g(r[mk])})),lo=Math.min(...data.map(d=>d.v)),hi=Math.max(...data.map(d=>d.v)),pad=(hi-lo)*.3||.01
    const red3=data.filter(d=>RED.includes(d.k)),bestR=red3.reduce((a,b)=>b.gain>a.gain?b:a,red3[0]),tuned=data.find(d=>d.k==='tuned_original')
    const scale=Math.max(1e-9,...models.flatMap(mm=>reds.flatMap(r=>RED.map(st=>Math.abs(g(pick(mm,r,st)?.[mk]??base))))))
    return <>
      <div className="chips"><Chips v={m} set={setModel} items={models.map(x=>[x,x])}/><Chips v={rd} set={setRed} items={reds.map(x=>[x,x.toUpperCase()])}/><Chips v={String(mi)} set={v=>setMi(+v)} items={M[task].map((x,i)=>[String(i),x[1]])}/></div>
      <Card t="What this means"><p style={{margin:0}}>With <b>{rd.toUpperCase()}</b> ({sel.find(r=>r.n_components!=='-')?.n_components} component{rd==='lda'?'':'s'}), the best order for <b>{m}</b> is <b>{bestR.name}</b>: {ml} {fmt(bestR.v)}, which is {bestR.gain>=0?'better':'worse'} than the baseline by {fmt(Math.abs(bestR.gain))}
        {tuned&&<> and {g(bestR.v)>=g(tuned.v)?'at least as good as':'worse than'} simply tuning without reduction ({fmt(tuned.v)}).</>}</p></Card>
      <div className="grid"><Card t={`${ml} on the validation set (axis zoomed)`}><ResponsiveContainer width="100%" height={280}><BarChart data={data}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="name" tick={{fontSize:10}} interval={0}/><YAxis domain={[lo-pad,hi+pad]} tickFormatter={v=>v.toFixed(3)} tick={{fontSize:11}}/><Tooltip formatter={fmt}/>
        <Bar dataKey="v">{data.map(d=><Cell key={d.k} fill={COL[d.k]}/>)}<LabelList dataKey="v" position="top" formatter={fmt} style={{fontSize:11}}/></Bar></BarChart></ResponsiveContainer></Card>
      <Card t="Improvement over the baseline (above 0 = better)"><ResponsiveContainer width="100%" height={280}><BarChart data={data.slice(1)}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="name" tick={{fontSize:10}} interval={0}/><YAxis tick={{fontSize:11}} tickFormatter={v=>v.toFixed(3)}/><Tooltip formatter={fmt}/><ReferenceLine y={0} stroke="#16233a"/>
        <Bar dataKey="gain">{data.slice(1).map(d=><Cell key={d.k} fill={d.gain>=0?'#1d6b66':'#b3402f'}/>)}</Bar></BarChart></ResponsiveContainer></Card></div>
      <Card t="Details"><div className="scroll"><table><thead><tr><th>Strategy</th><th>{ml}</th><th>CV</th><th>Fit s</th><th>Search s</th><th>Settings</th></tr></thead><tbody>{sel.map(r=><tr key={r.strategy}><td>{NAME[r.strategy]}</td><td><b>{fmt(r[mk])}</b></td><td>{fmt(r[ck])}</td><td>{fmt(r.fit_time_s)}</td><td>{fmt(r.search_time_s)}</td><td className="c">{r.best_params==='{}'?'defaults':r.best_params}</td></tr>)}</tbody></table></div></Card>
      <details style={{marginTop:12}}><summary className="mut">All models at a glance (improvement over each model's baseline)</summary><div className="scroll"><table style={{textAlign:'center'}}><thead><tr><th>Model · reducer</th>{RED.map(s=><th key={s}>{NAME[s]}</th>)}</tr></thead><tbody>{models.flatMap(mm=>reds.map(r=><tr key={mm+r}><td style={{textAlign:'left'}}>{mm} · {r.toUpperCase()}</td>{RED.map(st=>{const v=pick(mm,r,st)?.[mk],b0=pick(mm,r,'baseline')?.[mk],x=v==null?null:(up?v-b0:b0-v)
        return <td key={st} style={{background:x==null?'none':`rgba(${x>=0?'29,107,102':'179,64,47'},${Math.min(.55,Math.abs(x)/scale*.55)})`}}>{x==null?'—':(x>=0?'+':'')+fmt(x)}</td>})}</tr>))}</tbody></table></div></details></>}}</Load>
}
export default function Study(){
  const [task,setTask]=useState('classification'),names=useGet('/tables')
  return <><Recipe/><Chips v={task} set={setTask} items={[['classification','Classification'],['regression','Regression']]}/>
    <Load s={names}>{ns=>{const f=ns.find(n=>n.endsWith(`dimred_strategies_${task}.csv`))||ns.find(n=>n.endsWith(`dimred_strategies_${task}_quick.csv`))
      if(f)return <Result key={f} f={f} task={task}/>
      if(task==='classification'){const cmp=ns.find(n=>n.endsWith('dimred_comparison_classification.csv'));if(cmp)return <ComparisonFallback f={cmp}/>}
      return <Card><p className="mut" style={{margin:0}}>{task==='regression'?'PCA and LDA dimensionality reduction were evaluated on the classification task (IsCanceled); switch to Classification to view the full comparison.':'No dimensionality reduction study results found.'}</p></Card>}}</Load></>
}
