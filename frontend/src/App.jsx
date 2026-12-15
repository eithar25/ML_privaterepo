import {useState} from 'react'
import {BarChart,Bar,Line,ComposedChart,XAxis,YAxis,Tooltip,Legend,ResponsiveContainer,CartesianGrid} from 'recharts'
import {useGet} from './api'
import {C,Card,Chips,Load,Stat,Glance,fmt} from './ui'
import Try from './Predict'
import {Items,ModelViz} from './Spec'
import Study from './Study'
import {Idea,Verdicts,Tests,Field} from './Timeline'
import {EDA,LEAK,CLU,DIM,ARENA} from './specs'
const has=(n,a)=>a.some(t=>n.toLowerCase().includes(t))
const TK={regression:['reg','adr'],classification:['cls','class','cancel']}
const tok=id=>id.replace(/(^|_)(regression|reg|classification|class|cls)(_|$)/i,'_').replace(/_(baseline|best|tuned)$/i,'').replace(/^_|_$/g,'').toLowerCase()
const cap=s=>s[0].toUpperCase()+s.slice(1)
const INFO={regression:['ADR (average daily rate)','Predicted at booking time. ReservationStatus, ReservationStatusDate, AssignedRoomType and IsCanceled are excluded.'],classification:['IsCanceled','Predicted when the reservation is created. Fields that only exist after booking are excluded.']}
const J=[['overview','Overview','Start','The big picture and where to start.'],['data','Data explorer','Data','Quality, distributions, targets and time.'],['leak','Leakage study','Data','Which columns each task may use, and the proof.'],
['regression','Regression','Tasks','Predict the nightly price (ADR).'],['classification','Classification','Tasks','Predict whether a booking is cancelled.'],['clustering','Clustering','Tasks','Discover booking segments.'],
['dimred','PCA / LDA','Labs','Does compressing the features help?'],['arena','Model arena','Labs','Every model side by side.'],['predict','Best-model predictions','Use it','Score one booking or a whole CSV file.']]
const REL={'data/t':[['Which columns are safe to use?','leak','verdicts']],'data/time':[['How the chronological split is used by the models','classification']],'data/q':[['Why hidden traps matter','leak','more']],
'leak/ver':[['Models built on the safe columns','classification']],'dimred/study':[['How the models compare','arena','cls'],['Which columns are used','leak','ver']],'leak/fix':[['Compare the models','arena','cls']],'leak/clu':[['Clustering results','clustering']],'clustering/tune':[['Leakage check for clustering','leak','more']],'dimred/cmp':[['Back to the classification models','classification']],'arena/cls':[['Open a classification model','classification']],'arena/reg':[['Open a regression model','regression']]}
const Crumb=({go,trail})=><nav className="crumb"><button className="link" onClick={()=>go('overview')}>Home</button>{trail.map(([l,f],i)=><span key={i}> › {f?<button className="link" onClick={f}>{l}</button>:<b>{l}</b>}</span>)}</nav>
const Foot=({prev,next})=><div className="foot">{prev?<button className="btn ghost" onClick={prev[1]}>← {prev[0]}</button>:<span/>}{next?<button className="btn" onClick={next[1]}>{next[0]} →</button>:<span/>}</div>
const jn=(p,go,d)=>{const x=J[J.findIndex(y=>y[0]===p)+d];return x&&[(d>0?'Next: ':'Back to ')+x[1],()=>go(x[0])]}
const Head=({t,s})=><><h2>{t}</h2><p className="sub">{s}</p></>
function Col(){
  const d=useGet('/dataset'),[col,setCol]=useState('LeadTime'),e=useGet('/eda/'+col)
  return <><div className="grid"><Card t="Column"><Load s={d}>{x=><select value={col} onChange={v=>setCol(v.target.value)}>{x.columns.map(c=><option key={c}>{c}</option>)}</select>}</Load></Card>
    <Card t="Most missing values"><Load s={d}>{x=><ResponsiveContainer width="100%" height={130}><BarChart data={x.missing} layout="vertical"><XAxis type="number" hide/><YAxis type="category" dataKey="column" width={100} tick={{fontSize:11}}/><Tooltip/><Bar dataKey="missing" fill={C[1]}/></BarChart></ResponsiveContainer>}</Load></Card></div>
  <Card t={`${col}: bookings and cancellation rate`}><Load s={e}>{r=><ResponsiveContainer width="100%" height={300}><ComposedChart data={r}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="value" tick={{fontSize:11}} interval="preserveStartEnd" angle={-20} height={56} textAnchor="end"/><YAxis yAxisId="l"/><YAxis yAxisId="r" orientation="right" domain={[0,1]}/><Tooltip/><Legend/>
    <Bar yAxisId="l" dataKey="count" fill={C[0]}/><Line yAxisId="r" dataKey="cancel_rate" stroke={C[3]} strokeWidth={3}/></ComposedChart></ResponsiveContainer>}</Load></Card></>
}
const SPEC={data:{t:'Data explorer',s:'Understand the data before any model. Pick a topic.',tabs:[['col','Explore a column','Pick any column and see its distribution, cancellation rate and mean ADR.',[]],...EDA],extra:{col:<Col/>}},
leak:{t:'Leakage study',s:'Which fields a model may use, and how we proved the rest are leaks.',tabs:[['idea','The big idea','Every booking has a life. A field written late is a leak.',[]],['verdicts','Verdict for every field','Leak, excluded or safe, for each of the fields we checked.',[]],['tests','How we proved it','Four simple tests for a field that is filled in after booking.',[]],['field','Look at one field','Pick a field to see its evidence in four views.',[]],...LEAK],extra:{idea:<Idea/>,verdicts:<Verdicts/>,tests:<Tests/>,field:<Field/>}},
clustering:{t:'Clustering',s:'Unsupervised booking segments. Outcome columns are never used to build them.',tabs:CLU},dimred:{t:'PCA / LDA',s:'Does compressing the features help? Start with the four-way study.',tabs:DIM,extra:{study:<Study/>}},arena:{t:'Model arena',s:'Every model side by side on the same split.',tabs:ARENA}}
function Hub({p,go}){const S=SPEC[p]
  return <><Crumb go={go} trail={[[S.t]]}/><Head t={S.t} s={S.s}/><div className="tiles">{S.tabs.map(([k,l,d,it],i)=><button key={k} className="tile" onClick={()=>go(p,k)}><span className="n">{i+1}</span><b>{l}</b><span>{d}</span><small>{it.length?`${it.length} views`:'Interactive'} →</small></button>)}</div><Foot prev={jn(p,go,-1)} next={jn(p,go,1)}/></>}
function Sub({p,s,go}){const S=SPEC[p],i=S.tabs.findIndex(t=>t[0]===s),t=S.tabs[i],pv=S.tabs[i-1],nx=S.tabs[i+1],rel=REL[p+'/'+s]
  return <><Crumb go={go} trail={[[S.t,()=>go(p)],[t[1]]]}/><Head t={t[1]} s={t[2]}/>{S.extra?.[s]||<Items key={s} items={t[3]}/>}
    {rel&&<div className="related"><span className="mut">Related:</span>{rel.map(([l,a,b],j)=><button key={j} className="link" onClick={()=>go(a,b)}>{l} →</button>)}</div>}
    <Foot prev={pv?[pv[1],()=>go(p,pv[0])]:['All topics',()=>go(p)]} next={nx?['Next: '+nx[1],()=>go(p,nx[0])]:jn(p,go,1)}/></>}
function Overview({go}){
  const d=useGet('/dataset'),m=useGet('/models')
  return <><h2>HotelMind AI</h2><p className="sub">City Hotel booking demand: predict the price, predict cancellations and find booking segments. Follow the numbered steps, or jump to any page from the menu.</p>
    <div className="grid g4"><Load s={d}>{x=><><Stat l="Bookings" v={x.rows.toLocaleString()}/><Stat l="Cancelled" v={(x.cancel_rate*100).toFixed(1)+'%'}/><Stat l="Duplicate rows" v={x.duplicates.toLocaleString()}/></>}</Load>
      <Load s={m}>{x=><Stat l="Trained models" v={x.length}/>}</Load></div>
    <h3 style={{marginBottom:0}}>Your journey</h3><div className="tiles">{J.slice(1).map(([k,l,,desc],i)=><button key={k} className="tile" onClick={()=>go(k)}><span className="n">{i+1}</span><b>{l}</b><span>{desc}</span></button>)}</div></>
}
const Settings=({id})=>{const s=useGet(`/models/${id}/insight`);return <Card t="Settings used"><Load s={s}>{x=><><p className="mut">{x.estimator}</p><table><tbody>{Object.entries(x.params).slice(0,10).map(([k,v])=><tr key={k}><td>{k}</td><td><b>{String(v)}</b></td></tr>)}</tbody></table></>}</Load></Card>}
function Flow({id}){
  const s=useGet(`/models/${id}/insight`)
  return <Load s={s}>{x=><><Card t={`How the data reaches ${x.estimator}`}><div className="flow">{x.steps.map((st,i)=><span key={i} style={{display:'contents'}}><div className={'step '+(i===x.steps.length-1?'t':'')}>{st.name}</div>{i<x.steps.length-1&&<span>→</span>}</span>)}</div>
    <details><summary className="mut">Columns used at each step</summary><div className="scroll"><table><thead><tr><th>Step</th><th>Type</th><th>Columns</th></tr></thead><tbody>{x.steps.map((s,i)=><tr key={i}><td>{s.name}</td><td>{s.type}</td><td className="c">{s.cols.join(', ')||'all'}</td></tr>)}</tbody></table></div></details></Card>
    {x.importances.length?<div style={{marginTop:12}}><Card t="Most influential features"><ResponsiveContainer width="100%" height={340}><BarChart data={x.importances} layout="vertical"><XAxis type="number"/><YAxis type="category" dataKey="feature" width={160} tick={{fontSize:11}}/><Tooltip formatter={fmt}/><Bar dataKey="value" fill={C[0]}/></BarChart></ResponsiveContainer></Card></div>:<p className="mut">This estimator exposes no feature importances.</p>}</>}</Load>
}
function TaskHub({task,go}){
  const m=useGet('/models'),b=useGet(`/tables/models/${task}/baseline_${task}_results.csv`),[a,c]=INFO[task],mk=task==='classification'?['val_ROC_AUC','ROC-AUC']:['val_R2','R²']
  return <><Crumb go={go} trail={[[cap(task)]]}/><Head t={cap(task)} s={<><b>{a}.</b> {c}</>}/>
    <Load s={m}>{all=>{const ms=all.filter(x=>x.task===task);return ms.length?<div className="tiles">{ms.map(x=>{const row=b.d?.find?.(r=>String(r.model).toLowerCase().includes(tok(x.id)));return <button key={x.id} className="tile" onClick={()=>go(task,null,x.id)}><b>{x.id}{x.best&&<span className="star">selected</span>}</b><span>{row?`${mk[1]} ${fmt(row[mk[0]])} on validation`:'Open to see its results'}</span><small>Results · Data handling · Try it →</small></button>})}</div>:<p className="mut">No {task} model found in artifacts/. Run python main.py train --task {task} --model all.</p>}}</Load>
    <div className="related"><span className="mut">Related:</span><button className="link" onClick={()=>go('leak','verdicts')}>Which fields this task may use →</button><button className="link" onClick={()=>go('arena',task==='regression'?'reg':'cls')}>Compare all models →</button><button className="link" onClick={()=>go('predict')}>Predict with the selected model →</button></div>
    <Foot prev={jn(task,go,-1)} next={jn(task,go,1)}/></>}
function ModelPage({task,id,go}){
  const [tab,setTab]=useState('ov'),token=tok(id),T=TK[task],other=Object.keys(TK).filter(k=>k!==task).flatMap(k=>TK[k]),m=useGet('/models')
  const match=n=>!has(n,other)&&(has(n,[token])||has(n,T)),cur=m.d?.find(x=>x.id===id)
  return <><Crumb go={go} trail={[[cap(task),()=>go(task)],[id]]}/><h2 style={{overflowWrap:'anywhere'}}>{id}</h2>
    <Chips cls="tabs" v={tab} set={setTab} items={[['ov','Overview'],['vis','Visualisations'],['data','Data handling'],['try','Try this model']]}/>
    <div key={tab}>{tab==='ov'&&<div className="grid"><Glance match={match} token={token}/><Settings id={id}/></div>}{tab==='vis'&&<ModelViz task={task} token={token}/>}{tab==='data'&&<Flow id={id}/>}{tab==='try'&&(cur?<Try models={[cur]}/>:<p className="mut">Loading…</p>)}</div>
    <Foot prev={['All '+task+' models',()=>go(task)]} next={['Compare in the Model arena',()=>go('arena',task==='regression'?'reg':'cls')]}/></>}
function Best({go}){const m=useGet('/models');return <><Crumb go={go} trail={[['Best-model predictions']]}/><Head t="Best-model predictions" s="One booking or one CSV file, scored by the selected model of each task."/>
  <Load s={m}>{ms=>{const b=ms.filter(x=>x.best);return <><div className="grid g4">{b.map(x=><Stat key={x.id} l={x.task} v={x.id}/>)}</div><Try models={b}/></>}}</Load>
  <div className="related"><span className="mut">Related:</span><button className="link" onClick={()=>go('leak','verdicts')}>Why these inputs are safe to use →</button><button className="link" onClick={()=>go('arena')}>How the models compare →</button></div><Foot prev={jn('predict',go,-1)}/></>}
export default function App(){
  const [r,setR]=useState({p:'overview'}),go=(p,s,m)=>{setR({p,s,m});window.scrollTo(0,0)},p=r.p;let g=''
  const page=p==='overview'?<Overview go={go}/>:SPEC[p]?(r.s?<Sub p={p} s={r.s} go={go}/>:<Hub p={p} go={go}/>):p==='predict'?<Best go={go}/>:r.m?<ModelPage key={r.m} task={p} id={r.m} go={go}/>:<TaskHub task={p} go={go}/>
  return <><aside><h1>HotelMind <span>AI</span></h1>{J.map(([k,l,s])=>{const h=s!==g?<small key={'s'+k}>{s}</small>:null;g=s;return <span key={k}>{h}<button className={p===k?'on':''} onClick={()=>go(k)}>{l}</button></span>})}</aside><main>{page}</main></>
}
