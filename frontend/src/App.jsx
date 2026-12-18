import {useState} from 'react'
import {BarChart,Bar,Line,ComposedChart,XAxis,YAxis,Tooltip,Legend,ResponsiveContainer,CartesianGrid} from 'recharts'
import {useGet} from './api'
import {C,Card,Load,Stat} from './ui'
import Try from './Predict'
import {Items} from './Spec'
import Study from './Study'
import {Idea,Verdicts,Tests,Field} from './Timeline'
import {EDA,LEAK,CLU,DIM,ARENA} from './specs'
import Dashboard from './Dashboard'
import {Compare,FinalResults,SearchExplorer,TrainScores,ModelCatalog,ModelDetail} from './Results'
import {FigureGallery} from './Figures'
const INFO={regression:['ADR (average daily rate)','Predicted at booking time. ReservationStatus, ReservationStatusDate, AssignedRoomType and IsCanceled are excluded.'],classification:['IsCanceled','Predicted when the reservation is created. Fields that only exist after booking are excluded.']}
const J=[['overview','Overview','Hotel intelligence'],['predict','Booking forecasts','Hotel intelligence'],['data','Data explorer','Data & quality'],['leak','Leakage study','Data & quality'],
['regression','Rate forecast','Model reports'],['classification','Cancellation risk','Model reports'],['clustering','Guest segments','Model reports'],
['arena','Model arena','Evaluation'],['final','Final test results','Evaluation'],['train','Training scores','Evaluation'],['search','Hyperparameter lab','Evaluation'],['dimred','PCA / LDA','Evaluation'],['figures','Interactive charts','Evaluation']]
const ICONS={overview:'◫',predict:'→',data:'▥',leak:'◇',regression:'⌁',classification:'◉',clustering:'◇',arena:'▤',final:'✓',train:'◫',search:'⊙',dimred:'⋈',figures:'▩'}

const REL={'data/t':[['Which columns are safe to use?','leak','verdicts']],'data/time':[['How the chronological split is used by the models','classification']],'data/q':[['Why hidden traps matter','leak','more']],
'leak/ver':[['Models built on the safe columns','classification']],'dimred/study':[['How the models compare','arena','cls'],['Which columns are used','leak','verdicts']],'leak/fix':[['Compare the models','arena','cls']],'leak/clu':[['Clustering results','clustering']],'clustering/tune':[['Leakage check for clustering','leak','more']],'dimred/cmp':[['Back to the classification models','classification']],'arena/cls':[['Open a classification model','classification']],'arena/reg':[['Open a regression model','regression']]}
const Crumb=({go,trail})=><nav className="crumb"><button className="link" onClick={()=>go('overview')}>Home</button>{trail.map(([l,f],i)=><span key={i}> › {f?<button className="link" onClick={f}>{l}</button>:<b>{l}</b>}</span>)}</nav>
const Foot=({prev,next})=><div className="foot">{prev?<button className="btn ghost" onClick={prev[1]}>← {prev[0]}</button>:<span/>}{next?<button className="btn" onClick={next[1]}>{next[0]} →</button>:<span/>}</div>
const jn=(p,go,d)=>{const x=J[J.findIndex(y=>y[0]===p)+d];return x&&[(d>0?'Next: ':'Back to ')+x[1],()=>go(x[0])]}
const Head=({t,s})=><><h2>{t}</h2><p className="sub">{s}</p></>
function Col(){
  const d=useGet('/dataset'),[col,setCol]=useState('LeadTime'),e=useGet('/eda/'+col)
  return <><div className="grid"><Card t="Column"><Load s={d}>{x=><select value={col} onChange={v=>setCol(v.target.value)}>{x.columns.map(c=><option key={c}>{c}</option>)}</select>}</Load></Card>
    <Card t="Most missing values"><Load s={d}>{x=><ResponsiveContainer width="100%" height={130}><BarChart data={x.missing} layout="vertical"><XAxis type="number" hide/><YAxis type="category" dataKey="column" width={100} tick={{fontSize:11}}/><Tooltip/><Bar dataKey="missing" fill={C[1]}/></BarChart></ResponsiveContainer>}</Load></Card></div>
  <Card t={`${col}: bookings and cancellation rate`}>{d.d?.raw_available===false?<p className="empty">Live column distributions need data/H2.csv. Saved summary charts remain available in the Data explorer.</p>:<Load s={e}>{r=><ResponsiveContainer width="100%" height={300}><ComposedChart data={r}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="value" tick={{fontSize:11}} interval="preserveStartEnd" angle={-20} height={56} textAnchor="end"/><YAxis yAxisId="l"/><YAxis yAxisId="r" orientation="right" domain={[0,1]}/><Tooltip/><Legend/>
    <Bar yAxisId="l" dataKey="count" fill={C[0]}/><Line yAxisId="r" dataKey="cancel_rate" stroke={C[3]} strokeWidth={3}/></ComposedChart></ResponsiveContainer>}</Load>}</Card></>
}
const SPEC={data:{t:'Data explorer',s:'Understand the data before any model. Pick a topic.',tabs:[['col','Explore a column','Pick any column and see its distribution, cancellation rate and mean ADR.',[]],...EDA],extra:{col:<Col/>}},
leak:{t:'Leakage study',s:'Which fields a model may use, and how we proved the rest are leaks.',tabs:[['idea','The big idea','Every booking has a life. A field written late is a leak.',[]],['verdicts','Verdict for every field','Leak, excluded or safe, for each of the fields we checked.',[]],['tests','How we proved it','Four simple tests for a field that is filled in after booking.',[]],['field','Look at one field','Pick a field to see its evidence in four views.',[]],...LEAK],extra:{idea:<Idea/>,verdicts:<Verdicts/>,tests:<Tests/>,field:<Field/>}},
clustering:{t:'Clustering',s:'Unsupervised booking segments. Outcome columns are never used to build them.',tabs:CLU},dimred:{t:'PCA / LDA',s:'Does compressing the features help? Start with the four-way study.',tabs:DIM,extra:{study:<Study/>}},arena:{t:'Model arena',s:'Every model side by side on the same split.',tabs:ARENA}}
function Hub({p,go}){const S=SPEC[p]
  return <><Crumb go={go} trail={[[S.t]]}/><Head t={S.t} s={S.s}/>{p==='arena'&&<><Compare task="classification"/><Compare task="regression"/></>}{p==='clustering'&&<ModelCatalog task="clustering" go={go}/>}<div className="tiles">{S.tabs.map(([k,l,d,it],i)=><button key={k} className="tile" onClick={()=>go(p,k)}><b>{l}</b><span>{d}</span><small>{it.length?`${it.length} views`:'Interactive'} →</small></button>)}</div><Foot prev={jn(p,go,-1)} next={jn(p,go,1)}/></>}
function Sub({p,s,go}){const S=SPEC[p],i=S.tabs.findIndex(t=>t[0]===s),t=S.tabs[i],pv=S.tabs[i-1],nx=S.tabs[i+1],rel=REL[p+'/'+s]
  return <><Crumb go={go} trail={[[S.t,()=>go(p)],[t[1]]]}/><Head t={t[1]} s={t[2]}/>{p==='arena'&&['cls','reg'].includes(s)&&<Compare task={s==='cls'?'classification':'regression'}/>} {S.extra?.[s]||<Items key={s} items={t[3]}/>}
    {rel&&<div className="related"><span className="mut">Related:</span>{rel.map(([l,a,b],j)=><button key={j} className="link" onClick={()=>go(a,b)}>{l} →</button>)}</div>}
    <Foot prev={pv?[pv[1],()=>go(p,pv[0])]:['All topics',()=>go(p)]} next={nx?['Next: '+nx[1],()=>go(p,nx[0])]:jn(p,go,1)}/></>}
function Best({go}){const m=useGet('/models'),selection=useGet('/selected');return <><Head t="Booking forecasts" s="Score one booking or upload a CSV using saved fitted pipelines."/>
  <Load s={m}>{ms=><Load s={selection}>{selected=>{const chosen=ms.filter(x=>x.id===selected[x.task]?.model),b=chosen.length?chosen:ms.filter(x=>x.best);return <>{!chosen.length&&b.length>0&&<p className="empty">Final model selection is not available. These saved pipelines are provisional candidates.</p>}{b.length>0&&<div className="grid g4">{b.map(x=><Stat key={x.id} l={x.task} v={x.id}/>)}</div>}<Card t="Booking details"><Try models={b}/></Card></>}}</Load>}</Load>
  <div className="related"><button className="link" onClick={()=>go('final')}>View model selection and final evaluation →</button><button className="link" onClick={()=>go('arena')}>Compare models →</button></div></>}
export default function App(){
  const [r,setR]=useState({p:'overview'}),go=(p,s,m)=>{setR({p,s,m});window.scrollTo(0,0)},p=r.p;let g=''
  const titles={final:['Final test results','Read the locked test evaluation and the models selected on validation.'],train:['Training scores','Measure in-sample fit separately from CV, validation and test.'],search:['Hyperparameter lab','Explore saved search experiments, parameters and scores.'],figures:['Interactive charts','Explore the data behind the project’s visual outputs.']}
  const page=p==='overview'?<Dashboard go={go}/>:p==='final'?<><Head t={titles[p][0]} s={titles[p][1]}/><FinalResults/></>:p==='train'?<><Head t={titles[p][0]} s={titles[p][1]}/><TrainScores/></>:p==='search'?<><Head t={titles[p][0]} s={titles[p][1]}/><SearchExplorer/></>:p==='figures'?<><Head t={titles[p][0]} s={titles[p][1]}/><FigureGallery/></>:r.m?<ModelDetail key={p+r.m} task={p} id={r.m} go={go}/>:SPEC[p]?(r.s?<Sub p={p} s={r.s} go={go}/>:<Hub p={p} go={go}/>):p==='predict'?<Best go={go}/>:<><Head t={p==='regression'?'Rate forecast · regression':'Cancellation risk · classification'} s={INFO[p][1]}/><ModelCatalog key={p} task={p} go={go}/></>
  return <><aside><div className="brand"><span className="brand-mark">CH</span><div><h1>City Hotel</h1><small>Booking intelligence</small></div></div><nav>{J.map(([k,l,s])=>{const h=s!==g?<small className="nav-group" key={'s'+k}>{s}</small>:null;g=s;return <div key={k}>{h}<button aria-current={p===k?'page':undefined} className={p===k?'on':''} onClick={()=>go(k)}><span className="nav-icon" aria-hidden="true">{ICONS[k]}</span>{l}</button></div>})}</nav><div className="nav-bottom"><div className="nav-note"><strong>HotelMind AI</strong><span>City Hotel ML project</span></div></div></aside><main key={p+(r.s||'')+(r.m||'')}><div className="topline"><span>{J.find(x=>x[0]===p)?.[2]} / {J.find(x=>x[0]===p)?.[1]}</span><span className="top-right">ML EXPERIMENT DASHBOARD</span></div>{page}</main></>
}
