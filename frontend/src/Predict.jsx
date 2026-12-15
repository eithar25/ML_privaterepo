import {useState} from 'react'
import {ScatterChart,Scatter,LineChart,Line,BarChart,Bar,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid} from 'recharts'
import {api} from './api'
import {C,Card,Chips,fmt} from './ui'
const MO=['January','February','March','April','May','June','July','August','September','October','November','December']
const F=[['LeadTime',60],['ArrivalDateMonth','July',MO],['ArrivalDateYear',2017],['ArrivalDateWeekNumber',27],['ArrivalDateDayOfMonth',15],['StaysInWeekendNights',1],['StaysInWeekNights',2],['Adults',2],['Children',0],['Babies',0],['Meal','BB',['BB','HB','FB','SC']],
['Country','PRT',['PRT','GBR','FRA','ESP','DEU','ITA','IRL','BEL','BRA','NLD','USA','CHE']],['MarketSegment','Online TA',['Online TA','Offline TA/TO','Groups','Direct','Corporate','Complementary']],['DistributionChannel','TA/TO',['TA/TO','Direct','Corporate']],['CustomerType','Transient',['Transient','Transient-Party','Contract','Group']],
['DepositType','No Deposit',['No Deposit','Non Refund','Refundable']],['ReservedRoomType','A',[...'ABCDEFG']],['IsRepeatedGuest',0],['PreviousCancellations',0],['PreviousBookingsNotCanceled',0],['TotalOfSpecialRequests',0],['RequiredCarParkingSpaces',0]]
const Res=({m,r})=>{const t=m.task,v=r.value
  return <Card t={`${t} · ${m.id}`} cls={t==='classification'?(v>.5?'red':''):'blue'}>{t==='regression'?<div className="big">€{Math.round(v)}<small> per night</small></div>
  :t==='classification'?<><div className="big">{Math.round(v*100)}%<small> cancellation probability · {v>.5?'high':v>.3?'medium':'low'} risk</small></div><div className="gauge"><i style={{width:v*100+'%'}}/></div></>
  :<div className="big">Segment {Math.round(v)}</div>}</Card>}
function Single({models}){
  const [x,setX]=useState(Object.fromEntries(F.map(f=>[f[0],f[1]]))),[out,setOut]=useState([]),[err,setErr]=useState()
  const run=()=>{setErr();Promise.all(models.map(m=>api.post('/predict',{model:m.id,features:x}).then(r=>({m,r})))).then(setOut,e=>setErr(String(e)))}
  return <div><div className="form">{F.map(([k,d,o])=><label className="f" key={k}>{k}{o?<select value={x[k]} onChange={e=>setX({...x,[k]:e.target.value})}>{o.map(v=><option key={v}>{v}</option>)}</select>
    :<input type="number" min="0" style={{width:110}} value={x[k]} onChange={e=>setX({...x,[k]:+e.target.value})}/>}</label>)}</div>
    <button className="btn" onClick={run}>Predict</button>{err&&<p className="err">{err}</p>}<div className="grid">{out.map(o=><Res key={o.m.id} {...o}/>)}</div></div>}
function Csv({models}){
  const [mid,setMid]=useState(models[0].id),[file,setFile]=useState(),[r,setR]=useState(),[err,setErr]=useState(),[busy,setBusy]=useState(false),[hot,setHot]=useState(false)
  const run=()=>{const fd=new FormData();fd.append('model',mid);fd.append('file',file);setBusy(true);setErr();api.form('/predict/csv',fd).then(setR,e=>setErr(String(e))).finally(()=>setBusy(false))}
  const dl=()=>{const csv='row,prediction'+(r.actual?',actual':'')+'\n'+r.predictions.map((p,i)=>[i,p,...(r.actual?[r.actual[i]]:[])].join(',')).join('\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='predictions.csv';a.click()}
  const ax={tick:{fontSize:11}}
  return <div>{models.length>1&&<Chips v={mid} set={setMid} items={models.map(m=>[m.id,m.id])}/>}
    <label className={'drop'+(hot?' hot':'')} onDragOver={e=>{e.preventDefault();setHot(true)}} onDragLeave={()=>setHot(false)} onDrop={e=>{e.preventDefault();setHot(false);setFile(e.dataTransfer.files[0])}}>
      {file?<b>{file.name}</b>:'Drop a CSV here, or click to choose. Include ADR / IsCanceled to get test metrics.'}<input hidden type="file" accept=".csv" onChange={e=>setFile(e.target.files[0])}/></label>
    <button className="btn" disabled={!file||busy} onClick={run}>{busy?'Running…':'Run on this file'}</button>{err&&<p className="err">{err}</p>}
    {r&&<><div className="grid g4"><Card t="Rows scored"><div className="big">{r.n}</div></Card>{r.metrics?Object.entries(r.metrics).map(([k,v])=><Card key={k} t={k}><div className="big">{fmt(v)}</div></Card>):<Card t="Metrics"><span className="mut">{r.warning||'No target column in this file.'}</span></Card>}</div>
      <div className="grid">{r.scatter&&<Card t="Predicted vs actual"><ResponsiveContainer width="100%" height={260}><ScatterChart><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="a" name="actual" {...ax}/><YAxis dataKey="p" name="predicted" {...ax}/><Tooltip/><Scatter data={r.scatter} fill={C[0]}/></ScatterChart></ResponsiveContainer></Card>}
      {r.hist&&<Card t="Residuals (actual − predicted)"><ResponsiveContainer width="100%" height={260}><BarChart data={r.hist}><XAxis dataKey="bin" {...ax}/><YAxis {...ax}/><Tooltip/><Bar dataKey="count" fill={C[1]}/></BarChart></ResponsiveContainer></Card>}
      {r.roc&&<Card t="ROC curve"><ResponsiveContainer width="100%" height={260}><LineChart data={r.roc}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey="fpr" type="number" domain={[0,1]} {...ax}/><YAxis {...ax}/><Tooltip/><Line dataKey="tpr" stroke={C[0]} dot={false} strokeWidth={3}/></LineChart></ResponsiveContainer></Card>}
      {r.cm&&<Card t="Confusion matrix"><div className="cm"><span/><b>Pred stays</b><b>Pred cancels</b><b>True stays</b><div className="ok">{r.cm[0][0]}</div><div>{r.cm[0][1]}</div><b>True cancels</b><div>{r.cm[1][0]}</div><div className="ok">{r.cm[1][1]}</div></div></Card>}
      {r.counts&&<Card t="Rows per segment"><ResponsiveContainer width="100%" height={260}><BarChart data={Object.entries(r.counts).map(([k,v])=>({k,v}))}><XAxis dataKey="k"/><YAxis/><Bar dataKey="v" fill={C[0]}/></BarChart></ResponsiveContainer></Card>}</div>
      <button className="btn" onClick={dl}>Download predictions CSV</button></>}</div>}
export default function Try({models}){
  const [mode,setMode]=useState('one')
  if(!models.length)return <p className="mut">No saved model found in artifacts/ yet.</p>
  return <div><Chips v={mode} set={setMode} items={[['one','Single booking'],['csv','Upload CSV']]}/>{mode==='one'?<Single models={models}/>:<Csv models={models}/>}</div>}
