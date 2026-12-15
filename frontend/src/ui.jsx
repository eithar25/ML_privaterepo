import {useEffect,useState} from 'react'
import {BarChart,Bar,LineChart,Line,XAxis,YAxis,Tooltip,Legend,ResponsiveContainer,CartesianGrid} from 'recharts'
import {api,useGet} from './api'
export const C=['#1d6b66','#a97c25','#16233a','#b7791f','#5d6b7e','#b3402f']
export const Card=({t,cls='',children})=><section className={'card '+cls}>{t&&<h3>{t}</h3>}{children}</section>
export const Stat=({l,v})=><div className="card stat"><span>{l}</span><b>{v}</b></div>
export const Chips=({v,set,items,cls=''})=><div className={'chips '+cls}>{items.map(([k,l])=><button key={k} className={k===v?'on':''} onClick={()=>set(k)}>{l}</button>)}</div>
export const Load=({s,children})=>s.e?<p className="err">{String(s.e)}</p>:!s.d?<p className="mut">Loading…</p>:children(s.d)
export const fmt=v=>typeof v==='number'?(Math.abs(v)>=100?v.toFixed(1):v.toFixed(3)):v
const Empty=({children})=><Card><p className="mut">{children}</p></Card>
export function AutoChart({name}){
  const s=useGet('/tables/'+name),[sel,setSel]=useState(null),[kind,setKind]=useState('bar')
  return <Load s={s}>{rows=>{
    if(!rows.length)return <p className="mut">Empty table.</p>
    const keys=Object.keys(rows[0]),num=keys.filter(k=>rows.every(r=>r[k]==null||typeof r[k]==='number')),lab=keys.find(k=>!num.includes(k))||keys[0]
    const ys=(sel||num.filter(k=>k!==lab).slice(0,1)),Ch=kind==='bar'?BarChart:LineChart,Sr=kind==='bar'?Bar:Line
    return <div><div className="chips"><Chips v={kind} set={setKind} items={[['bar','Bars'],['line','Lines']]}/>
      {num.filter(k=>k!==lab).map(k=><button key={k} className={ys.includes(k)?'on':''} onClick={()=>setSel(ys.includes(k)?ys.filter(x=>x!==k):[...ys,k])}>{k}</button>)}</div>
      <ResponsiveContainer width="100%" height={280}><Ch data={rows.slice(0,40)}><CartesianGrid stroke="#d9dfd9"/><XAxis dataKey={lab} tick={{fontSize:11}} interval="preserveStartEnd" angle={-20} height={56} textAnchor="end"/><YAxis tick={{fontSize:11}}/><Tooltip/><Legend/>
        {ys.map((k,i)=><Sr key={k} dataKey={k} fill={C[i%6]} stroke={C[i%6]} strokeWidth={2}/>)}</Ch></ResponsiveContainer>
      <details><summary className="mut">Show table ({rows.length} rows)</summary><div className="scroll"><table><thead><tr>{keys.map(k=><th key={k}>{k}</th>)}</tr></thead>
        <tbody>{rows.slice(0,25).map((r,i)=><tr key={i}>{keys.map(k=><td key={k}>{fmt(r[k])}</td>)}</tr>)}</tbody></table></div></details></div>}}</Load>
}
export function Figs({match}){
  const f=useGet('/figures'),[i,setI]=useState(0)
  return <Load s={f}>{fs=>{const l=fs.filter(x=>match(x.name));if(!l.length)return <Empty>No figures match yet. They appear once your code saves them to outputs/figures.</Empty>
    const k=Math.min(i,l.length-1),x=l[k]
    return <Card><div className="bar"><button className="btn sm" disabled={!k} onClick={()=>setI(k-1)}>‹</button>
      <select value={k} onChange={e=>setI(+e.target.value)}>{l.map((y,j)=><option key={y.name} value={j}>{y.name}</option>)}</select>
      <button className="btn sm" disabled={k===l.length-1} onClick={()=>setI(k+1)}>›</button><span className="mut">{k+1} of {l.length}</span><a href={x.url} target="_blank" rel="noreferrer">Open full size</a></div>
      <img className="fig" src={x.url} alt={x.name}/></Card>}}</Load>
}
export function Tables({match}){
  const t=useGet('/tables'),[n,setN]=useState()
  return <Load s={t}>{ts=>{const l=ts.filter(match);if(!l.length)return <Empty>No tables match in outputs/tables.</Empty>;const cur=l.includes(n)?n:l[0]
    return <Card><div className="bar"><select value={cur} onChange={e=>setN(e.target.value)}>{l.map(x=><option key={x}>{x}</option>)}</select><span className="mut">{l.length} table{l.length>1?'s':''}</span></div><AutoChart key={cur} name={cur}/></Card>}}</Load>
}
export function Lab({match}){const [v,setV]=useState('t');return <><Chips v={v} set={setV} items={[['t','Tables & charts'],['f','Figures']]}/>{v==='t'?<Tables match={match}/>:<Figs match={match}/>}</>}
export function Glance({match,token}){
  const t=useGet('/tables'),[g,setG]=useState()
  useEffect(()=>{if(!t.d)return;let live=1;setG();Promise.all(t.d.filter(match).slice(0,20).map(n=>api.get('/tables/'+n).then(r=>({n,r}),()=>null))).then(a=>live&&setG(a.filter(Boolean)));return()=>{live=0}},[t.d,token])
  const kind=n=>/untuned|baseline/i.test(n)?'Baseline':/tuned|tuning|best|optim/i.test(n)?'Tuned':null
  return ['Baseline','Tuned'].map(k=>{let hit
    for(const {n,r} of g||[]){if(kind(n)!==k)continue;const row=r.find(x=>Object.values(x).some(v=>typeof v==='string'&&v.toLowerCase().includes(token)))||(n.toLowerCase().includes(token)?r[0]:null);if(row){hit={n,row};break}}
    const all=hit?Object.entries(hit.row).filter(([,v])=>typeof v==='number'):[],pref=all.filter(([a])=>/^val_|fit_time|^best_|^cv_(ROC|R2|MAE)/.test(a)),nums=(pref.length?pref:all).slice(0,8)
    return <Card key={k} t={k}>{!g?<p className="mut">Loading…</p>:hit?<><table><tbody>{nums.map(([a,v])=><tr key={a}><td>{a}</td><td><b>{fmt(v)}</b></td></tr>)}</tbody></table><p className="mut small">{hit.n}</p></>:<p className="mut">No {k.toLowerCase()} result found for this model.</p>}</Card>})
}
