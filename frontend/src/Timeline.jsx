import {useEffect,useState} from 'react'
import {BarChart,Bar,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid,Cell,ReferenceLine} from 'recharts'
import {api,useGet} from './api'
import {Card,Chips,Load,Stat,fmt} from './ui'
const RED='#b3402f',AMB='#b7791f',TEAL='#1d6b66',INK='#16233a'
const tone=r=>r.role==='included'?'safe':r.verdict==='NOT DEMONSTRATED'?'defn':'leak'
const TONE={leak:[RED,'Filled in after booking'],defn:[AMB,'Excluded by definition'],safe:[TEAL,'Safe to use']}
const label=r=>r.verdict==='DIRECT'?'It is the answer itself':TONE[tone(r)][1]
const RISK={direct:'is the label in disguise',indirect:'carries the outcome indirectly',temporal:'can change after the booking is made',quality:'redundant or too sparse',outcome:'is an outcome of the booking',lifetime:'changes during the booking’s life',creation:'is set at creation but unreliable'}
const TESTS=[['1','Timestamp','Does the field carry a date that is later than the day the booking was created?','ReservationStatusDate is later than the booking date in almost every row.'],
['2','Never filled when cancelled','Does a value that appears for guests who stayed never appear for cancelled bookings?','Parking spaces: 5.5% of stays have one, 0% of cancelled bookings do.'],
['3','Grows as the booking ages','Among cancelled bookings, is the value bigger the later the booking was cancelled (guest type held fixed)?','Special requests keep being added during the booking’s life.'],
['4','No-shows look cancelled','A no-show never cancelled and never arrived. Does the field look like a cancelled booking for them?','If so, it was written at check-in or later, not at creation.']]
const fired=r=>String(r.tests_fired).startsWith('no test')?[]:String(r.tests_fired).split('; ').filter(p=>/^\d/.test(p)).map(p=>({n:p[0],t:p.includes(': ')?p.split(': ').slice(1).join(': '):p.slice(2)}))
const detail=(r,f)=>f.n==='3'?`rises by ${Number(r.d_adjusted).toFixed(2)} standard deviations from early to late cancellations`:f.t
const Dot=({c,children,t})=><span className="dot" title={t} style={{background:c,margin:'0 4px 4px 0'}}>{children}</span>
function Need({task,children}){
  const t=useGet('/tables'),f=useGet('/figures')
  return <Load s={t}>{ns=>{const n=ns.find(x=>x.endsWith(`leakage_timeline_${task}.csv`))
    return n?<Rows n={n} figs={f.d} task={task}>{children}</Rows>:<Card><p className="mut" style={{margin:0}}>The timeline study has not been run yet. In the project folder run <code>python main.py timeline --task all</code> (about 1 minute per task), then refresh.</p></Card>}}</Load>
}
const Rows=({n,figs,task,children})=>{const s=useGet('/tables/'+n);return <Load s={s}>{rows=>children(rows,figs,task)}</Load>}
function ByTask({children}){const [task,setTask]=useState('classification');return <><Chips v={task} set={setTask} items={[['classification','Classification (IsCanceled)'],['regression','Regression (ADR)']]}/><Need key={task} task={task}>{children}</Need></>}
export function Idea(){
  const [rows,setRows]=useState(null),t=useGet('/tables'),n=t.d?.find(x=>x.endsWith('leakage_timeline_classification.csv'))
  useEffect(()=>{if(n)api.get('/tables/'+n).then(setRows,()=>{})},[n])
  const red=rows?rows.filter(r=>tone(r)==='leak').map(r=>r.feature):['ReservationStatus','ReservationStatusDate','RequiredCarParkingSpaces','TotalOfSpecialRequests']
  const green=['LeadTime','MarketSegment','DepositType','CustomerType','Country','ReservedRoomType'].filter(f=>!rows||rows.some(r=>r.feature===f))
  return <><Card t="Every booking has a life"><svg viewBox="0 0 720 190" style={{width:'100%'}} role="img" aria-label="A booking is created, lives for a while, then ends in a cancellation or the guest arriving">
      <rect x="60" y="42" width="600" height="62" rx="10" fill="#f6dcd6"/>
      <text x="360" y="68" textAnchor="middle" fontSize="14" fill={INK}>The life of the booking: requests added, deposits paid, changes made…</text>
      <text x="360" y="90" textAnchor="middle" fontSize="14" fontWeight="600" fill={RED}>Anything written down here comes from the future</text>
      <line x1="60" y1="28" x2="60" y2="130" stroke={TEAL} strokeWidth="2" strokeDasharray="5 4"/><text x="68" y="26" fontSize="14" fontWeight="600" fill={TEAL}>We make the prediction here</text>
      <line x1="60" y1="130" x2="660" y2="130" stroke={INK} strokeWidth="3"/><circle cx="60" cy="130" r="9" fill={TEAL}/><circle cx="660" cy="130" r="9" fill={RED}/>
      <text x="60" y="164" fontSize="14" fill={INK}>Booking is created</text><text x="660" y="164" textAnchor="end" fontSize="14" fill={INK}>It ends: cancelled, or the guest arrives</text></svg>
    <p style={{margin:'6px 0 10px'}}>A field is a <b>leak</b> if it only gets its value after the dashed line. A model that uses it is looking at the future.</p>
    <div><b>Known at creation </b>{green.map(f=><Dot key={f} c={TEAL}>{f}</Dot>)}</div><div><b>Filled in later </b>{red.map(f=><Dot key={f} c={RED}>{f}</Dot>)}</div></Card>
    <div className="grid"><Card t="The problem"><p style={{margin:0}}>The database keeps one snapshot per booking, taken at the end of its life. It never says <i>when</i> a field was written.</p></Card>
      <Card t="Our method"><p style={{margin:0}}>We look for fingerprints of late writing with four simple tests. A field that fails any of them is proven to be filled in after booking.</p></Card>
      <Card t="The limit"><p style={{margin:0}}>The tests can prove a field is filled in late. They cannot prove a field is known at creation. “Safe” means no sign of late filling was found.</p></Card></div></>
}
export function Verdicts(){
  return <ByTask>{rows=>{
    const g=k=>rows.filter(r=>tone(r)===k),leak=g('leak'),defn=g('defn'),safe=g('safe')
    return <><div className="grid g4"><Stat l="Fields checked" v={rows.length}/><Stat l="Proven leaks" v={leak.length}/><Stat l="Excluded by definition" v={defn.length}/><Stat l="Safe to use" v={safe.length}/></div>
      <Card t="Proven leaks: excluded from the model"><div className="scroll"><table><thead><tr><th>Field</th><th>What we found</th></tr></thead><tbody>{leak.map(r=><tr key={r.feature}><td><b>{r.feature}</b><br/><span className="mut small">{r.meaning}</span></td>
        <td><Dot c={RED}>{label(r)}</Dot>{fired(r).map(f=><div key={f.n} className="small"><b>Test {f.n}:</b> {detail(r,f)}</div>)}</td></tr>)}</tbody></table></div></Card>
      <div style={{marginTop:12}}><Card t="Excluded, but the data cannot prove it"><p className="cap">No test fired, so these are excluded because of what the dataset’s own definition says about the field.</p><div className="scroll"><table><tbody>{defn.map(r=><tr key={r.feature}><td><b>{r.feature}</b></td><td className="mut">{RISK[r.register_risk]||r.register_risk}</td></tr>)}</tbody></table></div></Card></div>
      <div style={{marginTop:12}}><Card t={`Safe to use (${safe.length})`}><p className="cap">All four tests were run on these as a control. None fired.</p>{safe.map(r=><Dot key={r.feature} c={TEAL} t={`${r.meaning}. Change with booking age: ${Number(r.d_adjusted).toFixed(2)}`}>{r.feature}</Dot>)}</Card></div></>}}</ByTask>
}
export function Tests(){
  return <ByTask>{rows=>{
    const top=[...rows].sort((a,b)=>Math.abs(b.d_adjusted)-Math.abs(a.d_adjusted)).slice(0,14).map(r=>({feature:r.feature,d:Number(r.d_adjusted),tone:tone(r)}))
    return <><div className="grid">{TESTS.map(([n,name,q,ex])=>{const hit=rows.filter(r=>fired(r).some(f=>f.n===n)).map(r=>r.feature)
      return <Card key={n} t={`Test ${n} · ${name}`}><p style={{marginTop:0}}>{q}</p><p className="mut small">Example: {ex}</p><div><b className="small">Caught: </b>{hit.length?hit.map(f=><Dot key={f} c={RED}>{f}</Dot>):<span className="mut small">no field</span>}</div></Card>})}</div>
      <Card t="Test 3 in one picture: how much each field changes as the booking ages"><p className="cap">Bars beyond the dotted lines (±0.25) change more than guest type alone can explain. Red = proven leak.</p>
        <ResponsiveContainer width="100%" height={380}><BarChart data={top} layout="vertical"><CartesianGrid stroke="#d9dfd9"/><XAxis type="number" tick={{fontSize:11}}/><YAxis type="category" dataKey="feature" width={160} tick={{fontSize:11}}/><Tooltip formatter={fmt}/>
          <ReferenceLine x={.25} stroke={INK} strokeDasharray="4 4"/><ReferenceLine x={-.25} stroke={INK} strokeDasharray="4 4"/><Bar dataKey="d">{top.map(x=><Cell key={x.feature} fill={TONE[x.tone][0]}/>)}</Bar></BarChart></ResponsiveContainer></Card></>}}</ByTask>
}
export function Field(){
  const [feat,setFeat]=useState()
  return <ByTask>{(rows,figs,task)=>{
    const f=rows.find(r=>r.feature===feat)||rows.find(r=>tone(r)==='leak')||rows[0],tn=tone(f),fg=figs?.find(x=>x.name.endsWith(`timeline_${task}_${f.feature}.png`)),pf=v=>v==null?'—':(v*100).toFixed(1)+'%'
    return <><div className="bar"><select value={f.feature} onChange={e=>setFeat(e.target.value)}>{[['leak','Proven leaks'],['defn','Excluded by definition'],['safe','Safe to use']].map(([k,l])=><optgroup key={k} label={l}>{rows.filter(r=>tone(r)===k).map(r=><option key={r.feature}>{r.feature}</option>)}</optgroup>)}</select><Dot c={TONE[tn][0]}>{label(f)}</Dot></div>
      <div className="grid"><Card t={f.feature}><p style={{marginTop:0}}>{f.meaning}</p>{fired(f).length?fired(f).map(x=><p key={x.n} style={{margin:'4px 0'}}><b>Test {x.n} ({TESTS[x.n-1][1]}):</b> {detail(f,x)}</p>):<p className="mut">No test fired for this field.</p>}</Card>
        <Card t="Key numbers"><table><tbody><tr><td>Has a value: cancelled / stayed</td><td><b>{pf(f.nonzero_cancelled)} / {pf(f.nonzero_stayed)}</b></td></tr><tr><td>Average: cancelled / no-show / stayed</td><td><b>{fmt(f.mean_canceled)} / {fmt(f.mean_noshow)} / {fmt(f.mean_checkout)}</b></td></tr>
          <tr><td>Change as the booking ages</td><td><b>{fmt(Number(f.d_adjusted))}</b></td></tr><tr><td>No-show position (0 = like cancelled, 1 = like stayed)</td><td><b>{fmt(Number(f.noshow_position))}</b></td></tr><tr><td>{task==='classification'?'AUC':'R²'} on its own</td><td><b>{fmt(Number(f.strength))}</b></td></tr></tbody></table></Card></div>
      {fg?<Card t="Four views of the same field"><img className="fig" src={fg.url} alt={`Timeline evidence for ${f.feature}`}/><details><summary className="mut">How to read the four panels</summary><p className="small">A: does the value rise with the booking’s age? B: where do no-shows sit, near cancelled or near stayed? C: the same comparison at equal booking age. D: how the value relates to the outcome.</p></details></Card>
        :<Card><p className="mut" style={{margin:0}}>{figs?'No figure for this field yet. Run python main.py timeline to create one per field.':'Loading…'}</p></Card>}</>}}</ByTask>
}
