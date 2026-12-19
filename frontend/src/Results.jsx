import {useState} from 'react'
import {BarChart,Bar,LineChart,Line,XAxis,YAxis,Tooltip,Legend,ResponsiveContainer,CartesianGrid,Cell,ReferenceLine,Brush} from 'recharts'
import {useGet} from './api'
import {C,Card,Chips,Load,fmt} from './ui'
import Try from './Predict'
import ModelVisualizer from './ModelVisualizer'

export const pretty=s=>String(s??'').replace(/_/g,' ').replace(/\b\w/g,c=>c.toUpperCase()).replace(/\bSvm\b/g,'SVM').replace(/\bSvr\b/g,'SVR').replace(/\bMlp\b/g,'MLP').replace(/\bKnn\b/g,'KNN').replace(/\bKmeans\b/g,'K-Means').replace(/Xgboost/g,'XGBoost').replace(/Catboost/g,'CatBoost').replace(/Gmm/g,'GMM').replace(/Birch/g,'BIRCH')
const metricNames={ROC_AUC:'ROC-AUC',PR_AUC:'PR-AUC',R2:'R²',MAE:'MAE',RMSE:'RMSE',MSE:'MSE',Accuracy:'Accuracy',Precision:'Precision',Recall:'Recall',F1:'F1',silhouette:'Silhouette',davies_bouldin:'Davies–Bouldin',calinski_harabasz:'Calinski–Harabasz'}
const metrics=t=>t==='classification'?['ROC_AUC','PR_AUC','Accuracy','Precision','Recall','F1']:t==='regression'?['MAE','RMSE','R2','MSE']:['silhouette','davies_bouldin','calinski_harabasz']
const low=k=>['MAE','RMSE','MSE','davies_bouldin'].includes(k)
const mark=k=>metricNames[k]||pretty(k)
const finite=v=>typeof v==='number'&&Number.isFinite(v)
const display=v=>finite(v)?(Number.isInteger(v)?v.toLocaleString():Math.abs(v)>0&&Math.abs(v)<0.001?v.toExponential(4):fmt(v)):v==null?'—':String(v)
const short=n=>n.split('/').pop()
const canonical=(id,task)=>{let k=String(id||'').replace(/^(classification|regression|clustering|cls|reg)_/,'').replace(/(_(baseline|tuned|untuned|best|full|quick|1seed|bundle|benchmark))+$/,'');if(task==='regression'&&k==='catboost_regression')k='catboost';if(task==='classification'&&k==='xgboost_classification')k='xgboost';if(task==='classification'&&['svm','svc','svc_rbf'].includes(k))k='svm_rbf';if(task==='regression'&&['svm','svr','svm_rbf'].includes(k))k='svr_rbf';if(task==='regression'&&k==='xgboost')k='xgboost_regressor';return k}
const HIDDEN={regression:new Set(['dummy_mean','hist_gradient_boosting']),classification:new Set(['dummy_prior','gaussian_nb','hist_gradient_boosting'])}
const isHidden=(task,id)=>Boolean(HIDDEN[task]?.has(canonical(id,task)))
const cmpMetric=(a,b,mk)=>{if(!finite(a)&&!finite(b))return 0;if(!finite(a))return 1;if(!finite(b))return -1;return low(mk)?a-b:b-a}
const bestOf=(vals,mk)=>vals.filter(finite).sort((a,b)=>cmpMetric(a,b,mk))[0]??null
const pickVariantRow=(arr,variant)=>arr?.find(r=>r.variant===variant)||arr?.[0]
const selectedFlag=v=>v===true||v===1||String(v).toLowerCase()==='true'
const value=(rec,t,k)=>rec?.data?.[t==='clustering'?k:'val_'+k]
const trainValue=(m,variant,k)=>pickVariantRow(m.train?.filter(r=>r.variant===variant),variant)?.data?.['train_'+k]??null
const testValue=(m,variant,k)=>pickVariantRow(m.test?.filter(r=>r.variant===variant),variant)?.data?.['test_'+k]??null
const sourceText=r=>r?.source?short(r.source):'No saved result'
const empty=(m)=> <p className="empty">{m}</p>
const names=rows=>[...new Set(rows.flatMap(r=>Object.keys(r)))]
export function DataTable({rows,columns,initial=12}){
  const [q,setQ]=useState(''),[sort,setSort]=useState({key:null,dir:1}),[page,setPage]=useState(0),keys=columns||names(rows)
  let shown=rows.filter(r=>!q||Object.values(r).some(v=>String(v??'').toLowerCase().includes(q.toLowerCase())))
  if(sort.key)shown=[...shown].sort((a,b)=>{const x=a[sort.key],y=b[sort.key];if(x==null)return 1;if(y==null)return -1;return sort.dir*(finite(x)&&finite(y)?x-y:String(x).localeCompare(String(y)))})
  const count=Math.max(1,Math.ceil(shown.length/initial)),p=Math.min(page,count-1)
  return <><div className="bar table-tools"><input aria-label="Filter table" placeholder="Filter rows…" value={q} onChange={e=>{setQ(e.target.value);setPage(0)}}/><span className="mut">{shown.length} rows</span><button className="btn ghost sm" onClick={()=>{const csv=[keys,...shown.map(r=>keys.map(k=>r[k]??''))].map(a=>a.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\n');const a=document.createElement('a');const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.href=url;a.download='results.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}}>Export CSV</button></div><div className="scroll"><table><thead><tr>{keys.map(k=><th key={k}><button className="sort" onClick={()=>setSort({key:k,dir:sort.key===k?-sort.dir:1})}>{k.replace(/^Unnamed: \d+$/,'Label')} {sort.key===k?(sort.dir===1?'↑':'↓'):''}</button></th>)}</tr></thead><tbody>{shown.slice(p*initial,(p+1)*initial).map((r,i)=><tr key={i}>{keys.map(k=><td key={k} className={finite(r[k])?'number-cell':''}>{typeof r[k]==='boolean'?(r[k]?'Yes':'No'):display(r[k])}</td>)}</tr>)}</tbody></table></div>{!shown.length&&empty('No matching rows.')}<div className="pager"><button className="btn ghost sm" disabled={!p} onClick={()=>setPage(p-1)}>Previous</button><span>{p+1} / {count}</span><button className="btn ghost sm" disabled={p>=count-1} onClick={()=>setPage(p+1)}>Next</button></div></>
}
export function MetricPicker({task,metric,setMetric,list}){return <label className="inline-field">Metric <select value={metric} onChange={e=>setMetric(e.target.value)}>{(list||metrics(task)).map(k=><option key={k} value={k}>{mark(k)} {low(k)?'↓':'↑'}</option>)}</select></label>}
export function Compare({ task, embedded = false }) {
  const results = useGet('/results')
  const [mk, setMk] = useState(metrics(task)[0])

  return (
    <Card t="Baseline vs tuned · validation">
      <div className="bar">
        <MetricPicker
          task={task}
          metric={mk}
          setMetric={setMk}
        />

        <span className="mut">
          {low(mk) ? 'Lower' : 'Higher'} is better
        </span>
      </div>

      <Load s={results}>
        {data => {
          const models = data.models.filter(
            m => m.task === task && !isHidden(task, m.key)
          )

          const d = models.map(m => {
            const metric = 'val_' + mk

            const baselineRows = m.baseline.filter(
              r => finite(r.data[metric])
            )

            const tunedRows = m.tuned.filter(
              r => finite(r.data[metric])
            )

            // Prefer baseline and tuned results
            // from the same comparison experiment.
            const pairedBaseline = baselineRows.find(
              b => tunedRows.some(
                t => t.source === b.source
              )
            )

            const baseline =
              pairedBaseline || baselineRows[0]

            const tuned =
              tunedRows.find(
                t => t.source === baseline?.source
              ) || tunedRows[0]

            const b = baseline?.data[metric] ?? null
            const t = tuned?.data[metric] ?? null

            const comparable =
              baseline &&
              tuned &&
              baseline.source === tuned.source

            const change =
              finite(b) && finite(t) && comparable
                ? low(mk) ? b - t : t - b
                : null

            return {
              name: pretty(m.key),
              model: m.key,
              baseline: b,
              tuned: t,
              change,
              baseline_source:
                baseline?.source || 'N/A',
              tuned_source:
                tuned?.source || 'N/A'
            }
          }).sort((x, y) => cmpMetric(bestOf([x.baseline, x.tuned], mk), bestOf([y.baseline, y.tuned], mk), mk))

          // Top 3 by the selected metric (best of baseline / tuned score)
          const top3 = d
            .map(r => {
              const c = [r.baseline, r.tuned].filter(finite)
              if (!c.length) return null
              const best = low(mk) ? Math.min(...c) : Math.max(...c)
              return { ...r, best, from: r.tuned === best ? 'Tuned' : 'Baseline' }
            })
            .filter(Boolean)
            .sort((a, b) => low(mk) ? a.best - b.best : b.best - a.best)
            .slice(0, 3)

          return (
            <>
              <ResponsiveContainer
                width="100%"
                height={Math.max(320, d.length * 60)}
              >
                <BarChart
                  data={d}
                  layout="vertical"
                  margin={{ left: 8, right: 25 }}
                >
                  <CartesianGrid
                    strokeDasharray="3 3"
                    horizontal={false}
                  />

                  <XAxis type="number" />

                  <YAxis
                    type="category"
                    width={165}
                    dataKey="name"
                    tick={{ fontSize: 12 }}
                  />

                  <Tooltip formatter={fmt} />
                  <Legend />

                  <Bar
                    dataKey="baseline"
                    name="Baseline"
                    fill={C[1]}
                    maxBarSize={22}
                    radius={[0, 5, 5, 0]}
                  />

                  <Bar
                    dataKey="tuned"
                    name="Tuned"
                    fill={C[0]}
                    maxBarSize={22}
                    radius={[0, 5, 5, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>

              <div className="delta-grid">
                {d.map(r => (
                  <div key={r.model} className="mini">
                    <span>{r.name}</span>

                    <small>
                      Baseline: {r.baseline ?? 'N/A'}
                    </small>

                    <small>
                      Tuned: {r.tuned ?? 'N/A'}
                    </small>

                    <b
                      className={
                        r.change == null
                          ? 'mut'
                          : r.change >= 0
                            ? 'positive'
                            : 'negative'
                      }
                    >
                      {r.change == null
                        ? 'N/A'
                        : (r.change >= 0 ? '+' : '') +
                          r.change.toFixed(5)}
                    </b>

                    <small>
                      Improvement in {mark(mk)}
                    </small>
                  </div>
                ))}
              </div>

              <p className="cap">
                Missing scores are shown as N/A.
                Improvement is calculated only for
                results from the same comparison source.
              </p>

              {top3.length > 0 && (
                <div className="top3">
                  <h4>Top {top3.length} models · {mark(mk)}</h4>
                  <div className="podium">
                    {[1, 0, 2].filter(i => top3[i]).map(i => {
                      const r = top3[i]
                      return (
                        <div key={r.model} className={'podium-col rank' + (i + 1)}>
                          <div className="podium-info">
                            <b>{r.name}</b>
                            <strong>{display(r.best)}</strong>
                            <small>{r.from}</small>
                          </div>
                          <div className="podium-step"><span>{i + 1}</span></div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}

              <details>
                <summary>
                  Source results and exact scores
                </summary>

                <DataTable rows={d} />
              </details>
            </>
          )
        }}
      </Load>
    </Card>
  )
}
export function Confusion({file,title='Confusion matrix'}){
  const s=useGet('/tables/'+file),[pct,setPct]=useState(false)
  return <Card t={title}><Load s={s}>{r=>{
    if(r.length<2||!['pred_0','pred_1'].every(k=>finite(r[0][k])&&finite(r[1][k])))return empty('Unexpected confusion-matrix format.')
    const row=i=>r[i].pred_0+r[i].pred_1,col=j=>'pred_'+j,total=row(0)+row(1),acc=total?(r[0].pred_0+r[1].pred_1)/total:null
    return <><div className="bar"><Chips v={pct?'percent':'counts'} set={v=>setPct(v==='percent')} items={[['counts','Counts'],['percent','Row %']]}/><span className="mut">{total.toLocaleString()} evaluated bookings</span></div><div className="heatmatrix"><span/><b>Predicted stay</b><b>Predicted cancel</b>{[0,1].map(i=><div className="matrix-row" key={i}><b>Actual {i?'cancel':'stay'}</b>{[0,1].map(j=><div key={j} className={'matrix-cell '+(i===j?'correct':'wrong')} style={{'--intensity':row(i)?r[i][col(j)]/row(i):0}} title={['True negative','False positive','False negative','True positive'][i*2+j]+': '+r[i][col(j)]}><strong>{pct?(row(i)?(100*r[i][col(j)]/row(i)).toFixed(1)+'%':'—'):r[i][col(j)].toLocaleString()}</strong><span>{['True negative','False positive','False negative','True positive'][i*2+j]}</span></div>)}</div>)}</div><p className="mut">Threshold 0.5 · Accuracy {acc==null?'—':(acc*100).toFixed(2)+'%'}</p></>
  }}</Load></Card>
}
function FinalTask({task,selection,names:files}){
  const [mk,setMk]=useState(metrics(task)[0]),file=files.find(n=>short(n)==='final_test_results_'+task+'.csv')
  return <><Card t="Validation-selected model" cls="hero-card"><div className="hero-split"><div><span className="eyebrow">{pretty(task)} · model selection</span><h2>{selection?pretty(selection.model):'Awaiting final evaluation'}</h2><p>{selection?.rule||'Selection is made using validation scores, never test performance.'}</p>{selection&&<div className="hero-numbers"><div><small>Validation {mark(mk)}</small><strong>{display(selection.validation?.['val_'+mk])}</strong></div><div><small>Test {mark(mk)}</small><strong>{display(selection.test?.['test_'+mk])}</strong></div><div><small>Test bookings</small><strong>{selection.test_rows?.toLocaleString()||'—'}</strong></div></div>}</div><div className="hero-status">{selection?'Selected on validation':'Test report pending'}<small>{selection?.evaluated_on||'No selected_models.json entry'}</small></div></div></Card>
  {!file?<Card t="Held-out test results">{empty('No final-test CSV has been saved for this task. Add the fitted artifacts and run the project’s existing final evaluation once, then refresh.')}<code>python main.py evaluate --task {task} --confirm-final</code></Card>:<FinalChart file={file} mk={mk} setMk={setMk} task={task} selection={selection}/>}
  {task==='classification'&&(files.find(n=>short(n)==='confusion_matrix_test_selected.csv')?<Confusion file={files.find(n=>short(n)==='confusion_matrix_test_selected.csv')} title="Held-out test confusion matrix · selected classifier"/>:<Card t="Held-out test confusion matrix">{empty('The selected classifier’s test confusion matrix has not been saved yet.')}</Card>)}</>
}
function FinalChart({file,mk,setMk,task,selection}){
  const s=useGet('/tables/'+file)
  return <Card t="Final test report · all evaluated candidates"><div className="bar"><MetricPicker task={task} metric={mk} setMetric={setMk}/><span className="mut">Sorted by Test {mark(mk)} · Selected using validation only</span></div><Load s={s}>{rawRows=>{
    const rows=[...rawRows].filter(r=>!isHidden(task,r.model)&&!String(r.model||'').toLowerCase().includes('benchmark')).sort((a,b)=>cmpMetric(a['test_'+mk]??a['val_'+mk],b['test_'+mk]??b['val_'+mk],mk))
    const d=rows.map(r=>({name:pretty(r.model)+(selectedFlag(r.selected)||r.model===selection?.model?' ★':''),Validation:r['val_'+mk],Test:r['test_'+mk]}))
    return <><ResponsiveContainer width="100%" height={Math.max(280,45*d.length)}><BarChart data={d} layout="vertical"><CartesianGrid strokeDasharray="3 3" horizontal={false}/><XAxis type="number"/><YAxis dataKey="name" type="category" width={210} tick={{fontSize:11}}/><Tooltip formatter={fmt}/><Legend/><Bar dataKey="Validation" fill={C[1]} maxBarSize={20}/><Bar dataKey="Test" fill={C[0]} maxBarSize={20}/></BarChart></ResponsiveContainer><DataTable rows={rows} columns={['model','selected',...names(rows).filter(k=>/^(val|test)_/.test(k))]}/></>
  }}</Load></Card>
}
export function FinalResults(){
  const [task,setTask]=useState('classification'),sel=useGet('/selected'),files=useGet('/tables')
  return <><Chips v={task} set={setTask} items={[['classification','Cancellation risk'],['regression','Rate forecast']]}/><Load s={sel}>{selected=><Load s={files}>{ns=><FinalTask key={task} task={task} selection={selected[task]} names={ns}/>}</Load>}</Load></>
}
const scoreKeys=['mean_test_score','mean_cv_MAE','cv_MAE_mean','score','value','silhouette','davies_bouldin']
function trialScore(search){
  const keys=names(search.rows),key=scoreKeys.find(k=>keys.includes(k))||keys.find(k=>search.rows.some(r=>finite(r[k]))),neg=search.task==='regression'&&['mean_test_score','value'].includes(key)&&search.rows.some(r=>finite(r[key])&&r[key]<0),lower=search.task==='regression'||key==='davies_bouldin',label=search.task==='regression'?'CV MAE':search.task==='classification'?'CV ROC-AUC':mark(key)
  return {key,neg,lower,label,values:search.rows.map((r,i)=>({...r,_index:i+1,_trial:r.trial??r.number??i+1,_score:finite(r[key])?(neg?-r[key]:r[key]):null})).filter(r=>finite(r._score))}
}
function TrialView({search}){
  const {label,lower,values,key}=trialScore(search),[picked,setPicked]=useState(null),[order,setOrder]=useState('stored')
  const best=values.reduce((b,r)=>!b||(lower?r._score<b._score:r._score>b._score)?r:b,null),d=order==='rank'?[...values].sort((a,b)=>lower?a._score-b._score:b._score-a._score):values,chosen=d.find(r=>r._index===picked)||best
  const params=chosen?Object.entries(chosen).filter(([k])=>k==='params'||k.startsWith('param_')||k.startsWith('params_')||(!['selected','rank','state','model','algorithm','trial','number','value','score'].includes(k)&&!k.startsWith('_')&&!/score|mean|std|cv_|time|seconds|silhouette|davies|calinski|inertia|rows|rank|share/.test(k))):[]
  return <><div className="grid g4"><div className="mini"><span>Saved trials</span><b>{search.rows.length}</b></div><div className="mini"><span>Scored trials</span><b>{values.length}</b></div><div className="mini"><span>Best observed {label}</span><b>{display(best?._score)}</b></div><div className="mini"><span>Objective</span><b>{lower?'Minimize':'Maximize'}</b></div></div><Card t="Search landscape"><div className="bar"><Chips v={order} set={setOrder} items={[['stored','Saved order'],['rank','Best first']]}/><span className="mut">Click any bar to inspect its parameters.</span></div><ResponsiveContainer width="100%" height={310}><BarChart data={d}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="_trial" tick={{fontSize:10}}/><YAxis tick={{fontSize:12}}/><Tooltip formatter={fmt} labelFormatter={v=>'Trial '+v}/>{best&&<ReferenceLine y={best._score} stroke={C[1]} strokeDasharray="5 4" label="Best observed"/>}<Bar name={label} dataKey="_score" maxBarSize={32} onClick={r=>setPicked(r._index)}>{d.map(r=><Cell key={r._index} fill={r._index===chosen?._index?C[1]:C[0]} cursor="pointer"/>)}</Bar>{d.length>35&&<Brush dataKey="_trial" height={24} stroke={C[0]}/>}</BarChart></ResponsiveContainer></Card>
  {chosen&&<Card t={'Trial '+chosen._trial+' · details'}><div className="bar"><span className="badge">{label}: {display(chosen._score)}</span>{chosen._index===best?._index&&<span className="badge goldbadge">Best observed score</span>}{selectedFlag(chosen.selected)&&<span className="badge">Marked selected</span>}</div><div className="param-grid">{params.map(([k,v])=><div key={k}><small>{k}</small><b>{display(v)}</b></div>)}</div></Card>}
  <Card t="All search results"><p className="cap">Source: {search.source}. Scores are search/CV results (not held-out test or full-training scores).</p><DataTable rows={search.rows}/></Card></>
}
export function SearchExplorer({task:initial,model,embedded=false}){
  const all=useGet('/results'),[task,setTask]=useState(initial||'classification'),[choice,setChoice]=useState('')
  return <Load s={all}>{data=>{const list=data.searches.filter(s=>s.task===task&&(!model||s.model===model)),key=s=>s.model+'|'+s.source,cur=list.find(s=>key(s)===choice)||list[0]
    return <>{!initial&&<Chips v={task} set={v=>{setTask(v);setChoice('')}} items={['classification','regression','clustering'].map(k=>[k,pretty(k)])}/>}<Card t="Hyperparameter search"><div className="bar"><select aria-label="Search experiment" value={cur?key(cur):''} onChange={e=>setChoice(e.target.value)}>{list.map(s=><option key={key(s)} value={key(s)}>{pretty(s.model)} · {short(s.source)}</option>)}</select></div>{!cur&&empty('No search results have been saved for this model.')}</Card>{cur&&<TrialView key={key(cur)} search={cur}/>}</>
  }}</Load>
}
export function TrainScores({task:initial,model}){
  const all=useGet('/results'),[task,setTask]=useState(initial||'classification'),[mk,setMk]=useState(metrics(initial||'classification')[0])
  return <Load s={all}>{data=>{const rows=data.models.filter(m=>m.task===task&&!isHidden(task,m.key)&&(!model||m.key===model)).flatMap(m=>m.train.filter(r=>!String(r.data?.model||'').toLowerCase().includes('benchmark')).map(r=>({...r.data,source:r.source}))).sort((a,b)=>cmpMetric(a['train_'+mk],b['train_'+mk],mk)),xgb=data.searches.find(s=>s.task==='regression'&&s.model==='xgboost_regressor'&&s.rows.some(r=>finite(r.mean_train_MAE)))
    return <>{!initial&&<Chips v={task} set={v=>{setTask(v);setMk(metrics(v)[0])}} items={[['classification','Classification'],['regression','Regression']]}/>}
      <Card t="Full training-set scores"><p className="cap">In-sample scores of saved fitted pipelines. These indicate fit, not generalization. Validation, cross-validation and test scores are kept separate.</p>{!rows.length?<>{empty('Full-training results have not been exported for these models. Run the following only after saving the fitted artifacts and adding the dataset. It does not unlock the test split.')}<code>python -m api.export_train_scores --task {task}</code></>:<><div className="bar"><MetricPicker task={task} metric={mk} setMetric={setMk}/><span className="mut">Sorted by Train {mark(mk)}</span></div><ResponsiveContainer width="100%" height={Math.max(270,rows.length*38)}><BarChart data={rows.map(r=>({...r,name:pretty(r.model)}))} layout="vertical"><CartesianGrid strokeDasharray="3 3"/><XAxis type="number"/><YAxis type="category" width={210} dataKey="name" tick={{fontSize:11}}/><Tooltip formatter={fmt}/><Bar dataKey={'train_'+mk} name={'Train '+mark(mk)} fill={C[0]} maxBarSize={25}/></BarChart></ResponsiveContainer><DataTable rows={rows}/></>}</Card>
      {task==='regression'&&(!model||model==='xgboost_regressor')&&xgb&&<Card t="XGBoost · mean fold-training MAE"><p className="cap">Available from the saved tuning trials. These are average training-fold scores, not full-training-set metrics.</p><ResponsiveContainer width="100%" height={260}><BarChart data={xgb.rows.map(r=>({...r,label:'Depth '+r.max_depth+' / '+r.n_estimators+' trees'}))}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="label" tick={{fontSize:11}}/><YAxis/><Tooltip formatter={fmt}/><Legend/><Bar dataKey="mean_train_MAE" name="Mean fold train MAE" fill={C[0]}/><Bar dataKey="mean_cv_MAE" name="Mean CV MAE" fill={C[1]}/></BarChart></ResponsiveContainer></Card>}</>
  }}</Load>
}
function BestMetadata({m}){
  return m.best.map(r=><Card key={r.source} t={'Search summary · '+short(r.source)}><div className="param-grid">{Object.entries(r.data).filter(([k,v])=>finite(v)||typeof v==='string').map(([k,v])=><div key={k}><small>{pretty(k)}</small><b>{display(v)}</b></div>)}</div>{r.data.best_params||r.data.chosen_params?<><h4>Best parameters</h4><div className="param-grid">{Object.entries(r.data.best_params||r.data.chosen_params).map(([k,v])=><div key={k}><small>{k}</small><b>{display(v)}</b></div>)}</div></>:null}</Card>)
}
function Variant({m,variant}){
  const [idx,setIdx]=useState(0),items=m[variant],r=items[Math.min(idx,items.length-1)]
  const trainRow=pickVariantRow(m.train?.filter(x=>x.variant===variant),variant)?.data
  const testRow=pickVariantRow(m.test?.filter(x=>x.variant===variant),variant)?.data
  const merged=r||trainRow||testRow?{...(r?.data||{}),...(trainRow||{}),...(testRow||{})}:null
  return <Card t={pretty(variant)+' results'}>{!merged?empty('No saved evaluation row for this variant. Search-only results can be viewed under Hyperparameters.'):<>{items.length>0&&<div className="bar"><select aria-label={variant+' result source'} value={idx} onChange={e=>setIdx(+e.target.value)}>{items.map((x,i)=><option key={i} value={i}>{sourceText(x)}</option>)}</select></div>}<div className="metric-list">{Object.entries(merged).filter(([k,v])=>finite(v)&&(/^(val_|cv_|mean_cv_|train_|test_)/.test(k)||['silhouette','davies_bouldin','calinski_harabasz','fit_time_s'].includes(k))).map(([k,v])=><div key={k}><span>{k}</span><b>{fmt(v)}</b></div>)}</div><details><summary>Full saved result</summary><DataTable rows={[merged]}/></details></>}</Card>
}
export function ModelCatalog({task,go}){
  const results=useGet('/results'),sel=useGet('/selected'),[q,setQ]=useState(''),[filter,setFilter]=useState('all'),[mk,setMk]=useState(metrics(task)[0])
  return <Load s={results}>{d=>{
    const scoreForSort=m=>bestOf([value(m.baseline[0],task,mk),value(m.tuned[0],task,mk),testValue(m,'baseline',mk),testValue(m,'tuned',mk)],mk)
    const list=d.models.filter(m=>m.task===task&&!isHidden(task,m.key)&&pretty(m.key).toLowerCase().includes(q.toLowerCase())&&(filter==='all'||filter==='tuned'&&(m.tuned.length||m.best.length||d.searches.some(s=>s.model===m.key&&s.task===task))||filter==='artifact'&&m.artifacts.length)).sort((a,b)=>cmpMetric(scoreForSort(a),scoreForSort(b),mk))
    const rankColor=i=>i===0?'#b78628':i===1?'#64748b':i===2?'#9a5b32':'#475569'
    const rankBg=i=>i===0?'#fef3c7':i===1?'#f1f5f9':i===2?'#ffedd5':'#f8fafc'
    return <><div className="bar filters"><input aria-label="Search models" placeholder="Search models…" value={q} onChange={e=>setQ(e.target.value)}/><MetricPicker task={task} metric={mk} setMetric={setMk}/><Chips v={filter} set={setFilter} items={[['all','All models'],['tuned','Tuned / searched'],['artifact','Predict-ready']]}/></div>
      <Card t={`Leaderboard · sorted by ${mark(mk)} (${low(mk)?'lowest first':'highest first'})`}>
        {!list.length?empty('No models match your filters.'):<div className="scroll"><table>
          <thead><tr>
            <th style={{width:58}}>Rank</th>
            <th>Model</th>
            <th>Baseline {mark(mk)}</th>
            <th>Tuned {mark(mk)}</th>
            {task!=='clustering'&&<><th>Train {mark(mk)}</th><th>Val {mark(mk)}</th><th>Test {mark(mk)}</th></>}
            <th>Info</th>
            <th style={{width:80}}></th>
          </tr></thead>
          <tbody>{list.map((m,idx)=>{
            const search=d.searches.filter(s=>s.task===task&&s.model===m.key),chosen=m.artifacts.some(a=>a.id===sel.d?.[task]?.model)||canonical(sel.d?.[task]?.model,task)===m.key,b=value(m.baseline[0],task,mk),t=value(m.tuned[0],task,mk),trBest=bestOf([trainValue(m,'baseline',mk),trainValue(m,'tuned',mk)],mk),valBest=bestOf([b,t],mk),teBest=bestOf([testValue(m,'baseline',mk),testValue(m,'tuned',mk)],mk)
            return <tr key={m.key} onClick={()=>go(task,null,m.key)} style={{cursor:'pointer'}}>
              <td><span style={{display:'inline-block',minWidth:30,textAlign:'center',padding:'3px 8px',borderRadius:999,fontWeight:700,fontSize:12,background:rankBg(idx),color:rankColor(idx)}}>#{idx+1}</span></td>
              <td><b>{pretty(m.key)}</b> {chosen&&<span className="badge goldbadge" style={{marginLeft:6}}>Selected</span>}</td>
              <td className="number-cell">{display(b)}</td>
              <td className="number-cell">{display(t)}</td>
              {task!=='clustering'&&<><td className="number-cell">{display(trBest)}</td><td className="number-cell"><b>{display(valBest)}</b></td><td className="number-cell">{display(teBest)}</td></>}
              <td><small className="mut">{search.length?search.reduce((n,s)=>n+s.rows.length,0)+' trials':m.best.length?'Search summary':'Saved'} · {m.artifacts.length?'Artifact ready':'Report only'}</small></td>
              <td><button className="btn ghost sm" onClick={e=>{e.stopPropagation();go(task,null,m.key)}}>View ↗</button></td>
            </tr>
          })}</tbody>
        </table></div>}
      </Card>
      {task!=='clustering'&&<div className="grid"><button className="tile" onClick={()=>go('arena',task==='classification'?'cls':'reg')}><b>Compare baseline and tuned scores</b><span>Open the model arena →</span></button><button className="tile" onClick={()=>go('final')}><b>Held-out final evaluation</b><span>See the selected model and test results →</span></button></div>}</>
  }}</Load>
}
export function ModelDetail({task,id,go}){
  const all=useGet('/results'),files=useGet('/tables'),[tab,setTab]=useState('overview')
  return <Load s={all}>{d=>{const m=d.models.find(m=>m.task===task&&m.key===id)
    if(!m)return empty('Model not found in saved output catalog.')
    const matrixFiles=(files.d||[]).filter(n=>{const f=short(n).replace('.csv','');return f==='confusion_matrix_val_'+id||f==='confusion_matrix_val_'+id+'_tuned'})
    return <><button className="link" onClick={()=>go(task)}>← All {task} models</button><h2>{pretty(m.key)}</h2><p className="sub">Saved experiments · {m.artifacts.length?'Prediction artifact available':'Reports available independently of model artifacts'}</p><Chips cls="tabs" v={tab} set={setTab} items={[['overview','Model results'],...(m.artifacts.length?[['visual','Visual architecture']]:[]),['search','Hyperparameters'],...(task!=='clustering'?[['train','Train scores']]:[]),...(matrixFiles.length?[['matrix','Validation matrix']]:[]),...(m.artifacts.length?[['pipeline','Data handling'],['try','Try model']]:[])]}/>
      {tab==='overview'&&<><div className="grid"><Variant m={m} variant="baseline"/><Variant m={m} variant="tuned"/></div><BestMetadata m={m}/>{m.artifacts.length>0&&<ModelVisualizer models={m.artifacts}/>}</>}{tab==='visual'&&<ModelVisualizer models={m.artifacts}/>}{tab==='search'&&<SearchExplorer task={task} model={id}/>} {tab==='train'&&<TrainScores task={task} model={id}/>} {tab==='matrix'&&<div className="grid">{matrixFiles.map(f=><Confusion key={f} file={f} title={f.includes('_tuned')?'Tuned · validation':'Baseline · validation'}/>)}</div>}{tab==='pipeline'&&<Pipeline models={m.artifacts}/>} {tab==='try'&&<Try models={m.artifacts}/>}</>
  }}</Load>
}

function Pipeline({models}){
  const [id,setId]=useState(models[0].id),s=useGet('/models/'+id+'/insight')
  return <><Card t="Fitted pipeline"><label className="inline-field">Artifact <select value={id} onChange={e=>setId(e.target.value)}>{models.map(m=><option key={m.id}>{m.id}</option>)}</select></label><Load s={s}>{x=><><div className="flow">{x.steps.map((st,i)=><span key={i} className="step">{st.name}</span>)}</div><DataTable rows={x.steps.map(st=>({Step:st.name,Type:st.type,Columns:st.cols.join(', ')||'All',Parameters:JSON.stringify(st.params)}))}/><h4>{x.estimator} parameters</h4><div className="param-grid">{Object.entries(x.params).map(([k,v])=><div key={k}><small>{k}</small><b>{display(v)}</b></div>)}</div>{x.importances?.length>0&&<><h4>Feature importance</h4><ResponsiveContainer width="100%" height={Math.max(260,x.importances.length*23)}><BarChart data={x.importances} layout="vertical"><CartesianGrid strokeDasharray="3 3"/><XAxis type="number"/><YAxis type="category" dataKey="feature" width={160} tick={{fontSize:11}}/><Tooltip formatter={fmt}/><Bar dataKey="value" fill={C[0]}/></BarChart></ResponsiveContainer></>}</>}</Load></Card></>
}