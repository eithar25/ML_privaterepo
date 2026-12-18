import {useState} from 'react'
import {BarChart,Bar,LineChart,Line,ScatterChart,Scatter,XAxis,YAxis,Tooltip,Legend,ResponsiveContainer,CartesianGrid,Brush} from 'recharts'
import {useGet} from './api'
import {Card,Chips,Load,C,fmt,Tables} from './ui'
import {DataTable,pretty} from './Results'
const D='data_analysis/',L='leakage/',M='models/clustering/',R='dimensionality_reduction/',S='seasonal_analysis/'
const link=(table,metrics,kind='bar',label,related=false)=>({table,metrics,kind,label,related})
// The sources below are actual published numeric tables, not values read off PNG pixels.
// For source figures that need individual point coordinates, related summary charts are clearly labelled.
const MAP={
 fig01_missing_cardinality:[link(D+'missing_values.csv',['missing_pct']),link(D+'cardinality.csv',['n_unique'])],
 fig02_numeric_distributions:[link(D+'summary_numeric.csv',['min','25%','50%','75%','max'],'bar',null,true)],
 fig03_skew_log_transform:[link(D+'skew_outliers.csv',['skew_raw','skew_after_log1p'])],
 fig04_outliers:[link(D+'skew_outliers.csv',['pct_outside_1.5IQR'])],
 fig05_categorical_distributions:[link(D+'summary_categorical.csv',['top_share'],'bar',null,true)],
 fig06_cancellation_by_category:[link(D+'cramers_v_with_target.csv',['cramers_v_with_IsCanceled'],'bar',null,true)],
 fig07_adr_analysis:[link(D+'monthly_trend.csv',['mean_ADR'],'line','ArrivalDate'),link(D+'adr_summary.csv',['train','val'])],
 fig08_correlation:[link(D+'correlated_pairs.csv',['spearman'],'bar','a',true)],
 fig09_time_split:[link(D+'split_summary.csv',['rows'])],
 fig10_leakage_evidence:[link(L+'shared/leakage_single_feature_scan_classification.csv',['single_feature_AUC'],'bar','feature'),link(L+'shared/leakage_single_feature_scan_regression.csv',['single_feature_R2'],'bar','feature')],
 fig11_previous_cancellations:[link(L+'shared/previous_cancellations_contamination_by_year.csv',['cancel_rate'],'bar','ArrivalDateYear')],
 fig12_duplicates_profile:[link(D+'duplicates_profile.csv',['duplicate copy','unique booking']),link(D+'duplicates_market_segment_mix.csv',['duplicate copy','unique booking'],'bar','MarketSegment')],
 fig13_cramers_v:[link(D+'cramers_v.csv',[],'heatmap')],
 fig14_dependence_with_targets:[link(D+'mutual_information.csv',['MI_IsCanceled','MI_ADR'],'bar')],
 fig15_temporal_trends:[link(D+'monthly_trend.csv',['mean_ADR'],'line','ArrivalDate'),link(D+'monthly_trend.csv',['bookings'],'line','ArrivalDate'),link(D+'monthly_trend.csv',['cancel_rate'],'line','ArrivalDate')],
 fig16_pca_preview:[link(D+'pca_explained_variance.csv',['cumulative','explained_variance_ratio'],'line')],
 fig17_adr_outliers_by_segment:[link(D+'adr_outliers_by_segment.csv',['median','Q1','Q3'],'bar','MarketSegment'),link(D+'adr_outliers_by_segment.csv',['pct_above_1p5'],'bar','MarketSegment')],
 fig18_drift_train_vs_val:[link(D+'drift_train_vs_val.csv',['psi_seasonal','psi_all_train'],'bar','feature')],
 pca_variance_and_k_classification:[link(R+'pca_variance_classification.csv',['cumulative','explained_variance_ratio'],'line'),link(R+'pca_k_selection_classification.csv',['cv_score','val_score'],'line','n_components')],
 pca_2d_by_class_classification:[link(R+'pca_variance_classification.csv',['cumulative','explained_variance_ratio'],'line',null,true)],
 lda_projection_classification:[link(R+'lda_summary_classification.csv',['val_auc_of_lda_axis','explained_variance_ratio'],'bar','n_components',true)],
 evidence_structural_checks:[link(L+'shared/leakage_audit_checks.csv',[],'table')],
 evidence_provenance_map:[link(L+'shared/investigation_lifecycle.csv',[],'table')],
 evidence_decision_matrix:[link(L+'shared/evidence_verdict_summary.csv',[],'table')],
 evidence_verdict_matrix:[link(L+'shared/evidence_verdict_summary.csv',[],'table')],
 investigation_booking_age:[link(L+'shared/investigation_booking_age.csv',['share_positive'],'line','life_band')],
 investigation_outcome_proxies:[link(L+'shared/investigation_outcome_proxies.csv',['cancel_rate'],'bar','value')],
 investigation_proxy_stability:[link(L+'shared/investigation_proxy_stability.csv',['cancel_rate'],'line','half_year')],
 investigation_adr_proxies:[link(L+'shared/investigation_adr_proxies.csv',['mean','median','p25','p75'],'bar','value')],
 evidence_cluster_no_target:[link(L+'clustering/evidence_features_clustering.csv',['silhouette_reference','silhouette_with_column'],'bar','column')],
 evidence_cluster_sensitivity:[link(L+'clustering/investigation_cluster_sensitivity.csv',['silhouette','adjusted_rand_vs_reference'],'bar','run')],
 investigation_cluster_sensitivity:[link(L+'clustering/investigation_cluster_sensitivity.csv',['silhouette','adjusted_rand_vs_reference'],'bar','run')],
 cluster_k_selection:[link(M+'kmeans_k_sweep.csv',['silhouette'],'line','k'),link(M+'kmeans_k_sweep.csv',['inertia'],'line','k')],
 agglomerative_k_selection:[link(M+'agglomerative_tuning_trials.csv',['silhouette','davies_bouldin'],'line','k')],
 agglomerative_dendrogram:[link(M+'agglomerative_tuning_trials.csv',['silhouette','davies_bouldin'],'line','k',true)],
 agglomerative_pca_baseline:[link(M+'agglomerative_cluster_sizes.csv',['n_bookings'],'bar','cluster',true)],
 agglomerative_pca_tuned:[link(M+'agglomerative_cluster_sizes.csv',['n_bookings'],'bar','cluster',true)],
 cluster_pca_baseline:[link(M+'kmeans_baseline_cluster_profile.csv',['size'],'bar','cluster',true)],
 cluster_pca_tuned:[link(M+'kmeans_tuned_cluster_profile.csv',['size'],'bar','cluster',true)],
 gmm_clusters_pca:[link(M+'gmm_cluster_profiles.csv',['bookings'],'bar','cluster',true)],
 gmm_tuned_clusters_pca:[link(M+'gmm_tuned_cluster_profiles.csv',['bookings'],'bar','cluster',true)],
 birch_cluster_sizes:[link(M+'birch_cluster_sizes.csv',['NumberOfBookings'],'bar','Cluster')],
 kmeans_tuned_cluster_sizes:[link(M+'kmeans_tuned_cluster_sizes.csv',['NumberOfBookings'],'bar','cluster')],
 cluster_tuning_search:[link(M+'kmeans_tuning_trials.csv',['silhouette','davies_bouldin'],'bar','n_clusters')],
 fig19_validation_by_month:[link(S+'validation_by_month_classification.csv',['AUC'],'line','period'),link(S+'validation_by_month_regression.csv',['MAE'],'line','period')]
}
for(const task of ['classification','regression']){
 const p=L+task+'/',metric=task==='classification'?'AUC':'R2',m=task==='classification'?'roc_auc':'r2'
 MAP['evidence_scan_'+task]=[link(p+'evidence_features_'+task+'.csv',['single_feature_'+metric],'bar','column')]
 MAP['evidence_ablation_'+task]=[link(p+'evidence_features_'+task+'.csv',['delta_'+metric+'_when_added'],'bar','column')]
 MAP['evidence_association_'+task]=MAP['evidence_scan_'+task]
 MAP['evidence_leak_cost_'+task]=[link(p+'audit_leak_cost_'+task+'.csv',['gain_vs_reference_'+metric],'bar','setting')]
 MAP['evidence_rf_rank_drop_refit_'+task]=[link(p+'investigation_rf_scores_'+task+'.csv',[m],'line','run'),link(p+'investigation_rf_ranks_'+task+'.csv',['impurity_share'],'bar','feature')]
 MAP['investigation_rf_peeling_'+task]=MAP['evidence_rf_rank_drop_refit_'+task]
}
const stem=f=>f.split('/').pop().replace(/\.[^.]+$/,'')
const readable=f=>pretty(stem(f).replace(/^fig\d+_/,''))
const isNum=(r,k)=>r.some(q=>typeof q[k]==='number')&&r.every(q=>q[k]==null||typeof q[k]==='number')
function Heat({rows,keys,label}){
  return <div className="scroll"><table className="heat-table"><thead><tr><th>{label}</th>{keys.map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}><th>{r[label]}</th>{keys.map(k=><td key={k} title={r[label]+' / '+k+': '+fmt(r[k])} style={{backgroundColor:'rgba(36,107,88,'+Math.min(.85,Math.abs(Number(r[k])||0)*.85)+')',color:Math.abs(r[k])>.7?'white':'inherit'}}>{fmt(r[k])}</td>)}</tr>)}</tbody></table></div>
}
function NumericView({spec}){
  const s=useGet('/tables/'+spec.table),[x,setX]=useState(''),[y,setY]=useState(null),[kind,setKind]=useState(spec.kind),[group,setGroup]=useState(''),[groupValue,setGroupValue]=useState('all')
  return <Load s={s}>{rows=>{
    if(!rows.length)return <p className="empty">The saved source table is empty.</p>
    const keys=Object.keys(rows[0]),num=keys.filter(k=>isNum(rows,k)),lab=x||spec.label||keys.find(k=>!num.includes(k))||keys[0],ys=y||spec.metrics.filter(k=>num.includes(k)),metrics=ys.length?ys:(num.filter(k=>k!==lab).slice(0,1)),cats=keys.filter(k=>!num.includes(k)&&k!==lab&&new Set(rows.map(r=>r[k])).size<=30),filtered=group&&groupValue!=='all'?rows.filter(r=>String(r[group])===groupValue):rows,Ch=kind==='line'?LineChart:BarChart
    return <><p className="cap">Source: {spec.table}{spec.related?' · Related saved statistics; original point-level coordinates not available in this snapshot.':''}</p>{kind==='table'?<DataTable rows={rows}/>:kind==='heatmap'?<Heat rows={rows} keys={num} label={lab}/>:<><div className="bar"><Chips v={kind} set={setKind} items={[['bar','Bars'],['line','Lines']]}/><label className="inline-field">Category <select value={lab} onChange={e=>setX(e.target.value)}>{keys.map(k=><option key={k}>{k}</option>)}</select></label>{cats.length>0&&<label className="inline-field">Group <select value={group} onChange={e=>{setGroup(e.target.value);setGroupValue('all')}}><option value="">None</option>{cats.map(k=><option key={k}>{k}</option>)}</select></label>}{group&&<select aria-label="Group value" value={groupValue} onChange={e=>setGroupValue(e.target.value)}><option value="all">All values</option>{[...new Set(rows.map(r=>String(r[group])))].map(k=><option key={k}>{k}</option>)}</select>}</div><div className="chips">{num.filter(k=>k!==lab).map(k=><button key={k} className={metrics.includes(k)?'on':''} onClick={()=>setY(metrics.includes(k)?metrics.filter(v=>v!==k):[...metrics,k])}>{k}</button>)}</div>
    <ResponsiveContainer width="100%" height={350}><Ch data={filtered} margin={{bottom:25}}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey={lab} tick={{fontSize:10}} angle={-20} height={65} textAnchor="end"/><YAxis tick={{fontSize:11}}/><Tooltip formatter={fmt}/><Legend/>{metrics.map((k,i)=>kind==='line'?<Line key={k} dataKey={k} stroke={C[i%6]} strokeWidth={2.5} dot={filtered.length<35}/>:<Bar key={k} dataKey={k} fill={C[i%6]} radius={[4,4,0,0]} maxBarSize={35}/>)}{filtered.length>20&&<Brush dataKey={lab} height={22} stroke={C[0]}/>}</Ch></ResponsiveContainer><details><summary>Inspect and export source rows</summary><DataTable rows={filtered}/></details></>}</>
  }}</Load>
}
function ExportedPanel({panel}){
  const [mode,setMode]=useState('chart')
  const series=panel.series||[],lines=series.filter(s=>s.kind==='line'),points=series.filter(s=>s.kind==='scatter'),bars=series.filter(s=>s.kind==='bar'),matrix=panel.matrix,all=series.flatMap(s=>(s.points||[]).map(p=>({series:s.label,x:p.x,y:p.y})))
  return <Card t={panel.title||'Plot data'}><div className="bar"><Chips v={mode} set={setMode} items={[['chart','Chart'],['data','Data']]}/></div>{mode==='data'?<DataTable rows={all}/>:matrix?<Heat rows={matrix.values.map((r,i)=>Object.fromEntries([['row',matrix.ylabels?.[i]??i],...r.map((v,j)=>[matrix.xlabels?.[j]??String(j),v])]))} keys={matrix.values[0].map((_,j)=>matrix.xlabels?.[j]??String(j))} label="row"/>:bars.length&&!lines.length&&!points.length?<ResponsiveContainer width="100%" height={320}><BarChart data={bars.flatMap(s=>s.points.map(p=>({...p,series:s.label})))}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="x"/><YAxis/><Tooltip formatter={fmt}/><Bar dataKey="y" fill={C[0]}/></BarChart></ResponsiveContainer>:series.length?<ResponsiveContainer width="100%" height={340}><ScatterChart><CartesianGrid strokeDasharray="3 3"/><XAxis type="number" dataKey="x" name={panel.xlabel||'X'} tick={{fontSize:11}}/><YAxis type="number" dataKey="y" name={panel.ylabel||'Y'} tick={{fontSize:11}}/><Tooltip formatter={fmt}/><Legend/>{series.map((s,i)=><Scatter key={i} name={s.label||'Series '+(i+1)} data={s.points.filter(p=>typeof p.x==='number'&&typeof p.y==='number')} fill={C[i%C.length]} line={s.kind==='line'} shape={s.kind==='line'?()=>null:'circle'}/>)}</ScatterChart></ResponsiveContainer>:<p className="empty">No numerical artists were exported for this panel.</p>}</Card>
}
export function InteractiveFigure({f,title,note}){
  const exported=useGet('/plots/'+f),specs=MAP[stem(f)], [index,setIndex]=useState(0)
  const data=exported.d?.panels?.filter(p=>p.series?.length||p.matrix)
  return <Card t={title||readable(f)}>{note&&<p className="cap">{note}</p>}{data?.length?<><p className="cap">Numeric data exported from the original plotting code.</p>{data.map((p,i)=><ExportedPanel key={i} panel={p}/>)}</>:specs?<>{specs.length>1&&<label className="inline-field">View <select value={index} onChange={e=>setIndex(+e.target.value)}>{specs.map((s,i)=><option key={i} value={i}>{pretty(stem(s.table))}</option>)}</select></label>}<NumericView key={index} spec={specs[index]||specs[0]}/></>:<p className="empty">No machine-readable source is available for this figure yet. Re-run the original command to export the interactive data.</p>}<details className="original"><summary>Original report figure</summary><a href={'/figures/'+f} target="_blank" rel="noreferrer">Open archived PNG</a></details></Card>
}
export function FigureGallery(){
  const f=useGet('/figures'),[tab,setTab]=useState('figures'),[group,setGroup]=useState('all'),[q,setQ]=useState(''),[name,setName]=useState('')
  return <><Chips v={tab} set={setTab} items={[['figures','Visual outputs'],['tables','All saved tables']]}/>{tab==='tables'?<Tables match={()=>true}/>:<Load s={f}>{list=>{const groups=[...new Set(list.map(x=>x.name.split('/')[0]))],filtered=list.filter(x=>(group==='all'||x.name.startsWith(group+'/'))&&readable(x.name).toLowerCase().includes(q.toLowerCase())),cur=filtered.find(x=>x.name===name)||filtered[0]
    return <><div className="bar filters"><label className="inline-field">Category <select value={group} onChange={e=>{setGroup(e.target.value);setName('')}}><option value="all">All outputs</option>{groups.map(g=><option key={g} value={g}>{pretty(g)}</option>)}</select></label><input aria-label="Find figure" value={q} placeholder="Find a figure…" onChange={e=>setQ(e.target.value)}/><span className="mut">{filtered.length} figures</span></div><div className="gallery-layout"><div className="card gallery-list">{filtered.map(x=><button className={cur?.name===x.name?'active':''} key={x.name} onClick={()=>setName(x.name)}>{readable(x.name)}<small>{x.name.split('/').slice(0,-1).join(' / ')}</small></button>)}</div><div>{cur?<InteractiveFigure key={cur.name} f={cur.name}/>:<p className="empty">No matching figure.</p>}</div></div></>
  }}</Load>}</>
}
