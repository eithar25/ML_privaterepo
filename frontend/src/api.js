import {useEffect,useState} from 'react'
const j=(u,o)=>fetch(u,o).then(async r=>{const d=await r.json().catch(()=>({}));if(!r.ok)throw d.detail||r.statusText;return d})
// Models hidden from the whole front end (HistGradientBoosting).
const HIDE=/hist[_\s-]*(grad|gb)|hgb/i
const hidden=r=>typeof r==='string'?HIDE.test(r):!!r&&typeof r==='object'&&!Array.isArray(r)&&['model','key','id','name','algorithm'].some(k=>typeof r[k]==='string'&&HIDE.test(r[k]))
const strip=d=>Array.isArray(d)?d.filter(r=>!hidden(r)).map(strip):d&&typeof d==='object'?Object.fromEntries(Object.entries(d).map(([k,v])=>[k,strip(v)])):d
export const api={get:u=>j('/api'+u).then(strip),post:(u,b)=>j('/api'+u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}),form:(u,fd)=>j('/api'+u,{method:'POST',body:fd})}
export const useGet=u=>{const[s,set]=useState({d:null,e:null});useEffect(()=>{let live=true;set({d:null,e:null});api.get(u).then(d=>live&&set({d,e:null}),e=>live&&set({d:null,e:String(e)}));return()=>{live=false}},[u]);return s}