import {useEffect,useState} from 'react'
const j=(u,o)=>fetch(u,o).then(async r=>{const d=await r.json().catch(()=>({}));if(!r.ok)throw d.detail||r.statusText;return d})
export const api={get:u=>j('/api'+u),post:(u,b)=>j('/api'+u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}),form:(u,fd)=>j('/api'+u,{method:'POST',body:fd})}
export const useGet=u=>{const[s,set]=useState({d:null,e:null});useEffect(()=>{let live=true;set({d:null,e:null});api.get(u).then(d=>live&&set({d,e:null}),e=>live&&set({d:null,e:String(e)}));return()=>{live=false}},[u]);return s}
