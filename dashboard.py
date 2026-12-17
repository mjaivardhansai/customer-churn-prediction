"""Render the self-contained interactive HTML dashboard (no CDN, offline).

The clean customer rows (with model-predicted churn probability and risk
segment) are embedded as compact JSON; all KPIs and SVG charts are
recomputed in the browser when filters change.
"""
from __future__ import annotations

import json

# Compact column order for the embedded row arrays.
COLUMNS = ["tenure_months", "contract_type", "monthly_charges",
           "internet_service", "payment_method", "tech_support",
           "support_tickets_6m", "churn", "churn_probability", "risk_segment"]


def render_dashboard(rows: list[dict], summary: dict) -> str:
    data = [[r[c] for c in COLUMNS] for r in rows]
    payload = json.dumps({"columns": COLUMNS, "rows": data},
                         separators=(",", ":"))
    auc = summary["models"]["logistic_regression"]["roc_auc"]
    return _TEMPLATE.replace("__DATA__", payload).replace("__AUC__", f"{auc:.3f}")


_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Churn Prediction &amp; Retention Analytics — Dashboard (Synthetic Data)</title>
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f4f6f9;color:#1c2733}
 header{background:linear-gradient(120deg,#12355b,#1d6f8e);color:#fff;padding:26px 32px}
 header h1{margin:0 0 6px;font-size:26px} header p{margin:0;opacity:.88;max-width:900px}
 .warn{background:#fff3cd;border-bottom:1px solid #e6cf7a;padding:10px 32px;font-size:14px}
 main{padding:22px 32px 40px;max-width:1200px;margin:auto}
 .filters{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:18px}
 label{font-size:13px;font-weight:600;display:flex;flex-direction:column;gap:5px}
 select{padding:8px 10px;border:1px solid #b9c4cf;border-radius:8px;background:#fff;min-width:170px}
 .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:20px}
 .kpi{background:#fff;border-radius:12px;padding:16px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
 .kpi b{font-size:26px;display:block}.kpi span{font-size:13px;color:#5b6b7a}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}
 .card{background:#fff;border-radius:12px;padding:18px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
 .card h2{font-size:16px;margin:0 0 12px}
 footer{color:#5b6b7a;font-size:13px;padding:0 32px 28px;max-width:1200px;margin:auto}
</style></head><body>
<header><h1>Customer Churn Prediction &amp; Retention Analytics</h1>
<p>Interactive dashboard over the cleaned synthetic customer base. Logistic-regression
churn probabilities (test ROC-AUC __AUC__) drive the risk segments and revenue-at-risk KPIs.
Change any filter — every KPI and chart recomputes instantly in your browser.</p></header>
<div class="warn"><strong>⚠ Synthetic data:</strong> all customers and figures are simulated
for portfolio demonstration. No real customer or company data is shown.</div>
<main>
 <div class="filters">
  <label>Contract type<select id="f-contract"><option value="">All contracts</option></select></label>
  <label>Internet service<select id="f-internet"><option value="">All services</option></select></label>
  <label>Payment method<select id="f-payment"><option value="">All payment methods</option></select></label>
  <label>Risk segment<select id="f-segment"><option value="">All segments</option>
   <option>Low</option><option>Medium</option><option>High</option></select></label>
 </div>
 <section class="kpis" id="kpis"></section>
 <section class="grid">
  <div class="card"><h2>Churn rate by contract type</h2><div id="c-contract"></div></div>
  <div class="card"><h2>Churn rate by tenure band (months)</h2><div id="c-tenure"></div></div>
  <div class="card"><h2>Customers &amp; expected monthly revenue at risk by segment</h2><div id="c-segment"></div></div>
  <div class="card"><h2>Churn rate by payment method</h2><div id="c-payment"></div></div>
 </section>
</main>
<footer>Method: seeded synthetic data → cleaning/validation → one-hot + standardisation →
logistic regression (gradient descent, from scratch) vs Gaussian naive Bayes.
See REPORT.md for methodology, limitations and retention recommendations.</footer>
<script>
const DATA = __DATA__;
const idx = {}; DATA.columns.forEach((c,i)=>idx[c]=i);
const rows = DATA.rows;
function uniq(col){return [...new Set(rows.map(r=>r[idx[col]]))].sort();}
function fill(id,col){const s=document.getElementById(id);
 uniq(col).forEach(v=>{const o=document.createElement('option');o.textContent=v;s.appendChild(o);});}
fill('f-contract','contract_type'); fill('f-internet','internet_service'); fill('f-payment','payment_method');
function tenureBand(t){return t<=6?'0–6':t<=12?'7–12':t<=24?'13–24':t<=48?'25–48':'49+';}
function filtered(){
 const c=document.getElementById('f-contract').value, i=document.getElementById('f-internet').value,
       p=document.getElementById('f-payment').value, s=document.getElementById('f-segment').value;
 return rows.filter(r=>(!c||r[idx.contract_type]===c)&&(!i||r[idx.internet_service]===i)
   &&(!p||r[idx.payment_method]===p)&&(!s||r[idx.risk_segment]===s));
}
function bars(el, groups, fmt){
 const max=Math.max(...groups.map(g=>g.value),0.0001), W=460,H=34*groups.length+8;
 let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
 groups.forEach((g,i)=>{const y=6+i*34,w=Math.max(2,(W-210)*g.value/max);
  svg+=`<text x="0" y="${y+15}" font-size="12">${g.label}</text>`
     +`<rect x="150" y="${y}" width="${w}" height="19" rx="4" fill="${g.color||'#1d6f8e'}"></rect>`
     +`<text x="${156+w}" y="${y+15}" font-size="12">${fmt(g.value)} (n=${g.n})</text>`;});
 document.getElementById(el).innerHTML=svg+'</svg>';
}
function churnGroups(data,keyFn,order){
 const m={}; data.forEach(r=>{const k=keyFn(r); m[k]=m[k]||{n:0,churn:0};
  m[k].n++; m[k].churn+=r[idx.churn];});
 const keys=order?order.filter(k=>m[k]):Object.keys(m).sort();
 return keys.map(k=>({label:k,value:m[k].n?m[k].churn/m[k].n:0,n:m[k].n}));
}
const pct=v=>(100*v).toFixed(1)+'%';
function render(){
 const d=filtered(), n=d.length;
 const churn=n?d.reduce((a,r)=>a+r[idx.churn],0)/n:0;
 const avgMonthly=n?d.reduce((a,r)=>a+r[idx.monthly_charges],0)/n:0;
 const atRisk=d.reduce((a,r)=>a+r[idx.monthly_charges]*r[idx.churn_probability],0);
 const high=d.filter(r=>r[idx.risk_segment]==='High').length;
 const kpis=[[n.toLocaleString(),'customers (filtered)'],[pct(churn),'observed churn rate'],
  ['$'+avgMonthly.toFixed(2),'avg monthly charges'],[high.toLocaleString(),'high-risk customers'],
  ['$'+Math.round(atRisk).toLocaleString(),'expected monthly revenue at risk'],
  ['$'+Math.round(atRisk*12).toLocaleString(),'annualised revenue at risk']];
 document.getElementById('kpis').innerHTML=kpis.map(k=>
  `<div class="kpi"><b>${k[0]}</b><span>${k[1]}</span></div>`).join('');
 bars('c-contract',churnGroups(d,r=>r[idx.contract_type],
   ['Month-to-month','One year','Two year']),pct);
 bars('c-tenure',churnGroups(d,r=>tenureBand(r[idx.tenure_months]),
   ['0–6','7–12','13–24','25–48','49+']),pct);
 bars('c-payment',churnGroups(d,r=>r[idx.payment_method]),pct);
 const segColors={Low:'#2e9e6b',Medium:'#e0a100',High:'#c0392b'};
 const seg=['Low','Medium','High'].map(s=>{const g=d.filter(r=>r[idx.risk_segment]===s);
  return {label:s+' risk',n:g.length,color:segColors[s],
   value:g.reduce((a,r)=>a+r[idx.monthly_charges]*r[idx.churn_probability],0)};});
 bars('c-segment',seg,v=>'$'+Math.round(v).toLocaleString()+'/mo');
}
['f-contract','f-internet','f-payment','f-segment'].forEach(id=>
 document.getElementById(id).addEventListener('change',render));
render();
</script></body></html>
"""
