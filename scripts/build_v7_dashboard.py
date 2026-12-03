"""Generate a self-contained, interactive Node Zero historical dashboard."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from html import escape


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--title", default="Node Zero | Historical Replay")
    args = p.parse_args()

    root = Path(args.root)
    summary = json.loads(
        (root / "ensemble_top20/summary.json").read_text()
    )
    equity = read_csv(root / "ensemble_top20/equity_curves.csv")
    trades = read_csv(root / "ensemble_top20/daily_trades.csv")
    predictions = read_csv(root / "ensemble_rank.csv")

    assert equity and predictions and trades
    dates = [r["asof_date"] for r in equity]
    assert len(dates) == len(set(dates))

    ranks = defaultdict(list)
    for r in predictions:
        ranks[r["asof_date"]].append({
            "ticker": r["ticker"],
            "score": float(r["predicted_1d_log_return"]),
        })

    for day in ranks:
        ranks[day].sort(key=lambda x: x["score"], reverse=True)

    top_trades = {
        r["asof_date"]: r
        for r in trades
        if r["strategy"] == "Top20"
    }

    assert set(dates) == set(ranks) == set(top_trades)
    assert all(len(ranks[d]) >= 20 for d in dates)

    payload = {
        "title": args.title,
        "summary": summary["results"],
        "cost_bps": summary["transaction_cost_bps_one_way"],
        "equity": [
            {
                k: (v if k == "asof_date" else float(v))
                for k, v in row.items()
            }
            for row in equity
        ],
        "rankings": ranks,
        "trades": top_trades,
    }

    # Make the embedded JSON safe inside an HTML script element.
    data = json.dumps(payload, separators=(",", ":"))
    data = data.replace("<", "\\u003c").replace(">", "\\u003e")

    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Node Zero — Historical Replay v2</title>
<style>
:root{color-scheme:dark;font-family:system-ui,-apple-system,sans-serif}
*{box-sizing:border-box}
body{margin:0;background:#0a101c;color:#e5edf8}
header{background:#111c30;border-bottom:1px solid #283750;padding:24px 5%}
h1{margin:0;font-size:30px}
p{color:#a6b6d0;line-height:1.5}
main{max-width:1250px;margin:auto;padding:24px}
.panel{background:#131f32;border:1px solid #2b3b54;border-radius:14px;padding:20px;margin:18px 0}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.metric{background:#1a2940;padding:16px;border-radius:10px}
.metric strong{display:block;font-size:25px;margin-top:8px}
.small{font-size:13px;color:#9eafca}
.row{display:flex;justify-content:space-between;gap:16px;align-items:center;flex-wrap:wrap}
select,input{background:#24354f;color:white;border:1px solid #52647d;padding:8px;border-radius:7px}
input[type=range]{width:min(100%,520px)}
svg{width:100%;height:auto;display:block}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:10px;border-bottom:1px solid #34445e;text-align:left}
th{color:#b8c9e0}
.tablewrap{overflow-x:auto}
.warning{border-left:3px solid #e7ad4c;padding:12px 16px;background:#29261d;color:#f5dfa9}
#legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:#b8c9e0}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
footer{padding:24px 5%;font-size:12px;color:#8fa1bd}

/* Node Zero dashboard refinements */
body { min-width: 320px; }
header { padding: 30px max(24px, calc((100vw - 1320px)/2)); }
header h1 { font-size: clamp(25px, 3vw, 38px); letter-spacing: -1px; }
main {
  width: min(100% - 48px, 1320px);
  max-width: 1320px;
  margin: 0 auto;
  padding: 24px 0 48px;
}
.panel {
  padding: clamp(18px, 2.5vw, 30px);
  border-radius: 16px;
  margin: 20px 0;
  box-shadow: 0 8px 28px #00000020;
}
.panel h2 { margin-top: 0; font-size: 21px; }
.metrics { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.metric {
  min-width: 0;
  border: 1px solid #30425e;
  background: #1b2b42;
}
.metric strong { font-size: clamp(19px, 2.2vw, 29px); }
#daySlider { width: 100%; margin: 16px 0; cursor: pointer; }
select { min-height: 38px; cursor: pointer; }
#chart { max-height: 470px; }
#legend { margin-top: 15px; gap: 18px; }
.warning { border-radius: 8px; margin-bottom: 24px; }
.tablewrap { max-height: 680px; overflow: auto; }
th { position: sticky; top: 0; background: #17243a; }
tr:hover td { background: #20324c; }
footer { text-align: center; }
@media(max-width: 850px) {
  .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media(max-width: 500px) {
  main { width: calc(100% - 24px); }
  header { padding: 20px 16px; }
  .metrics { grid-template-columns: 1fr 1fr; }
  .metric { padding: 12px; }
  .metric strong { font-size: 20px; }
  .panel { padding: 16px; }
}

</style>
</head>
<body>
<header>
  <div class="small">DISTRIBUTED DEEP LEARNING / NODE ZERO</div>
  <h1 id="pageTitle">Node Zero — Historical Replay</h1>
  <p>Six-model multimodal Transformer ensemble • Historical portfolio simulation</p>
</header>
<main>
<div class="warning">
  <strong>Research demonstration — not live trading.</strong>
  This replay uses historical data, retrospectively selected stocks, and simulated
  next-open transactions. The rank scores are not calibrated return forecasts.
  The held-out 2023 strategy underperformed market benchmarks.
</div>

<section class="panel">
<h2>Historical strategy performance</h2>
<div class="metrics" id="metrics"></div>
<p class="small">Equity indexed by signal date. Each observation includes the
subsequently realized next-open to following-open trading cycle,
not a return already known on the signal date.</p>
<svg id="chart" viewBox="0 0 1000 390" role="img"
 aria-label="Historical simulated equity curves"></svg>
<div id="legend"></div>
</section>

<section class="panel">
<div class="row">
  <div>
    <h2>Historical replay</h2>
    <p class="small">Choose a signal date to inspect the model's simulated selection.</p>
  </div>
  <div>
    <label for="daySelect">Signal date</label>
    <select id="daySelect"></select>
  </div>
</div>
<input id="daySlider" type="range" min="0" value="0" step="1">
<div class="metrics" id="dayMetrics" style="margin-top:16px"></div>
</section>

<section class="panel">
<h2>Selected Top 20 stocks</h2>
<p class="small">Scores are daily average percentile ranks across six models,
not predicted percentages or log returns. Higher means higher ranked.</p>
<div class="tablewrap">
<table>
<thead><tr><th>#</th><th>Ticker</th><th>Rank score</th><th>Selected in trade file?</th></tr></thead>
<tbody id="holdings"></tbody>
</table>
</div>
</section>

<section class="panel">
<h2>Execution and transaction assumptions</h2>
<div id="execution"></div>
<p class="small">Daily rebalancing; 20 equal-weight long positions selected
from the available stock universe. One-way turnover cost:
<span id="cost"></span> basis points.</p>
</section>
</main>
<footer>Node Zero V7 | Frozen research outputs | No external data or scripts required</footer>

<script>
const D = __NODEZERO_DATA__;
const names = ["Top20","EqualEligible","SPY","QQQ","VTI","VOO"];
const colors = {
 Top20:"#5dddb9", EqualEligible:"#bd97f7", SPY:"#f6b867",
 QQQ:"#ef7290", VTI:"#6eacff", VOO:"#dbd772"
};
const dates = D.equity.map(x=>x.asof_date);
const pct = n => (n*100).toFixed(2)+"%";
const signedPct = n => (n>=0?"+":"")+pct(n);
const fmt = n => Number(n).toFixed(4);
const safe = s => String(s).replace(/[&<>"']/g,
  c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
document.getElementById("pageTitle").textContent=D.title;
document.getElementById("cost").textContent=D.cost_bps;

const metrics = document.getElementById("metrics");
["Top20","SPY","EqualEligible","QQQ"].forEach(k=>{
 const r=D.summary[k];
 const el=document.createElement("div");
 el.className="metric";
 el.innerHTML=`<span class="small">${safe(k)} return</span>
   <strong>${signedPct(r.total_return)}</strong>
   <span class="small">Max drawdown: ${pct(r.max_drawdown)}</span>`;
 metrics.append(el);
});

const svg=document.getElementById("chart");
const W=1000,H=390,L=72,R=20,T=25,B=48;
const all=D.equity.flatMap(row=>names.map(k=>row[k]));
const min=Math.min(...all,1), max=Math.max(...all,1);
const low=Math.floor((min-0.05)*10)/10;
const high=Math.ceil((max+0.05)*10)/10;
const x=i=>L+(W-L-R)*i/Math.max(1,dates.length-1);
const y=v=>T+(H-T-B)*(high-v)/(high-low);
function addSvg(tag,attrs,text){
 const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
 for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
 if(text!==undefined)n.textContent=text;
 svg.append(n);
 return n;
}
for(let i=0;i<=5;i++){
 const v=low+(high-low)*i/5;
 const yy=y(v);
 addSvg("line",{x1:L,y1:yy,x2:W-R,y2:yy,stroke:"#34445c"});
 addSvg("text",{x:10,y:yy+4,fill:"#a4b5cd","font-size":13},v.toFixed(2)+"x");
}
for(const k of names){
 const points=D.equity.map((r,i)=>`${x(i)},${y(r[k])}`).join(" ");
 addSvg("polyline",{points,fill:"none",stroke:colors[k],"stroke-width":k==="Top20"?3:1.8});
}
[0,Math.floor((dates.length-1)/2),dates.length-1].forEach(i=>
 addSvg("text",{x:x(i),y:H-10,fill:"#a4b5cd","font-size":13,
   "text-anchor":i===0?"start":i===dates.length-1?"end":"middle"},dates[i])
);
const marker=addSvg("line",{x1:L,y1:T,x2:L,y2:H-B,
 stroke:"#e7eef8","stroke-dasharray":"5 5","stroke-width":1.5});
document.getElementById("legend").innerHTML=names.map(k=>
 `<span><i class="dot" style="background:${colors[k]}"></i>${k}</span>`).join("");

const daySelect=document.getElementById("daySelect");
const daySlider=document.getElementById("daySlider");
daySlider.max=dates.length-1;
dates.forEach((d,i)=>{
 const o=document.createElement("option");o.value=i;o.textContent=d;
 daySelect.append(o);
});
function showDay(index){
 const i=Math.max(0,Math.min(dates.length-1,Number(index)));
 daySelect.value=i;daySlider.value=i;
 const d=dates[i], row=D.equity[i],tr=D.trades[d];
 marker.setAttribute("x1",x(i));marker.setAttribute("x2",x(i));
 document.getElementById("dayMetrics").innerHTML=[
  ["Portfolio growth",fmt(row.Top20)+"x"],
  ["SPY growth",fmt(row.SPY)+"x"],
  ["Trade net return",signedPct(Number(tr.net_return))],
  ["Turnover",pct(Number(tr.turnover))]
 ].map(([a,b])=>`<div class="metric"><span class="small">${a}</span>
   <strong>${b}</strong></div>`).join("");
 const holdings=(tr.tickers||"").split("|").filter(Boolean);
 const chosen=new Set(holdings);
 const entries=D.rankings[d];
 document.getElementById("holdings").innerHTML=entries
  .filter(r=>chosen.has(r.ticker))
  .sort((a,b)=>b.score-a.score)
  .map((r,j)=>`<tr><td>${j+1}</td><td>${safe(r.ticker)}</td>
    <td>${r.score.toFixed(4)}</td><td>Yes</td></tr>`).join("");
 document.getElementById("execution").innerHTML=`
  <p><strong>Signal:</strong> ${safe(d)} |
     <strong>Entry:</strong> ${safe(tr.entry_open)} |
     <strong>Exit:</strong> ${safe(tr.exit_open)}</p>
  <p><strong>Holdings:</strong> ${safe(tr.number_holdings)} |
     <strong>Gross return:</strong> ${signedPct(Number(tr.gross_return))} |
     <strong>Fee fraction:</strong> ${pct(Number(tr.fee_fraction))} |
     <strong>Net return:</strong> ${signedPct(Number(tr.net_return))}</p>`;
}
daySelect.addEventListener("change",()=>showDay(daySelect.value));
daySlider.addEventListener("input",()=>showDay(daySlider.value));
showDay(0);
</script>
</body>
</html>
"""

    html = html.replace("__NODEZERO_DATA__", data)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")

    print("Dashboard:", output)
    print("Dates:", len(dates))
    print("Predictions:", len(predictions))
    print("Trade rows:", len(trades))
    print("Size:", round(output.stat().st_size / 1024 / 1024, 2), "MiB")


if __name__ == "__main__":
    main()
