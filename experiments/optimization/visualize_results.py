"""Generate readable PNGs and a self-contained filterable local dashboard."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def visualize(run):
    run=Path(run); figs=run/"figures"; figs.mkdir(exist_ok=True)
    rows=[]
    for path in run.glob("*/*/history.json"):
        try: h=pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError,OSError): continue
        if not len(h): continue
        h["model"]=path.parent.parent.name+"/"+path.parent.name; rows.append(h)
    if rows:
        df=pd.concat(rows,ignore_index=True)
        for col in ["mean_reward","conversion_rate","churn_rate","entropy","policy_loss","value_loss"]:
            fig,ax=plt.subplots(figsize=(10,5))
            for name,h in df.groupby("model"):
                ax.plot(h.step,h[col],label=name,alpha=.8)
            ax.set(xlabel="Training steps",ylabel=col.replace("_"," "),title=col.replace("_"," ").title())
            ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2); fig.tight_layout()
            fig.savefig(figs/(col+".png"),dpi=220); plt.close(fig)
    summary=[]
    for p in run.glob("*/*/evaluation.json"):
        for mode,m in json.loads(p.read_text(encoding="utf-8")).items():
            summary.append({"model":p.parent.parent.name+"/"+p.parent.name,"mode":mode,
                            **{k:v for k,v in m.items() if not isinstance(v,(dict,list))},**m["action_counts"]})
    if summary:
        d=pd.DataFrame(summary); d.to_csv(run/"comparison.csv",index=False)
        grouped=d.assign(candidate=d.model.str.split("/").str[0]).groupby(["candidate","mode"])
        grouped[["conversion_rate","churn_rate","timeout_rate","mean_cost","mean_reward"]].agg(["mean","std"]).to_csv(run/"multiseed_statistics.csv")
        actions=["Email","Call","Demo","Wait","Disqualify"]
        counts=d.set_index(["model","mode"])[actions]; counts=counts.div(counts.sum(axis=1),axis=0)*100
        ax=counts.plot.bar(stacked=True,figsize=(12,6)); ax.set_ylabel("Action share (%)"); plt.tight_layout(); plt.savefig(figs/"actions.png",dpi=220); plt.close()
        agg=grouped.conversion_rate.agg(["mean","std"]); ax=agg["mean"].plot.bar(yerr=agg["std"].fillna(0),figsize=(10,5)); ax.set_ylabel("Conversion (%) ± SD"); plt.tight_layout(); plt.savefig(figs/"conversion_summary.png",dpi=220); plt.close()
    # Detailed diagnostics: per-action immediate rewards and CRM scenario probabilities.
    reward_rows=[]
    for p in run.glob("*/*/evaluation.json"):
        for mode,m in json.loads(p.read_text(encoding="utf-8")).items():
            reward_rows.append({"model":p.parent.parent.name+"/"+p.parent.name,"mode":mode,**m.get("reward_by_action",{})})
    if reward_rows:
        reward_df=pd.DataFrame(reward_rows)
        cols=[c for c in ("Email","Call","Demo","Wait","Disqualify") if c in reward_df]
        ax=reward_df.set_index(["model","mode"])[cols].plot.bar(figsize=(12,5))
        ax.set_ylabel("Mean immediate reward"); plt.tight_layout(); plt.savefig(figs/"reward_by_action.png",dpi=220); plt.close()
    for p in run.glob("*/*/crm_scenarios.csv"):
        matrix=pd.read_csv(p,index_col=0)
        percentages=matrix.div(matrix.sum(axis=1),axis=0)*100
        fig,ax=plt.subplots(figsize=(9,6))
        img=ax.imshow(percentages.values,aspect="auto",vmin=0,vmax=100,cmap="Blues")
        ax.set_xticks(range(len(matrix.columns)),matrix.columns)
        ax.set_yticks(range(len(matrix.index)),matrix.index)
        for i in range(len(matrix.index)):
            for j in range(len(matrix.columns)):
                v=percentages.iloc[i,j]
                ax.text(j,i,f"{v:.0f}%",ha="center",va="center",color="white" if v>55 else "#17243d")
        fig.colorbar(img,ax=ax,label="Greedy action share (%)")
        ax.set_title(p.parent.parent.name+"/"+p.parent.name+" CRM snapshots")
        fig.tight_layout(); fig.savefig(figs/("crm_"+p.parent.parent.name+"_"+p.parent.name+".png"),dpi=220); plt.close(fig)
    # The table filters actual outcomes; trajectories and CRM matrices are linked as data.
    table=pd.DataFrame(summary).to_html(index=False,classes="metrics",float_format=lambda x:f"{x:.2f}") if summary else "<p>No completed training yet.</p>"
    pictures="".join(f'<figure><img src="figures/{p.name}" loading="lazy"><figcaption>{p.stem.replace("_"," ").title()}</figcaption></figure>' for p in sorted(figs.glob("*.png")))
    links="".join(f'<li><a href="{p.relative_to(run).as_posix()}">{p.relative_to(run).as_posix()}</a></li>' for p in sorted(run.glob("*/*/crm_scenarios.csv")))+ "".join(f'<li><a href="{p.relative_to(run).as_posix()}">{p.relative_to(run).as_posix()}</a> (trajectory examples)</li>' for p in sorted(run.glob("*/*/evaluation.json")))
    (run/"dashboard.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><title>SmartSales PPO experiments</title><style>body{font:15px system-ui;background:#f4f7fb;color:#142744;margin:2rem}h1{font-size:2rem}section{background:white;padding:1.3rem;border-radius:12px;margin:1rem 0}input{padding:.7rem;width:320px;border:1px solid #bdc9d8;border-radius:8px}table{border-collapse:collapse;font-size:12px;white-space:nowrap}td,th{padding:.65rem;border-bottom:1px solid #ddd;text-align:right}th{background:#193652;color:white}main{overflow:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}figure{margin:0;background:white;padding:10px}img{width:100%}a{color:#185b95}</style><h1>SmartSales · PPO optimization</h1><p>Synthetic simulation only. Screening is not final validation; one-step CRM predictions are not conversion observations.</p><section><h2>Evaluations</h2><input id="filter" placeholder="Filter by model or mode" oninput="document.querySelectorAll('.metrics tbody tr').forEach(r=>r.hidden=!r.innerText.toLowerCase().includes(this.value.toLowerCase()))"><main>"""+table+"</main></section><div class='grid'>"+pictures+"</div><section><h2>Scenario and trajectory data</h2><ul>"+links+"</ul></section></html>",encoding="utf-8")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    visualize(p.parse_args().run)
