import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from optimizer import load_fx, backtest, summarize, ASSETS

ROOT=Path(__file__).parent
def write(name, header, rows):
    with open(ROOT/"results"/name,"w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

def main():
    dates,r=load_fx(ROOT/"data"/"fred_fx_2024_2025.csv")
    records,weights=backtest(dates,r)
    summary=summarize(records)
    write("backtest.csv",["date","model","net_return","wealth","one_way_turnover"],records)
    write("monthly_weights.csv",["date","model",*ASSETS,"one_way_turnover"],weights)
    write("summary.csv",["model","observations","net_return","annualized_vol","max_drawdown","daily_es95","total_turnover"],summary)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,ax=plt.subplots(2,1,figsize=(11,8),gridspec_kw={"height_ratios":[1.45,1]},layout="constrained")
    fig.get_layout_engine().set(rect=(0.015,0.045,0.97,0.94))
    colors=["#264653","#2a9d8f","#e76f51","#5d50a6"]
    for row,c in zip(summary,colors):
        model=row[0]
        rs=[x for x in records if x[1]==model]
        ax[0].plot(np.arange(len(rs)),[x[3] for x in rs],label=model,color=c,linewidth=2)
    ax[0].set_title("2025 walk-forward FX allocation | net growth of $1",loc="left",weight="bold")
    ax[0].set_ylabel("USD portfolio index")
    rs=[x for x in records if x[1]==summary[0][0]]
    ticks=[i for i in range(len(rs)) if i==0 or rs[i][0][:7]!=rs[i-1][0][:7]]
    ax[0].set_xticks(ticks,[rs[i][0][5:7] for i in ticks])
    ax[0].set_xlabel("Month of 2025")
    ax[0].legend(ncol=2,frameon=False)
    names=[x[0] for x in summary]
    x=np.arange(len(names))
    ax[1].bar(x-.18,[q[2]*100 for q in summary],width=.36,label="Net return",color="#2a9d8f")
    ax[1].bar(x+.18,[q[4]*100 for q in summary],width=.36,label="Max drawdown",color="#e76f51")
    ax[1].set_xticks(x,names)
    ax[1].set_ylabel("%")
    ax[1].axhline(0,color="black",linewidth=.7)
    ax[1].set_ylim(-6,12)
    ax[1].legend(frameon=False, loc="upper left", ncol=2)
    fig.suptitle("Portfolio optimization | real FX movements, hypothetical portfolios",fontsize=15,weight="bold")
    fig.text(.03,.012,"Source: Federal Reserve H.10 via FRED | 240-observation lookback; monthly rebalancing; 5 bp one-way cost; no currency carry.",fontsize=8)
    for ext in ["png","svg"]:
        fig.savefig(ROOT/"results"/f"backtest.{ext}",dpi=170,bbox_inches="tight")
    plt.close(fig)
    for row in summary:
        print(row)

if __name__=="__main__":
    main()


