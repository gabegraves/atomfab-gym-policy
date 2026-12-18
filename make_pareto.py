"""Rebuild figures/pareto.png from results.json and pareto_sweep.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK, TEAL, RED, GRAY = "#152f41", "#007366", "#af4522", "#415975"
BASELINES = {"planner": ("Risk planner", "s"), "mf_edge_ppo": ("PPO", "^"),
             "policy": ("FVI", "P"),
             "dose_aware": ("Dose-aware", "D"), "exposure": ("Learned exposure", "v")}

def inputs():
    return tuple(json.loads((HERE / name).read_text()) for name in ("results.json", "pareto_sweep.json"))

def frontier(points):
    return sorted((d, c) for d, c in points if not any(
        x <= d and y >= c and (x < d or y > c) for x, y in points))

def plot(results, sweep):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
                         "axes.labelcolor":INK, "text.color":INK, "xtick.color":INK,
                         "ytick.color":INK, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.edgecolor":"#8193a0", "axes.linewidth":0.8})
    fig, axs = plt.subplots(1, 2, figsize=(10,4.45))
    fig.subplots_adjust(left=.077,right=.985,bottom=.215,top=.805,wspace=.17)
    for i, (ax, title, key, rec) in enumerate(zip(
            axs, ["A   Development", "B   Second draw"], ["demo","repeat"], results["studies"][:2], strict=True)):
        study = sweep["studies"][key]
        assert (rec["seed"], rec["episodes"]) == (study["seed"], study["trials"])
        metrics = rec["metrics"]
        pts = {p["dmg_pen"]:(p["damage"],p["built"]) for p in study["points"]}
        assert list(pts) == sweep["lambda_grid"] and all(p["valid"] == rec["episodes"] for p in study["points"])
        assert pts[.85] == (metrics["joint_dp"]["damage"],metrics["joint_dp"]["complete"])
        ax.set_title(f'{title}  ·  {rec["episodes"]} trials',loc="left",fontsize=13,fontweight="bold",pad=10)
        ax.set_axisbelow(True)
        ax.grid(color="#dae3e7",lw=.7)
        ax.tick_params(length=0,pad=5)
        ax.set_xlabel("Damaged sheets",labelpad=6,fontsize=12)
        if i==0:
            ax.set_ylabel("Completed rings",labelpad=7,fontsize=12)
            ax.set(xlim=(15,43),ylim=(66,101),xticks=range(16,43,4),yticks=range(70,101,5))
            labels={2.5:(16.8,91),1.4:(19.8,98.5),.85:(24.4,99),.5:(29.1,92),.2:(32.9,98),
                    "planner":(23.35,79),"mf_edge_ppo":(31.2,70),"policy":(24.9,91.9),"dose_aware":(37.6,73),"exposure":(35.8,84.7)}
        else:
            ax.set(xlim=(5,17),ylim=(35,51.5),xticks=range(6,17,2),yticks=range(36,51,2))
            labels={2.5:(6.15,49.4),1.4:(8.5,50.35),.85:(11.15,47.25),.5:(10.8,50.55),.2:(13.85,50.3),
                    "planner":(6.95,39.5),"mf_edge_ppo":(10.05,37),"policy":(10.08,44.65),"dose_aware":(12.25,39),"exposure":(14.1,44.9)}
        efficient = frontier(pts.values())
        ax.plot(*zip(*efficient),color=TEAL,lw=2.2,zorder=2)
        for lam,(d,c) in pts.items():
            ax.scatter(d,c,s=62,facecolors=TEAL if (d,c) in efficient else "white",
                       edgecolors=TEAL,linewidths=1.8,zorder=4)
            ax.annotate(f"{lam:.2f}",(d,c),xytext=labels[lam],ha="center",va="center",
                        color=TEAL,fontweight="bold",fontsize=11,arrowprops=dict(
                            arrowstyle="-",lw=.95,color=TEAL,shrinkA=1,shrinkB=5),zorder=3)
        for name,(label,marker) in BASELINES.items():
            d,c=metrics[name]["damage"],metrics[name]["complete"]
            color={"planner":RED, "policy":"#624299"}.get(name, GRAY)
            ax.scatter(d,c,s=69,c=color,marker=marker,zorder=4)
            ax.annotate(label,(d,c),xytext=labels[name],ha="center",va="center",color=color,
                        fontsize=11,fontweight="bold" if name in ("planner","policy") else "normal")
        if i:
            d,c = pts[2.5]
            rd,rc = metrics["planner"]["damage"],metrics["planner"]["complete"]
            gain,saved = c-rc,rd-d
            assert (gain,saved) == (6,1)
            ax.plot([d,rd,rd],[c,c,rc],ls=(0,(3,3)),color=RED,lw=1.25,zorder=1)
            ax.text(7.25,42.7,f"{gain} more rings\n{saved} fewer damaged sheet",color=INK,fontsize=11,
                    va="center",linespacing=1.3)
    fig.legend(handles=[Line2D([],[],marker='o',color=TEAL,lw=2,label="Joint planner frontier"),
                        Line2D([],[],marker='o',mfc='white',mew=1.7,color=TEAL,lw=0,label="Other joint settings")],
               loc="upper left",bbox_to_anchor=(.055,1.015),ncol=2,frameon=False,columnspacing=1.4)
    fig.text(.985,.967,"Labels give damage penalty λ",ha="right",va="center",color=TEAL,fontsize=11)
    fig.savefig(HERE / "figures" / "pareto.png",dpi=320,facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    plot(*inputs())
