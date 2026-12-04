"""Descriptive paired seed means; no confidence intervals or significance claims."""
from pathlib import Path
from collections import defaultdict
import argparse, csv, json, statistics, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from erebus.runtime import path, write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='artifacts/cooperative/channel-v1');args=parser.parse_args()
    root=path(args.run);report=json.loads((root/'metrics.json').read_text());assert report['test_evaluated'] is False
    groups=defaultdict(list)
    for v in report['variants'].values():groups[(v['profile'],v['method'],v['budget'])].append(v)
    rows=[]
    for (profile,method,budget),values in groups.items():
        row={'profile':profile,'method':method,'budget':budget,'variants_averaged':len(values)}
        for key in ('precision','recall'):
            row['trash_'+key]=statistics.mean(v['full']['per_class']['trash'][key] for v in values)
        for key in ('attempted_bytes','delivered_by_deadline_bytes','lost_bytes','late_bytes','arrived_bytes'):
            row[key+'_per_receiver']=statistics.mean(v['communication'][key]/v['communication']['receiver_trials'] for v in values)
        rows.append(row)
    rows.sort(key=lambda r:(r['profile'],r['method'],-1 if r['budget'] is None else r['budget']))
    out=root/'reports';out.mkdir(exist_ok=True)
    write_json(out/'channel-summary.json',{'note':'Descriptive means across channel seeds and, for random only, policy shuffles. Correlated factors/receiver roles; not independent scene replicas or confidence intervals. Application bytes; synthetic conditions.', 'rows':rows})
    with (out/'channel-summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
    colors={'ideal':'#1f77b4','loss':'#ff7f0e','delay':'#2ca02c','combined':'#d62728'}
    local=next(r['trash_recall'] for r in rows if r['method']=='none')
    for ax,method in zip(axes,('random','confidence','selective')):
        for profile,color in colors.items():
            points=sorted([r for r in rows if r['profile']==profile and r['method']==method],key=lambda r:r['budget'])
            ax.plot([r['attempted_bytes_per_receiver'] for r in points],[100*r['trash_recall'] for r in points],'-o',color=color,label=profile,markersize=4)
        ax.axhline(100*local,color='gray',linestyle='--',label='local only')
        ax.set_title(method);ax.set_xlabel('Attempted application bytes / receiver');ax.grid(alpha=.25)
    axes[0].set_ylabel('Trash recall at confidence 0.25, IoU 0.5 (%)');axes[-1].legend(fontsize=8)
    fig.suptitle('Synthetic loss/delay stress on 30 fixed validation crop scenes\nSeed means; ranking frozen; no physical channel or significance claim',fontsize=11)
    fig.tight_layout();fig.savefig(out/'channel-tradeoff.png',dpi=160);plt.close(fig)
    print(json.dumps({'summary':str(out),'rows':len(rows)},indent=2))


if __name__=='__main__':main()
