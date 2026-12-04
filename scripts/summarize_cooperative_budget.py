"""Export budget curves and random shuffle variation, never an inference run."""
from pathlib import Path
import argparse,csv,json,statistics,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from erebus.runtime import path,setup_runtime,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='artifacts/cooperative/budget-v1')
    args=parser.parse_args();root=path(args.run)
    record=json.loads((root/'run.json').read_text());report=json.loads((root/'metrics.json').read_text())
    if record['status']!='complete' or report['split']!='val' or report['test_evaluated']:
        raise ValueError('Expected a completed validation-only budget run.')
    output=root/'reports';output.mkdir(exist_ok=True)
    summary={'engineering_only':True,'scenes':report['scenes'],'test_evaluated':False,'by_budget':[],'references':{}}
    for method in ('none','unrestricted','threshold-matched'):
        case=report['cases'][method]
        summary['references'][method]={'trash':case['full']['per_class']['trash'],
               'bytes_per_receiver':case['communication']['attempted_bytes']/case['communication']['receiver_trials']}
    for budget in report['config']['budgets']:
        byte_totals=set()
        for method in report['config']['methods']:
            cases=[c for c in report['cases'].values() if c['budget']==budget and c['method']==method]
            entry={'method':method,'budget':budget,'shuffle_replicates':len(cases) if method=='random' else 0,'cases':len(cases)}
            byte_totals.update(c['communication']['attempted_bytes'] for c in cases)
            entry['bytes_per_receiver']=statistics.mean(c['communication']['attempted_bytes']/c['communication']['receiver_trials'] for c in cases)
            for metric in ('precision','recall'):
                values=[c['full']['per_class']['trash'][metric] for c in cases]
                entry[metric]={'mean':statistics.mean(values),'sample_std':statistics.stdev(values) if len(values)>1 else None,'values':values}
            summary['by_budget'].append(entry)
        if len(byte_totals)!=1:raise AssertionError('Equal-cap finite methods did not use equal actual bytes.')
    write_json(output/'budget-summary.json',summary)
    with (output/'budget-summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['method','cap_per_link','cases','bytes_per_receiver','trash_precision','precision_sampling_sd','trash_recall','recall_sampling_sd'])
        writer.writeheader()
        for row in summary['by_budget']:
            writer.writerow({'method':row['method'],'cap_per_link':row['budget'],'cases':row['cases'],'bytes_per_receiver':row['bytes_per_receiver'],
                'trash_precision':row['precision']['mean'],'precision_sampling_sd':row['precision']['sample_std'],
                'trash_recall':row['recall']['mean'],'recall_sampling_sd':row['recall']['sample_std']})
    setup_runtime()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
    colors={'random':'#64748b','confidence':'#2563eb','selective':'#ea580c'}
    for ax,metric in zip(axes,('recall','precision')):
        for method in ('random','confidence','selective'):
            rows=sorted((r for r in summary['by_budget'] if r['method']==method),key=lambda r:r['budget'])
            ax.errorbar([r['bytes_per_receiver'] for r in rows],[100*r[metric]['mean'] for r in rows],
                yerr=[100*(r[metric]['sample_std'] or 0) for r in rows],marker='o',capsize=3,label=method,color=colors[method])
        for ref,marker,color in [('unrestricted','X','#9333ea'),('threshold-matched','D','#16a34a')]:
            row=summary['references'][ref]
            ax.scatter([row['bytes_per_receiver']],[100*row['trash'][metric]],marker=marker,s=75,color=color,label=ref,zorder=5)
        ax.set_xlabel('Actual application bytes / receiver trial');ax.set_ylabel(f'Trash {metric} (%)')
        ax.set_ylim(0,100);ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
    fig.suptitle(f'Byte-limited replay: {report["scenes"]} scenes; confidence {report["report_conf"]}, IoU {report["match_iou"]}\nRandom error bars: SD across {len(report["config"]["random_seeds"])} shuffles; deterministic policies have one run',fontsize=10)
    fig.savefig(output/'budget-tradeoff.png',dpi=160);plt.close(fig)
    print(json.dumps({'output':str(output),'references':summary['references'],'budget_points':len(summary['by_budget'])},indent=2))


if __name__=='__main__':main()
