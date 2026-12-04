"""Export the engineering reference measurements; no detector inference."""
from pathlib import Path
import argparse
import csv
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from erebus.runtime import path,setup_runtime


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='artifacts/cooperative/replay-v1-verified')
    args=parser.parse_args();root=path(args.run)
    run=json.loads((root/'run.json').read_text());report=json.loads((root/'metrics.json').read_text())
    if run['status']!='complete' or report['split']!='val' or report['test_evaluated']:
        raise ValueError('Expected a completed validation-only engineering run.')
    output=root/'reports';output.mkdir(exist_ok=True)
    rows=[]
    for policy,result in report['policies'].items():
        for scope in ('full','overlap'):
            for name,metrics in result[scope]['per_class'].items():
                rows.append({'policy':policy,'scope':scope,'class':name,**metrics})
    with (output/'fixed-threshold-counts.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['policy','scope','class','instances','tp','fp','fn','precision','recall'])
        writer.writeheader();writer.writerows(rows)
    setup_runtime()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    policies=['none','unrestricted'];labels=['Local only','Unrestricted sharing']
    precision=[report['policies'][p]['full']['per_class']['trash']['precision']*100 for p in policies]
    recall=[report['policies'][p]['full']['per_class']['trash']['recall']*100 for p in policies]
    byte_means=[report['policies'][p]['communication']['bytes']/report['policies'][p]['communication']['receiver_trials'] for p in policies]
    fig,axes=plt.subplots(1,3,figsize=(11,4),constrained_layout=True)
    for ax,values,title in zip(axes,[precision,recall,byte_means],['Trash precision (%)','Trash recall (%)','Application bytes / receiver trial']):
        bars=ax.bar(labels,values,color=['#2563eb','#ea580c'])
        ax.set_title(title,fontsize=10);ax.tick_params(axis='x',labelsize=8)
        ax.set_ylim(0,100 if title.endswith('(%)') else max(values)*1.25)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+1,f'{value:.1f}',ha='center',fontsize=10)
    fig.suptitle(f'Engineering references: {report["scenes"]} scenes, rotated receivers; confidence {report["report_conf"]}, IoU {report["match_iou"]}',fontsize=11)
    fig.savefig(output/'reference-comparison.png',dpi=160);plt.close(fig)
    print(output)


if __name__=='__main__':main()
