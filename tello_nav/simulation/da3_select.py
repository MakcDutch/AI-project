"""Predeclared dev/validation selection. Never opens held-out test labels."""
import hashlib
import json
from pathlib import Path

from .da3_study import ROOT,CONFIGS,summarize,dump
from .da3_navigation import navigation


def run():
    if (ROOT/'selection.json').exists():raise FileExistsError('selection already locked; do not reselect after test access')
    devpath=ROOT/'development_confirmed/report.json';valpath=ROOT/'validation_grid/report.json'
    dev=json.loads(devpath.read_text());val=json.loads(valpath.read_text())
    extra=json.loads((ROOT/'development252/report.json').read_text());dev['configs'].update(extra['configs'])
    navroot=ROOT/'navigation_selection';navroot.mkdir(exist_ok=True)
    eligible=[];audit={}
    baseline={}
    for split,data in [('development',dev),('validation',val)]:
        corpus=data['corpus'];parent=(ROOT/'development_confirmed') if split=='development' else ROOT/'validation_grid'
        baseline[split]=summarize(data['configs']['baseline']['rows'])
        for name,record in data['configs'].items():
            if name not in val['configs'] or record['status']!='measured':continue
            directory=ROOT/'development252'/name if split=='development' and name=='fast252' else parent/name
            nav=navigation(record['rows'],corpus,directory,summarize(record['rows'])['latency_percentiles_s']['p95'])
            dump(navroot/(split+'_'+name+'.json'),nav)
            audit.setdefault(name,{})[split]=dict(summary=summarize(record['rows']),
                actual_false_safe=nav['false_safe_disagreement'],actual_GT_blocked_forward=nav['forward_when_GT_sector_blocked'],
                actual_false_stop=nav['false_stop_disagreement'],transitions=nav['state_transitions'])
    for name,splits in audit.items():
        if name=='baseline' or len(splits)!=2:continue
        failures=[]
        for split,values in splits.items():
            b=audit['baseline'][split];s=values['summary'];bs=b['summary']
            if s['paired_coverage']<.9999 or s['near_paired_coverage']<.9999:failures.append(split+':lost coverage')
            if values['actual_false_safe']>b['actual_false_safe']:failures.append(split+':actual false-safe regression')
            if s['static_false_safe_215']>bs['static_false_safe_215']:failures.append(split+':static false-safe regression')
            if s['near_ROI_over_050m']>bs['near_ROI_over_050m']+1e-9:failures.append(split+':near positive-error regression')
            if s['latency_percentiles_s']['p95']>.15:failures.append(split+':offline P95 >150ms')
        audit[name]['rejections']=failures
        if not failures:eligible.append(name)
    def key(name):
        v=audit[name]['validation'];s=v['summary']
        return (v['actual_false_safe'],s['near_ROI_over_050m'],s['AbsRel'],s['latency_percentiles_s']['p95'])
    chosen=min(eligible,key=key) if eligible else 'fast504'
    config=CONFIGS[chosen]
    from dataclasses import asdict
    selection=dict(config=chosen,configuration=asdict(config),policy='protocol.json predeclared non-regression predicates and lexicographic ranking',
        eligible=eligible,audit=audit,navigation_qualified=False,test_labels_opened=False,
        optimized_implementation_sha256=hashlib.sha256(Path('tello_nav/replay/da3_optimized.py').read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
        validation_report_sha256=hashlib.sha256(valpath.read_bytes()).hexdigest())
    dump(ROOT/'selection.json',selection)
    print('LOCKED research configuration:',chosen,'; NO flight qualification.',flush=True)


if __name__=='__main__':run()
