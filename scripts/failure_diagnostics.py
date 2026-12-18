"""Describe errors after frozen test evaluation; does not select or retrain models."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

root=Path('results/full')
rows=list(csv.DictReader((root/'test/per_sample.csv').open()))
methods={m:{r['id']:r for r in rows if r['method']==m} for m in {r['method'] for r in rows}}
output=[]; summary={}
for condition in ['l1','gan']:
    values=[]
    for sid,base in methods['telea'].items():
        error=float(np.mean([float(methods[f'refiner_{condition}_seed{s}'][sid]['masked_mae']) for s in [42,43,44]]))
        values.append(dict(condition=condition,id=sid,background_id=base['background_id'],language=base['language'],background=base['background'],
            mask_ratio=float(base['mask_ratio']),telea_mae=float(base['masked_mae']),model_mean_mae=error,difference=error-float(base['masked_mae'])))
    summary[condition]={'improved_samples':sum(v['difference']<0 for v in values),'worse_samples':sum(v['difference']>0 for v in values),'n':len(values),'groups':{}}
    for group in sorted({v['background'] for v in values}):
        selected=[v for v in values if v['background']==group]
        summary[condition]['groups'][group]={'n':len(selected),'telea_mae':float(np.mean([v['telea_mae'] for v in selected])),
            'model_mae':float(np.mean([v['model_mean_mae'] for v in selected]))}
    output+=sorted(values,key=lambda v:v['difference'],reverse=True)[:10]
with (root/'failure_cases.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=output[0].keys()); w.writeheader(); w.writerows(output)
(root/'failure_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
report=root/'REPORT.md'
body=report.read_text().split('\n## 잔여 오류 분석')[0]
extra=['', '## 잔여 오류 분석', '',
'픽셀 정확도는 L1 보정 조건, 지각 지표 LPIPS는 GAN 보정 조건이 더 좋았다. 어떤 지표에서도 모든 이미지가 개선된다고 해석하면 안 된다.', '']
for c,label in [('l1','L1'),('gan','GAN')]:
    r=summary[c]
    extra.append(f"- {label}: 샘플별 3-seed 평균 MAE가 Telea보다 낮은 이미지 {r['improved_samples']}/1,000장, 높은 이미지 {r['worse_samples']}/1,000장.")
extra+=['', '확인한 예시에서는 가려진 사람·우산·옷의 무늬처럼 복잡한 내용의 흐림과 경계 손실이 여전히 남는다. 평균 오차 개선을 원래 배경의 완벽한 복원으로 해석할 수 없다. 성능이 악화된 상위 사례는 `failure_cases.csv`에 별도로 보존했다. 이 분석 뒤 모델을 재학습하거나 테스트 결과로 설정을 바꾸지 않았다.', '']
report.write_text(body+'\n'.join(extra))
