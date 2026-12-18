"""Flag cross-split perceptual near-duplicates for human review (natural backgrounds)."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

root=Path('data/pilot')
rows=[json.loads(x) for x in (root/'manifest.jsonl').read_text().splitlines()]
unique={r['background_id']:r for r in rows if r['background_kind']=='natural'}
records=list(unique.values()); hashes=[]
for r in records:
    im=np.asarray(Image.open(root/r['target']).convert('L'))
    coeff=cv2.dct(cv2.resize(im,(32,32)).astype('float32'))[:8,:8].flatten()[1:]
    hashes.append(coeff>np.median(coeff))
flags=[]
for i in range(len(records)):
    for j in range(i):
        if records[i]['split']==records[j]['split']: continue
        distance=int(np.count_nonzero(hashes[i]!=hashes[j]))
        if distance<=6:
            flags.append(dict(first=records[i]['background_id'],second=records[j]['background_id'],hamming=distance))
result=dict(natural_backgrounds=len(records),threshold=6,cross_split_candidates=flags,
            note='Perceptual screening is not proof that all near-duplicates are absent.')
Path('results/near_duplicates.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
