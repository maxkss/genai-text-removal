"""Cache a deterministic baseline without accessing targets."""
import argparse,concurrent.futures,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from text_removal.data import sha


def one(task):
    root,r=task; dst=root/'telea'/f"{r['id']}.png"
    if not dst.exists():
        s=np.array(Image.open(root/r['source']).convert('RGB')); m=np.array(Image.open(root/r['mask']))
        y=cv2.inpaint(s,m,3,cv2.INPAINT_TELEA)
        tmp=dst.with_suffix('.tmp.png'); Image.fromarray(y).save(tmp); tmp.replace(dst)
    return r['id'],sha(dst)


def main():
    p=argparse.ArgumentParser(); p.add_argument('root'); a=p.parse_args(); root=Path(a.root)
    (root/'telea').mkdir(exist_ok=True)
    rows=[json.loads(x) for x in (root/'manifest.jsonl').read_text().splitlines()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: hashes=dict(pool.map(one,[(root,r) for r in rows]))
    (root/'telea/index.json').write_text(json.dumps(dict(manifest_sha256=sha(root/'manifest.jsonl'),opencv=cv2.__version__,radius=3,sha256=hashes)))
    print('Cached Telea:',len(hashes),flush=True)

if __name__=='__main__': main()
