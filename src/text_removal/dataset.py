import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    def __init__(self, root, split, limit=None, input_mode="masked", packed=False):
        self.input_mode = input_mode
        self.packed = None
        self.root = Path(root)
        self.records = [
            json.loads(s)
            for s in (self.root / 'manifest.jsonl').read_text().splitlines()
            if s
        ]
        self.records = [r for r in self.records if r['split'] == split]
        if limit:
            self.records = self.records[:limit]
        if not self.records:
            raise ValueError('Empty dataset')
        if packed:
            from .data import sha

            info = json.loads((self.root / 'packed/index.json').read_text())
            if info['manifest_sha256'] != sha(self.root / 'manifest.jsonl'):
                raise ValueError('Stale packed data')
            if [r['id'] for r in self.records] != info['splits'][split]['ids'][
                : len(self.records)
            ]:
                raise ValueError('Packed order mismatch')
            self.packed = np.load(self.root / 'packed' / f'{split}.npy', mmap_mode='r')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        if self.packed is not None:
            a = torch.from_numpy(self.packed[i].copy()).float() / 255
            s, t, m = a[:3], a[3:6], a[6:7]
            filled = a[7:10] if self.input_mode == 'telea' else s * (1 - m)
            return dict(x=torch.cat((filled, m)), source=s, target=t, mask=m, index=i)
        s, t = [
            torch.from_numpy(np.array(Image.open(self.root / r[k]).convert('RGB')))
            .permute(2, 0, 1)
            .float()
            / 255
            for k in ('source', 'target')
        ]
        m = (
            torch.from_numpy(np.array(Image.open(self.root / r['mask'])))
            .unsqueeze(0)
            .float()
            / 255
        )
        filled = s * (1 - m)
        if self.input_mode == 'telea':
            filled = (
                torch.from_numpy(
                    np.array(
                        Image.open(self.root / 'telea' / f"{r['id']}.png").convert(
                            'RGB'
                        )
                    )
                )
                .permute(2, 0, 1)
                .float()
                / 255
            )
        return dict(x=torch.cat((filled, m)), source=s, target=t, mask=m, index=i)
