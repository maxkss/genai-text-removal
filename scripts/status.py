import json
from pathlib import Path
for p in sorted(Path('runs').glob('*/status.json')):
    print(p.parent.name, json.dumps(json.loads(p.read_text()),ensure_ascii=False))
