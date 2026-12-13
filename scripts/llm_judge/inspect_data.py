"""No GPU needed. Show counts/labels without printing private conversation text."""
import json
from collections import Counter
from pathlib import Path
for split in ('dev','val','test'):
    path=Path('data')/f'{split}.jsonl'
    if not path.exists():
        print(f'{path}: missing; run python prepare_data.py')
        continue
    rows=[json.loads(line) for line in path.open(encoding='utf-8') if line.strip()]
    print(split,'pairs:',len(rows),'unique questions:',len({r['question_id'] for r in rows}),
          'turns:',dict(Counter(r['turn'] for r in rows)),
          'labels:',dict(Counter(r['winner'] for r in rows)))
