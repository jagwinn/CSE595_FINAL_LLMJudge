"""Download MT-Bench human judgments and make question-disjoint splits.

The same comparison can have multiple human annotations. We collapse identical
ordered/unordered response pairs to one unique-plurality-vote example, without allowing
duplicated annotations to inflate the number of inference calls.
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

SEED = 595
OUT = Path('data')
OUT.mkdir(exist_ok=True)

raw = load_dataset('lmsys/mt_bench_human_judgments', split='human')
print('Raw annotations:', len(raw))
print('Columns:', raw.column_names)
print('Human labels:', dict(Counter(raw['winner'])))
print('Turn counts:', dict(Counter(raw['turn'])))
print('Distinct question IDs:', len(set(raw['question_id'])))

# Normalize each comparison to a stable A/B order, allowing votes from
# duplicate annotations and reversed presentation order to be combined.
groups = defaultdict(Counter)
examples = {}
for row in raw:
    # a = json.dumps(row['conversation_a'], sort_keys=True, ensure_ascii=False)
    # b = json.dumps(row['conversation_b'], sort_keys=True, ensure_ascii=False)
    
    # Retain only the messages covered by the human judgment.
    # Each turn contains one user message and one assistant response.
    num_messages = 2 * int(row['turn'])

    a_messages = row['conversation_a'][:num_messages]
    b_messages = row['conversation_b'][:num_messages]

    if len(a_messages) != num_messages or len(b_messages) != num_messages:
        continue

    a = json.dumps(a_messages, sort_keys=True, ensure_ascii=False)
    b = json.dumps(b_messages, sort_keys=True, ensure_ascii=False)

    if a == b:
        continue
    is_reversed = a > b
    a_norm, b_norm = (b, a) if is_reversed else (a, b)
    key = (int(row['question_id']), int(row['turn']), a_norm, b_norm)
    winner = row['winner']
    if winner == 'tie':
        label = 'TIE'
    elif winner in ('model_a', 'model_b'):
        label = 'A' if ((winner == 'model_a') != is_reversed) else 'B'
    else:
        raise ValueError(f'Unexpected winner label: {winner}')
    groups[key][label] += 1
    examples[key] = {
        'question_id': int(row['question_id']),
        'turn': int(row['turn']),
        'conversation_a': json.loads(a_norm),
        'conversation_b': json.loads(b_norm),
    }

pairs = []
ambiguous = 0
for key, votes in groups.items():
    ordered = votes.most_common()
    if len(ordered) > 1 and ordered[0][1] == ordered[1][1]:
        ambiguous += 1
        continue  # Discard unresolved vote ties; not an instruction to predict TIE.
    rec = dict(examples[key])
    rec['winner'] = ordered[0][0]
    rec['vote_counts'] = dict(votes)
    rec['n_human_votes'] = sum(votes.values())
    pairs.append(rec)

# Split by question, never by row, to prevent repeated questions leaking.
qids = sorted({p['question_id'] for p in pairs})
rng = random.Random(SEED)
rng.shuffle(qids)
n = len(qids)
# 50/25/25 by unique questions (40/20/20 when n=80).
cut1, cut2 = round(n * .5), round(n * .75)
qid_sets = {
    'dev': set(qids[:cut1]),
    'val': set(qids[cut1:cut2]),
    'test': set(qids[cut2:]),
}

for split, ids in qid_sets.items():
    records = [p for p in pairs if p['question_id'] in ids]
    rng.shuffle(records)
    path = OUT / f'{split}.jsonl'
    with path.open('w') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{split}: {len(ids)} questions, {len(records)} unique comparisons -> {path}')
print('Unresolved vote ties omitted:', ambiguous)
print('Plurality labels:', dict(Counter(p['winner'] for p in pairs)))
print('Ready. Inspect one record in data/dev.jsonl to see its structure.')
