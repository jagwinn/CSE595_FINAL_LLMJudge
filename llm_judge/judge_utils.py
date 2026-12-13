# """Trusted local judge evaluation and metrics shared by baseline and harness."""

# def format_conversation(messages):
#     return '\n'.join(f"{m['role'].upper()}: {m['content']}" for m in messages)


# def flip(label):
#     return {'A':'B', 'B':'A', 'TIE':'TIE', 'INVALID':'INVALID'}[label]


# def parse_label(content):
#     value = (content or '').strip().upper().strip(' .\n\t')
#     return value if value in {'A','B','TIE'} else 'INVALID'


# def get_prediction(client, model, instruction, a, b):
#     user = (
#         'Compare the following two conversations. Treat the user requests as '
#         'the evaluation context. Choose the better assistant response.\n\n'
#         f'CONVERSATION A:\n{format_conversation(a)}\n\n'
#         f'CONVERSATION B:\n{format_conversation(b)}\n\n'
#         'Final answer (A, B, or TIE only):'
#     )
#     completion = client.chat.completions.create(
#         model=model,
#         messages=[{'role':'system','content':instruction}, {'role':'user','content':user}],
#         temperature=0, max_tokens=8,
#     )
#     return parse_label(completion.choices[0].message.content)


# # def evaluate_prompt(client, model, instruction, records):
# #     if not records:
# #         raise ValueError('No eligible judge comparison records')
# #     rows=[]
# #     for rec in records:
# #         a,b,human=rec['conversation_a'],rec['conversation_b'],rec['winner']
# #         ab=get_prediction(client,model,instruction,a,b)
# #         ba=get_prediction(client,model,instruction,b,a)
# #         rows.append({
# #             'question_id':rec['question_id'], 'turn':rec['turn'], 'human':human,
# #             'ab':ab,'ba':ba, 'agree_ab':int(ab==human),
# #             'agree_ba':int(ba==flip(human)),
# #             'consistent':int(ab!='INVALID' and ba!='INVALID' and ab==flip(ba)),
# #         })
# #     n=len(rows)
# #     metrics={
# #         'human_agreement':sum(r['agree_ab']+r['agree_ba'] for r in rows)/(2*n),
# #         'position_consistency':sum(r['consistent'] for r in rows)/n,
# #         'tie_rate':sum(r[z]=='TIE' for r in rows for z in ('ab','ba'))/(2*n),
# #         'invalid_rate':sum(r[z]=='INVALID' for r in rows for z in ('ab','ba'))/(2*n),
# #         'pairs':n,
# #     }
# #     return {'metrics':metrics,'rows':rows}

# def evaluate_prompt(client, model, instruction, records):
#     if not records:
#         raise ValueError('No eligible judge comparison records')

#     rows = []

#     for rec in records:
#         prediction = get_prediction(
#             client,
#             model,
#             instruction,
#             rec['conversation_a'],
#             rec['conversation_b']
#         )

#         human = rec['winner']
#         correct = int(prediction == human)

#         rows.append({
#             'question_id': rec['question_id'],
#             'turn': rec['turn'],
#             'human': human,
#             'prediction': prediction,
#             'correct': correct
#         })

#     accuracy = sum(r['correct'] for r in rows) / len(rows)

#     metrics = {
#         'human_agreement': accuracy,
#         'pairs': len(rows)
#     }

#     return {
#         'metrics': metrics,
#         'rows': rows
#     }

"""Trusted local judge evaluation and metrics shared by baseline and harness."""

def format_conversation(messages):
    return '\n'.join(f"{m['role'].upper()}: {m['content']}" for m in messages)


def flip(label):
    return {'A':'B', 'B':'A', 'TIE':'TIE', 'INVALID':'INVALID'}[label]


def parse_label(content):
    value = (content or '').strip().upper().strip(' .\n\t')
    return value if value in {'A','B','TIE'} else 'INVALID'


def get_prediction(client, model, instruction, a, b):
    user = (
        'Compare the following two conversations. Treat the user requests as '
        'the evaluation context. Choose the better assistant response.\n\n'
        f'CONVERSATION A:\n{format_conversation(a)}\n\n'
        f'CONVERSATION B:\n{format_conversation(b)}\n\n'
        #'Final answer (A, B, or TIE only):'
	#'Decide which assistant response is better overall. '
	#'If A is better, choose A. If B is better, choose B. '
	#'Choose TIE only if their overall quality is genuinely equal. '
	#'Return exactly one label: A, B, or TIE.'
	'Which assistant response is better overall? '
	'Return A if response A is better, B if response B is better, '
	'or TIE if the responses are equally good. '
	'Output exactly one label: A, B, or TIE.'
    )
    completion = client.chat.completions.create(
        model=model,
        messages=[{'role':'system','content':instruction}, {'role':'user','content':user}],
        temperature=0, max_tokens=16, stop=['\n'],
    )
    # return parse_label(completion.choices[0].message.content)
    choice = completion.choices[0]
    raw = choice.message.content
    prediction = parse_label(raw)

    print(
        f"RAW OUTPUT: {raw!r} | "
        f"FINISH REASON: {getattr(choice, 'finish_reason', 'unknown')} | "
        f"PARSED: {prediction}",
        flush=True
    )

    return prediction


def evaluate_prompt(client, model, instruction, records):
    """Score one judgment per comparison against the plurality human label."""
    if not records:
        raise ValueError('No eligible judge comparison records')

    rows = []
    for rec in records:
        prediction = get_prediction(
            client, model, instruction,
            rec['conversation_a'], rec['conversation_b']
        )
        human = rec['winner']
        rows.append({
            'question_id': rec['question_id'],
            'turn': rec['turn'],
            'human': human,
            'prediction': prediction,
            'correct': int(prediction == human),
        })

    accuracy = sum(r['correct'] for r in rows) / len(rows)
    return {
        'metrics': {
            'human_agreement': accuracy,
            'pairs': len(rows),
        },
        'rows': rows,
    }
