# from types import SimpleNamespace
# from llm_judge.judge_utils import flip, parse_label, evaluate_prompt

# def test_labels():
#     assert flip('TIE')=='TIE'
#     assert flip(flip('A'))=='A'
#     assert parse_label('B.')=='B'
#     assert parse_label('B because better')=='INVALID'

# class FakeCompletions:
#     def __init__(self,labels):self.labels=iter(labels)
#     def create(self,**kwargs):
#         return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(self.labels)))])

# def test_agreement_and_position_consistency():
#     client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(['A','B'])))
#     sample=[{'question_id':1,'turn':1,'winner':'A',
#              'conversation_a':[{'role':'user','content':'Q'},{'role':'assistant','content':'correct'}],
#              'conversation_b':[{'role':'user','content':'Q'},{'role':'assistant','content':'wrong'}]}]
#     got=evaluate_prompt(client,'model','some prompt',sample)
#     assert got['metrics']['human_agreement']==1.0
#     assert got['metrics']['position_consistency']==1.0
#     assert got['metrics']['pairs']==1

# def test_tie_does_not_silently_improve_accuracy():
#     client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(['TIE','TIE'])))
#     sample=[{'question_id':1,'turn':1,'winner':'A',
#              'conversation_a':[{'role':'assistant','content':'one'}],
#              'conversation_b':[{'role':'assistant','content':'two'}]}]
#     got=evaluate_prompt(client,'model','some prompt',sample)
#     assert got['metrics']['human_agreement']==0
#     assert got['metrics']['position_consistency']==1
#     assert got['metrics']['tie_rate']==1


from types import SimpleNamespace
from llm_judge.judge_utils import flip, parse_label, evaluate_prompt


def test_labels():
    assert flip('TIE') == 'TIE'
    assert flip(flip('A')) == 'A'
    assert parse_label('B.') == 'B'
    assert parse_label('B because better') == 'INVALID'


class FakeCompletions:
    def __init__(self, labels):
        self.labels = iter(labels)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=next(self.labels))
            )]
        )


def make_client(labels):
    completions = FakeCompletions(labels)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def sample(winner='A'):
    return [{
        'question_id': 1, 'turn': 1, 'winner': winner,
        'conversation_a': [{'role': 'assistant', 'content': 'one'}],
        'conversation_b': [{'role': 'assistant', 'content': 'two'}],
    }]


def test_correct_prediction_only_calls_model_once():
    client, completions = make_client(['A'])
    got = evaluate_prompt(client, 'model', 'prompt', sample('A'))
    assert got['metrics'] == {'human_agreement': 1.0, 'pairs': 1}
    assert got['rows'][0]['correct'] == 1
    assert completions.calls == 1


def test_wrong_or_tie_prediction_is_not_correct():
    client, completions = make_client(['TIE'])
    got = evaluate_prompt(client, 'model', 'prompt', sample('A'))
    assert got['metrics']['human_agreement'] == 0.0
    assert got['rows'][0]['prediction'] == 'TIE'
    assert completions.calls == 1
