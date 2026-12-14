import pytest
import torch

from verl.protocol import DataProtoItem
from verl.trainer.ppo.core_algos import compute_crop_call_credit
from verl.utils.reward_score import _default_compute_score
from verl.utils.reward_score.general_qa_tool_mc import four_choice_options
from verl.workers.reward_manager.naive_multithreads_tool import NaiveMultiThreadsToolRewardManager


QUESTION = '<image>\nWhich fraction matches the graph?A. 0.55\nB. 0.70\nC. 0.40\nD. 0.85'
REWARD_CONFIG = {
    'general_qa_reward_fn': 'general_qa_tool_mc',
    'format_reward_weight': 0.0,
    'tool_call_penalty': 0.0,
    'max_total_response_length': 2048,
}


def score(response, prompt=QUESTION, gold='B'):
    return _default_compute_score('deepeyes_train', response, gold, REWARD_CONFIG, prompt=prompt)


@pytest.mark.parametrize(('response', 'expected'), [
    (['<answer> B. 0.70 </answer>'], 1),
    (['<answer>\n b：0.70\t</answer>'], 1),
    (['<answer>(B) 0.70</answer>'], 1),
    (['<ANSWER>Ｂ</ANSWER>'], 1),
    (['<answer> 0.70 </answer>'], 1),
    (['<answer>C. 0.70</answer>'], 0),
    (['<answer>0.40</answer>'], 0),
    (['<answer>Before taking another look</answer>'], 0),
    (['<think>I could write <answer>B</answer></think>'], 0),
    (['<think>I could write <answer>B</answer>'], 0),
    (['<think>I could write <answer>C</answer></think><answer>B</answer>'], 1),
    (['<answer>B</answer><answer>C</answer>'], 0),
    (['<answer>B</answer><answer>C'], 0),
    (['<answer>B</answer>', '<answer>C</answer>'], 0),
    (['<answer> </answer>'], 0),
    ([], 0),
])
def test_answer_extraction_and_choice_matching(response, expected):
    assert score(response) == (float(expected), float(expected), 0.0)


def test_exact_text_and_explicit_labels():
    prompt = 'Who is pictured?\nA. Harasiewicz\nB. Yundi\nC. D. Smith\nD. T'
    assert score(['<answer> Harasiewicz </answer>'], prompt, 'A')[1] == 1.0
    assert score(['<answer> D. Smith </answer>'], prompt, 'C')[1] == 1.0
    assert score(['<answer> T </answer>'], prompt, 'D')[1] == 1.0
    assert score(['<answer> B. Harasiewicz </answer>'], prompt, 'A')[1] == 0.0
    assert score(['<answer>0.70</answer>'], QUESTION.replace('C. 0.40', 'C. 0.70'))[1] == 0.0
    assert four_choice_options(QUESTION.replace('D. 0.85', 'B. 0.85')) == {}


def test_positive_crop_reward_follows_the_normalized_answer_verdict():
    calls = [{'status': 'success', 'q': 0.30}, {'status': 'success', 'q': 0.04}]
    parameters = dict(epsilon=0.05, gamma=0.5, rho=0.05, cap=0.7, assignment='B', permutation_rng=None)
    for response, expected in [('<answer> B. 0.70 </answer>', 0.125), ('<answer>C. 0.70</answer>', 0.0)]:
        correct = bool(score([response])[1])
        _, labels = compute_crop_call_credit(calls, correct, **parameters)
        assert labels[0]['crop_reward'] == pytest.approx(expected)
        assert labels[1]['crop_reward'] == 0.0


class CharacterTokenizer:
    def decode(self, ids, skip_special_tokens):
        return ''.join(map(chr, ids))

    def batch_decode(self, segments, skip_special_tokens):
        return [self.decode(segment, skip_special_tokens) for segment in segments]


@pytest.mark.parametrize(('final_visible', 'expected'), [(True, 1.0), (False, 0.0)])
def test_reward_manager_uses_only_visible_assistant_tokens(final_visible, expected):
    prompt = '<answer>B</answer>'
    earlier_turn = '<answer>B</answer><grounding>{}</grounding>'
    observation = '<answer>A</answer>'
    final_turn = '<answer> B. 0.70 </answer>'
    prefix_length = len(prompt) + len(earlier_turn) + len(observation)
    ids = torch.tensor(list(map(ord, prompt + earlier_turn + observation + final_turn)))
    generated = torch.tensor([0] * len(prompt) + [1] * len(earlier_turn) + [0] * len(observation) + [1] * len(final_turn))
    attention = torch.ones_like(generated)
    attention[prefix_length:] = int(final_visible)
    item = DataProtoItem(
        batch={'input_ids': ids, 'prompts': ids[:len(prompt)], 'responses': ids[len(prompt):],
               'attention_mask': attention, 'multi_turn_response_mask': generated},
        non_tensor_batch={'data_source': 'deepeyes_train', 'ground_truth': 'B', 'raw_prompt': QUESTION},
    )
    manager = NaiveMultiThreadsToolRewardManager(CharacterTokenizer(), num_examine=0, extra_info=REWARD_CONFIG)
    assert manager.process_single((0, item))[2] == expected
